"""Runtime session: observation pipeline + shared top-down waypoint executor."""
from __future__ import annotations

import numpy as np
import torch

from ..memory.store import EventDetector, MemoryStore, SnapshotBank
from .perception import DEPTH_SCALE, Tracker, detect

POS_SCALE = 0.1          # normalized action 1.0 == 0.1 m (panda pos bounds)
GRIP_CLOSE = -1.0   # Panda gripper: -1 closes (finger qpos -> 0.04)
GRIP_OPEN = 1.0     # +1 opens   (finger qpos -> 0.0, 8 cm gap)
OBS_EVERY = 3            # control steps between perception updates


def _cam(sensor_param: dict):
    """Return (K, cam2world) in the OpenCV convention (z forward, y down)."""
    sp = sensor_param["base_camera"]
    K = np.asarray(sp["intrinsic_cv"][0].cpu().numpy(), dtype=np.float64)
    if "extrinsic_cv" in sp:
        E = np.asarray(sp["extrinsic_cv"][0].cpu().numpy(), dtype=np.float64)
        R, t = E[:, :3], E[:, 3]
        M = np.eye(4)
        M[:3, :3], M[:3, 3] = R.T, -R.T @ t
        return K, M
    if "cam2world_cv" in sp:
        return K, np.asarray(sp["cam2world_cv"][0].cpu().numpy(), dtype=np.float64)
    raise KeyError("no cv camera matrix in sensor_param")


class Session:
    """One episode: perception, memory updates and scripted transport."""

    def __init__(self, env, cfg: dict):
        self.env = getattr(env, "unwrapped", env)
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.get("seed", 0))
        self.t = 0
        self.wall = 0.0
        self.store = MemoryStore()
        self.tracker = Tracker()
        self.detector = EventDetector(self.store)
        self.snap = SnapshotBank(stride=cfg.get("snapshot_stride", 3), cap=cfg.get("snapshot_cap", 400))
        self.dets: dict = {}
        self.obs = None
        self._exclude = None
        self.noise_mm = cfg.get("depth_noise_mm", 2.5)
        self.track_stats = {"versions": 0, "events": 0, "plan_calls": 0, "cache_hits": 0}
        self.recording = False
        self.rec_every = 8
        self.rec_actions = []
        self.rec_frames = []
        self.rec_qpos = []
        self.rec_pos = []
        self.rec_tcp = []
        self.rec_tid = None

    # ------------------------------------------------------------- perception
    def _exclude_ids(self) -> set:
        """Segment ids that are not manipulable objects (robot body, table, ground)."""
        if self._exclude is None:
            ids = set()
            keep = {getattr(a, "name", "") for a in self.env.objs}
            actors = self.env.scene.actors
            it = actors.values() if isinstance(actors, dict) else actors
            for a in it:
                nm = getattr(a, "name", "") or ""
                pid = getattr(a, "per_scene_id", None)
                if pid is None or nm in keep:
                    continue
                ids.add(int(pid.item()) if hasattr(pid, "item") else int(pid))
            try:
                for link in self.env.agent.robot.links:
                    pid = link.per_scene_id
                    ids.add(int(pid.reshape(-1)[0].item()))
            except Exception:
                for link in self.env.agent.robot.links:
                    for ob in link._objs:
                        try:
                            ids.add(int(ob.entity.per_scene_id))
                        except Exception:
                            pass
            ids.discard(0)
            self._exclude = ids
        return self._exclude

    def observe(self):
        obs = self.obs
        sd = obs["sensor_data"]["base_camera"]
        rgb = sd["rgb"][0].cpu().numpy()
        depth = sd["depth"][0, ..., 0].cpu().numpy().astype(np.float32) / DEPTH_SCALE
        if self.noise_mm > 0:
            depth = depth + self.rng.normal(0, self.noise_mm / 1000.0, depth.shape).astype(np.float32)
            depth = np.clip(depth, 0, None)
        seg = sd["segmentation"][0, ..., 0].cpu().numpy().astype(np.int32)
        K, cam2world = _cam(obs["sensor_param"])

        dets = detect(seg, depth, K, cam2world, self._exclude_ids(), self.rng, rgb=rgb)
        assigned = self.tracker.step(dets)
        self.dets = assigned

        positions = {tid: d.centroid for tid, d in assigned.items()}
        published = {}
        for tid, d in assigned.items():
            vid = self.store.add_version(tid, d.centroid, tau=self.t, eta=self.t)
            published[tid] = vid
            self.track_stats["versions"] += 1
        n_before = len(self.store.events)
        self.detector.observe(self.t, positions, published)
        self.track_stats["events"] += len(self.store.events) - n_before
        self.snap.maybe_add(self.t, positions)
        self.t += 1
        return assigned

    def frame96(self) -> np.ndarray:
        rgb = self.obs["sensor_data"]["base_camera"]["rgb"][0].cpu().numpy()
        small = rgb[::5, ::5][:96, :96]
        out = np.zeros((96, 96, 3), dtype=np.uint8)
        h, w = small.shape[:2]
        out[:min(96, h), :min(96, w)] = small[:96, :96]
        return out

    def prop(self) -> np.ndarray:
        """Proprioception: joint angles + measured TCP pose (18 dims).

        The goal is expressed in the base frame, so exposing the TCP pose lets
        the policy compute the residual directly instead of learning forward
        kinematics from a few hundred demonstrations. Rotation uses the 6D
        matrix-column form to avoid quaternion sign flips.
        """
        pose = self.env.agent.tcp_pose
        p = pose.p[0].cpu().numpy().astype(np.float32)
        q = pose.q[0].cpu().numpy().astype(np.float64)
        w, x, y, z = q
        R = np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        return np.concatenate([self.qpos(), p, R[:, 0], R[:, 1]]).astype(np.float32)

    def qpos(self) -> np.ndarray:
        q = self.obs["agent"]["qpos"][0].cpu().numpy()
        return np.asarray(q, dtype=np.float32)

    def color_map(self) -> dict:
        return {tid: self.tracker.tracks[tid].color for tid in self.tracker.tracks}

    def find_by_color(self, color: str):
        for tid, tr in self.tracker.tracks.items():
            if tr.color == color:
                return tid
        return None

    def est_pos(self, tid: int):
        tr = self.tracker.tracks.get(tid)
        if tr is None:
            return None
        return self.store.available_pos(tid, self.t)

    # --------------------------------------------------------------- stepping
    def _act(self, action: np.ndarray):
        a = torch.tensor(action, dtype=torch.float32).unsqueeze(0)
        self.obs, _, _, _, _ = self.env.step(a)
        self.wall += 1.0 / self.cfg.get("control_hz", 20)
        if getattr(self, "recording", False):
            self.rec_actions.append(np.asarray(action, dtype=np.float32))
            if len(self.rec_actions) % self.rec_every == 0:
                self.rec_frames.append(self.frame96())
                self.rec_qpos.append(self.prop())
                self.rec_tcp.append(np.asarray(self.env.tcp_pos, dtype=np.float32))
                self.rec_pos.append(self.est_pos(self.rec_tid)
                                    if self.rec_tid is not None else None)

    def goto(self, target, grip: float, tol: float = 0.012, max_steps: int = 60,
             observe: bool = True) -> bool:
        target = np.asarray(target, dtype=np.float64)
        for i in range(max_steps):
            tcp = self.env.tcp_pos
            err = target - tcp
            if np.linalg.norm(err) < tol:
                break
            d = np.clip(err * 4.0, -0.03, 0.03) / POS_SCALE
            self._act(np.concatenate([d, [0, 0, 0, grip]]))
            if observe and i % OBS_EVERY == 0:
                self.observe()
        return bool(np.linalg.norm(target - self.env.tcp_pos) < tol * 2)

    def close_gripper(self, steps: int = 14):
        for i in range(steps):
            self._act(np.array([0, 0, 0, 0, 0, 0, GRIP_CLOSE]))
            if i % OBS_EVERY == 0:
                self.observe()

    def open_gripper(self, steps: int = 12):
        for i in range(steps):
            self._act(np.array([0, 0, 0, 0, 0, 0, GRIP_OPEN]))
            if i % OBS_EVERY == 0:
                self.observe()

    def settle(self, steps: int = 10):
        for i in range(steps):
            self._act(np.array([0, 0, 0, 0, 0, 0, GRIP_CLOSE]))
            if i % OBS_EVERY == 0:
                self.observe()

    def go_home(self):
        home = np.array(self.cfg.get("home_tcp", [0.12, 0.0, 0.30]))
        self.goto(home, GRIP_OPEN, tol=0.02, max_steps=70)

    # -------------------------------------------------------------- transport
    def grasp_object(self, tid: int, lift: float = 0.06):
        """Scripted grasp used to enter the short-horizon start state."""
        p = self.est_pos(tid)
        if p is None:
            return None
        self.goto(np.array([p[0], p[1], p[2] + 0.10]), GRIP_OPEN, tol=0.02, max_steps=60)
        self.goto(np.array([p[0], p[1], p[2]]), GRIP_OPEN, tol=0.006, max_steps=50)
        self.close_gripper(14)
        self.goto(np.array([p[0], p[1], p[2] + lift]), GRIP_CLOSE, tol=0.02, max_steps=40)
        return p

    def transport_and_release(self, dest_xy, dest_z: float, retreat: float = 0.10):
        """Everything after the grasp: carry to the target, release, withdraw."""
        self.goto(np.array([dest_xy[0], dest_xy[1], dest_z]), GRIP_CLOSE,
                  tol=0.008, max_steps=110)
        self.open_gripper(14)
        self.goto(np.array([dest_xy[0], dest_xy[1], dest_z + retreat]), GRIP_OPEN,
                  tol=0.02, max_steps=40)
        return dict(ok=True, grasped=True, released=True)

    def pick_and_place(self, tid: int, dest_xy, dest_top_z: float = 0.045,
                       grasp_below_top: float = 0.000, lift_z: float = 0.15) -> dict:
        """Scripted top-down transport of the object tracked as `tid`.

        All positions come from memory estimates; grasp success is judged from
        observations (the tracked position rises with the gripper), never from
        simulator state.
        """
        log = {"ok": False, "grasped": False, "released": False, "target_obj": int(tid)}
        p = self.est_pos(tid)
        if p is None:
            log["error"] = "no_estimate"
            return log
        grasp_z = p[2] - grasp_below_top
        self.goto(np.array([p[0], p[1], p[2] + 0.10]), GRIP_OPEN, tol=0.02, max_steps=60)
        self.goto(np.array([p[0], p[1], grasp_z]), GRIP_OPEN, tol=0.008, max_steps=50)
        self.close_gripper()
        self.goto(np.array([p[0], p[1], grasp_z + lift_z]), GRIP_CLOSE, tol=0.02, max_steps=50)

        p2 = self.est_pos(tid)
        log["grasped"] = bool(p2 is not None and (p2[2] - p[2]) > 0.04)

        self.goto(np.array([dest_xy[0], dest_xy[1], grasp_z + lift_z]), GRIP_CLOSE,
                  tol=0.012, max_steps=80)
        place_z = dest_top_z - grasp_below_top
        self.goto(np.array([dest_xy[0], dest_xy[1], place_z]), GRIP_CLOSE, tol=0.008, max_steps=45)
        self.open_gripper()
        self.goto(np.array([dest_xy[0], dest_xy[1], place_z + lift_z]), GRIP_OPEN,
                  tol=0.02, max_steps=40)
        log["released"] = True
        log["ok"] = True
        return log
