"""Custom ManiSkill3 tabletop environment: multi-object, fixed top-down grasp."""
from __future__ import annotations

import numpy as np
import sapien
import torch

from mani_skill.agents.robots import Panda
from mani_skill.envs.sapien_env import BaseEnv
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import sapien_utils
from mani_skill.utils.building import actors
from mani_skill.utils.registration import register_env
from mani_skill.utils.scene_builder.table import TableSceneBuilder
from mani_skill.utils.structs.pose import Pose

OBJ_COLORS = {
    "red": [0.85, 0.10, 0.10, 1.0],
    "blue": [0.10, 0.30, 0.85, 1.0],
    "green": [0.10, 0.65, 0.20, 1.0],
    "yellow": [0.90, 0.75, 0.10, 1.0],
    "purple": [0.55, 0.15, 0.70, 1.0],
}

CUBE_HALF = 0.0225  # 4.5 cm cube


@register_env("ESMTabletop-v1", max_episode_steps=4000)
class ESMTabletopEnv(BaseEnv):
    """Four 4.5 cm cubes on a table, fixed base Panda, top-down grasp.

    The environment exposes privileged placement helpers used only by the
    simulator shell (never by the method under test).
    """

    SUPPORTED_ROBOTS = ["panda"]
    agent: Panda

    def __init__(self, *args, num_objs: int = 4, robot_uids="panda", **kwargs):
        self.num_objs = num_objs
        self.obj_names = ["red", "blue", "green", "yellow"][:num_objs]
        self.spawn_poses = [[0.0, 0.0, CUBE_HALF]] * num_objs
        self.sensor_cam_eye_pos = [0.95, 0.0, 0.95]
        self.sensor_cam_target_pos = [0.10, 0.0, 0.02]
        self.human_cam_eye_pos = [1.05, -0.55, 1.00]
        self.human_cam_target_pos = [0.10, 0.0, 0.02]
        super().__init__(*args, robot_uids=robot_uids, **kwargs)

    # ---------------------------------------------------------------- sensors
    @property
    def _default_sensor_configs(self):
        pose = sapien_utils.look_at(
            eye=self.sensor_cam_eye_pos, target=self.sensor_cam_target_pos
        )
        return [CameraConfig("base_camera", pose, 640, 480, np.pi / 3, 0.01, 100)]

    @property
    def _default_human_render_camera_configs(self):
        pose = sapien_utils.look_at(
            eye=self.human_cam_eye_pos, target=self.human_cam_target_pos
        )
        return [CameraConfig("render_camera", pose, 800, 600, np.pi / 4, 0.01, 100)]

    # ------------------------------------------------------------------ build
    def _load_agent(self, options: dict):
        super()._load_agent(options, sapien.Pose(p=[-0.615, 0, 0]))

    def _load_scene(self, options: dict):
        self.table_scene = TableSceneBuilder(self, robot_init_qpos_noise=0.0)
        self.table_scene.build()
        self.objs = []
        for name in self.obj_names:
            a = actors.build_cube(
                self.scene,
                half_size=CUBE_HALF,
                color=OBJ_COLORS[name],
                name=f"obj_{name}",
                initial_pose=sapien.Pose(p=[0, 0, CUBE_HALF]),
            )
            self.objs.append(a)

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            self.table_scene.initialize(env_idx)
            for i, a in enumerate(self.objs):
                p = torch.tensor([self.spawn_poses[i]], dtype=torch.float32)
                p = p.repeat(len(env_idx), 1)
                a.set_pose(Pose.create_from_pq(p))

    def _get_obs_extra(self, info: dict):
        return {}

    def evaluate(self):
        return {}

    def compute_dense_reward(self, obs, action, info):
        return torch.zeros(self.num_envs, device=self.device)

    def compute_normalized_dense_reward(self, obs, action, info):
        return torch.zeros(self.num_envs, device=self.device)

    # ------------------------------------------------------- privileged hooks
    def true_poses(self) -> np.ndarray:
        """Evaluator-only ground truth object positions (base frame)."""
        return np.stack([a.pose.p[0].cpu().numpy() for a in self.objs])

    def place_objects(self, poses: np.ndarray):
        """Teleport objects (simulator shell only, used for layout setup)."""
        with torch.device(self.device):
            for i, a in enumerate(self.objs):
                p = torch.tensor([poses[i]], dtype=torch.float32)
                a.set_pose(Pose.create_from_pq(p))
        self.settle(6)

    def settle(self, n: int = 8):
        """Hold the current end-effector pose while contacts relax.

        Uses the controller (zero delta action) rather than raw physics steps,
        so the arm does not drift to its zero joint configuration.
        """
        z = torch.zeros((self.num_envs, 7), device=self.device)
        for _ in range(n):
            self.step(z)

    def set_obj_pose(self, idx: int, pos, yaw: float = 0.0):
        with torch.device(self.device):
            q = torch.tensor([[np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]], dtype=torch.float32)
            p = torch.tensor([pos], dtype=torch.float32)
            self.objs[idx].set_pose(Pose.create_from_pq(p, q))

    @property
    def tcp_pos(self) -> np.ndarray:
        return self.agent.tcp_pose.p[0].cpu().numpy()

    def is_grasped(self, idx: int) -> bool:
        return bool(self.agent.is_grasping(self.objs[idx])[0].item())

    def render_human(self) -> np.ndarray:
        return self.render()[0].cpu().numpy()
