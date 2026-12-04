"""P0 preflight: six acceptance checks before any scored run."""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import gymnasium as gym  # noqa: E402
import mani_skill.envs  # noqa: E402
from esm_vla.sim import env as esm_env  # noqa: F401,E402
from esm_vla.sim.perception import DEPTH_SCALE, camera_rays  # noqa: E402

OUT = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else "runs/sim/preflight"
os.makedirs(OUT, exist_ok=True)
res = {}


def log(name, **kw):
    res[name] = kw
    print(f"[{name}] " + json.dumps(kw, ensure_ascii=False)[:400])


def make_env():
    return gym.make("ESMTabletop-v1", obs_mode="rgb+depth+segmentation",
                    control_mode="pd_ee_delta_pose", render_mode="rgb_array",
                    num_envs=1, sim_backend="physx_cpu")


# ---------------------------------------------------------------- 1. CUDA
x = torch.randn(2048, 2048, device="cuda")
y = (x @ x).sum().item()
log("cuda", ok=True, gpu=torch.cuda.get_device_name(0),
    vram_gb=round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1),
    sample=round(float(y), 1))

env = make_env()
layout = {"red": [0.10, -0.10, 0.0225], "blue": [0.10, 0.10, 0.0225],
          "green": [0.22, -0.10, 0.0225], "yellow": [0.22, 0.10, 0.0225]}
env.unwrapped.spawn_poses = [layout[c] for c in env.unwrapped.obj_names]
obs, _ = env.reset(seed=7)
env.unwrapped.settle(10)
obs, *_ = env.step(np.zeros((1, 7), dtype=np.float32))

# ------------------------------------------------------- 2. render + noise
sd = obs["sensor_data"]["base_camera"]
rgb = sd["rgb"][0].cpu().numpy()
depth = sd["depth"][0, ..., 0].cpu().numpy().astype(np.float32) / DEPTH_SCALE
seg = sd["segmentation"][0, ..., 0].cpu().numpy().astype(np.int32)
rng = np.random.default_rng(0)
depth_n = depth + rng.normal(0, 0.0025, depth.shape)
from PIL import Image  # noqa: E402
Image.fromarray(rgb).save(os.path.join(OUT, "frame_rgb.png"))
Image.fromarray(((depth_n - depth_n.min()) / max(1e-6, depth_n.max() - depth_n.min()) * 255)
                .astype(np.uint8)).save(os.path.join(OUT, "frame_depth.png"))
np.save(os.path.join(OUT, "frame_seg.npy"), seg)
log("render", rgb_shape=list(rgb.shape), depth_dtype=str(sd["depth"].dtype),
    depth_range_mm=[float(sd["depth"].min()), float(sd["depth"].max())],
    n_labels=len(np.unique(seg)), bytes=os.path.getsize(os.path.join(OUT, "frame_rgb.png")))

# ------------------------------------------- 3. determinism + reprojection
env2 = make_env()
env2.unwrapped.spawn_poses = [layout[c] for c in env2.unwrapped.obj_names]
obs2, _ = env2.reset(seed=7)
env2.unwrapped.settle(10)
obs2, *_ = env2.step(np.zeros((1, 7), dtype=np.float32))
same_qpos = torch.allclose(obs["agent"]["qpos"], obs2["agent"]["qpos"], atol=1e-8)
same_rgb = bool(np.array_equal(obs["sensor_data"]["base_camera"]["rgb"].cpu().numpy(),
                              obs2["sensor_data"]["base_camera"]["rgb"].cpu().numpy()))

sp = obs["sensor_param"]["base_camera"]
K = np.asarray(sp["intrinsic_cv"][0].cpu().numpy(), dtype=np.float64)
E = np.asarray(sp["extrinsic_cv"][0].cpu().numpy(), dtype=np.float64)
_R, _t = E[:, :3], E[:, 3]
M = np.eye(4)
M[:3, :3], M[:3, 3] = _R.T, -_R.T @ _t

errs = []
idmap = env.unwrapped.segmentation_id_map
for i, a in enumerate(env.unwrapped.objs):
    lab = a.per_scene_id if hasattr(a, "per_scene_id") else a._objs[0].per_scene_id
    mask = seg == int(lab)
    if mask.sum() < 30:
        continue
    pts = camera_rays(K, M, mask, depth)
    est = np.median(pts, axis=0)
    gt = env.unwrapped.true_poses()[i]
    errs.append(dict(obj=env.unwrapped.obj_names[i], est=est.tolist(),
                     gt=gt.tolist(), xy_err=float(np.linalg.norm(est[:2] - gt[:2])),
                     z_err=float(abs(est[2] - (gt[2] + 0.0225)))))
log("reprojection", same_qpos=same_qpos, same_rgb=same_rgb,
    max_xy_err=round(max(e["xy_err"] for e in errs), 4) if errs else None,
    z_vs_top=round(max(e["z_err"] for e in errs), 4) if errs else None,
    per_obj=errs)

# ------------------------------------------------- 4. controller directions
p0 = env.unwrapped.tcp_pos.copy()
for _ in range(6):
    env.unwrapped.step(torch.tensor([[0.3, 0, 0, 0, 0, 0, -1]], dtype=torch.float32))
p1 = env.unwrapped.tcp_pos.copy()
for _ in range(6):
    env.unwrapped.step(torch.tensor([[-0.3, 0, 0, 0, 0, 0, 1]], dtype=torch.float32))
p2 = env.unwrapped.tcp_pos.copy()
env.unwrapped.step(torch.tensor([[0, 0, 0.3, 0, 0, 0, -1]], dtype=torch.float32))
p3 = env.unwrapped.tcp_pos.copy()
log("control", dx_up=round(float(p1[0] - p0[0]), 4),
    dx_down=round(float(p2[0] - p1[0]), 4), dz_up=round(float(p3[2] - p2[2]), 4),
    ctrl=env.unwrapped.agent.control_mode, action_dim=int(env.action_space.shape[-1]))

env.close()
env2.close()

# ------------------------------------------------------------- 6. LLM check
from esm_vla.planning.planner import LLMPlanner  # noqa: E402
lp = LLMPlanner(cache_path=os.path.join(OUT, "llm_cache.json"))
fixture = '{"object": "red", "event": "relocate", "ordinal": 2, "side": "-", "mode": "absolute", "anchor": null}'
from esm_vla.planning.planner import _extract_json  # noqa: E402
log("llm_fixture", parsed=_extract_json(fixture) is not None)
try:
    out = lp._call('Return JSON only: {"ok": true}')
    log("llm_live", ok=True, raw=out[:120], latency=round(lp.latencies[-1], 2) if lp.latencies else None)
except Exception as e:
    log("llm_live", ok=False, error=str(e)[:200])

with open(os.path.join(OUT, "preflight.json"), "w") as f:
    json.dump(res, f, indent=1, ensure_ascii=False)
print("PREFLIGHT_DONE")
