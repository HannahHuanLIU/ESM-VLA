"""Rebuild the short-horizon demonstrations with an 18-dim proprio vector.

prop = [9 joint angles, 3 TCP position, 6 TCP rotation (first two rotation-matrix
columns)]. TCP pose is recomputed by forward kinematics from the stored joint
angles, so no re-collection is needed.
"""
import sys

import numpy as np
import torch

sys.path.insert(0, "/root/esm/src")
import gymnasium as gym  # noqa: E402
import mani_skill.envs  # noqa: E402
from esm_vla.sim import env as E  # noqa: F401,E402

SRC = "/root/esm/runs/sim/short/learned/demos.npz"
DST = "/root/esm/runs/sim/short/learned/demos_v2.npz"


def quat_to_rot6d(q):
    w, x, y, z = [float(v) for v in q]
    R = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])
    return np.concatenate([R[:, 0], R[:, 1]])


d = np.load(SRC)
q9 = d["qpos"][:, :9]
N = len(q9)
print("samples", N, "stored prop dim", d["qpos"].shape[1])

env = gym.make("ESMTabletop-v1", obs_mode="rgb", control_mode="pd_ee_delta_pose",
               num_envs=1, sim_backend="physx_cpu")
env.unwrapped.spawn_poses = [[0.05, -0.1, 0.0225]] * 4
env.reset(seed=0)
robot = env.unwrapped.agent.robot

prop = np.zeros((N, 18), dtype=np.float32)
uniq, inv = np.unique(q9, axis=0, return_inverse=True)
print("unique joint configs", len(uniq))
cache = {}
for i, q in enumerate(uniq):
    qt = torch.tensor(q[None, :], dtype=torch.float32)
    robot.set_qpos(qt)
    try:
        robot.compute_forward_kinematics(qt)
    except Exception:
        pass
    p = env.unwrapped.agent.tcp_pose.p[0].cpu().numpy()
    quat = env.unwrapped.agent.tcp_pose.q[0].cpu().numpy()
    cache[i] = np.concatenate([q, p, quat_to_rot6d(quat)]).astype(np.float32)

for j in range(N):
    prop[j] = cache[inv[j]]

out = {k: d[k] for k in d.files if k != "qpos"}
out["prop"] = prop
np.savez_compressed(DST, **out)
print("wrote", DST, "prop", prop.shape)
print("tcp pos range", np.round(prop[:, 9:12].min(0), 3), np.round(prop[:, 9:12].max(0), 3))
print("rot6d std", np.round(prop[:, 12:18].std(0), 4))
