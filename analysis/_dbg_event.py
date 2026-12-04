import json
import sys

import numpy as np
import gymnasium as gym
import torch

sys.path.insert(0, "/root/esm/src")
import mani_skill.envs
from esm_vla.sim import env as esm_env  # noqa
from esm_vla.protocol.conditions import build_t2
from esm_vla.run.rollout import Runner
from esm_vla.sim.session import Session, GRIP_OPEN, GRIP_CLOSE

CFG = {"seed": 0, "control_hz": 20, "depth_noise_mm": 2.5,
       "home_tcp": [0.10, 0.0, 0.30], "snapshot_stride": 3, "snapshot_cap": 400}
import random
rng = random.Random(20261203)
conds = [c for c in build_t2(rng, n_pairs=3) if c["branch"] == 0 and c.get("rq2_perturb")]
c = conds[0]
print("cond", c["condition_id"], "|", c["instruction"], "| obj", c["gt_object"])

env = gym.make("ESMTabletop-v1", obs_mode="rgb+depth+segmentation",
               control_mode="pd_ee_delta_pose", num_envs=1, sim_backend="physx_cpu")
runner = Runner(env, CFG, None, "/tmp/dbg2")
obs = runner._setup_env(c["layout"], 7)
sess = Session(env, CFG)
sess.obs = obs
for _ in range(2):
    sess.observe()
for mv in c["history"]:
    tid = sess.find_by_color(mv["obj"])
    sess.pick_and_place(tid, mv["dest"][:2], dest_top_z=mv["dest"][2] + 0.0225)
    sess.observe()
sess.go_home()
sess.observe()
tid = sess.find_by_color(c["gt_object"])
print("tid", tid, "events", len(sess.store.events), "colors", sorted(set(sess.color_map().values())))
print("est", np.round(sess.est_pos(tid), 4))

# first attempt
p0 = sess.est_pos(tid)
sess.goto(np.array([p0[0], p0[1], p0[2] + 0.10]), GRIP_OPEN, tol=0.02, max_steps=60)
sess.goto(np.array([p0[0], p0[1], p0[2]]), GRIP_OPEN, tol=0.006, max_steps=50)
sess.close_gripper(14)
sess.goto(np.array([p0[0], p0[1], p0[2] + 0.06]), GRIP_CLOSE, tol=0.02, max_steps=40)
sess.open_gripper(10)
sess.go_home()
sess.settle(6)
sess.observe()
sess.observe()
print("after first attempt: est", np.round(sess.est_pos(tid), 4),
      "true", np.round(env.unwrapped.true_poses()[runner._idx(c['gt_object'])], 4))

p = sess.est_pos(tid)
newp = p.copy()
newp[1] = float(np.clip(p[1] + 0.06, -0.20, 0.20))
newp[2] = 0.0225
print("nudge ->", np.round(newp, 4))
env.unwrapped.set_obj_pose(runner._idx(c["gt_object"]), newp.tolist())
print("true right after set:", np.round(env.unwrapped.true_poses(), 3).tolist())
env.unwrapped.settle(10)
print("true after settle   :", np.round(env.unwrapped.true_poses(), 3).tolist())
sess.observe()
print("tracks:", {k: (tr.color, np.round(tr.centroid, 3).tolist()) for k, tr in sess.tracker.tracks.items()})
for i in range(8):
    sess.observe()
    st = sess.detector.state.get(tid, {})
    pos = sess.est_pos(tid)
    print(f"  obs{i}: detected={tid in sess.dets} pos={None if pos is None else np.round(pos,4)} "
          f"phase={st.get('phase')} static={st.get('static')} "
          f"total={None if st.get('anchor') is None else round(float(np.linalg.norm(np.asarray(pos)-st['anchor'])),4)} "
          f"events={len(sess.store.events)}")
    env.unwrapped.settle(2)
print("DONE")
