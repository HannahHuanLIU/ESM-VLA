"""Run scored trials over generated conditions."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np  # noqa: E402
import gymnasium as gym  # noqa: E402
import mani_skill.envs  # noqa: E402
from esm_vla.sim import env as esm_env  # noqa: F401,E402
from esm_vla.planning.planner import LLMPlanner  # noqa: E402
from esm_vla.run.rollout import Runner  # noqa: E402

CFG = {
    "seed": 0,
    "control_hz": 20,
    "depth_noise_mm": 2.5,
    "home_tcp": [0.10, 0.0, 0.30],
    "snapshot_stride": 3,
    "snapshot_cap": 400,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", default="runs/sim/formal")
    ap.add_argument("--conditions", default=None)
    ap.add_argument("--tasks", default="T1,T2,T4,T5,Reactive")
    ap.add_argument("--methods", default="S0,S1,S2")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tag", default="main")
    ap.add_argument("--perturb", action="store_true")
    ap.add_argument("--only-rq2", action="store_true")
    ap.add_argument("--re-resolve", action="store_true")
    args = ap.parse_args()

    cpath = args.conditions or os.path.join(args.study, "conditions", "conditions.json")
    conds = json.load(open(cpath))
    tasks = set(args.tasks.split(","))
    conds = [c for c in conds if c["task"] in tasks]
    if args.only_rq2:
        conds = [c for c in conds if c.get("in_rq2")]
    if args.limit:
        conds = conds[: args.limit]
    methods = args.methods.split(",")

    out_dir = os.path.join(args.study, "runs")
    os.makedirs(out_dir, exist_ok=True)
    jsonl_path = os.path.join(out_dir, f"{args.tag}.jsonl")
    done = set()
    if os.path.exists(jsonl_path):
        for line in open(jsonl_path):
            try:
                r = json.loads(line)
                done.add((r["condition_id"], r["method"], bool(r.get("perturb") and r["perturb"])))
            except Exception:
                pass

    env = gym.make("ESMTabletop-v1", obs_mode="rgb+depth+segmentation",
                   control_mode="pd_ee_delta_pose", render_mode="rgb_array",
                   num_envs=1, sim_backend="physx_cpu")
    planner = LLMPlanner(cache_path=os.path.join(args.study, "llm_cache.json"))
    runner = Runner(env, CFG, planner, out_dir)
    runner.re_resolve = bool(args.re_resolve)

    total = len(conds) * len(methods)
    n = 0
    t0 = time.time()
    with open(jsonl_path, "a") as f:
        for c in conds:
            for m in methods:
                n += 1
                key = (c["condition_id"], m, args.perturb)
                if key in done:
                    continue
                try:
                    if c.get("stages"):
                        rec = runner.run_staged(c, m)
                    else:
                        if args.perturb and not c.get("rq2_perturb"):
                            continue
                        rec = runner.run(c, m, perturb=args.perturb)
                    rec["perturb_flag"] = args.perturb
                    if args.perturb:
                        rec["method"] = "S2-ReResolve" if args.re_resolve else "S2-FixedBind"
                    f.write(json.dumps(rec) + "\n")
                    f.flush()
                except Exception as e:
                    f.write(json.dumps(dict(run_id=f"{m}-{c['condition_id']}-ERR",
                                            condition_id=c["condition_id"], method=m,
                                            task=c["task"], error=str(e)[:300],
                                            success_score=False)) + "\n")
                    f.flush()
                if n % 5 == 0 or n == total:
                    el = time.time() - t0
                    print(f"[{n}/{total}] {el:.0f}s  eta {el/max(1,n)*(total-n):.0f}s "
                          f"live={planner.live} cache={planner.hits}", flush=True)
    planner.save()
    print("EVAL_DONE", jsonl_path)


if __name__ == "__main__":
    main()
