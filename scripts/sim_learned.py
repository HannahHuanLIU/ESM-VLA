"""Learned interface pilot: collect demos, train L-Geo / L-Text, closed-loop eval."""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import torch
import gymnasium as gym
import mani_skill.envs

from esm_vla.sim import env as esm_env  # noqa: F401  (registers ESMTabletop-v1)
from esm_vla.memory.store import BindingManager, Query, QueryResolver
from esm_vla.planning.planner import GoalCompiler
from esm_vla.policies.diffusion import (H, K, MODE_MODES, DiffusionPolicy,
                                        FrozenTextEncoder, geo_features, text_features)
from esm_vla.protocol.conditions import build_t2
from esm_vla.run.rollout import Runner, EPS
from esm_vla.sim.session import Session, POS_SCALE

CFG = {"seed": 0, "control_hz": 20, "depth_noise_mm": 2.5,
       "home_tcp": [0.10, 0.0, 0.30], "snapshot_stride": 3, "snapshot_cap": 400}
MODE_IX = {"absolute": 0, "relative": 1, "current": 2}


def cond_vector(p, p_star, delta, mode, variant, p_tcp=None):
    if variant == "geo":
        g = geo_features(p, p_star, delta, mode, p_tcp)
        oh = np.zeros(MODE_MODES, dtype=np.float32)
        oh[MODE_IX.get(mode, 0)] = 1.0
        return np.concatenate([g, oh])
    s = text_features(p, p_star, delta, mode, p_tcp)
    return FrozenTextEncoder()(s)


def _load_demos(study):
    for name in ("demos_v3.npz", "demos_v2.npz", "demos.npz"):
        pth = os.path.join(study, "learned", name)
        if os.path.exists(pth):
            return np.load(pth)
    raise FileNotFoundError(f"no demonstrations under {study}/learned")


def build_env():
    return gym.make("ESMTabletop-v1", obs_mode="rgb+depth+segmentation",
                    control_mode="pd_ee_delta_pose", render_mode="rgb_array",
                    num_envs=1, sim_backend="physx_cpu")


def resolve_target(runner, sess, cond, t):
    q = Query(**cond["query"])
    res = QueryResolver(sess.store).resolve(q, sess.tracker.tracks, t)
    if not res.ok:
        return None, None, res.reason
    b = BindingManager().bind(res, q, t)
    gc = runner.compiler.compile(sess.store, b, q, t)
    if not gc.valid:
        return None, None, "goal_invalid"
    return np.array(gc.target), np.array(gc.delta_ref) if gc.delta_ref else None, ""


def prepare(runner, cond, seed):
    obs = runner._setup_env(cond["layout"], seed)
    sess = Session(runner.env, dict(CFG))
    sess.obs = obs
    for _ in range(2):
        sess.observe()
    for mv in cond.get("history", []):
        tid = sess.find_by_color(mv["obj"])
        if tid is not None:
            sess.pick_and_place(tid, mv["dest"][:2], dest_top_z=mv["dest"][2] + 0.0225)
            sess.observe()
    sess.go_home()
    sess.observe()
    return sess


def cmd_collect(args):
    runner_env = build_env()
    runner = Runner(runner_env, CFG, None, os.path.join(args.study, "learned"))
    rng = random.Random(args.seed)
    conds = build_t2(rng, n_pairs=args.n, colors=("red", "blue", "green", "yellow"))
    conds = [c for c in conds if c["branch"] == 0]
    os.makedirs(os.path.join(args.study, "learned"), exist_ok=True)
    data = {"rgb": [], "qpos": [], "geo": [], "text": [], "mode": [],
            "chunk": [], "p": [], "tgt": [], "delta": [], "anc": [], "tcp": [],
            "prev": [], "demo_id": []}
    n_ok = 0
    for i, c in enumerate(conds):
        sess = prepare(runner, c, 1000 + i)
        t = sess.t
        target, delta, why = resolve_target(runner, sess, c, t)
        if target is None:
            print("  skip", c["condition_id"], why)
            continue
        tid = sess.find_by_color(c["gt_object"])
        p = sess.est_pos(tid)
        mode = c["query"]["sigma"]
        if args.short:
            gp = sess.grasp_object(tid)
            if gp is None:
                continue
        sess.recording = True
        sess.rec_actions, sess.rec_frames, sess.rec_qpos, sess.rec_pos = [], [], [], []
        sess.rec_tcp = []
        sess.rec_tid = tid
        sess.rec_every = K
        if args.short:
            sess.transport_and_release([target[0], target[1]],
                                       float(np.clip(target[2], 0.03, 0.06)))
        else:
            sess.pick_and_place(tid, [target[0], target[1]],
                                dest_top_z=float(np.clip(target[2], 0.03, 0.06)))
        sess.recording = False
        A = np.stack(sess.rec_actions) if sess.rec_actions else None
        if A is None or len(sess.rec_frames) < 2:
            continue
        A = A[:, [0, 1, 2, 6]]      # normalised controller action, rotation fixed at 0
        for j, (fr, qp) in enumerate(zip(sess.rec_frames, sess.rec_qpos)):
            s0 = j * K
            if s0 + H > len(A):
                break
            # condition must reflect the object state AT THIS SAMPLE, matching the
            # per-refresh conditioning used at inference
            pj = sess.rec_pos[j] if j < len(sess.rec_pos) and sess.rec_pos[j] is not None \
                else (sess.rec_tcp[j] if j < len(sess.rec_tcp) else p)
            data["rgb"].append(fr)
            data["qpos"].append(qp)
            tcpj = sess.rec_tcp[j] if j < len(sess.rec_tcp) else None
            data["geo"].append(cond_vector(pj, target, delta, mode, "geo", tcpj))
            data["text"].append(cond_vector(pj, target, delta, mode, "text", tcpj))
            data.setdefault("phase", []).append(float(s0) / max(1, len(A)))
            data["mode"].append(MODE_IX.get(mode, 0))
            data["chunk"].append(A[s0:s0 + H])
            prev = A[max(0, s0 - 4):s0]
            if len(prev) < 4:
                prev = np.concatenate([np.zeros((4 - len(prev), 4), dtype=np.float32), prev])
            data["prev"].append(prev.reshape(-1))
            data["demo_id"].append(n_ok)
            data["p"].append(np.asarray(pj, dtype=np.float32))
            data["tgt"].append(np.asarray(target, dtype=np.float32))
            data["delta"].append(np.asarray(delta if delta is not None else [np.nan] * 3,
                                            dtype=np.float32))
            data["anc"].append(np.asarray(target, dtype=np.float32))
            data["tcp"].append(np.asarray(sess.rec_tcp[j], dtype=np.float32))
        n_ok += 1
        print(f"  [{i+1}/{len(conds)}] {c['condition_id']} samples={len(sess.rec_frames)}")
    out = {}
    for k, v in data.items():
        arr = np.stack(v) if k != "mode" else np.array(v, dtype=np.int64)
        out[k] = arr
        print(k, arr.shape, arr.dtype)
    out["n_demos"] = np.array([n_ok], dtype=np.int64)
    np.savez_compressed(os.path.join(args.study, "learned", "demos.npz"), **out)
    print("COLLECT_DONE demos", n_ok)


def cmd_train(args):
    d = _load_demos(args.study)
    variant = args.variant
    key = "geo" if variant == "geo" else "text"
    rgb = torch.tensor(d["rgb"]).permute(0, 3, 1, 2).float() / 255.0
    _pk = "prop" if "prop" in d else "qpos"
    prop = torch.tensor(d[_pk]).float()             # 18 = 9 joints + 3 TCP + 6 rot
    prop = torch.cat([prop, torch.tensor(d["prev"]).float()], dim=1)
    cond = torch.tensor(d[key]).float()
    target = torch.tensor(d["chunk"]).float().permute(0, 2, 1)  # (N, A_DIM, H)
    N = rgb.shape[0]
    policy = DiffusionPolicy(variant, backbone=args.backbone).cuda()
    for p in policy.parameters():
        p.requires_grad = True
    bb = [p for n, p in policy.named_parameters() if n.startswith("vis.")]
    rest = [p for n, p in policy.named_parameters() if not n.startswith("vis.")]
    opt = torch.optim.AdamW([{"params": bb, "lr": args.lr * 0.1},
                             {"params": rest, "lr": args.lr}], weight_decay=1e-4)
    warmup = 500

    def _lr_scale(it):
        if it < warmup:
            return (it + 1) / warmup
        prog = (it - warmup) / max(1, args.iters - warmup)
        return 0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * prog))
    ema = {k: v.detach().clone().float() for k, v in policy.state_dict().items()}
    bs = args.bs
    t0 = time.time()
    for it in range(1, args.iters + 1):
        idx = torch.randint(0, N, (bs,))
        ph = torch.tensor(d["phase"][idx]).float().cuda() if "phase" in d else None
        loss = policy.loss(rgb[idx].cuda(), prop[idx].cuda(), cond[idx].cuda(),
                           target[idx].cuda(), phase=ph)
        opt.zero_grad()
        loss.backward()
        _sc = _lr_scale(it - 1)
        for gi, g in enumerate(opt.param_groups):
            g["lr"] = args.lr * (0.1 if gi == 0 else 1.0) * _sc
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            for k, v in policy.state_dict().items():
                if v.dtype.is_floating_point:
                    ema[k].mul_(args.ema).add_(v.float(), alpha=1 - args.ema)
        if it % 100 == 0 or it == 1:
            print(f"  [{variant}] iter {it}/{args.iters} loss {loss.item():.4f} "
                  f"{time.time()-t0:.0f}s", flush=True)
    suffix = args.out_suffix
    torch.save({"state": {k: v.to(dtype=policy.state_dict()[k].dtype)
                          for k, v in ema.items()},
                "state_raw": policy.state_dict(),
                "variant": variant, "backbone": args.backbone,
                "n": int(N), "iters": args.iters, "ema": args.ema},
               os.path.join(args.study, "learned", f"{variant}{suffix}.pt"))
    meta = {"variant": variant, "backbone": args.backbone,
            "n_samples": int(N), "iters": int(args.iters)}
    nd = d["n_demos"][0] if "n_demos" in d else -1
    meta["n_demos"] = int(nd)
    json.dump(meta, open(os.path.join(args.study, "learned", f"meta_{variant}{suffix}.json"), "w"))
    print("TRAIN_DONE", variant, N)


def cmd_cf(args):
    """Diagnostics: can the policy fit demos, and does it use the target at all?"""
    d = _load_demos(args.study)
    ck = torch.load(os.path.join(args.study, "learned", f"{args.variant}{args.out_suffix}.pt"), weights_only=False)
    policy = DiffusionPolicy(ck["variant"], backbone=ck.get("backbone", "cnn")).cuda()
    policy.load_state_dict(ck["state"])
    policy.eval()
    rng = np.random.default_rng(0)

    def make_cond(p, tgt, delta):
        return torch.tensor(np.stack([
            cond_vector(p[i], tgt[i], delta[i], "relative", args.variant)
            for i in range(len(p))])).float().cuda()

    def prep(idx):
        rgb = torch.tensor(d["rgb"][idx]).permute(0, 3, 1, 2).float().cuda() / 255.0
        _pk = "prop" if "prop" in d else "qpos"
        q = torch.tensor(d[_pk][idx]).float()
        q = torch.cat([q, torch.tensor(d["prev"][idx]).float()], dim=1)
        return rgb, q.cuda()

    # (a) can it fit the demonstrations at all?
    idx = rng.choice(len(d["rgb"]), size=min(256, len(d["rgb"])), replace=False)
    rgb, q = prep(idx)
    target = torch.tensor(d["chunk"][idx]).float().permute(0, 2, 1).cuda()
    with torch.no_grad():
        pred = policy.sample(rgb, q, make_cond(d["p"][idx], d["tgt"][idx], d["delta"][idx]))
    fit = (pred - target).abs().mean().item()

    # (b) counterfactual, averaged over samples so sampling noise cancels
    n = min(40, len(d["rgb"]))
    idx = rng.choice(len(d["rgb"]), size=n, replace=False)
    rgb, q = prep(idx)
    p, tgt, delta = d["p"][idx], d["tgt"][idx], d["delta"][idx]
    shifted = tgt.copy()
    shifted[:, 0] += 0.08
    with torch.no_grad():
        same = torch.stack([policy.sample(rgb, q, make_cond(p, tgt, delta), steps=10)
                            for _ in range(8)])
        shift = torch.stack([policy.sample(rgb, q, make_cond(p, shifted, delta), steps=10)
                             for _ in range(8)])
    mean_same = same.mean(0)
    se = (same - mean_same).abs().mean().item() / (8 ** 0.5)
    d_cf = (mean_same - shift.mean(0)).abs().mean().item()
    mp = os.path.join(args.study, "learned", f"meta_{args.variant}{args.out_suffix}.json")
    if os.path.exists(mp):
        mj = json.load(open(mp))
        mj.update({"fit_err": fit, "target_shift_ratio": d_cf / max(1e-6, se)})
        json.dump(mj, open(mp, "w"))
    print(f"COUNTERFACTUAL {args.variant}: fit_err={fit:.4f} "
          f"same_target_se={se:.4f} target_shift_response={d_cf:.4f} "
          f"ratio={d_cf/max(1e-6, se):.2f}")


def cmd_eval(args):
    ck = torch.load(os.path.join(args.study, "learned", f"{args.variant}{args.out_suffix}.pt"),
                    weights_only=False)
    policy = DiffusionPolicy(ck["variant"], backbone=ck.get("backbone", "cnn")).cuda()
    policy.load_state_dict(ck["state"])          # EMA weights are stored as "state"
    policy.eval()
    runner = Runner(build_env(), CFG, None, os.path.join(args.study, "learned"))
    rng = random.Random(9999)
    conds = [c for c in build_t2(rng, n_pairs=args.n, colors=("red", "blue", "green", "yellow"))
             if c["branch"] == 0]
    rows = []
    TA = max(1, int(getattr(args, "ta", 2)))
    for i, c in enumerate(conds):
        sess = prepare(runner, c, 5000 + i)
        t = sess.t
        target, delta, why = resolve_target(runner, sess, c, t)
        tid = sess.find_by_color(c["gt_object"])
        mode = c["query"]["sigma"]
        steps = 0
        prev_actions, buf = [], []
        min_d, d_rel, released = 1e9, None, False
        grip_hist = []
        if target is not None and tid is not None and getattr(args, "short", False):
            sess.grasp_object(tid)
            sess.settle(4)
            sess.observe()
        if target is not None and tid is not None:
            horizon = args.refresh * TA
            for t in range(horizon):
                if t % TA == 0:
                    p = sess.est_pos(tid)
                    if p is None:
                        break
                    cv = cond_vector(p, target, delta, mode, args.variant,
                                     np.asarray(sess.prop()[9:12], dtype=np.float32))
                    rgb = torch.tensor(sess.frame96()).permute(2, 0, 1).float().unsqueeze(0) / 255.0
                    q = torch.tensor(sess.prop()).unsqueeze(0)
                    hist = np.array(prev_actions[-4:], dtype=np.float32).reshape(1, -1) \
                        if len(prev_actions) >= 4 else \
                        np.concatenate([np.zeros((1, (4 - len(prev_actions)) * 4), dtype=np.float32),
                                        np.array(prev_actions, dtype=np.float32).reshape(1, -1)],
                                       axis=1)
                    q = torch.cat([q, torch.tensor(hist)], dim=1)
                    with torch.no_grad():
                        chunk = policy.sample(rgb.cuda(), q.cuda(),
                                              torch.tensor(cv).unsqueeze(0).cuda().float())
                    chunk = chunk[0].cpu().numpy().T          # (H, 4)
                    buf = [(st, ch) for (st, ch) in buf if t - st < chunk.shape[0]]
                    buf.append((t, chunk))

                num, den = np.zeros(4), 0.0
                for st, ch in buf:
                    j = t - st
                    if 0 <= j < ch.shape[0]:
                        w = float(np.exp(-getattr(args, "ensemble", 0.5) * (t - st) / TA))
                        num += w * ch[j]
                        den += w
                a = np.clip(num / den if den > 0 else chunk[0], -1, 1)

                # gripper hysteresis: release only after 3 consecutive open commands
                grip_hist.append(1 if a[3] > 0 else -1)
                if len(grip_hist) > 3:
                    grip_hist.pop(0)
                if len(grip_hist) == 3 and sum(grip_hist) == 3:
                    a[3] = 1.0
                else:
                    a[3] = -1.0 if not released else 1.0
                if a[3] > 0 and not released and prev_actions:
                    released = True
                    d_rel = float(np.linalg.norm(sess.est_pos(tid)[:2] - target[:2])) \
                        if sess.est_pos(tid) is not None else None
                sess._act(np.array([a[0], a[1], a[2], 0.0, 0.0, 0.0, a[3]], dtype=np.float32))
                prev_actions.append(a.reshape(-1))
                steps += 1
                if (t + 1) % TA == 0:
                    sess.settle(2)
                    sess.observe()
                    pp = sess.est_pos(tid)
                    if pp is not None:
                        min_d = min(min_d, float(np.linalg.norm(pp[:2] - target[:2])))
            sess.settle(10)
            p_end = sess.est_pos(tid)
            if p_end is not None:
                min_d = min(min_d, float(np.linalg.norm(p_end[:2] - target[:2])))
        true = runner.env.true_poses()[runner._idx(c["gt_object"])]
        err = float(np.linalg.norm(true[:2] - np.array(c["gt_target"])[:2]))
        rows.append(dict(run_id=f"{args.variant}-{c['condition_id']}", method=args.variant,
                         condition_id=c["condition_id"], task="T2", branch=0,
                         cluster_id=c["cluster_id"], instruction=c["instruction"],
                         success_score=bool(err <= EPS),
                         success_run=bool(min_d <= EPS), place_err=err, steps=steps,
                         min_dist=(min_d if min_d < 1e8 else None),
                         dist_at_release=d_rel,
                         wall=0.0, verify={"state": "success" if min_d <= EPS else "unfinished"}))
        print(f"  [{i+1}/{len(conds)}] {c['condition_id']} err={err*1000:.0f}mm "
              f"min={0 if min_d > 1e8 else min_d*1000:.0f}mm steps={steps}", flush=True)
    os.makedirs(os.path.join(args.study, "runs"), exist_ok=True)
    _tag = args.variant + args.out_suffix + ("_bin" if getattr(args, "binarize_grip", False) else "")
    with open(os.path.join(args.study, "runs", f"learned_{_tag}.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    sr = np.mean([r["success_score"] for r in rows]) if rows else 0
    hit = np.mean([r["success_run"] for r in rows]) if rows else 0
    print(f"LEARNED_EVAL_DONE {args.variant} n={len(rows)} SR={sr*100:.0f}% "
          f"(ever-within-tolerance={hit*100:.0f}%)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["collect", "train", "eval", "cf"])
    ap.add_argument("--study", default="runs/sim/formal")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--variant", default="geo")
    ap.add_argument("--iters", type=int, default=2500)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--refresh", type=int, default=25)
    ap.add_argument("--backbone", default="cnn", choices=["cnn", "resnet", "resnet2"])
    ap.add_argument("--out-suffix", default="")
    ap.add_argument("--binarize-grip", action="store_true")
    ap.add_argument("--short", action="store_true", help="grasp-then-transport mode")
    ap.add_argument("--ema", type=float, default=0.995)
    ap.add_argument("--ta", type=int, default=2, help="actions executed per chunk")
    ap.add_argument("--ensemble", type=float, default=0.5, help="temporal-ensembling decay")
    args = ap.parse_args()
    {"collect": cmd_collect, "train": cmd_train, "eval": cmd_eval,
     "cf": cmd_cf}[args.cmd](args)
