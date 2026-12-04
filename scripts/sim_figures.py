"""Capture recorded simulator frames (Fig. 4) and a process trace (Fig. 6)."""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch  # noqa: E402
import gymnasium as gym  # noqa: E402
import mani_skill.envs  # noqa: E402

from esm_vla.sim import env as esm_env  # noqa: F401,E402
import esm_vla.sim.session as S  # noqa: E402
from esm_vla.planning.planner import LLMPlanner  # noqa: E402
from esm_vla.run.rollout import Runner  # noqa: E402

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                     "figure.dpi": 200, "savefig.dpi": 300, "savefig.bbox": "tight"})

STORE = {"frames": {}, "sess": None, "log": [], "target": None}
_orig_pick = S.Session.pick_and_place
_orig_obs = S.Session.observe


def _crop(img):
    if img is None:
        return None
    h, w = img.shape[:2]
    return img[int(0.17 * h):int(0.86 * h), int(0.14 * w):int(0.88 * w)]


FRAME_DIR = os.environ.get("ESM_FRAME_DIR", "")


def _save(env, key):
    img = _crop(env.render()[0].cpu().numpy())
    if key not in STORE["frames"]:
        STORE["frames"][key] = img
        if FRAME_DIR:
            os.makedirs(FRAME_DIR, exist_ok=True)
            from PIL import Image
            Image.fromarray(img).save(os.path.join(FRAME_DIR, f"{key}.png"))


def patched_observe(self):
    out = _orig_obs(self)
    if "init" not in STORE["frames"]:
        STORE["sess"] = self
        _save(self.env, "init")
    return out


def patched_pick(self, tid, dest_xy, dest_top_z=0.045, grasp_below_top=0.0, lift_z=0.15):
    i = STORE.setdefault("n", 0)
    _save(self.env, f"pre{i}")
    log = _orig_pick(self, tid, dest_xy, dest_top_z, grasp_below_top, lift_z)
    _save(self.env, f"post{i}")
    STORE["n"] = i + 1
    return log


S.Session.pick_and_place = patched_pick
S.Session.observe = patched_observe

CFG = {"seed": 0, "control_hz": 20, "depth_noise_mm": 2.5,
       "home_tcp": [0.10, 0.0, 0.30], "snapshot_stride": 3, "snapshot_cap": 400}
CLIP_LABEL = {
    "T1": "T1  initial-position restoration",
    "T2": "T2  event-specific restoration",
    "T4": "T4  historical-relation restoration",
    "T5": "T5  ordered rearrangement + restoration",
    "Reactive": "Reactive control (no history needed)",
}


def run_one(runner, cond):
    STORE["frames"] = {}
    STORE["n"] = 0
    if cond.get("stages"):
        rec = runner.run_staged(cond, "S2")
    else:
        rec = runner.run(cond, "S2")
    return rec, dict(STORE["frames"]), STORE["sess"]


def main():
    study = sys.argv[sys.argv.index("--study") + 1] if "--study" in sys.argv else "runs/sim/formal"
    out_dir = os.path.join(study, "paper", "figures")
    os.makedirs(out_dir, exist_ok=True)
    conds = json.load(open(os.path.join(study, "conditions", "conditions.json")))

    env = gym.make("ESMTabletop-v1", obs_mode="rgb+depth+segmentation",
                   control_mode="pd_ee_delta_pose", render_mode="rgb_array",
                   num_envs=1, sim_backend="physx_cpu")
    planner = LLMPlanner(cache_path=os.path.join(study, "llm_cache.json"))
    runner = Runner(env, CFG, planner, os.path.join(study, "figruns"))

    # ---------------- Figure 4: one representative trial per task family
    picks = {}
    for c in conds:
        t = c["task"]
        if t not in picks and c.get("branch", 0) == 0:
            picks[t] = c
    order = ["T1", "T2", "T4", "T5", "Reactive"]
    fig, axes = plt.subplots(2, len(order), figsize=(11.0, 4.6))
    for j, t in enumerate(order):
        c = picks.get(t)
        if c is None:
            continue
        globals()["FRAME_DIR"] = (os.environ.get("ESM_FRAME_DIR", "") + f"/{t}"
                                  if os.environ.get("ESM_FRAME_DIR") else "")
        rec, frames, sess = run_one(runner, c)
        n = STORE.get("n", 0)
        init = frames.get("init")
        pre = frames.get(f"pre{n-1}") if n >= 1 else None
        post = frames.get(f"post{n-1}")
        for i, (img, lab) in enumerate([(init, "initial scene"), (post, "after execution")]):
            ax = axes[i, j]
            if img is not None:
                ax.imshow(img)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if i == 0:
                ax.set_title(CLIP_LABEL[t], fontsize=7.5, pad=6)
            if j == 0:
                ax.set_ylabel(lab, fontsize=7.5)
        ok = rec.get("success_score")
        axes[1, j].set_xlabel(("scored success" if ok else "scored failure") +
                              f"  (err {1000*(rec.get('place_err') or 0):.0f} mm)", fontsize=6.5)
        print(f"  {t}: success={ok} err={rec.get('place_err')}")
    fig.suptitle("Recorded simulator frames per task family (fixed external view, "
                 "4.5 cm cubes, fixed-base Panda)", fontsize=8.5, y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    f4 = os.path.join(out_dir, "fig4_task_families.png")
    fig.savefig(f4)
    plt.close(fig)

    # ---------------- Figure 6: process trace on a T2 trial
    c2 = picks.get("T2")
    if c2 is not None:
        STORE["frames"] = {}
        STORE["n"] = 0
        rec = runner.run(c2, "S2")
        sess = STORE["sess"]
        frames = dict(STORE["frames"])
        n = STORE.get("n", 0)
        fig = plt.figure(figsize=(10.6, 4.3))
        gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.2], hspace=0.45, wspace=0.28)
        titles = ["(i) initial scene", "(ii) after paired history, before query",
                  "(iii) after execution"]
        keys = ["init", f"pre{n-1}", f"post{n-1}"]
        for k, (key, tt) in enumerate(zip(keys, titles)):
            ax = fig.add_subplot(gs[0, k])
            img = frames.get(key)
            if img is not None:
                ax.imshow(img)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.set_title(tt, fontsize=7.5)

        ax = fig.add_subplot(gs[1, 0])
        ax2 = fig.add_subplot(gs[1, 1])
        tid_final = rec["resolution"]["object_id"] if rec.get("resolution") else None
        if sess is not None and tid_final is not None:
            vs = [v for v in sess.store.versions if v.object_id == tid_final]
            xs = np.array([v.pos[0] for v in vs])
            ys = np.array([v.pos[1] for v in vs])
            ts = np.array([v.obs_time for v in vs])
            ax.plot(xs, ys, "-", color="#2f5d8a", lw=1.1, alpha=0.9)
            ax.scatter(xs[::max(1, len(xs) // 40)], ys[::max(1, len(xs) // 40)],
                       s=4, color="#2f5d8a", alpha=0.5)
            ax.scatter(xs[0], ys[0], s=26, color="#2f5d8a", zorder=5)
            ax.annotate("start", (xs[0], ys[0]), textcoords="offset points",
                        xytext=(6, 6), fontsize=6.5)
            for e in sess.store.events:
                if tid_final not in e.participants:
                    continue
                pv = sess.store.get(e.pre_version(tid_final))
                qv = sess.store.get(e.post_version(tid_final))
                if pv and qv:
                    ax.add_patch(FancyArrowPatch((pv.pos[0], pv.pos[1]), (qv.pos[0], qv.pos[1]),
                                                 arrowstyle="-|>", mutation_scale=10,
                                                 color="#c4643b", lw=1.1, zorder=4))
                    ax.annotate(f"$e_{{{e.event_id}}}^-$", ((pv.pos[0] + qv.pos[0]) / 2,
                                                            (pv.pos[1] + qv.pos[1]) / 2),
                                textcoords="offset points", xytext=(-16, 6),
                                fontsize=6.5, color="#c4643b")
            goal = rec.get("goal") or {}
            tgt = goal.get("target")
            if tgt:
                ax.scatter(tgt[0], tgt[1], s=130, facecolors="none", edgecolors="#b03030",
                           linewidths=1.3, zorder=6)
                ax.annotate("$p_j^*(t)$", (tgt[0], tgt[1]), textcoords="offset points",
                            xytext=(8, -10), fontsize=7, color="#b03030")
            pad = 0.03
            ax.set_xlim(min(xs.min(), *( [tgt[0]] if tgt else [])) - pad,
                        max(xs.max(), *([tgt[0]] if tgt else [])) + pad)
            ax.set_ylim(min(ys.min(), *( [tgt[1]] if tgt else [])) - pad,
                        max(ys.max(), *([tgt[1]] if tgt else [])) + pad)
            ax.set_xlabel("x (m, robot base)", fontsize=7.5)
            ax.set_ylabel("y (m)", fontsize=7.5)
            ax.tick_params(labelsize=6.5)
            ax.set_title("(iv) trajectory + linked versions", fontsize=7.5, loc="left")
            ax.grid(alpha=0.25, lw=0.5)

            # timeline of distance to the compiled target
            if tgt:
                d = np.linalg.norm(np.stack([xs, ys], 1) - np.array(tgt[:2]), axis=1)
                expo = ts - ts[0]
                ax2.plot(expo, d * 100, color="#2f5d8a", lw=1.2)
                for e in sess.store.events:
                    if tid_final in e.participants:
                        ax2.axvline(e.eta - ts[0], color="#c4643b", lw=0.8, ls=":", alpha=0.9)
                        ax2.annotate(f"$e_{{{e.event_id}}}$", (e.eta - ts[0], ax2.get_ylim()[1] * 0.02),
                                     fontsize=6.2, color="#c4643b", rotation=90,
                                     textcoords="offset points", xytext=(3, 2))
                ax2.axhspan(0, 3.5, color="#b03030", alpha=0.10)
                ax2.text(expo[-1] * 0.42, 0.9, r"tolerance $\epsilon_j$", fontsize=6.2,
                         color="#b03030")
                ax2.set_xlabel("observation tick (since query)", fontsize=7.5)
                ax2.set_ylabel("distance to target (cm)", fontsize=7.5)
                ax2.tick_params(labelsize=6.5)
                ax2.set_ylim(0, max(4, d.max() * 100 * 1.1))
                ax2.set_title("(v) distance to bound target", fontsize=7.5, loc="left")
                ax2.grid(alpha=0.25, lw=0.5)
        f6 = os.path.join(out_dir, "fig6_process_trace.png")
        fig.savefig(f6)
        plt.close(fig)
    planner.save()
    print("FIGURES_DONE", out_dir)


if __name__ == "__main__":
    main()
