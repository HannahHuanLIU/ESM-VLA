"""Diagnostic chart for the learned track: six variants, why none passed the gate."""
import glob
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

STUDY = "runs/sim/formal"
OUT = os.path.join(STUDY, "paper", "figures", "fig7_learned_diagnostics.png")

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
                     "figure.dpi": 200, "savefig.dpi": 300, "savefig.bbox": "tight"})

rows = []
_metas = sorted(glob.glob(os.path.join(STUDY, "learned", "meta_*.json")))
_metas += sorted(glob.glob("runs/sim/short/learned/meta_*.json"))
for mp in _metas:
    stem = os.path.basename(mp)[5:-5]
    m = json.load(open(mp))
    jl = os.path.join(STUDY, "runs", f"learned_{stem}.jsonl")
    if "short" in mp:
        jl = os.path.join("runs/sim/short/runs", f"learned_{stem}.jsonl")
        stem = stem + "_short"
    if not os.path.exists(jl):
        continue
    rs = [json.loads(l) for l in open(jl) if l.strip()]
    errs = [r["place_err"] * 100 for r in rs if r.get("place_err") is not None]
    rows.append(dict(stem=stem, fit=m.get("fit_err", np.nan),
                     ratio=m.get("target_shift_ratio", np.nan),
                     sr=sum(1 for r in rs if r["success_score"]) / max(1, len(rs)),
                     errs=errs, n=len(rs)))

order = ["geo", "text", "geo_resnet", "text_resnet", "geo_cond", "text_cond",
         "geo_short", "text_short"]
rows.sort(key=lambda r: order.index(r["stem"]) if r["stem"] in order else 99)
labels = [r["stem"].replace("_", "\n") for r in rows]
x = np.arange(len(rows))

fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.0), gridspec_kw={"width_ratios": [1.1, 1]})

ax = axes[0]
ax.bar(x - 0.19, [r["fit"] for r in rows], width=0.36, color="#2f5d8a",
       label="training fit error (lower better)")
ax.set_ylabel("fit error (MAE, normalised action)", color="#2f5d8a")
ax.tick_params(axis="y", labelcolor="#2f5d8a")
ax.set_ylim(0, 0.3)
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=6.6)

ax2 = ax.twinx()
ax2.plot(x, [r["ratio"] for r in rows], "o-", color="#c4643b", lw=1.4, ms=4,
         label="counterfactual ratio (higher better)")
ax2.axhline(2.5, color="#b03030", ls="--", lw=1.0)
ax2.text(len(rows) - 0.55, 2.55, "gate 2.5", color="#b03030", fontsize=6.5, ha="right")
ax2.set_ylabel("counterfactual ratio", color="#c4643b")
ax2.tick_params(axis="y", labelcolor="#c4643b")
ax2.set_ylim(0, 3.0)
ax2.grid(False)
ax.set_title("a  Every intervention moved a metric, none reached the gate",
             fontsize=8, loc="left")
h1, l1 = ax.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, fontsize=6.2, frameon=False, loc="upper left")

ax3 = axes[1]
for i, r in enumerate(rows):
    e = np.array(r["errs"])
    ax3.scatter(e, np.full(len(e), i) + np.random.default_rng(i).normal(0, 0.045, len(e)),
                s=6, alpha=0.55, color="#2f5d8a", linewidths=0)
    ax3.plot([np.median(e)], [i], marker="|", ms=12, mew=1.6, color="#2f5d8a")
ax3.axvline(3.5, color="#b03030", ls="--", lw=1.0)
ax3.text(4.2, -0.55, r"$\epsilon_j=3.5$ cm", color="#b03030", fontsize=6.5)
ax3.set_yticks(range(len(rows)))
ax3.set_yticklabels([r["stem"] for r in rows], fontsize=6.6)
ax3.set_ylim(-0.8, len(rows) - 0.4)
ax3.set_xlabel("final placement error (cm)")
ax3.set_title("b  20 closed-loop trials per variant, 0 successes", fontsize=8, loc="left")

fig.tight_layout()
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT)
print("saved", OUT)
for r in rows:
    print(f"  {r['stem']:14s} fit={r['fit']:.3f} ratio={r['ratio']:.2f} "
          f"sr={r['sr']*100:.0f}% best={min(r['errs']):.1f}cm")
