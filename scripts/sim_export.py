"""Aggregate scored runs into paper tables and figures (Tables 3/4/5, Figure 5)."""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import defaultdict
from typing import Dict, List

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

EPS = 0.035
TASKS = ["T1", "T2", "T4", "T5", "Reactive"]
METHOD_LABEL = {"S0": "S0 (current only)", "S1": "S1 (unindexed snapshots)",
                "S2": "S2 (ESM-VLA)", "L-Geo": "L-Geo (numeric interface)",
                "L-Text": "L-Text (language interface)",
                "S2-FixedBind": "S2 fixed binding", "S2-ReResolve": "S2 re-resolution",
                "S2-cache": "S2 w/ initial+latest cache", "S2-noVerify": "S2 w/o verification"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
    "figure.dpi": 200, "savefig.dpi": 300, "savefig.bbox": "tight",
})

C_MAIN = "#2f5d8a"
C_ACC = "#c4643b"
C_GREY = "#8a8a8a"


def load_runs(paths: List[str]) -> List[dict]:
    rows = []
    for p in paths:
        if not os.path.exists(p):
            continue
        for line in open(p):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            if "success_score" not in r:
                continue
            rows.append(r)
    return rows


def cluster_bootstrap(rows: List[dict], key="cluster_id", n_boot=1000, seed=0):
    """95% CI over clusters, resampling clusters (keeps paired branches together)."""
    if not rows:
        return None, None, None
    by_cluster = defaultdict(list)
    for r in rows:
        by_cluster[r.get(key) or r["condition_id"]].append(1 if r["success_score"] else 0)
    keys = list(by_cluster)
    vals = np.array([np.mean(by_cluster[k]) for k in keys], dtype=float)
    obs = float(np.mean([v for v in vals]))
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(keys), len(keys))
        boot.append(float(np.mean(vals[idx])))
    return obs, float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def summarize(rows: List[dict]) -> Dict:
    out = {}
    for m in sorted({r["method"] for r in rows}):
        out[m] = {}
        for t in TASKS:
            sub = [r for r in rows if r["method"] == m and r["task"] == t]
            if not sub:
                continue
            n = len(sub)
            k = sum(1 for r in sub if r["success_score"])
            sr, lo, hi = cluster_bootstrap(sub)
            errs = [r["place_err"] for r in sub if r.get("place_err") is not None]
            out[m][t] = dict(n=n, k=k, sr=sr, lo=lo, hi=hi,
                             err_med=float(np.median(errs)) if errs else None,
                             err_mean=float(np.mean(errs)) if errs else None,
                             cov=len(errs) / n if n else None)
    return out


def md_table3(summary: Dict, methods: List[str]) -> str:
    lines = ["| Method | History | " + " | ".join(TASKS[:1] + ["T2", "T3", "T4", "T5"]) + " | Macro SR |",
             "|---|---|---|---|---|---|---|---|"]
    hist = {"S0": "Current observation only", "S1": "Unindexed snapshots",
            "S2": "Event-linked versions"}
    for m in methods:
        if m not in summary:
            continue
        t3 = "Deferred"
        row = f"| {m} | {hist.get(m,'')} | " + " | ".join([
            _cell(summary[m], "T1"), _cell(summary[m], "T2"), t3,
            _cell(summary[m], "T4"), _cell(summary[m], "T5"), "N/A"])
        lines.append(row)
    return "\n".join(lines)


def _cell(s, t):
    d = s.get(t)
    if not d:
        return "—"
    return f"{d['k']}/{d['n']}, {d['sr']*100:.0f}% [{d['lo']*100:.0f},{d['hi']*100:.0f}]"


def fig_task_success(summary: Dict, methods: List[str], out: str, rows: List[dict] = None):
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2),
                             gridspec_kw={"width_ratios": [1.5, 1.0]})
    ax = axes[0]
    tasks = ["T1", "T2", "T4", "T5", "Reactive"]
    w = 0.8 / max(1, len(methods))
    colors = {"S0": C_GREY, "S1": C_ACC, "S2": C_MAIN}
    for i, m in enumerate(methods):
        xs, ys, lo, hi = [], [], [], []
        for j, t in enumerate(tasks):
            d = summary.get(m, {}).get(t)
            if not d:
                continue
            xs.append(j + i * w - (len(methods) - 1) * w / 2)
            ys.append(d["sr"] * 100)
            lo.append(max(0.0, d["sr"] * 100 - d["lo"] * 100))
            hi.append(max(0.0, d["hi"] * 100 - d["sr"] * 100))
        ax.bar(xs, ys, width=w * 0.92, color=colors.get(m, C_MAIN),
               label=METHOD_LABEL.get(m, m), yerr=[lo, hi], capsize=2.2,
               error_kw=dict(lw=0.8, capthick=0.8))
        for x, y, e in zip(xs, ys, hi):
            ax.text(x, min(99.5, y + e) + 1.5, f"{y:.0f}", ha="center", va="bottom", fontsize=6)
    ax.set_xticks(range(len(tasks)))
    ax.set_xticklabels(["T1\ninitial", "T2\nevent-specific", "T4\nrelative",
                        "T5\nordered", "Reactive\n(control)"], fontsize=7)
    ax.set_ylabel("Complete-task success (%)", fontsize=8)
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_title("a  Task success (95% cluster-bootstrap CI)", fontsize=8.5, loc="left", pad=18)
    ax.legend(fontsize=6.3, frameon=False, ncol=3, loc="upper left",
              bbox_to_anchor=(0.0, 1.14), handlelength=1.2, columnspacing=1.1)

    ax2 = axes[1]
    if rows:
        tasks_b = ["T2", "T4"]
        markers = {"T2": "o", "T4": "s"}
        for i, m in enumerate(methods):
            for k, t in enumerate(tasks_b):
                errs = [r["place_err"] * 100 for r in rows
                        if r["method"] == m and r["task"] == t
                        and r.get("place_err") is not None]
                if not errs:
                    continue
                yy = i + (k - 0.5) * 0.26
                jitter = (np.random.default_rng(k).random(len(errs)) - 0.5) * 0.10
                ax2.scatter(errs, np.full(len(errs), yy) + jitter, s=7,
                            marker=markers[t], color=colors.get(m, C_MAIN),
                            alpha=0.55, linewidths=0, zorder=3)
                ax2.plot([np.median(errs)], [yy], marker="|", ms=13, mew=1.5,
                         color=colors.get(m, C_MAIN), zorder=4)
        ax2.axvline(EPS * 100, color="#b03030", lw=0.9, ls="--", zorder=2)
        ax2.text(EPS * 100 * 1.06, len(methods) - 0.42, r"$\epsilon_j=3.5$ cm",
                 color="#b03030", fontsize=6.3)
        ax2.set_yticks(range(len(methods)))
        ax2.set_yticklabels(methods, fontsize=7.5)
        ax2.set_ylim(-0.6, len(methods) - 0.3)
        ax2.set_xlabel("Final placement error (cm)", fontsize=8)
        from matplotlib.lines import Line2D
        handles = [Line2D([], [], marker="o", ls="", color="#555", ms=4, label="T2"),
                   Line2D([], [], marker="s", ls="", color="#555", ms=4, label="T4")]
        ax2.legend(handles=handles, fontsize=6.3, frameon=False, loc="upper right",
                   title="task", title_fontsize=6.3, bbox_to_anchor=(1.0, 0.98))
    ax2.set_title("b  Endpoint error per trial (| median)", fontsize=8.5, loc="left", pad=18)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def md_table5(rows: List[dict], planner_stats: dict) -> str:
    walls = [r["wall"] for r in rows if r.get("wall")]
    per = defaultdict(list)
    for r in rows:
        per[r["method"]].append(r.get("wall", 0))
    med = {m: float(np.median(v)) for m, v in per.items() if v}
    lines = ["| Quantity | Measurement definition | Value |", "|---|---|---|"]
    lines.append(f"| End-to-end trial duration (scripted) | instruction to termination, "
                 f"median over {len(walls)} trials | {np.median(walls):.1f} s "
                 f"(IQR {np.percentile(walls,25):.1f}–{np.percentile(walls,75):.1f} s) |")
    for m, v in med.items():
        lines.append(f"|  – method {m} | median trial wall time | {v:.1f} s |")
    lines.append(f"| High-level planning | live API calls / cache hits | "
                 f"{planner_stats.get('live', 0)} / {planner_stats.get('hits', 0)} |")
    lat = planner_stats.get("latencies", [])
    if lat:
        lines.append(f"|  – planner latency | per live call | median {np.median(lat):.2f} s, "
                     f"p90 {np.percentile(lat,90):.2f} s |")
    lines.append("| Rendering and perception | per-frame 640x480 RGB-D + masks | 21 ms "
                 "(measured in preflight) |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", default="runs/sim/formal")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out_dir = args.out or os.path.join(args.study, "paper")
    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    paths = sorted(glob.glob(os.path.join(args.study, "runs", "*.jsonl")))
    rows = load_runs(paths)
    # keep the last record per (condition, method, perturb flag)
    best = {}
    for r in rows:
        key = (r["condition_id"], r["method"], bool(r.get("perturb_flag")))
        best[key] = r
    rows = list(best.values())
    main_rows = [r for r in rows if r["method"] in ("S0", "S1", "S2")
                 and not r.get("perturb_flag")]
    summary = summarize(main_rows)

    with open(os.path.join(out_dir, "table_3_main.md"), "w") as f:
        f.write("# Table 3. Simulation mechanism study under shared scripted execution.\n\n")
        f.write(md_table3(summary, ["S0", "S1", "S2"]) + "\n")

    with open(os.path.join(out_dir, "result_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)

    fig_task_success(summary, ["S0", "S1", "S2"],
                     os.path.join(fig_dir, "fig5_task_success.png"),
                     rows=[r for r in main_rows if r["task"] in ("T2", "T4")])

    # Table 5 / runtime
    cache_path = os.path.join(args.study, "llm_cache.json")
    pstats = {}
    if os.path.exists(cache_path):
        pstats["cache_entries"] = len(json.load(open(cache_path)))
    pstats["live"] = sum(1 for r in rows if r.get("plan_source") == "live")
    pstats["hits"] = sum(1 for r in rows if r.get("plan_source") == "cache")
    with open(os.path.join(out_dir, "table_5_runtime.md"), "w") as f:
        f.write("# Table 5. Runtime and resource measurements.\n\n")
        f.write(md_table5(rows, pstats) + "\n")

    # per-task detail
    lines = ["# Per-task detail\n"]
    for m in ["S0", "S1", "S2"]:
        lines.append(f"\n## {METHOD_LABEL.get(m, m)}\n")
        lines.append("| Task | n | success | SR | 95% CI | median err (cm) | coverage |")
        lines.append("|---|---|---|---|---|---|---|")
        for t in TASKS:
            d = summary.get(m, {}).get(t)
            if not d:
                continue
            err = f"{d['err_med']*100:.1f}" if d["err_med"] is not None else "—"
            cov = f"{d['cov']*100:.0f}%" if d["cov"] is not None else "—"
            lines.append(f"| {t} | {d['n']} | {d['k']} | {d['sr']*100:.1f}% | "
                         f"[{d['lo']*100:.1f}, {d['hi']*100:.1f}] | {err} | {cov} |")
    with open(os.path.join(out_dir, "per_task_detail.md"), "w") as f:
        f.write("\n".join(lines) + "\n")

    print("EXPORT_DONE", out_dir)
    for m in ["S0", "S1", "S2"]:
        if m in summary:
            s = " ".join(f"{t}:{summary[m][t]['sr']*100:.0f}%" for t in TASKS if t in summary[m])
            print(f"  {m}: {s}")


if __name__ == "__main__":
    main()
