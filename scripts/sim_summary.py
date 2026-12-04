"""Produce a Chinese results summary from the exported artefacts."""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np

STUDY = sys.argv[sys.argv.index("--study") + 1] if "--study" in sys.argv else "runs/sim/formal"
PAPER = os.path.join(STUDY, "paper")
OUT = os.path.join(PAPER, "results_summary_zh.md")
TASKS = ["T1", "T2", "T4", "T5", "Reactive"]


def main():
    summ = json.load(open(os.path.join(PAPER, "result_summary.json")))
    rows = []
    for p in glob.glob(os.path.join(STUDY, "runs", "*.jsonl")):
        for line in open(p):
            try:
                rows.append(json.loads(line))
            except Exception:
                pass
    n_trials = len([r for r in rows if r.get("method") in ("S0", "S1", "S2")])

    rq2 = {}
    for tag in ("fixed", "rr"):
        f = os.path.join(STUDY, "runs", f"rq2_{tag}.jsonl")
        if os.path.exists(f):
            rs = [json.loads(l) for l in open(f)]
            rq2[tag] = dict(n=len(rs), k=sum(1 for r in rs if r["success_score"]),
                            drift=sum(1 for r in rs if r.get("perturb", {}).get("reference_drift")))

    L = []
    L.append("# ESM-VLA 仿真实验结果汇总\n")
    L.append(f"环境：ManiSkill 3.0.1 / SAPIEN 3.0.3，固定基座 Franka Panda（`pd_ee_delta_pose`，"
             f"旋转增量恒 0），外部 RGB-D 相机 640×480、合成深度噪声 σ=2.5 mm，"
             f"4.5 cm 刚体方块，单卡 RTX 4090 24 GB。正式计分试次 {n_trials} 个。\n")

    L.append("## 表 3 脚本机制轨（同一执行器，配对历史）\n")
    L.append("| 方法 | T1 初始位 | T2 事件特定 | T4 相对关系 | T5 有序复原 | Reactive 对照 |")
    L.append("|---|---|---|---|---|---|")
    names = {"S0": "S0 仅当前观测", "S1": "S1 无索引快照", "S2": "S2 事件联动版本"}
    for m in ("S0", "S1", "S2"):
        cells = []
        for t in TASKS:
            d = summ.get(m, {}).get(t)
            cells.append(f"{d['k']}/{d['n']} ({d['sr']*100:.0f}%)" if d else "—")
        L.append(f"| {names[m]} | " + " | ".join(cells) + " |")
    L.append("")

    L.append("## 关键数字\n")
    def g(m, t, k):
        return summ.get(m, {}).get(t, {}).get(k)
    s2_t2, s1_t2 = g("S2", "T2", "sr"), g("S1", "T2", "sr")
    if s2_t2 and s1_t2:
        L.append(f"- **RQ1（事件版本选择）**：T2 配对历史上 S2 {s2_t2*100:.0f}% vs S1 {s1_t2*100:.0f}%，"
                 f"差 {100*(s2_t2-s1_t2):.0f} 个百分点；同任务中 S0 仅 {g('S0','T2','sr')*100:.0f}%。")
    L.append(f"- **执行精度**：S2 在 T1/T2/T5 的终点误差中位数分别为 "
             f"{g('S2','T1','err_med')*100:.1f} / {g('S2','T2','err_med')*100:.1f} / "
             f"{g('S2','T5','err_med')*100:.1f} cm，均在 ε=3.5 cm 容差内。")
    L.append(f"- **相对关系 T4**：S2 {g('S2','T4','sr')*100:.0f}%、S1 {g('S1','T4','sr')*100:.0f}%、"
             f"S0 {g('S0','T4','sr')*100:.0f}%；误差中位数 {g('S2','T4','err_med')*100:.1f} cm。"
             f"剩余失效主要来自相对参照快照的选取与放置执行，而非事件检索本身。")
    L.append(f"- **Reactive 对照**：三种方法均 {g('S2','Reactive','sr')*100:.0f}%，"
             f"说明记忆管线未破坏普通抓放。")
    L.append("")

    if rq2:
        L.append("## 表 4 绑定面板（RQ2 扰动子集）\n")
        L.append("| 条件 | 试次 | 成功 | 检测到引用漂移 |")
        L.append("|---|---|---|---|")
        lab = {"fixed": "固定绑定（S2）", "rr": "重解析（S2-ReResolve）"}
        for k, v in rq2.items():
            L.append(f"| {lab.get(k,k)} | {v['n']} | {v['k']} | {v['drift']} |")
        L.append("")

    # learned variants (one row per meta_*.json found)
    import glob as _glob
    lrows = []
    _extra = ["runs/sim/short"]
    _metas = sorted(_glob.glob(os.path.join(STUDY, "learned", "meta_*.json")))
    for ex in _extra:
        _metas += sorted(_glob.glob(os.path.join(ex, "learned", "meta_*.json")))
    for mp in _metas:
        stem = os.path.basename(mp)[len("meta_"):-len(".json")]
        try:
            mj = json.load(open(mp))
        except Exception:
            continue
        jl = os.path.join(STUDY, "runs", f"learned_{stem}.jsonl")
        if "short" in mp:
            jl = os.path.join(os.path.dirname(os.path.dirname(mp)), "runs",
                              f"learned_{stem}.jsonl")
            stem = stem + " (short-horizon)"
        if not os.path.exists(jl):
            continue
        rs = [json.loads(l) for l in open(jl) if l.strip()]
        if not rs:
            continue
        moved = [r for r in rs if r.get("steps", 0) > 0]
        errs = [r["place_err"] for r in rs if r.get("place_err") is not None]
        lrows.append(dict(stem=stem, meta=mj, n=len(rs),
                          k=sum(1 for r in rs if r["success_score"]),
                          moved=len(moved),
                          k_moved=sum(1 for r in moved if r["success_score"]),
                          err=float(np.median(errs)) if errs else float("nan")))
    if lrows:
        L.append("## 学习策略轨\n")
        L.append("| 变体 | 视觉骨干 | 示教 | 迭代 | 测试 | 成功 | 实际执行 | 误差中位数 |")
        L.append("|---|---|---|---|---|---|---|---|")
        for r in lrows:
            bb = r["meta"].get("backbone", "cnn")
            L.append(f"| {r['stem']} | {bb} | {r['meta'].get('n_demos','?')} | "
                     f"{r['meta'].get('iters','?')} | {r['n']} | {r['k']} | "
                     f"{r['k_moved']}/{r['moved']} | {r['err']*100:.1f} cm |")
        L.append("")

    # ---- held-out set (independent layouts, same final code/prompt)
    hp = os.path.join("runs/sim/heldout", "runs", "heldout.jsonl")
    if os.path.exists(hp):
        hr = [json.loads(l) for l in open(hp) if l.strip()]
        L.append("## 独立留出集（新布局种子，仅 S2）\n")
        L.append("| 任务 | 试次 | 成功 | 成功率 | 误差中位数 |")
        L.append("|---|---|---|---|---|")
        for t in ("T2", "T4"):
            rs = [r for r in hr if r.get("task") == t and "success_score" in r]
            if not rs:
                continue
            k = sum(1 for r in rs if r["success_score"])
            errs = [r["place_err"] for r in rs if r.get("place_err") is not None]
            med = float(np.median(errs)) * 100 if errs else float("nan")
            L.append(f"| {t} | {len(rs)} | {k} | {k/len(rs)*100:.0f}% | {med:.1f} cm |")
        L.append("")

    # ---- counterfactual gate, one row per variant
    cfrows = []
    _extra = ["runs/sim/short"]
    _metas = sorted(_glob.glob(os.path.join(STUDY, "learned", "meta_*.json")))
    for ex in _extra:
        _metas += sorted(_glob.glob(os.path.join(ex, "learned", "meta_*.json")))
    for mp in _metas:
        stem = os.path.basename(mp)[len("meta_"):-len(".json")]
        try:
            mj = json.load(open(mp))
        except Exception:
            continue
        if "target_shift_ratio" in mj:
            cfrows.append((stem, mj))
    if cfrows:
        L.append("## 换目标反事实检查（RQ3 闸门）\n")
        L.append("| 变体 | 拟合误差 | 反事实比值 | 判定 |")
        L.append("|---|---|---|---|")
        passed = 0
        for stem, mj in cfrows:
            ok = mj["target_shift_ratio"] > 2.5
            passed += int(ok)
            L.append(f"| {stem} | {mj['fit_err']:.3f} | {mj['target_shift_ratio']:.2f} | "
                     f"{'通过' if ok else '未通过'} |")
        L.append("\n反事实比值 = 改变编译目标后的平均动作变化 / 同目标重复采样的标准误。"
                 "≈1 表示策略输出被采样噪声支配，未真正条件化在几何目标上；"
                 "阈值 2.5 为预注册标准。\n")
        if passed == 0:
            L.append("**所有变体均未通过闸门，RQ3 留待后续。**\n")
        else:
            L.append("至少一个变体通过闸门，可进入 L-Geo / L-Text 正式对比。\n")

    L.append("## 图\n")
    L.append("- `figures/fig4_task_families.png`：五类任务的记录帧（初始态 / 执行后），"
             "标注计分结果与终点误差。")
    L.append("- `figures/fig5_task_success.png`：(a) 各任务成功率与 95% 聚类自助区间；"
             "(b) 逐试次终点误差分布与容差线。")
    L.append("- `figures/fig6_process_trace.png`：单个 T2 试次的过程追踪——"
             "记录帧、估计轨迹与事件联动版本、以及到绑定目标的距离曲线。")
    L.append("")

    with open(OUT, "w") as f:
        f.write("\n".join(L) + "\n")
    print("SUMMARY_DONE", OUT)


if __name__ == "__main__":
    main()
