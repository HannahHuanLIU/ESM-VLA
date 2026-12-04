"""Task-family condition generator (T1/T2/T4/T5/Reactive + RQ2 subset).

Ground-truth targets are produced here and stored in the evaluator-side file
only; the runtime never reads them.
"""
from __future__ import annotations

import json
import os
import random
from typing import Dict, List

TABLE_Z = 0.0225
WS = {"x": (-0.12, 0.08), "y": (-0.22, 0.22)}
MIN_SEP = 0.10


def _sample_layout(rng: random.Random, colors: List[str]) -> Dict[str, List[float]]:
    pts: Dict[str, List[float]] = {}
    tries = 0
    for c in colors:
        while True:
            tries += 1
            p = [rng.uniform(*WS["x"]), rng.uniform(*WS["y"]), TABLE_Z]
            if all((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 > MIN_SEP ** 2 for q in pts.values()):
                pts[c] = p
                break
            if tries > 500:
                pts[c] = p
                break
    return pts


def _far(rng: random.Random, ref, taken, min_d=0.12):
    for _ in range(400):
        p = [rng.uniform(*WS["x"]), rng.uniform(*WS["y"]), TABLE_Z]
        if min_d ** 2 < (p[0] - ref[0]) ** 2 + (p[1] - ref[1]) ** 2:
            if all((p[0] - t[0]) ** 2 + (p[1] - t[1]) ** 2 > 0.07 ** 2 for t in taken):
                return p
    return [ref[0] + 0.15, ref[1], TABLE_Z]


def build_t1(rng, n=10, colors=("red", "blue", "green", "yellow")) -> List[dict]:
    out = []
    for i in range(n):
        c = colors[i % len(colors)]
        layout = _sample_layout(rng, list(colors))
        temp = _far(rng, layout[c], list(layout.values()))
        out.append(dict(
            condition_id=f"T1-{i:03d}", task="T1", cluster_id=f"T1-{i:03d}", branch=0,
            instruction=f"Return the {c} cube to its starting position.",
            layout=layout,
            history=[dict(obj=c, dest=temp)],
            query=dict(omega=c, kappa="relocate", n=1, xi="-", sigma="absolute", h=None),
            gt_object=c, gt_target=layout[c],
        ))
    return out


def build_t2(rng, n_pairs=20, colors=("red", "blue", "green", "yellow")) -> List[dict]:
    out = []
    for i in range(n_pairs):
        c = colors[i % 3]
        anchor_c = colors[(i + 1) % 4]
        layout = _sample_layout(rng, list(colors))
        A = layout[c]
        B = _far(rng, A, [v for k, v in layout.items() if k != c])
        D = _far(rng, A, [B] + [v for k, v in layout.items() if k != c])
        C = _far(rng, B, [A, D])
        # keep the comparator object away from the transport corridor
        kind = i % 3
        if kind == 0:
            q = dict(omega=c, kappa="relocate", n=2, xi="-", sigma="absolute", h=None)
            instr = f"Return the {c} cube to where it was before the second move."
            gt = B
        elif kind == 1:
            q = dict(omega=c, kappa="relocate", n=1, xi="+", sigma="absolute", h=None)
            instr = f"Return the {c} cube to where it was right after the first move."
            gt = B
        else:
            q = dict(omega=c, kappa="relocate", n=-1, xi="-", sigma="absolute", h=None)
            instr = f"Return the {c} cube to where it was before its latest move."
            gt = B
        for branch, mid in ((0, B), (1, D)):
            out.append(dict(
                condition_id=f"T2-{i:03d}-b{branch}", task="T2",
                cluster_id=f"T2-{i:03d}", branch=branch,
                instruction=instr, layout=layout,
                history=[dict(obj=c, dest=mid), dict(obj=c, dest=C)],
                query=q, gt_object=c, gt_target=mid, rq2_perturb=(kind == 2),
                anchor=anchor_c,
            ))
    return out


def build_t4(rng, n_pairs=20, colors=("red", "blue", "green", "yellow")) -> List[dict]:
    out = []
    for i in range(n_pairs):
        c = colors[i % 2]
        anc = colors[(i % 2) + 2]
        layout = _sample_layout(rng, list(colors))
        A, Aa = layout[c], layout[anc]
        # final (matched) layout for both branches
        C = _far(rng, A, [Aa])
        Ca = _far(rng, Aa, [C])
        # branch-specific pre-rearrangement states
        B0 = _far(rng, A, [Aa])
        Ba0 = _far(rng, Aa, [B0])
        for branch in (0, 1):
            if branch == 0:
                hist = [dict(obj=c, dest=B0), dict(obj=c, dest=C),
                        dict(obj=anc, dest=Ca)]
                obj_ref, anc_ref = B0, Aa
            else:
                hist = [dict(obj=anc, dest=Ba0), dict(obj=c, dest=C),
                        dict(obj=anc, dest=Ca)]
                obj_ref, anc_ref = A, Ba0
            delta = [obj_ref[0] - anc_ref[0], obj_ref[1] - anc_ref[1]]
            gt = [Ca[0] + delta[0], Ca[1] + delta[1], TABLE_Z]
            out.append(dict(
                condition_id=f"T4-{i:03d}-b{branch}", task="T4",
                cluster_id=f"T4-{i:03d}", branch=branch,
                instruction=(f"Restore the position of the {c} cube relative to the {anc} cube "
                             f"as it was before the rearrangement."),
                layout=layout, history=hist,
                query=dict(omega=c, kappa="relocate", n=-1, xi="-", sigma="relative", h=anc),
                gt_object=c, gt_target=gt, anchor=anc,
            ))
    return out


def build_t5(rng, n=15, colors=("red", "blue", "green", "yellow")) -> List[dict]:
    out = []
    for i in range(n):
        tgt = colors[i % 2]
        obs = colors[(i % 2) + 2]
        anc = colors[(i % 2) + 1]
        layout = _sample_layout(rng, list(colors))
        O0 = layout[obs]
        aside = _far(rng, O0, [layout[tgt]])
        T1 = [layout[anc][0], max(WS["y"][0] + 0.02, layout[anc][1] - 0.10), TABLE_Z]
        out.append(dict(
            condition_id=f"T5-{i:03d}", task="T5", cluster_id=f"T5-{i:03d}", branch=0,
            instruction=(f"Clear the {obs} cube out of the way, put the {tgt} cube ten "
                         f"centimetres to the left of the {anc} cube, then put the {obs} "
                         f"cube back where it was."),
            layout=layout,
            stages=[
                dict(kind="aside", obj=obs, dest=aside),
                dict(kind="reactive", obj=tgt, anchor=anc, offset=[0.0, -0.10], dest=T1),
                dict(kind="restore", obj=obs, dest=O0,
                     query=dict(omega=obs, kappa="relocate", n=1, xi="-", sigma="absolute", h=None)),
            ],
            history=[dict(obj=obs, dest=aside)],
            gt_targets={tgt: T1, obs: O0},
            gt_object=tgt,
        ))
    return out


def build_reactive(rng, n=10, colors=("red", "blue", "green", "yellow")) -> List[dict]:
    out = []
    for i in range(n):
        c = colors[i % 3]
        anc = colors[(i + 1) % 4]
        layout = _sample_layout(rng, list(colors))
        gt = [layout[anc][0], layout[anc][1] - 0.10, TABLE_Z]
        out.append(dict(
            condition_id=f"RC-{i:03d}", task="Reactive", cluster_id=f"RC-{i:03d}", branch=0,
            instruction=f"Put the {c} cube ten centimetres to the left of the {anc} cube.",
            layout=layout, history=[],
            query=dict(omega=c, kappa="reactive", n=0, xi="+", sigma="reactive", h=anc),
            gt_object=c, gt_target=gt, anchor=anc,
        ))
    return out


def build_all(seed: int = 20261203, root: str = "runs/sim/formal/conditions"):
    rng = random.Random(seed)
    conds = (build_t1(rng) + build_t2(rng) + build_t4(rng) +
             build_t5(rng) + build_reactive(rng))
    # RQ2 subset: T2 conditions that use the "latest move" phrasing
    rq2 = [c for c in conds if c.get("rq2_perturb")]
    for c in conds:
        c["in_rq2"] = c.get("rq2_perturb", False)
    os.makedirs(root, exist_ok=True)
    with open(os.path.join(root, "conditions.json"), "w") as f:
        json.dump(conds, f, indent=1)
    with open(os.path.join(root, "eval_private.json"), "w") as f:
        json.dump({c["condition_id"]: {"gt_object": c.get("gt_object"),
                                       "gt_target": c.get("gt_target"),
                                       "gt_targets": c.get("gt_targets")} for c in conds}, f)
    pub = [{k: v for k, v in c.items() if k not in ("gt_object", "gt_target", "gt_targets")}
           for c in conds]
    with open(os.path.join(root, "public.json"), "w") as f:
        json.dump(pub, f, indent=1)
    return conds, len(rq2)


if __name__ == "__main__":
    cs, n_rq2 = build_all()
    from collections import Counter
    print("conditions:", len(cs), "rq2:", n_rq2)
    print(Counter(c["task"] for c in cs))
