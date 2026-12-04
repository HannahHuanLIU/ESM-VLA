"""Generate task conditions (public + evaluator-private)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from esm_vla.protocol.conditions import build_all  # noqa: E402

if __name__ == "__main__":
    out = "runs/sim/formal/conditions"
    if "--out" in sys.argv:
        out = sys.argv[sys.argv.index("--out") + 1]
    conds, n_rq2 = build_all(seed=20261203, root=out)
    from collections import Counter
    print(f"written {len(conds)} conditions to {out}  (rq2 subset: {n_rq2})")
    print(dict(Counter(c["task"] for c in conds)))
