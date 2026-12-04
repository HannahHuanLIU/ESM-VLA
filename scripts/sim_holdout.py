"""Generate an independent held-out condition set (different seed)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from esm_vla.protocol.conditions import build_all  # noqa: E402

if __name__ == "__main__":
    root = "runs/sim/heldout/conditions"
    if "--out" in sys.argv:
        root = sys.argv[sys.argv.index("--out") + 1]
    conds, n_rq2 = build_all(seed=777001, root=root)
    from collections import Counter
    print(f"heldout {len(conds)} conditions -> {root}")
    print(dict(Counter(c["task"] for c in conds)))
