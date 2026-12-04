"""Rebuild condition vectors + phase weights from the stored demonstrations (no re-collection)."""
import sys

import numpy as np

sys.path.insert(0, "/root/esm/src")
from esm_vla.policies.diffusion import FrozenTextEncoder, geo_features, text_features

SRC = "/root/esm/runs/sim/short/learned/demos_v2.npz"
DST = "/root/esm/runs/sim/short/learned/demos_v3.npz"
K, H = 8, 16

d = np.load(SRC)
n = len(d["rgb"])
p, tgt, delta, tcp = d["p"], d["tgt"], d["delta"], d["tcp"]
demo = d["demo_id"]

geo, txt, phase = [], [], []
enc = FrozenTextEncoder()
for i in range(n):
    dd = None if not np.isfinite(delta[i]).all() else delta[i]
    geo.append(np.concatenate([
        geo_features(p[i], tgt[i], dd, "absolute", tcp[i]),
        np.array([1.0, 0.0, 0.0], dtype=np.float32)]))
    txt.append(enc(text_features(p[i], tgt[i], dd, "absolute", tcp[i])))

for did in np.unique(demo):
    idx = np.where(demo == did)[0]
    m = len(idx)
    for j, i in enumerate(idx):
        phase.append(j / max(1, m - 1))

out = {k: d[k] for k in d.files}
out["geo"] = np.stack(geo).astype(np.float32)
out["text"] = np.stack(txt).astype(np.float32)
out["phase"] = np.array(phase, dtype=np.float32)
np.savez_compressed(DST, **out)
print("wrote", DST)
print("  geo", out["geo"].shape, "text", out["text"].shape, "phase", out["phase"].shape)
print("  phase quantiles", np.round(np.percentile(out["phase"], [10, 50, 90]), 2))
