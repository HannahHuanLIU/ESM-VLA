"""Counterfactual ratio measured per action-chunk window (does the target matter late?)."""
import sys

import numpy as np
import torch

sys.path.insert(0, "/root/esm/src")
from esm_vla.policies.diffusion import (MODE_MODES, DiffusionPolicy, geo_features,
                                        text_features, FrozenTextEncoder)

NAME = sys.argv[1] if len(sys.argv) > 1 else "geo_resnet.pt"
VARIANT = "text" if NAME.startswith("text") else "geo"
d = np.load("/root/esm/runs/sim/formal/learned/demos.npz")
ck = torch.load(f"/root/esm/runs/sim/formal/learned/{NAME}", weights_only=False)
pol = DiffusionPolicy(ck["variant"], backbone=ck.get("backbone", "cnn")).cuda()
pol.load_state_dict(ck["state"])
pol.eval()

rng = np.random.default_rng(0)
n = 40
idx = rng.choice(len(d["rgb"]), size=n, replace=False)
rgb = torch.tensor(d["rgb"][idx]).permute(0, 3, 1, 2).float().cuda() / 255.0
q = torch.tensor(d["qpos"][idx]).float()
q = torch.cat([q, torch.zeros(q.shape[0], 10 - q.shape[1])], 1)
q = torch.cat([q, torch.tensor(d["prev"][idx]).float()], 1).cuda()
p, tgt, delta = d["p"][idx], d["tgt"][idx], d["delta"][idx]
shifted = tgt.copy()
shifted[:, 0] += 0.08


def enc(pp, tt, dd):
    if VARIANT == "geo":
        base = torch.tensor(np.stack([geo_features(pp[i], tt[i], dd[i], "relative")
                                      for i in range(len(pp))])).float()
        oh = torch.zeros(len(pp), MODE_MODES)
        oh[:, 0] = 1.0
        return torch.cat([base, oh], 1).cuda()
    e = FrozenTextEncoder()
    return torch.tensor(np.stack([e(text_features(pp[i], tt[i], dd[i], "relative"))
                                  for i in range(len(pp))])).float().cuda()


with torch.no_grad():
    same = torch.stack([pol.sample(rgb, q, enc(p, tgt, delta), steps=10) for _ in range(8)])
    shf = torch.stack([pol.sample(rgb, q, enc(p, shifted, delta), steps=10) for _ in range(8)])

m_same, m_shf = same.mean(0), shf.mean(0)
print(f"{NAME}  variant={VARIANT}  n={n}")
print(f"{'window':>14} {'response':>10} {'std.err':>10} {'ratio':>7}")
for lo, hi, label in [(0, 16, "all 16"), (0, 8, "steps 0-7"), (8, 12, "steps 8-11"),
                      (12, 16, "steps 12-15"), (14, 16, "steps 14-15")]:
    d_cf = (m_same[:, :, lo:hi] - m_shf[:, :, lo:hi]).abs().mean().item()
    se = (same[:, :, :, lo:hi] - m_same[:, :, lo:hi]).abs().mean().item() / (8 ** 0.5)
    print(f"{label:>14} {d_cf:10.4f} {se:10.4f} {d_cf/max(1e-6,se):7.2f}")

# translation channels only, late window
tr_cf = (m_same[:, :3, 12:16] - m_shf[:, :3, 12:16]).abs().mean().item()
tr_se = (same[:, :, :3, 12:16] - m_same[:, :3, 12:16]).abs().mean().item() / (8 ** 0.5)
print(f"{'late, xyz only':>14} {tr_cf:10.4f} {tr_se:10.4f} {tr_cf/max(1e-6,tr_se):7.2f}")
