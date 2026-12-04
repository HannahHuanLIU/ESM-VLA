import sys, numpy as np, torch
sys.path.insert(0, "/root/esm/src")
from esm_vla.policies.diffusion import DiffusionPolicy, H
from esm_vla.policies.diffusion import geo_features
import json, os

d = np.load("/root/esm/runs/sim/formal/learned/demos.npz")
import sys as _s
_name = _s.argv[1] if len(_s.argv)>1 else "geo.pt"
ck = torch.load(f"/root/esm/runs/sim/formal/learned/{_name}", weights_only=False)
pol = DiffusionPolicy("geo", backbone=ck.get("backbone","cnn")).cuda(); pol.load_state_dict(ck["state"]); pol.eval()
rng = np.random.default_rng(1)
idx = rng.choice(len(d["rgb"]), size=256, replace=False)
rgb = torch.tensor(d["rgb"][idx]).permute(0,3,1,2).float().cuda()/255.0
q = torch.tensor(d["qpos"][idx]).float()
q = torch.cat([q, torch.zeros(q.shape[0], 10-q.shape[1])], 1)
q = torch.cat([q, torch.tensor(d["prev"][idx]).float()], 1).cuda()
cv = torch.tensor(np.stack([geo_features(d["p"][i], d["tgt"][i], d["delta"][i], "relative")
                            for i in idx])).float().cuda()
import numpy as np
from esm_vla.policies.diffusion import MODE_MODES
oh = torch.zeros(len(idx), MODE_MODES).cuda(); oh[:,0]=1
c = torch.cat([cv, oh], 1)
tgt = torch.tensor(d["chunk"][idx]).float().permute(0,2,1).cuda()
with torch.no_grad():
    pr = pol.sample(rgb, q, c, steps=10)
print(_name)
print("target  mean/std per dim:", np.round(tgt.mean((0,2)).cpu().numpy(),3),
      np.round(tgt.std((0,2)).cpu().numpy(),3))
print("predict mean/std per dim:", np.round(pr.mean((0,2)).cpu().numpy(),3),
      np.round(pr.std((0,2)).cpu().numpy(),3))
print("corr(pred,target) per dim:",
      [round(float(np.corrcoef(pr[:,k].flatten().cpu(), tgt[:,k].flatten().cpu())[0,1]),3) for k in range(4)])
print("MAE per dim:", np.round((pr-tgt).abs().mean((0,2)).cpu().numpy(),3))
