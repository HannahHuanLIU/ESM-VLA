"""Lightweight conditional diffusion policy (Eq. 7 / Eq. 9).

Two matched variants share the visual encoder, proprioception MLP, 1D-UNet and
training budget; they differ only in how the compiled geometric condition is
represented:
  * L-Geo  : numeric vector [p, p*-p, delta_ref] with validity masks + mode one-hot
  * L-Text : the same fields serialised to text and encoded by a frozen,
             non-learned featuriser, then projected by a parameter-matched MLP
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

H = 16          # prediction horizon
K = 8           # executed prefix
A_DIM = 4       # dx, dy, dz, gripper (rotation increments fixed at zero)
GEO_DIM = 19    # 9 Eq.7 fields + 8 explicit TCP-relative features + 2 masks
TEXT_DIM = 64
MODE_MODES = 3  # absolute / relative / current


# --------------------------------------------------------------------- encoders
class VisualEncoder(nn.Module):
    def __init__(self, out=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 24, 5, stride=2, padding=2), nn.SiLU(),
            nn.Conv2d(24, 48, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(48, 64, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.SiLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, out), nn.SiLU(),
        )

    def forward(self, x):
        return self.net(x)


def _bn_to_gn(module, groups=32):
    """Replace every BatchNorm2d with GroupNorm, carrying the affine parameters.

    BatchNorm statistics estimated on 1.4k demonstrations shift under closed-loop
    rollouts; GroupNorm removes that dependence and lets the trunk be fine-tuned.
    """
    for name, child in module.named_children():
        if isinstance(child, nn.BatchNorm2d):
            gn = nn.GroupNorm(groups, child.num_features, affine=True)
            with torch.no_grad():
                gn.weight.copy_(child.weight)
                gn.bias.copy_(child.bias)
            setattr(module, name, gn)
        else:
            _bn_to_gn(child, groups)
    return module


class ResNetVisualSpatial(nn.Module):
    """ResNet-18 trunk (GroupNorm, fine-tunable) + spatial softmax head.

    Global average pooling discards where features are; spatial softmax keeps a
    soft argmax coordinate per channel, which is what a centimetre-level
    alignment task needs.
    """

    def __init__(self, out=128, upsize=224, groups=16):
        super().__init__()
        from torchvision.models import ResNet18_Weights, resnet18
        trunk = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        _bn_to_gn(trunk, groups)
        self.stem = nn.Sequential(*list(trunk.children())[:-2])   # -> (512, H/32, W/32)
        self.compress = nn.Conv2d(512, 64, kernel_size=1)
        self.proj = nn.Sequential(nn.Linear(64 * 2, out), nn.SiLU())
        self.upsize = upsize
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        x = (x - self.mean) / self.std
        if x.shape[-1] != self.upsize:
            x = F.interpolate(x, size=self.upsize, mode="bilinear", align_corners=False)
        f = self.compress(self.stem(x))
        B, C, H, W = f.shape
        att = F.softmax(f.view(B, C, -1), dim=-1)
        ys = torch.linspace(-1, 1, H, device=f.device).view(1, 1, H, 1).expand(B, C, H, W)
        xs = torch.linspace(-1, 1, W, device=f.device).view(1, 1, 1, W).expand(B, C, H, W)
        ex = (att * xs.reshape(B, C, -1)).sum(-1)
        ey = (att * ys.reshape(B, C, -1)).sum(-1)
        return self.proj(torch.cat([ex, ey], dim=1))


class ResNetVisual(nn.Module):
    """Frozen ImageNet ResNet-18 trunk + trainable projection.

    BatchNorm statistics stay frozen: `train()` keeps the trunk in eval mode so
    the pretrained features are not corrupted by small-batch statistics.
    """

    def __init__(self, out=128, upsize=224):
        super().__init__()
        from torchvision.models import ResNet18_Weights, resnet18
        trunk = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        self.stem = nn.Sequential(*list(trunk.children())[:-1])
        for p in self.stem.parameters():
            p.requires_grad = False
        self.proj = nn.Sequential(nn.Linear(512, out), nn.SiLU())
        self.upsize = upsize
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def train(self, mode=True):
        super().train(mode)
        self.stem.eval()
        return self

    def forward(self, x):
        x = (x - self.mean) / self.std
        if x.shape[-1] != self.upsize:
            x = F.interpolate(x, size=self.upsize, mode="bilinear", align_corners=False)
        return self.proj(self.stem(x).flatten(1))


class ProprioEncoder(nn.Module):
    def __init__(self, inp=34, out=32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(inp, 64), nn.SiLU(), nn.Linear(64, out), nn.SiLU())

    def forward(self, x):
        return self.net(x)


GEO_NORM = np.array([0.12, 0.24, 0.08,   # current position p
                     0.15, 0.30, 0.10,   # target residual p* - p
                     0.15, 0.25, 0.06,   # historical displacement
                     0.12, 0.24, 0.08,   # p* - p_tcp
                     1.0, 1.0, 1.0,      # unit vector to target
                     0.25,               # distance
                     2.5],               # log(1 + 20 d)
                    dtype=np.float32)


def geo_features(p, p_star, delta, mode, p_tcp=None) -> np.ndarray:
    """Eq. 7 fields plus explicit TCP-relative geometry.

    The log term expands the last ten centimetres so a one-centimetre error is
    not swamped by the scale of the coarse approach phase.
    """
    p = np.asarray(p, dtype=np.float32)
    p_star = np.asarray(p_star, dtype=np.float32)
    valid_t = np.isfinite(p_star).all()
    res = (p_star - p) if valid_t else np.zeros(3, dtype=np.float32)
    valid_d = delta is not None and np.isfinite(np.asarray(delta, dtype=np.float32)).all()
    dd = np.asarray(delta, dtype=np.float32) if valid_d else np.zeros(3, dtype=np.float32)

    if p_tcp is not None and np.isfinite(np.asarray(p_tcp, dtype=np.float32)).all():
        rel = (p_star - np.asarray(p_tcp, dtype=np.float32)) if valid_t else np.zeros(3, np.float32)
        dist = float(np.linalg.norm(rel))
        u = rel / (dist + 1e-6)
        logd = float(np.log1p(20.0 * dist))
    else:
        rel, u, dist, logd = (np.zeros(3, np.float32), np.zeros(3, np.float32), 0.0, 0.0)

    x = np.concatenate([p, res, dd, rel, u, [dist, logd]])
    x = x / GEO_NORM
    x[3:6] *= (1.0 if valid_t else 0.0)
    x[6:9] *= (1.0 if valid_d else 0.0)
    x[9:17] *= (1.0 if valid_t else 0.0)
    return np.concatenate([x, [1.0 if valid_t else 0.0,
                               1.0 if valid_d else 0.0]]).astype(np.float32)


def text_features(p, p_star, delta, mode, p_tcp=None) -> str:
    """Fixed textual serialisation of exactly the same fields as `geo_features`."""
    def f(v):
        return "none" if v is None or not np.all(np.isfinite(v)) else \
            "(" + ",".join(f"{float(x):.3f}" for x in v) + ")"

    valid_t = p_star is not None and np.all(np.isfinite(np.asarray(p_star, dtype=float)))
    valid_d = delta is not None and np.all(np.isfinite(np.asarray(delta, dtype=float)))
    res = (np.asarray(p_star) - np.asarray(p)) if valid_t else None
    if p_tcp is not None and valid_t:
        rel = np.asarray(p_star, dtype=float) - np.asarray(p_tcp, dtype=float)
        dist = float(np.linalg.norm(rel))
        u = rel / (dist + 1e-6)
        logd = float(np.log1p(20.0 * dist))
        rel_s = f(rel) + f"; unit_to_target={f(u)}; distance_m={dist:.4f}; " \
                 f"log_distance={logd:.4f}; "
    else:
        rel_s = "relative_to_tcp=none; "
    return (f"mode={mode}; current={f(p)}; residual={f(res)}; "
            f"historical_displacement={f(delta)}; {rel_s}"
            f"target_valid={valid_t}; displacement_valid={valid_d}; units=metres; "
            f"frame=robot_base")


class FrozenTextEncoder:
    """Frozen, non-learned featuriser: hashed character n-grams + fixed projection."""

    def __init__(self, dim=TEXT_DIM, seed=7):
        rng = np.random.default_rng(seed)
        self.proj = rng.normal(0, 1 / math.sqrt(512), size=(2048, dim)).astype(np.float32)

    def __call__(self, s: str) -> np.ndarray:
        v = np.zeros(2048, dtype=np.float32)
        toks = s.replace(";", " ; ").replace(",", " , ").split()
        for t in toks:
            for n in (3, 4):
                for i in range(max(1, len(t) - n + 1)):
                    h = hash((t[i:i + n], n)) % 2048
                    v[h] += 1.0
        v /= (np.linalg.norm(v) + 1e-6)
        out = np.tanh(v @ self.proj)
        return out.astype(np.float32)


class CondProjector(nn.Module):
    """Parameter-matched projection for the textual condition."""

    def __init__(self, inp=TEXT_DIM, out=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(inp, 96), nn.SiLU(), nn.Linear(96, out), nn.SiLU())

    def forward(self, x):
        return self.net(x)


class GeoProjector(nn.Module):
    def __init__(self, inp=GEO_DIM + MODE_MODES, out=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(inp, 96), nn.SiLU(), nn.Linear(96, out), nn.SiLU())

    def forward(self, x):
        return self.net(x)


# ------------------------------------------------------------------------ UNet
class CondUNet1D(nn.Module):
    """1D-UNet over the action chunk with two conditioning paths.

    * FiLM from the full conditioning vector at two depths (not one).
    * A direct linear path from the goal embedding to the predicted chunk,
      so the target reaches the output through a single projection instead of
      having to survive the whole encoder. Without this the geometry is
      effectively ignored (measured counterfactual ratio ~1.6).
    """

    def __init__(self, in_dim=A_DIM, cond_dim=224, goal_dim=64, h=128):
        super().__init__()
        self.h = h
        self.inp = nn.Conv1d(in_dim, h, 3, padding=1)
        self.t_mlp = nn.Sequential(nn.Linear(64, h), nn.SiLU(), nn.Linear(h, h))
        self.film1 = nn.Linear(cond_dim, 2 * h)
        self.film2 = nn.Linear(cond_dim, 4 * h)  # h2 has 2h channels
        self.d1 = nn.Conv1d(h, h, 3, padding=1)
        self.d2 = nn.Conv1d(h, 2 * h, 3, padding=1, stride=2)
        self.m1 = nn.Conv1d(2 * h, 2 * h, 3, padding=2, dilation=2)
        self.u1 = nn.ConvTranspose1d(2 * h, h, 4, stride=2, padding=1)
        self.out = nn.Conv1d(2 * h, in_dim, 3, padding=1)
        self.goal = nn.Sequential(nn.Linear(goal_dim, 256), nn.SiLU(),
                                  nn.Linear(256, A_DIM * H))

    @staticmethod
    def _film(x, mod):
        scale, shift = mod.chunk(2, dim=1)
        return x * (1 + scale.unsqueeze(-1)) + shift.unsqueeze(-1)

    def forward(self, a, t, cond, goal):
        B = a.shape[0]
        temb = torch.sin(t.float().unsqueeze(-1) * torch.arange(32, device=t.device) / 8.0)
        temb = self.t_mlp(torch.cat([temb, torch.cos(
            t.float().unsqueeze(-1) * torch.arange(32, device=t.device) / 8.0)], dim=-1))
        h = self.inp(a) + temb.unsqueeze(-1)
        h1 = F.silu(self.d1(self._film(h, self.film1(cond))))
        h2 = F.silu(self.d2(h1))
        h2 = h2 + F.silu(self.m1(self._film(h2, self.film2(cond))))
        u = F.silu(self.u1(h2))
        out = self.out(torch.cat([u, h1], dim=1))
        return out + self.goal(goal).view(B, A_DIM, H)


class DiffusionPolicy(nn.Module):
    def __init__(self, variant: str = "geo", vis_dim=128, prop_dim=32, prop_in=34, cond_in=None,
                 backbone: str = "cnn"):
        super().__init__()
        assert variant in ("geo", "text")
        self.variant = variant
        self.backbone = backbone
        if backbone == "resnet2":
            self.vis = ResNetVisualSpatial(vis_dim)
        elif backbone == "resnet":
            self.vis = ResNetVisual(vis_dim)
        else:
            self.vis = VisualEncoder(vis_dim)
        self.prop = ProprioEncoder(prop_in, prop_dim)
        if variant == "geo":
            self.cond_proj = GeoProjector(cond_in or (GEO_DIM + MODE_MODES))
        else:
            self.cond_proj = CondProjector(cond_in or TEXT_DIM)
        cond_dim = vis_dim + prop_dim + 64
        self.unet = CondUNet1D(A_DIM, cond_dim=cond_dim, goal_dim=64)
        self.register_buffer("betas", torch.linspace(1e-4, 0.02, 100))

    # ---------------------------------------------------------------- diffusion
    def _abar(self, u):
        a = 1.0 - self.betas
        return torch.cumprod(a, dim=0)[u]

    def loss(self, rgb, prop, cond, target, phase=None):
        B = rgb.shape[0]
        u = torch.randint(0, len(self.betas), (B,), device=rgb.device)
        eps = torch.randn_like(target)
        ab = self._abar(u).view(B, 1, 1)
        noisy = ab.sqrt() * target + (1 - ab).sqrt() * eps
        g = self.cond_proj(cond)
        c = torch.cat([self.vis(rgb), self.prop(prop), g], dim=-1)
        pred = self.unet(noisy, u, c, g)
        per = F.mse_loss(pred, eps, reduction="none")          # (B, A_DIM, H)
        w = torch.tensor([1.5, 1.5, 1.5, 2.0], device=per.device).view(1, A_DIM, 1)
        per = per * w
        if phase is not None:
            pw = torch.where(phase >= 0.70, torch.full_like(phase, 2.5), torch.ones_like(phase))
            per = per * pw.view(-1, 1, 1)
        return per.mean()

    @torch.no_grad()
    def sample(self, rgb, prop, cond, steps=10):
        g = self.cond_proj(cond)
        c = torch.cat([self.vis(rgb), self.prop(prop), g], dim=-1)
        B = rgb.shape[0]
        a = torch.randn(B, A_DIM, H, device=rgb.device)
        grid = np.linspace(len(self.betas) - 1, 0, steps).astype(int)
        for i, u in enumerate(grid):
            ut = torch.full((B,), int(u), device=rgb.device, dtype=torch.long)
            eps = self.unet(a, ut, c, g)
            ab = self._abar(ut).view(B, 1, 1)
            x0 = (a - (1 - ab).sqrt() * eps) / ab.sqrt()
            x0 = x0.clamp(-1.2, 1.2)
            if i == len(grid) - 1:
                a = x0
            else:
                nxt = torch.full((B,), int(grid[i + 1]), device=rgb.device, dtype=torch.long)
                abn = self._abar(nxt).view(B, 1, 1)
                a = abn.sqrt() * x0 + (1 - abn).sqrt() * eps
        return a.clamp(-1.0, 1.0)
