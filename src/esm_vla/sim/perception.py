"""Lightweight RGB-D front end: instance masks -> 3D object states -> tracking.

Runtime only sees: rgb, noisy depth, frame-local re-labelled instance masks,
camera intrinsics/extrinsics, proprioception. Ground-truth identities are not
available here; persistent ids come from the tracker.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

DEPTH_SCALE = 1000.0  # int16 depth is millimetres (validated in preflight)
MIN_MASK_PIXELS = 40

# observable colour palette used for referring-expression grounding
PALETTE = {
    "red": (0.85, 0.10, 0.10),
    "blue": (0.10, 0.30, 0.85),
    "green": (0.10, 0.65, 0.20),
    "yellow": (0.90, 0.75, 0.10),
    "purple": (0.55, 0.15, 0.70),
}


def classify_color(rgb: np.ndarray, mask: np.ndarray) -> str:
    px = rgb[mask].reshape(-1, 3).astype(np.float32) / 255.0
    if px.size == 0:
        return "unknown"
    m = np.median(px, axis=0)
    best, bd = "unknown", 1e9
    for name, c in PALETTE.items():
        d = float(np.linalg.norm(m - np.array(c)))
        if d < bd:
            best, bd = name, d
    return best


@dataclass
class FrameDet:
    """One detected instance in one frame (frame-local label)."""
    label: int
    mask: np.ndarray            # HxW bool
    centroid: np.ndarray        # 3D, base frame
    extent: np.ndarray          # 3D bbox size
    npix: int
    color: str = "unknown"


@dataclass
class Track:
    tid: int
    centroid: np.ndarray
    mask: np.ndarray
    age: int = 0
    missed: int = 0
    color: str = "unknown"
    history: List[np.ndarray] = field(default_factory=list)


def camera_rays(K: np.ndarray, cam2world: np.ndarray, mask: np.ndarray, depth_m: np.ndarray):
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return np.zeros((0, 3))
    d = depth_m[ys, xs]
    ok = np.isfinite(d) & (d > 0.05) & (d < 3.0)
    xs, ys, d = xs[ok], ys[ok], d[ok]
    if len(xs) == 0:
        return np.zeros((0, 3))
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    xc = (xs - cx) / fx * d
    yc = (ys - cy) / fy * d
    pts_cam = np.stack([xc, yc, d, np.ones_like(d)], axis=1)
    pts = (cam2world @ pts_cam.T).T[:, :3]
    return pts


def median_depth(depth_m: np.ndarray, mask: np.ndarray) -> float:
    d = depth_m[mask]
    d = d[np.isfinite(d) & (d > 0.05) & (d < 3.0)]
    return float(np.median(d)) if d.size else float("nan")


def detect(seg: np.ndarray, depth_m: np.ndarray, K: np.ndarray, cam2world: np.ndarray,
           exclude_labels: set, rng: np.random.Generator,
           rgb: Optional[np.ndarray] = None) -> List[FrameDet]:
    """Extract instance masks and re-label them frame-locally.

    The renderer's global ids are replaced by a random permutation per frame so
    that no persistent identity can leak through mask values.
    """
    labels = [int(v) for v in np.unique(seg) if int(v) != 0 and int(v) not in exclude_labels]
    # frame-local random relabelling
    perm = rng.permutation(len(labels))
    dets: List[FrameDet] = []
    for k, lab in enumerate(labels):
        mask = seg == lab
        npx = int(mask.sum())
        if npx < MIN_MASK_PIXELS:
            continue
        pts = camera_rays(K, cam2world, mask, depth_m)
        if len(pts) < 12:
            continue
        # robust centre: trimmed 3D bounding-box centre (unbiased under
        # perspective, unlike the pixel-weighted median of visible points)
        lo, hi = np.percentile(pts, 5, axis=0), np.percentile(pts, 95, axis=0)
        c = 0.5 * (lo + hi)
        col = classify_color(rgb, mask) if rgb is not None else "unknown"
        dets.append(FrameDet(label=int(perm[k]), mask=mask, centroid=c,
                             extent=(hi - lo), npix=npx, color=col))
    return dets


def iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / union) if union else 0.0


class Tracker:
    """IoU + 3D proximity association; new ids only on explicit association."""

    def __init__(self, iou_thr: float = 0.10, dist_thr: float = 0.06, max_missed: int = 40,
                 color_thr: float = 0.14):
        self.tracks: Dict[int, Track] = {}
        self._next = 0
        self.iou_thr = iou_thr
        self.dist_thr = dist_thr
        self.max_missed = max_missed
        self.color_thr = color_thr

    def step(self, dets: List[FrameDet]) -> Dict[int, FrameDet]:
        assigned: Dict[int, FrameDet] = {}
        used = set()
        # greedy best-match by combined score
        pairs = []
        for tid, tr in self.tracks.items():
            for di, d in enumerate(dets):
                if di in used:
                    continue
                # distinct-coloured objects may never exchange identities
                if (tr.color != "unknown" and d.color != "unknown"
                        and tr.color != d.color):
                    continue
                ov = iou(tr.mask, d.mask)
                dist = float(np.linalg.norm(tr.centroid - d.centroid))
                same_color = (tr.color != "unknown" and tr.color == d.color)
                if ov >= self.iou_thr or dist <= self.dist_thr or (same_color and dist <= self.color_thr):
                    score = ov - 0.5 * dist + (0.05 if same_color else 0.0)
                    pairs.append((score, tid, di))
        pairs.sort(reverse=True)
        for _, tid, di in pairs:
            if di in used or tid in assigned:
                continue
            used.add(di)
            assigned[tid] = dets[di]
            tr = self.tracks[tid]
            tr.centroid = dets[di].centroid
            tr.mask = dets[di].mask
            tr.age += 1
            tr.missed = 0
            if dets[di].color != "unknown":
                tr.color = dets[di].color
            tr.history.append(dets[di].centroid)

        for tid, tr in list(self.tracks.items()):
            if tid not in assigned:
                tr.missed += 1
                if tr.missed > self.max_missed:
                    self.tracks.pop(tid, None)

        for di, d in enumerate(dets):
            if di in used:
                continue
            tid = self._next
            self._next += 1
            self.tracks[tid] = Track(tid=tid, centroid=d.centroid, mask=d.mask,
                                     color=d.color, history=[d.centroid])
            assigned[tid] = d
        return assigned
