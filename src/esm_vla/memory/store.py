"""Event-linked object-state memory (Eq. 2-5): versions, events, resolution, binding."""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple

import numpy as np

MOVE_START_THR = 0.012      # metres, starts a candidate interaction
STATIC_EPS = 0.0035         # metres between consecutive observations
STATIC_FRAMES = 2           # consecutive static observations to confirm an event
SETTLE_MIN_DISP = 0.020     # minimum total displacement for a confirmed event


@dataclass
class Version:
    version_id: int
    object_id: int
    k: int
    obs_time: int
    avail_time: int
    pos: List[float]
    confidence: float = 1.0
    provenance: str = "perception"


@dataclass
class Event:
    event_id: int
    kind: str
    participants: List[int]
    t_start: int
    t_end: int
    eta: int                       # confirmation time
    pre: Dict[int, int] = field(default_factory=dict)   # obj -> version_id
    post: Dict[int, int] = field(default_factory=dict)

    def pre_version(self, obj: int) -> Optional[int]:
        return self.pre.get(obj)

    def post_version(self, obj: int) -> Optional[int]:
        return self.post.get(obj)


@dataclass
class Binding:
    object_id: int
    event_id: int
    version_id: int
    side: str
    mode: str
    anchor_id: Optional[int]
    anchor_version_id: Optional[int]
    t_query: int
    generation: int = 0
    drift: List[dict] = field(default_factory=list)

    def semantic_key(self) -> Tuple:
        """Semantic identity of the reference (for drift accounting)."""
        return (self.object_id, self.event_id, self.side, self.mode)


class MemoryStore:
    """Append-only version collection plus an event index (Eq. 2-3)."""

    def __init__(self):
        self.versions: List[Version] = []
        self.events: List[Event] = []
        self._per_obj_k: Dict[int, int] = {}
        self._last_version: Dict[int, int] = {}

    # -------------------------------------------------------------- versions
    def add_version(self, object_id: int, pos, tau: int, eta: Optional[int] = None,
                    provenance: str = "perception") -> int:
        k = self._per_obj_k.get(object_id, -1) + 1
        self._per_obj_k[object_id] = k
        vid = len(self.versions)
        self.versions.append(Version(
            version_id=vid, object_id=object_id, k=k, obs_time=tau,
            avail_time=tau if eta is None else eta,
            pos=[float(x) for x in pos], provenance=provenance))
        self._last_version[object_id] = vid
        return vid

    def get(self, vid: int) -> Optional[Version]:
        return self.versions[vid] if 0 <= vid < len(self.versions) else None

    def available_pos(self, object_id: int, t: int) -> Optional[np.ndarray]:
        """Latest version of `object_id` usable at time t (Eq. 2 causality)."""
        best = None
        for v in self.versions:
            if v.object_id == object_id and v.avail_time <= t:
                best = v
        return np.array(best.pos) if best else None

    def available_version_at(self, object_id: int, t: int) -> Optional[Version]:
        best = None
        for v in self.versions:
            if v.object_id == object_id and v.avail_time <= t:
                best = v
        return best

    # ---------------------------------------------------------------- events
    def add_event(self, ev: Event) -> int:
        ev.event_id = len(self.events)
        self.events.append(ev)
        return ev.event_id

    def events_available(self, t: int) -> List[Event]:
        return [e for e in self.events if e.eta <= t]

    def dump(self, path: str):
        with open(path, "w") as f:
            for v in self.versions:
                f.write(json.dumps(asdict(v)) + "\n")


class EventDetector:
    """Confirms interaction events from observed object motion only."""

    def __init__(self, store: MemoryStore):
        self.store = store
        self.state: Dict[int, dict] = {}

    def observe(self, t: int, dets: Dict[int, np.ndarray], published_versions: Dict[int, int]):
        """dets: track_id -> estimated position; published_versions: track_id -> vid."""
        for tid, pos in dets.items():
            st = self.state.setdefault(tid, {
                "phase": "stable", "anchor": np.array(pos), "pre_vid": published_versions.get(tid),
                "t_start": t, "static": 0, "last": np.array(pos), "last_vid": published_versions.get(tid),
            })
            disp = float(np.linalg.norm(np.asarray(pos) - st["anchor"]))
            step = float(np.linalg.norm(np.asarray(pos) - st["last"]))

            if st["phase"] == "stable":
                if disp > MOVE_START_THR:
                    st["phase"] = "moving"
                    st["t_start"] = t
                    st["pre_vid"] = st["last_vid"]
                    st["static"] = 0
            else:  # moving
                if step < STATIC_EPS:
                    st["static"] += 1
                else:
                    st["static"] = 0
                if st["static"] >= STATIC_FRAMES:
                    total = float(np.linalg.norm(np.asarray(pos) - st["anchor"]))
                    if total >= SETTLE_MIN_DISP and st["pre_vid"] is not None:
                        ev = Event(event_id=-1, kind="relocate", participants=[tid],
                                   t_start=st["t_start"], t_end=t, eta=t,
                                   pre={tid: st["pre_vid"]},
                                   post={tid: st["last_vid"]})
                        self.store.add_event(ev)
                    st["phase"] = "stable"
                    st["anchor"] = np.array(pos)
                    st["static"] = 0
            st["last"] = np.asarray(pos)
            st["last_vid"] = published_versions.get(tid, st["last_vid"])


@dataclass
class Query:
    omega: str                # object reference (colour descriptor)
    kappa: str = "relocate"   # event type
    n: int = 1                # ordinal, negative counts from the end
    xi: str = "-"             # '-' pre / '+' post
    sigma: str = "absolute"   # absolute | relative
    h: Optional[str] = None   # anchor descriptor for relative mode


@dataclass
class Resolution:
    ok: bool
    object_id: Optional[int] = None
    event_id: Optional[int] = None
    version_id: Optional[int] = None
    anchor_id: Optional[int] = None
    anchor_version_id: Optional[int] = None
    reason: str = ""


class QueryResolver:
    """Constrained resolution over permitted objects, events and sides (Eq. 4)."""

    def __init__(self, store: MemoryStore):
        self.store = store

    def _ground(self, tracks: Dict[int, "object"], desc: str) -> Optional[int]:
        hits = [tid for tid, tr in tracks.items() if getattr(tr, "color", None) == desc]
        if len(hits) > 1:
            return None
        return hits[0] if hits else None

    def resolve(self, q: Query, tracks: Dict[int, object], t_query: int) -> Resolution:
        obj = self._ground(tracks, q.omega)
        if obj is None:
            return Resolution(False, reason="object_reference_unresolved")

        evs = [e for e in self.store.events_available(t_query)
               if obj in e.participants and e.kind == q.kappa]
        evs.sort(key=lambda e: (e.t_start, e.event_id))
        if not evs:
            return Resolution(False, reason="no_matching_event")
        if q.n == 0 or abs(q.n) > len(evs):
            return Resolution(False, reason="ordinal_out_of_range")
        ev = evs[q.n - 1] if q.n > 0 else evs[q.n]

        vid = ev.pre_version(obj) if q.xi == "-" else ev.post_version(obj)
        if vid is None:
            return Resolution(False, reason="version_unavailable")

        anchor_id = anchor_vid = None
        if q.sigma == "relative":
            if not q.h:
                return Resolution(False, reason="anchor_required")
            anchor_id = self._ground(tracks, q.h)
            if anchor_id is None:
                return Resolution(False, reason="anchor_unresolved")
            # synchronised anchor snapshot at the reference instant
            ref_t = ev.t_start if q.xi == "-" else ev.t_end
            av = self.store.available_version_at(anchor_id, ref_t)
            if av is None:
                return Resolution(False, reason="anchor_snapshot_unavailable")
            anchor_vid = av.version_id

        return Resolution(True, object_id=obj, event_id=ev.event_id, version_id=vid,
                          anchor_id=anchor_id, anchor_version_id=anchor_vid)


class BindingManager:
    """Reference preservation during a subtask (Eq. 5) with drift accounting."""

    def __init__(self):
        self.binding: Optional[Binding] = None
        self._gen = 0

    def bind(self, res: Resolution, q: Query, t_query: int) -> Binding:
        self._gen += 1
        self.binding = Binding(object_id=res.object_id, event_id=res.event_id,
                               version_id=res.version_id, side=q.xi, mode=q.sigma,
                               anchor_id=res.anchor_id, anchor_version_id=res.anchor_version_id,
                               t_query=t_query, generation=self._gen)
        return self.binding

    def preserve(self, res: Resolution, q: Query, t_query: int) -> Tuple[Binding, bool]:
        """Keep the initial reference; record whether re-resolution would differ."""
        if self.binding is None:
            return self.bind(res, q, t_query), False
        new = Binding(object_id=res.object_id, event_id=res.event_id, version_id=res.version_id,
                      side=q.xi, mode=q.sigma, anchor_id=res.anchor_id,
                      anchor_version_id=res.anchor_version_id, t_query=t_query)
        drift = new.semantic_key() != self.binding.semantic_key()
        if drift:
            self.binding.drift.append({"t": t_query, "from": self.binding.semantic_key(),
                                       "to": new.semantic_key()})
        return self.binding, drift

    def release(self):
        self.binding = None


class SnapshotBank:
    """S1 baseline: fixed-stride, unindexed snapshots with a matched budget."""

    def __init__(self, stride: int = 6, cap: int = 64):
        self.stride = stride
        self.cap = cap
        self.snaps: List[dict] = []

    def maybe_add(self, t: int, dets: Dict[int, np.ndarray]):
        if t % self.stride != 0:
            return
        self.snaps.append({"t": t, "pos": {int(k): [float(x) for x in v] for k, v in dets.items()}})
        if len(self.snaps) > self.cap:
            self.snaps.pop(0)

    def budget_matched(self, n_versions: int) -> List[dict]:
        """Keep the most recent snapshots, matched to the S2 version budget."""
        return self.snaps[-max(1, n_versions):] if self.snaps else []

    def lookup(self, snapshot_id: int, object_id: int) -> Optional[np.ndarray]:
        if 0 <= snapshot_id < len(self.snaps):
            p = self.snaps[snapshot_id]["pos"].get(object_id)
            return np.array(p) if p else None
        return None
