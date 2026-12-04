"""Contract tests: causal availability, event resolution, binding, Eq. 6/8."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from esm_vla.memory.store import (BindingManager, Event, MemoryStore, Query,
                                  QueryResolver)
from esm_vla.planning.planner import GoalCompiler, Verifier


class FakeTrack:
    def __init__(self, color):
        self.color = color


def build_abc():
    """A -> B -> C history with two relocate events on object 0 (colour red)."""
    s = MemoryStore()
    v0 = s.add_version(0, [0.00, 0.00, 0.0], tau=0)
    v1 = s.add_version(0, [0.10, 0.00, 0.0], tau=1)
    e0 = Event(-1, "relocate", [0], t_start=1, t_end=2, eta=2, pre={0: v0}, post={0: v1})
    s.add_event(e0)
    v2 = s.add_version(0, [0.20, 0.10, 0.0], tau=3)
    e1 = Event(-1, "relocate", [0], t_start=3, t_end=4, eta=4, pre={0: v1}, post={0: v2})
    s.add_event(e1)
    return s, (v0, v1, v2)


def test_causal_availability():
    s, (v0, v1, v2) = build_abc()
    assert s.available_pos(0, 0).tolist() == [0.0, 0.0, 0.0]
    assert s.available_pos(0, 1).tolist() == [0.10, 0.0, 0.0]
    assert len([e for e in s.events_available(1)]) == 0
    assert len([e for e in s.events_available(2)]) == 1


def test_abc_retrieval_ordinal_and_side():
    s, (v0, v1, v2) = build_abc()
    r = QueryResolver(s)
    tracks = {0: FakeTrack("red")}
    q = Query(omega="red", n=2, xi="-", sigma="absolute")
    res = r.resolve(q, tracks, t_query=10)
    assert res.ok and res.version_id == v1          # before the second move
    q2 = Query(omega="red", n=1, xi="+", sigma="absolute")
    assert r.resolve(q2, tracks, 10).version_id == v1
    q3 = Query(omega="red", n=1, xi="-", sigma="absolute")
    assert r.resolve(q3, tracks, 10).version_id == v0
    q4 = Query(omega="red", n=-1, xi="-", sigma="absolute")
    assert r.resolve(q4, tracks, 10).version_id == v1


def test_resolution_failures_are_explicit():
    s, _ = build_abc()
    r = QueryResolver(s)
    tracks = {0: FakeTrack("red"), 1: FakeTrack("blue")}
    assert not r.resolve(Query(omega="green"), tracks, 10).ok
    assert r.resolve(Query(omega="red", n=5), tracks, 10).reason == "ordinal_out_of_range"
    reason = r.resolve(Query(omega="red", sigma="relative", h="blue"), tracks, 10).reason
    assert reason in ("anchor_unresolved", "anchor_snapshot_unavailable")
    assert r.resolve(Query(omega="red", sigma="relative", h="pink"),
                     tracks, 10).reason == "anchor_unresolved"


def test_binding_preserves_and_flags_drift():
    s, (v0, v1, v2) = build_abc()
    r = QueryResolver(s)
    tracks = {0: FakeTrack("red")}
    q = Query(omega="red", n=-1, xi="-", sigma="absolute")
    bm = BindingManager()
    res = r.resolve(q, tracks, 10)
    b = bm.bind(res, q, 10)
    assert b.version_id == v1

    # identical re-resolution: no drift
    b2, drift = bm.preserve(r.resolve(q, tracks, 10), q, 10)
    assert not drift and b2.version_id == v1

    # a new relocate event appears -> "latest move" now means something else
    v3 = s.add_version(0, [0.30, 0.30, 0.0], tau=11)
    s.add_event(Event(-1, "relocate", [0], t_start=11, t_end=12, eta=12,
                      pre={0: v2}, post={0: v3}))
    res3 = r.resolve(q, tracks, 20)
    b3, drift3 = bm.preserve(res3, q, 20)
    assert drift3, "re-resolution must be detected as drift"
    assert b3.version_id == v1, "the binding itself must not move"


def test_goal_compiler_absolute_and_relative():
    s, (v0, v1, v2) = build_abc()
    r = QueryResolver(s)
    tracks = {0: FakeTrack("red"), 1: FakeTrack("blue")}
    av0 = s.add_version(1, [0.00, -0.20, 0.0], tau=0)
    av1 = s.add_version(1, [0.05, -0.20, 0.0], tau=3)
    s.add_event(Event(-1, "relocate", [1], t_start=3, t_end=4, eta=4,
                      pre={1: av0}, post={1: av1}))

    gc = GoalCompiler(eps=0.035)
    q = Query(omega="red", n=1, xi="-", sigma="absolute")
    res = r.resolve(q, tracks, 10)
    bm = BindingManager()
    c = gc.compile(s, bm.bind(res, q, 10), q, 10)
    assert c.valid and np.allclose(c.target, [0.0, 0.0, 0.0])

    # relative: p* = anchor(t) + (obj_ref - anchor_ref)
    q2 = Query(omega="red", n=-1, xi="-", sigma="relative", h="blue")
    res2 = r.resolve(q2, tracks, 10)
    assert res2.ok
    c2 = gc.compile(s, bm.bind(res2, q2, 10), q2, 10)
    anchor_now = s.available_pos(1, 10)
    obj_ref = np.array(s.get(res2.version_id).pos)
    anc_ref = np.array(s.get(res2.anchor_version_id).pos)
    assert np.allclose(c2.target, anchor_now + (obj_ref - anc_ref))


def test_verifier_thresholds():
    v = Verifier(0.035)
    p = np.array([0.0, 0.0, 0.0])
    assert v.check(p, p + 0.01, released=True)["state"] == "success"
    assert v.check(p, p + 0.05, released=True)["state"] == "unfinished"
    assert v.check(p, p, released=False)["state"] == "unfinished"
    assert v.check(None, p, released=True)["state"] == "unknown"


def test_runtime_never_reads_ground_truth_fields():
    """Scored runtime records must not carry gt_* fields from the generator."""
    import inspect
    from esm_vla.sim import session as S
    src = inspect.getsource(S)
    assert "gt_target" not in src and "true_poses" not in src
