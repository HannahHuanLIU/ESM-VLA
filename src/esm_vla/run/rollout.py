"""Trial rollout: history preview -> planning -> resolution -> binding -> execution -> verification."""
from __future__ import annotations

import json
import os
import time
from typing import Dict, List, Optional

import numpy as np

from ..memory.store import BindingManager, Query, QueryResolver
from ..planning.planner import (GoalCompiler, LLMPlanner, PlanValidator, Verifier,
                                _fmt_events, _fmt_snaps, PROMPT_EVENT, PROMPT_NONE,
                                PROMPT_SNAPSHOT)
from ..sim.session import Session

EPS = 0.035


class Runner:
    def __init__(self, env, cfg: dict, planner: LLMPlanner, out_dir: str):
        self.env = getattr(env, "unwrapped", env)
        self.cfg = cfg
        self.planner = planner
        self.out_dir = out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.priv_dir = os.path.join(out_dir, "scorer_private")
        os.makedirs(self.priv_dir, exist_ok=True)
        self.compiler = GoalCompiler(EPS)
        self.verifier = Verifier(EPS)
        self.runs = 0

    # ------------------------------------------------------------------ setup
    def _setup_env(self, layout: Dict[str, List[float]], seed: int):
        self.env.spawn_poses = [layout[c] for c in self.env.obj_names]
        self.env.reset(seed=seed)
        self.env.settle(10)
        obs, *_ = self.env.step(np.zeros((1, 7), dtype=np.float32))
        return obs

    def _idx(self, color: str) -> int:
        return self.env.obj_names.index(color)

    # --------------------------------------------------------------- planning
    def _plan_s2(self, cond, sess: Session, t: int):
        colors = sorted({c for c in sess.color_map().values() if c != "unknown"})
        evs = sess.store.events_available(t)
        color_of = {tid: sess.tracker.tracks[tid].color for tid in sess.tracker.tracks}
        prompt = PROMPT_EVENT.format(
            instruction=cond["instruction"], objects=", ".join(colors),
            events=_fmt_events(evs, color_of))
        out = self.planner.plan(prompt)
        info = dict(prompt=prompt, raw=out, source=out.get("source"))
        if "object" not in out:
            return dict(ok=False, reason=out.get("error", "planner_failed"), **info), None
        ok, why = PlanValidator.validate(out, colors)
        if not ok:
            return dict(ok=False, reason=why, **info), None
        if out.get("mode") == "current":
            return dict(ok=True, mode="current", **info), None
        kappa = out.get("event", "relocate")
        if kappa not in ("relocate",):
            kappa = "relocate"
        q = Query(omega=out["object"], kappa=kappa,
                  n=int(out.get("ordinal", 1)), xi=out.get("side", "-"),
                  sigma=out.get("mode", "absolute"), h=out.get("anchor"))
        return info, q

    def _plan_s1(self, cond, sess: Session, t: int):
        colors = sorted({c for c in sess.color_map().values() if c != "unknown"})
        cnt: Dict[int, int] = {}
        for v in sess.store.versions:
            if v.avail_time <= t:
                cnt[v.object_id] = cnt.get(v.object_id, 0) + 1
        budget = max(1, max(cnt.values()) if cnt else 1)
        snaps = sess.snap.budget_matched(budget)
        prompt = PROMPT_SNAPSHOT.format(
            instruction=cond["instruction"], objects=", ".join(colors),
            snapshots=_fmt_snaps(snaps))
        out = self.planner.plan(prompt)
        info = dict(prompt=prompt, raw=out, source=out.get("source"),
                    budget=budget, n_snap=len(snaps))
        if out.get("mode") == "current" or "snapshot_id" not in out:
            return dict(ok=True, mode="current", **info), None
        try:
            sid = int(out["snapshot_id"])
        except Exception:
            return dict(ok=False, reason="bad_snapshot_id", **info), None
        tid = sess.find_by_color(out.get("object", ""))
        pos = sess.snap.lookup(sid, tid) if tid is not None else None
        if pos is None:
            return dict(ok=False, reason="snapshot_unavailable", **info), None
        return info, (tid, pos)

    def _plan_s0(self, cond, sess: Session, t: int):
        colors = sorted({c for c in sess.color_map().values() if c != "unknown"})
        prompt = PROMPT_NONE.format(instruction=cond["instruction"],
                                    objects=", ".join(colors))
        out = self.planner.plan(prompt)
        return dict(mode="current", ok=True, prompt=prompt, raw=out,
                    source=out.get("source")), None

    # ------------------------------------------------------------------- trial
    def run(self, cond: dict, method: str = "S2", perturb: bool = False) -> dict:
        self.runs += 1
        run_id = f"{method}-{cond['condition_id']}-{self.runs:05d}"
        seed = abs(hash(run_id)) % (2 ** 31)
        obs = self._setup_env(cond["layout"], seed)
        sess = Session(self.env, dict(self.cfg))
        sess.obs = obs
        sess.t = 0
        t0 = time.time()

        for _ in range(2):
            sess.observe()

        hist_ok = True
        for mv in cond.get("history", []):
            tid = sess.find_by_color(mv["obj"])
            if tid is None:
                hist_ok = False
                break
            sess.pick_and_place(tid, mv["dest"][:2], dest_top_z=mv["dest"][2] + 0.0225)
            sess.observe()
        sess.go_home()
        sess.observe()
        t_query = sess.t

        n_versions = len([v for v in sess.store.versions if v.avail_time <= t_query])
        n_events = len(sess.store.events_available(t_query))

        bm = BindingManager()
        resolver = QueryResolver(sess.store)
        q = None
        payload = None
        res = None
        binding = None
        target = None
        goal_info: dict = {}

        # Reactive control: the target is fully determined by the current scene,
        # so no historical evidence is consulted for any method.
        if cond["task"] == "Reactive":
            anc_tid = sess.find_by_color(cond.get("anchor", ""))
            p_anc = sess.est_pos(anc_tid) if anc_tid is not None else None
            target = (np.array([p_anc[0], p_anc[1] - 0.10, p_anc[2]])
                      if p_anc is not None else None)
            plan_info = dict(mode="reactive-current", ok=True, source="geometry")
            goal_info = dict(mode="reactive-current", valid=target is not None,
                             target=target.tolist() if target is not None else None)
        elif method == "S0":
            plan_info, _ = self._plan_s0(cond, sess, t_query)
        elif method == "S1":
            plan_info, payload = self._plan_s1(cond, sess, t_query)
        else:
            plan_info, q = self._plan_s2(cond, sess, t_query)

        if method in ("S2", "S2-ablate") and q is not None and plan_info.get("ok", True):
            res = resolver.resolve(q, sess.tracker.tracks, t_query)
            if res.ok:
                binding = bm.bind(res, q, t_query)
                gc = self.compiler.compile(sess.store, binding, q, t_query)
                goal_info = dict(mode=gc.mode, valid=gc.valid, anchor=gc.anchor_id,
                                 target=gc.target, delta=gc.delta_ref)
                if gc.valid:
                    target = np.array(gc.target)
            else:
                goal_info = dict(valid=False, reason=res.reason)

        # unresolved historical queries must NOT fall back to the current state
        if target is None and method in ("S0", "S1"):
            raw_obj = plan_info.get("raw", {}).get("object")
            tid_c = sess.find_by_color(raw_obj) if raw_obj else None
            if payload is not None:
                tid_c, pos = payload
                target = np.array(pos)
                goal_info = dict(mode="snapshot", valid=True, target=target.tolist())
            elif tid_c is not None:
                p = sess.est_pos(tid_c)
                if p is not None:
                    target = np.array(p)
                    goal_info = dict(mode="current", valid=True, target=target.tolist())

        # ---- optional deterministic mid-trial perturbation (RQ2)
        obj_color = cond.get("gt_object") or cond.get("query", {}).get("omega")
        tid = sess.find_by_color(obj_color) if obj_color else None
        perturb_info = {}
        exec_log: dict = {}
        verify = {"state": "unknown", "d": None}

        if target is not None and tid is not None:
            dest_top = float(np.clip(target[2], 0.03, 0.06)) if np.isfinite(target[2]) else 0.045

            if perturb and cond.get("rq2_perturb"):
                # ---- first grasp attempt only (subtask deliberately NOT completed),
                # then one identical external nudge for both binding policies
                p0 = sess.est_pos(tid)
                if p0 is not None:
                    sess.goto(np.array([p0[0], p0[1], p0[2] + 0.10]), 1.0, tol=0.02, max_steps=60)
                    sess.goto(np.array([p0[0], p0[1], p0[2]]), 1.0, tol=0.006, max_steps=50)
                    sess.close_gripper(14)
                    sess.goto(np.array([p0[0], p0[1], p0[2] + 0.06]), -1.0, tol=0.02, max_steps=40)
                    sess.open_gripper(10)
                    sess.go_home()          # withdraw: end effector must not occlude the object
                    sess.settle(6)
                    sess.observe()
                    sess.observe()

                    p = sess.est_pos(tid)
                    if p is not None:
                        newp = p.copy()
                        newp[1] = float(np.clip(p[1] + 0.06, -0.20, 0.20))
                        newp[2] = 0.0225          # place it flat on the table, no drop
                        self.env.set_obj_pose(self._idx(obj_color), newp.tolist())
                        # settle() must go through the session so the cached
                        # observation is refreshed before each perception update
                        sess.settle(10)
                        for _ in range(8):
                            sess.observe()
                            sess.settle(2)
                        perturb_info = dict(applied=True, at=[float(x) for x in newp],
                                            first_attempt=True,
                                            n_events_after=len(sess.store.events))
                        # Re-resolve the SAME parsed query at the new time. No new
                        # LLM call: the ablation isolates binding, not planner noise.
                        if q is None:
                            perturb_info["replan_no_query"] = True
                        else:
                            res2 = resolver.resolve(q, sess.tracker.tracks, sess.t)
                            drift = False
                            if res2.ok:
                                if getattr(self, "re_resolve", False):
                                    prev = bm.binding.semantic_key() if bm.binding else None
                                    binding = bm.bind(res2, q, sess.t)
                                    drift = bool(prev is not None and
                                                 binding.semantic_key() != prev)
                                else:
                                    binding, drift = bm.preserve(res2, q, sess.t)
                                gc = self.compiler.compile(sess.store, binding, q, sess.t)
                                if gc.valid:
                                    target = np.array(gc.target)
                            perturb_info.update({
                                "replan_ok": bool(res2.ok),
                                "reference_drift": bool(drift),
                                "replan_reason": res2.reason,
                                "resolved_event": res2.event_id,
                                "bound_event": (binding.event_id if binding else None),
                                "query": dict(omega=q.omega, n=q.n, xi=q.xi, sigma=q.sigma),
                                "new_target": target.tolist() if target is not None else None})
                            if res2.ok and binding is not None:
                                dt2 = float(np.clip(target[2], 0.03, 0.06))
                                exec_log["second_attempt"] = sess.pick_and_place(
                                    tid, [target[0], target[1]], dest_top_z=dt2)
                                sess.settle(12)
                                sess.observe()
            else:
                exec_log = sess.pick_and_place(tid, [target[0], target[1]], dest_top_z=dest_top)
                sess.settle(12)
                sess.observe()

            p_est = sess.est_pos(tid)
            verify = self.verifier.check(p_est, target,
                                         released=exec_log.get("released", False) or
                                         bool(exec_log.get("second_attempt", {}).get("released")))

        # ---- independent scoring
        score = {}
        if obj_color:
            true = self.env.true_poses()
            true_pos = true[self._idx(obj_color)].copy()
            gt = cond.get("gt_target")
            err = float(np.linalg.norm(true_pos[:2] - np.array(gt)[:2])) if gt else None
            score = dict(true_pos=true_pos.tolist(), place_err=err,
                         success_score=bool(err is not None and err <= EPS))

        wall = time.time() - t0
        rec = dict(
            run_id=run_id, method=method, condition_id=cond["condition_id"],
            task=cond["task"], branch=cond.get("branch", 0),
            cluster_id=cond.get("cluster_id", cond["condition_id"]),
            instruction=cond["instruction"], t_query=t_query,
            n_versions=n_versions, n_events=n_events, hist_ok=hist_ok,
            plan_source=plan_info.get("source", "n/a"),
            plan_reason=plan_info.get("reason"),
            plan_raw=plan_info.get("raw"),
            resolution=(res.__dict__ if res is not None else None),
            goal=goal_info, exec=exec_log, perturb=perturb_info, verify=verify,
            place_err=score.get("place_err"),
            success_score=bool(score.get("success_score", False)),
            success_run=bool(verify.get("state") == "success"),
            wall=wall, track_stats=sess.track_stats,
        )
        with open(os.path.join(self.priv_dir, f"{run_id}.json"), "w") as f:
            json.dump(dict(run_id=run_id, true_pos=score.get("true_pos"),
                           gt_target=cond.get("gt_target"),
                           gt_targets=cond.get("gt_targets")), f)
        return rec

    # ------------------------------------------------------- staged (T5) trial
    def run_staged(self, cond: dict, method: str = "S2") -> dict:
        self.runs += 1
        run_id = f"{method}-{cond['condition_id']}-{self.runs:05d}"
        seed = abs(hash(run_id)) % (2 ** 31)
        obs = self._setup_env(cond["layout"], seed)
        sess = Session(self.env, dict(self.cfg))
        sess.obs = obs
        sess.t = 0
        t0 = time.time()
        for _ in range(2):
            sess.observe()

        for mv in cond.get("history", []):
            tid = sess.find_by_color(mv["obj"])
            if tid is not None:
                sess.pick_and_place(tid, mv["dest"][:2], dest_top_z=mv["dest"][2] + 0.0225)
                sess.observe()
        sess.go_home()
        sess.observe()

        resolver = QueryResolver(sess.store)
        stage_records = []
        for st in cond.get("stages", []):
            if st["kind"] == "aside":
                continue
            obj_color = st["obj"]
            tid = sess.find_by_color(obj_color)
            if tid is None:
                stage_records.append(dict(kind=st["kind"], ok=False, reason="object_lost"))
                continue
            target = None
            info = {}
            if st["kind"] == "reactive":
                anc = sess.find_by_color(st["anchor"])
                p_anc = sess.est_pos(anc) if anc is not None else None
                if p_anc is not None:
                    target = np.array([p_anc[0] + st["offset"][0],
                                       p_anc[1] + st["offset"][1],
                                       p_anc[2]])
                    info = dict(mode="reactive-current", valid=True,
                                target=target.tolist())
            elif st["kind"] == "restore" and method != "S0":
                q = Query(**st["query"])
                res = resolver.resolve(q, sess.tracker.tracks, sess.t)
                info = dict(resolution=res.__dict__)
                if res.ok:
                    b = BindingManager().bind(res, q, sess.t)
                    gc = self.compiler.compile(sess.store, b, q, sess.t)
                    if gc.valid:
                        target = np.array(gc.target)
                        info.update(mode=gc.mode, target=gc.target)
                        info["resolved_from"] = "history"
            elif st["kind"] == "restore":
                p = sess.est_pos(tid)
                target = np.array(p) if p is not None else None
                info = dict(mode="current", valid=target is not None,
                            target=target.tolist() if target is not None else None)

            if target is None:
                stage_records.append(dict(kind=st["kind"], obj=obj_color, ok=False,
                                          reason=info.get("resolution", {}).get("reason", "no_target"),
                                          **info))
                continue

            log = sess.pick_and_place(tid, [target[0], target[1]],
                                      dest_top_z=float(np.clip(target[2], 0.03, 0.06)))
            sess.settle(12)
            sess.observe()
            true = self.env.true_poses()[self._idx(obj_color)]
            gt = cond.get("gt_targets", {}).get(obj_color)
            err = float(np.linalg.norm(true[:2] - np.array(gt)[:2])) if gt else None
            ok = bool(err is not None and err <= EPS and log.get("released"))
            stage_records.append(dict(kind=st["kind"], obj=obj_color, ok=ok,
                                      place_err=err, **info, exec=log))

        ok_all = all(s.get("ok") for s in stage_records) if stage_records else False
        wall = time.time() - t0
        rec = dict(run_id=run_id, method=method, condition_id=cond["condition_id"],
                   task=cond["task"], branch=cond.get("branch", 0),
                   cluster_id=cond.get("cluster_id", cond["condition_id"]),
                   instruction=cond["instruction"], t_query=sess.t,
                   n_versions=len(sess.store.versions),
                   n_events=len(sess.store.events),
                   stages=stage_records, success_score=ok_all,
                   success_run=ok_all, place_err=max([s.get("place_err") or 0
                                                      for s in stage_records], default=None),
                   wall=wall, track_stats=sess.track_stats,
                   plan_source="staged")
        with open(os.path.join(self.priv_dir, f"{run_id}.json"), "w") as f:
            json.dump(dict(run_id=run_id, gt_targets=cond.get("gt_targets")), f)
        return rec
