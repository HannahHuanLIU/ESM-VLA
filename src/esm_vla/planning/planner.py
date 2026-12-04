"""High-level planner (Qwen API), goal compiler (Eq. 6) and verifier (Eq. 8)."""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional

import numpy as np

DEFAULT_BASE_URL = "https://cn-beijing.maas.qianwenaiapi.com/compatible-mode/v1"
DEFAULT_MODEL = "qwen3.8-flash"

SYSTEM = (
    "You are the high-level planner of a robot manipulation system. "
    "You only select references that exist in the provided memory summary. "
    "Never invent coordinates. Reply with a single JSON object and nothing else."
)

PROMPT_EVENT = """Task instruction:
"{instruction}"

Objects currently observed (by colour): {objects}

Confirmed interaction events in memory, grouped by the object they moved.
Inside each object's list the entries are ordered by start time and numbered
from 1; "-1" means that object's most recent event.

{events}

Each entry links the version before the interaction (pre) with the version
after it (post). Those version numbers are opaque identifiers.

Decide which historical state the instruction refers to, then answer with JSON:
{{"object": "<colour>", "event": "relocate", "ordinal": <int>, "side": "-" or "+", "mode": "absolute" or "relative", "anchor": "<colour>" or null}}

Rules:
- "ordinal" counts inside the chosen object's own list only.
- "side" is "-" when the instruction refers to the state BEFORE that event and
  "+" when it refers to the state AFTER it.
- "mode" is "relative" only if the instruction expresses a displacement from
  another object; then "anchor" must name that object.
- If no listed event can supply the requested position, answer
  {{"object": "<colour>", "mode": "current"}}.
- The only event kind is "relocate".
- If the instruction says "latest", "most recent" or "last" move, answer
  with ordinal -1 rather than counting the entries yourself.
"""

PROMPT_SNAPSHOT = """Task instruction:
"{instruction}"

Objects currently observed (by colour): {objects}
Unindexed history snapshots (fixed stride, no event structure):
{snapshots}

Each line is: snapshot_id | tick | object -> x,y,z (metres, robot base frame).

Select the single snapshot that best supplies the position the instruction refers to,
then answer with JSON:
{{"object": "<colour>", "snapshot_id": <int>}}

If no snapshot can supply it, use {{"object": "<colour>", "mode": "current"}}.
"""

PROMPT_NONE = """Task instruction:
"{instruction}"

Objects currently observed (by colour): {objects}
No historical evidence is available.

Answer with JSON: {{"object": "<colour>", "mode": "current"}}
"""


def _fmt_events(events, color_of) -> str:
    """Group events by participant, numbering independently inside each object.

    Numbering per object removes the ordinal ambiguity of one global list:
    `ordinal` in the JSON answer is 1-based within the chosen object's own list
    (or -1 for that object's latest event).
    """
    if not events:
        return "  (none)"
    by_obj = {}
    for e in events:
        for p in e.participants:
            by_obj.setdefault(color_of.get(p, "?"), []).append((p, e))
    lines = []
    for color in sorted(by_obj):
        lines.append("  object %s:" % color)
        for i, (p, e) in enumerate(by_obj[color], 1):
            lines.append(
                "    %d) event_id=%d start_tick=%d end_tick=%d "
                "pre=version(%s) post=version(%s)"
                % (i, e.event_id, e.t_start, e.t_end,
                   e.pre_version(p), e.post_version(p)))
    return "\n".join(lines)


def _fmt_snaps(snaps) -> str:
    if not snaps:
        return "  (none)"
    lines = []
    for i, s in enumerate(snaps):
        pos = "; ".join(f"{k}->({v[0]:.3f},{v[1]:.3f},{v[2]:.3f})" for k, v in s["pos"].items())
        lines.append(f"  {i} | tick {s['t']} | {pos}")
    return "\n".join(lines)


class LLMPlanner:
    """Qwen planner with a disk cache and honest live/cache accounting."""

    def __init__(self, cache_path: str, model: str = DEFAULT_MODEL,
                 base_url: str = DEFAULT_BASE_URL, temperature: float = 0.0,
                 timeout: float = 40.0, max_live_calls: int = 4000):
        self.cache_path = cache_path
        self.model = model
        self.base_url = base_url
        self.temperature = temperature
        self.timeout = timeout
        self.max_live_calls = max_live_calls
        self.cache: Dict[str, dict] = {}
        if os.path.exists(cache_path):
            try:
                self.cache = json.load(open(cache_path))
            except Exception:
                self.cache = {}
        self.live = 0
        self.hits = 0
        self.fallbacks = 0
        self.latencies: List[float] = []
        self._client = None

    def _get_client(self):
        if self._client is None:
            from openai import OpenAI
            key = os.environ.get("DASHSCOPE_API_KEY")
            if not key:
                raise RuntimeError("DASHSCOPE_API_KEY missing")
            self._client = OpenAI(api_key=key, base_url=self.base_url, timeout=self.timeout)
        return self._client

    def _call(self, prompt: str) -> str:
        cli = self._get_client()
        r = cli.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": SYSTEM},
                      {"role": "user", "content": prompt}],
            temperature=self.temperature,
            max_tokens=200,
            response_format={"type": "json_object"},
            extra_body={"enable_thinking": False},
        )
        return r.choices[0].message.content or ""

    def plan(self, prompt: str) -> dict:
        key = hashlib.sha1((self.model + "|" + prompt).encode()).hexdigest()
        if key in self.cache:
            self.hits += 1
            out = dict(self.cache[key])
            out["source"] = "cache"
            return out
        raw = ""
        if self.live < self.max_live_calls:
            t0 = time.time()
            try:
                raw = self._call(prompt)
                self.latencies.append(time.time() - t0)
                self.live += 1
            except Exception as e:  # network/quota -> deterministic fallback
                self.fallbacks += 1
                return {"ok": False, "error": str(e)[:200], "source": "fallback"}
        parsed = _extract_json(raw)
        if parsed is None:
            self.fallbacks += 1
            return {"ok": False, "error": "unparsable", "raw": raw[:200], "source": "fallback"}
        parsed["source"] = "live"
        self.cache[key] = parsed
        return parsed

    def save(self):
        os.makedirs(os.path.dirname(self.cache_path), exist_ok=True)
        json.dump(self.cache, open(self.cache_path, "w"))


def _extract_json(text: str) -> Optional[dict]:
    if not text:
        return None
    s = text.strip()
    if s.startswith("```"):
        s = s.strip("`")
        s = s[s.find("{"):]
    i, j = s.find("{"), s.rfind("}")
    if i < 0 or j < 0:
        return None
    try:
        return json.loads(s[i:j + 1])
    except Exception:
        return None


class PlanValidator:
    ALLOWED_SIDE = {"-", "+"}
    ALLOWED_MODE = {"absolute", "relative", "current"}

    @staticmethod
    def validate(obj: dict, colors: List[str]) -> tuple:
        if not isinstance(obj, dict):
            return False, "not_object"
        c = obj.get("object")
        if c not in colors:
            return False, "unknown_object"
        mode = obj.get("mode", "absolute")
        if mode not in PlanValidator.ALLOWED_MODE:
            return False, "bad_mode"
        if mode == "current":
            return True, ""
        if mode == "relative" and obj.get("anchor") not in colors:
            return False, "bad_anchor"
        side = obj.get("side", "-")
        if side not in PlanValidator.ALLOWED_SIDE:
            return False, "bad_side"
        try:
            n = int(obj.get("ordinal", 1))
        except Exception:
            return False, "bad_ordinal"
        if n == 0:
            return False, "bad_ordinal"
        return True, ""


@dataclass
class GoalContract:
    skill: str
    object_id: int
    target: List[float]
    delta_ref: Optional[List[float]]
    mode: str
    valid: bool
    eps: float
    generation: int
    anchor_id: Optional[int] = None


class GoalCompiler:
    """Builds the executable goal from a bound version (Eq. 6)."""

    def __init__(self, eps: float = 0.035):
        self.eps = eps
        self._gen = 0

    def compile(self, store, binding_or_res, q, t: int) -> GoalContract:
        self._gen += 1
        from ..memory.store import Binding  # local import to avoid cycle
        b = binding_or_res
        obj = b.object_id
        ref = store.get(b.version_id)
        if ref is None:
            return GoalContract("place", obj, [np.nan] * 3, None, b.mode, False, self.eps, self._gen)

        if b.mode == "absolute" or b.mode == "current":
            p_star = np.array(ref.pos)
            delta = None
            if b.mode == "current":
                cur = store.available_pos(obj, t)
                p_star = cur if cur is not None else p_star
            return GoalContract("place", obj, p_star.tolist(), delta, b.mode, True,
                                self.eps, self._gen, b.anchor_id)

        # relative (Eq. 6): p* = p_anchor(t) + [p_obj(tau) - p_anchor(tau)]
        anchor = b.anchor_id
        if anchor is None or b.anchor_version_id is None:
            return GoalContract("place", obj, [np.nan] * 3, None, "relative", False,
                                self.eps, self._gen)
        a_ref_v = store.get(b.anchor_version_id)
        cur_anchor = store.available_pos(anchor, t)
        if a_ref_v is None or cur_anchor is None:
            return GoalContract("place", obj, [np.nan] * 3, None, "relative", False,
                                self.eps, self._gen, anchor)
        delta = np.array(ref.pos) - np.array(a_ref_v.pos)
        p_star = cur_anchor + delta
        return GoalContract("place", obj, p_star.tolist(), delta.tolist(), "relative", True,
                            self.eps, self._gen, anchor)


class Verifier:
    """Eq. 8: distance to the compiled target plus postconditions."""

    def __init__(self, eps: float = 0.035):
        self.eps = eps

    def check(self, p_est: Optional[np.ndarray], target: np.ndarray,
              released: bool, stable: bool = True, reliable: bool = True) -> dict:
        if p_est is None or target is None or not np.all(np.isfinite(target)):
            return {"state": "unknown", "d": None}
        d = float(np.linalg.norm(p_est - target))
        ok = (d <= self.eps) and released and stable
        return {"state": "success" if ok else "unfinished", "d": d,
                "released": bool(released), "stable": bool(stable)}
