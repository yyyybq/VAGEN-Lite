"""The continuous action of 2026-12-28 (docs/q38/cont_action_20261228): one move per answer, given as JSON.

An answer moves the camera once.  It holds one closed fence

    ```json
    {"forward_m": 0.47, "right_m": -0.12, "yaw_deg": 33}
    ```

with three real numbers relative to the camera at the start of the turn: metres forward, metres to the right, degrees
turned to the left (the pose line's rz grows).  Nothing is rounded.  The three numbers are the turn's end pose; the
camera gets there on the arc of constant speed (a constant velocity in its own frame: moving and turning at the same
time), a straight line when yaw_deg is 0 and a turn in place when only yaw_deg is given.

What the old actions' limits become: one unit is one old action, UNIT = step_translation metres of straight-line
displacement or step_rotation_deg degrees, so a move costs hypot(forward_m, right_m) / 0.3 + |yaw_deg| / 20 units.  A
turn has at most max_actions_per_step units and the episode max_episode_steps; a larger request is cut off on its arc
where the units run out.  Collisions are checked every 5 cm or 5 degrees; the camera stops at the last free sample (the
turn stops there too).  A blocked move is charged as requested (after the cut at the limit), like an old blocked action.

Everything here is pure (numpy only): the env, the demo generator, the replay and the near-transfer env use the same
functions, so they cannot disagree.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

KEYS = ("forward_m", "right_m", "yaw_deg")
# prompt_format_example values that select this answer format (the switch every tool already passes on)
DELTA_FORMATS = ("json_delta", "json_delta_think")
ANSWER_FORMAT_VERSION = "json_delta_v1"
SAMPLE_M = 0.05
SAMPLE_DEG = 5.0
EPS = 1e-9
MAX_ABS = 1e6  # a larger request is scaled down first (it is cut at the unit limit anyway)

Triple = Tuple[float, float, float]


def is_delta_format(format_example: Any) -> bool:
    return str(format_example) in DELTA_FORMATS


# ---------------------------------------------------------------------------
# reading an answer
# ---------------------------------------------------------------------------
_FENCE_RE = re.compile(r"```json(?=[\s{])(.*?)```", re.S)
_OPEN_RE = re.compile(r"```json(?=[\s{]|$)")


class _Bad(ValueError):
    pass


def _pairs(pairs: Sequence[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise _Bad("duplicate_key")
        out[k] = v
    return out


def _constant(name: str) -> float:
    raise _Bad("not_a_number")


def read_values(body: str) -> Tuple[Optional[Triple], str, bool]:
    """(the three numbers, error, a key was missing) of a fence's body."""
    if not body.strip():
        return None, "empty_json", False
    try:
        obj = json.loads(body, object_pairs_hook=_pairs, parse_constant=_constant)
    except _Bad as exc:
        return None, str(exc), False
    except (ValueError, RecursionError):
        return None, "bad_json", False
    if not isinstance(obj, dict):
        return None, "not_an_object", False
    if any(k not in KEYS for k in obj):
        return None, "unknown_key", False
    values = []
    for k in KEYS:
        v = obj.get(k, 0.0)
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return None, "not_a_number", False
        try:
            v = float(v)
        except OverflowError:
            return None, "not_a_number", False
        if not math.isfinite(v):
            return None, "not_a_number", False
        values.append(v)
    if all(v == 0.0 for v in values):
        return None, "all_zero", False
    return (values[0], values[1], values[2]), "", len(obj) < len(KEYS)


def parse_answer(text: str) -> Dict[str, Any]:
    """The env's reading of an answer, with the keys of ActiveSpatialEnv._strict_parse_func plus ``delta`` (the three
    numbers or None) and ``delta_missing_key`` (a key was left out: read as 0, the format was not strict)."""
    text = text or ""
    fences = _FENCE_RE.findall(text)
    has_tool_call = "<tool_call>" in text
    values: Optional[Triple] = None
    missing_key = False
    if fences:
        values, error, missing_key = read_values(fences[0])
    else:
        error = "unclosed_json_fence" if _OPEN_RE.search(text) else "missing_json_fence"
    ok = values is not None
    head = text.split("```json", 1)[0].strip()
    return {
        # as before: a tool call around a readable move is executed but not strictly correct
        "format_correct": bool(ok and not has_tool_call),
        "actions": [canonical(values)] if ok else [],
        "think": head,
        "llm_raw_response": text,
        "parse_error": "" if ok and not has_tool_call else ("tool_call_protocol" if ok else error),
        "missing_action_tag": not fences,
        "empty_action_body": error in ("empty_json", "all_zero"),
        "unknown_action_name": bool(fences) and not ok and error not in ("empty_json", "all_zero"),
        "truncated_before_action": error == "unclosed_json_fence",
        "multiple_action_tag": len(fences) > 1,
        "has_tool_call": has_tool_call,
        "has_strict_action_tag": bool(fences),
        "fallback_parse": False,
        "strict_parse_success": bool(ok and not has_tool_call),
        "delta": values,
        "delta_missing_key": bool(missing_key),
    }


def number_text(value: float, digits: int) -> str:
    """A number as the demos write it: at most ``digits`` decimals, no trailing zeros, never -0."""
    text = f"{float(value):.{digits}f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


def canonical(values: Triple) -> str:
    """One string for the move (the env's ``actions`` entry, logs): forward_m=0.47,right_m=-0.12,yaw_deg=33."""
    return ",".join(f"{k}={number_text(v, 4)}" for k, v in zip(KEYS, values))


def values_of(canonical_text: str) -> Triple:
    parts = dict(p.split("=", 1) for p in canonical_text.split(","))
    return tuple(float(parts[k]) for k in KEYS)  # type: ignore[return-value]


def answer_json(values: Triple) -> str:
    """The answer's fence as the demos write it: metres with 2 decimals, degrees as an integer."""
    f, r, y = (number_text(values[0], 2), number_text(values[1], 2), number_text(values[2], 0))
    return f'```json\n{{"forward_m": {f}, "right_m": {r}, "yaw_deg": {y}}}\n```'


# ---------------------------------------------------------------------------
# the arc and the units
# ---------------------------------------------------------------------------
def cost(values: Triple, unit_m: float, unit_deg: float) -> float:
    return math.hypot(values[0], values[1]) / unit_m + abs(values[2]) / unit_deg


class Arc:
    """The constant-speed arc from the turn's start pose to the displacement (forward, right, yaw), in the start
    camera's frame.  ``at(t)`` for t in [0, 1] is the displacement reached after the fraction t; at(1) is exactly the
    requested triple."""

    def __init__(self, values: Triple):
        f, r, y = (float(v) for v in values)
        big = max(abs(f), abs(r), abs(y))
        if big > MAX_ABS:
            f, r, y = (v / big * MAX_ABS for v in (f, r, y))
        self.moves = f != 0.0 or r != 0.0
        if self.moves and abs(y) > 180.0:  # past a half circle the arc is no longer the way to the end point
            k = 180.0 / abs(y)
            f, r, y = f * k, r * k, y * k
        self.values: Triple = (f, r, y)
        self.theta = math.radians(y)
        if self.moves and abs(self.theta) > 1e-12:
            s, c = math.sin(self.theta) / self.theta, 2.0 * math.sin(self.theta / 2.0) ** 2 / self.theta
            det = s * s + c * c
            dx, dy = f, -r  # x forward, y left
            self.ux, self.uy = (s * dx + c * dy) / det, (-c * dx + s * dy) / det
        else:
            self.ux, self.uy = f, -r
        self.length = math.hypot(self.ux, self.uy)  # metres travelled on the whole arc

    def at(self, t: float) -> Triple:
        if t >= 1.0:
            return self.values
        if t <= 0.0:
            return (0.0, 0.0, 0.0)
        a = self.theta * t
        if not self.moves:
            return (0.0, 0.0, self.values[2] * t)
        if abs(self.theta) > 1e-12:
            s, c = math.sin(a) / self.theta, 2.0 * math.sin(a / 2.0) ** 2 / self.theta
            x, y = s * self.ux - c * self.uy, c * self.ux + s * self.uy
        else:
            x, y = self.ux * t, self.uy * t
        return (x, -y, self.values[2] * t)

    def fraction_within(self, cap: float, unit_m: float, unit_deg: float) -> float:
        """The largest fraction whose displacement costs at most ``cap`` units (1.0 when the whole request fits)."""
        whole = cost(self.values, unit_m, unit_deg)
        if whole <= cap + EPS:
            return 1.0
        if cap <= 0.0:
            return 0.0
        # chord(t) >= t * chord(1) and <= t * chord(1) * pi/2 up to a half circle: the answer lies in this bracket
        hi = cap / whole
        lo = hi * 2.0 / math.pi * (1.0 - 1e-6)
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if cost(self.at(mid), unit_m, unit_deg) <= cap:
                lo = mid
            else:
                hi = mid
        return lo

    def samples(self, t_end: float) -> int:
        """How many equal steps up to ``t_end`` keep every step within SAMPLE_M and SAMPLE_DEG."""
        n = max(math.ceil(self.length * t_end / SAMPLE_M - 1e-6),
                math.ceil(abs(self.values[2]) * t_end / SAMPLE_DEG - 1e-6))
        return max(1, int(n))


def displaced(c2w: np.ndarray, values: Triple) -> np.ndarray:
    """The camera-to-world matrix (OpenCV axes: x right, y down, z forward) after the displacement, in the way the
    old actions move it (utils.ViewManipulator: forward = R z, right = R x, turning left = -yaw about the own y)."""
    f, r, y = values
    out = np.array(c2w, dtype=np.float64)
    rot = out[:3, :3].copy()
    out[:3, 3] = out[:3, 3] + rot[:, 2] * f + rot[:, 0] * r
    if y != 0.0:
        a = math.radians(-y)
        c, s = math.cos(a), math.sin(a)
        out[:3, :3] = rot @ np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    return out


# ---------------------------------------------------------------------------
# one turn
# ---------------------------------------------------------------------------
@dataclass
class DeltaRun:
    requested: Triple
    planned: Triple  # after the cut at the unit limit
    executed: Triple  # what the camera did (= planned unless blocked)
    charged: float  # units taken from the episode: the cost of ``planned``
    truncated: bool  # the request was over the turn's or the episode's units
    limit: str  # "turn" / "episode" when truncated, else ""
    blocked: Any  # the collision result, or None
    path: List[Triple]  # the free samples in order, from the start (excluded) to ``executed``

    def as_dict(self) -> Dict[str, Any]:
        return {"requested": [float(v) for v in self.requested], "executed": [round(v, 6) for v in self.executed],
                "charged": round(self.charged, 6), "truncated": self.truncated, "limit": self.limit,
                "blocked": self.blocked is not None}


def run_delta(values: Triple, c2w: np.ndarray, turn_units: float, episode_units_left: float, unit_m: float,
              unit_deg: float, check: Optional[Callable[[np.ndarray, np.ndarray], Any]] = None) -> DeltaRun:
    """Play one move from ``c2w``.  ``check(position, previous_position)`` is the env's collision check (its result
    has ``has_collision``); None: no collisions."""
    cap = min(float(turn_units), float(episode_units_left))
    arc = Arc(values)
    # Arc scales absurd requests down, always to more than any limit in use; the comparison is with the real request
    truncated = cost(values, unit_m, unit_deg) > cap + EPS
    t_end = arc.fraction_within(cap, unit_m, unit_deg) if truncated else 1.0
    if truncated and t_end >= 1.0:
        raise ValueError(f"unit limit {cap} is not below half a turn: {values}")
    planned = arc.at(t_end)
    charged = min(cap, cost(planned, unit_m, unit_deg)) if truncated else cost(planned, unit_m, unit_deg)
    if truncated:
        charged = max(0.0, cap)
    limit = "" if not truncated else ("turn" if float(turn_units) <= float(episode_units_left) else "episode")
    n = arc.samples(t_end)
    path: List[Triple] = []
    blocked = None
    if check is not None and not arc.moves:  # turning in place: the position does not change, one check says all
        position = np.asarray(c2w, dtype=np.float64)[:3, 3]
        hit = check(position.copy(), position.copy())
        if hit.has_collision:
            return DeltaRun(values, planned, (0.0, 0.0, 0.0), charged, truncated, limit, hit, [])
        check = None
    previous = np.asarray(c2w, dtype=np.float64)[:3, 3].copy()
    for i in range(1, n + 1):
        d = planned if i == n else arc.at(t_end * i / n)
        if check is not None:
            position = displaced(c2w, d)[:3, 3]
            hit = check(position.copy(), previous.copy())
            if hit.has_collision:
                blocked = hit
                break
            previous = position
        path.append(d)
    executed = path[-1] if path else (0.0, 0.0, 0.0)
    return DeltaRun(values, planned, executed, charged, truncated, limit, blocked, path)


def _signed(value: float, digits: int) -> str:
    text = f"{value:.{digits}f}"
    return text[1:] if text.startswith("-") and not text.strip("-0.") else text


def delta_feedback(run: DeltaRun, blocked_by: str = "") -> str:
    """The turn's feedback; the env, the SFT export and the near-transfer env call this.  ``blocked_by``: the env's
    words for the collision ("blocked by wall")."""
    if run.blocked is None and not run.truncated:
        return "Action executed."
    done = (f"forward_m {_signed(run.executed[0], 2)}, right_m {_signed(run.executed[1], 2)}, "
            f"yaw_deg {_signed(run.executed[2], 1)}")
    if run.blocked is not None:
        return f"Only part of the move was executed ({done}): {blocked_by or 'blocked'}."
    return f"Only part of the move was executed ({done}): the unit limit was reached."
