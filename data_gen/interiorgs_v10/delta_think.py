"""The short text before the move in the demos of the format ``json_delta_think`` (2026-12-28).

Every sentence is filled in from the scene's geometry at the turn's start pose and at the pose the move leads to; no
model writes anything.  A turn says what is in the picture (rough direction and distance, whole or partly), which
requirement is not met yet, what the move does and what should be seen after it.  An object that is not in the
picture, or that something hides, is only named as such: no direction, no distance.  Numbers are rounded to half metres
and tens of degrees; no gate names, scores or tolerances.
"""
from __future__ import annotations

import math
import random
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from vagen.envs.active_spatial.delta_action import Triple

SINGULAR_S = {"mattress", "pos", "pass", "glass", "canvas", "bus", "dress", "chess", "cactus", "press"}
MIN_WORDS = 40  # a shorter text also says what the task asks for
# An object's state is read from sample points on the sides of its box that face the camera, each weighted by the solid
# angle it takes: how much of it lies inside the frame, and how much of that part something else covers.
OUT, WHOLE = 0.02, 0.95  # share inside the frame: at most OUT = not in the picture, at least WHOLE = all of it
COVERED, FREE = 0.85, 0.1  # share of the part inside the frame that is covered: hidden from COVERED, whole up to FREE
SIDE_SAMPLES = 12  # sample points per side of the box, each way


# ---------------------------------------------------------------------------
# words
# ---------------------------------------------------------------------------
def short_name(ref: str) -> str:
    return re.split(r" (?:next to|in the|in|on|near|by|closest) ", ref)[0]


def plural(name: str) -> bool:
    head = name.split(" of ")[0].split(" with ")[0].split()[-1].lower()
    return head.endswith("s") and not head.endswith("ss") and head not in SINGULAR_S


class Thing:
    def __init__(self, ref: str, name: str):
        self.ref, self.name, self.many = ref, name, plural(short_name(ref))

    def be(self) -> str:
        return "are" if self.many else "is"

    def verb(self, singular: str, many: str) -> str:
        return many if self.many else singular

    def it(self) -> str:
        return "they" if self.many else "it"


def metres(d: float) -> str:
    if d < 0.75:
        return "less than 1 m" if d >= 0.25 else "right in front of me"
    return f"about {round(d * 2) / 2:g} m"


def away(d: float) -> str:
    text = metres(d)
    return text if text.startswith("right") else text + " away"


def side(bearing: float) -> str:
    """bearing: degrees to the left of the viewing direction."""
    if abs(bearing) < 5.0:
        return "straight ahead"
    return f"roughly {max(10, int(round(abs(bearing) / 10.0)) * 10)} degrees to the {'left' if bearing > 0 else 'right'}"


def move_words(v: Triple) -> str:
    f, r, y = v
    parts = []

    def shift(value: float, plus: str, minus: str) -> Optional[str]:
        if abs(value) < 0.02:
            return None
        amount = "a little" if abs(value) < 0.2 else f"about {max(0.5, round(abs(value) * 2) / 2):g} m" \
            if abs(value) >= 0.4 else "a short way"
        return f"{plus if value > 0 else minus} {amount}"

    if abs(f) >= abs(r):
        order = [shift(f, "move forward", "move back"), shift(r, "shift right", "shift left")]
        order[1] = order[1] if order[0] else shift(r, "move right", "move left")
    else:
        order = [shift(r, "move right", "move left"), shift(f, "go forward", "go back")]
    parts += [p for p in order if p]
    if abs(y) >= 1.0:
        way = "left" if y > 0 else "right"
        parts.append(f"turn slightly to the {way}" if abs(y) < 7.5 else
                     f"turn about {int(round(abs(y) / 5.0)) * 5} degrees to the {way}")
    if not parts:
        parts = ["move just a tiny bit"]
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


# ---------------------------------------------------------------------------
# facts
# ---------------------------------------------------------------------------
def shown(c2w: np.ndarray, obj: Dict[str, Any], occ: Any, K: np.ndarray, width: int, height: int) -> Dict[str, float]:
    """How much of the object's camera-facing sides is inside the frame, how much of that is covered by any other
    thing, and the direction (degrees to the left) of the middle of what can be seen."""
    from vagen.envs.active_spatial import target_visibility as TV

    eye, R = np.asarray(c2w, float)[:3, 3], np.asarray(c2w, float)[:3, :3]
    geom = TV.FaceGeometry(obj["bbox_min"], obj["bbox_max"], SIDE_SAMPLES)
    normal = geom.normals[geom.face_index]
    rel = geom.points - eye
    towards = -np.sum(rel * normal, axis=1)
    weight = np.where(towards > 0, towards * geom.areas[geom.face_index] /
                      np.maximum(np.linalg.norm(rel, axis=1), 0.05) ** 3, 0.0)
    cam = rel @ R
    z = np.maximum(cam[:, 2], TV.MIN_DEPTH_M)
    u, v = K[0, 0] * cam[:, 0] / z + K[0, 2], K[1, 1] * cam[:, 1] / z + K[1, 2]
    framed = (cam[:, 2] > TV.MIN_DEPTH_M) & (u >= 0) & (u <= width) & (v >= 0) & (v <= height)
    blocked = TV.blocked_mask(occ, eye[None], geom.points, geom.lo, geom.hi,
                              exclude_ids=(str(obj.get("id", obj.get("ins_id", ""))),))[0]
    total, inside, seen = float(weight.sum()), float(weight[framed].sum()), weight * (framed & ~blocked)
    middle = (seen[:, None] * cam).sum(axis=0) if seen.sum() > 0 else None
    return {"framed": inside / total if total > 0 else 0.0,
            "covered": 1.0 - float(seen.sum()) / inside if inside > 0 else 0.0,
            "bearing": math.degrees(math.atan2(-middle[0], middle[2])) if middle is not None else None}


def state_of(framed: float, covered: float, inside: float, clear: bool) -> str:
    """out (not in the picture) / hidden / whole / part.  ``inside``: the judge's share of the box inside the frame;
    ``clear``: the judge counts the object as clearly visible, so it is never called out or hidden."""
    if framed <= OUT and not clear:
        return "out"
    if covered >= COVERED and not clear:
        return "hidden"
    return "whole" if framed >= WHOLE and inside >= WHOLE and covered <= FREE else "part"


class View:
    """What one pose shows of the task's objects, and which requirements are met there."""

    def __init__(self, row: Dict[str, Any], c2w: np.ndarray, occ: Any):
        from vagen.envs.active_spatial import target_visibility as TV
        from vagen.envs.active_spatial.canonical_task_metrics_v2 import _Context, footprint_distance

        self.metric = TV.score_with_visibility(row, c2w, occ)
        self.gates = self.metric["gates"]
        self.success = bool(self.metric["success"])
        ctx = _Context(row, c2w)
        K, width, height = TV.item_camera(row)
        letters = ("a",) if row["task_type"] in ("absolute_positioning", "screen_occupancy") else ("a", "b")
        self.objects: Dict[str, Dict[str, Any]] = {}
        for letter, obj in zip(letters, ctx.roles(letters)):
            proj = ctx.project(obj)
            inside = float(proj["inside_fraction"]) if proj.get("visible") else 0.0
            face = TV.object_visibility(c2w, obj, occ, K, width, height)
            view = shown(c2w, obj, occ, K, width, height)
            # the task's own reading of "behind b" (occlusion tasks), for the object that should be hidden
            behind = (row["task_type"] == "occlusion_alignment" and letter == "a"
                      and view["framed"] > OUT and float(self.metric.get("target_hidden_fraction") or 0.0) >= COVERED)
            centre = np.asarray(obj["center"], float)[:3] - np.asarray(c2w, float)[:3, 3]
            right, forward = float(centre @ c2w[:3, 0]), float(centre @ c2w[:3, 2])
            state = "hidden" if behind else state_of(view["framed"], view["covered"], inside, bool(face["visible"]))
            bearing = math.degrees(math.atan2(-right, forward))
            half = math.degrees(math.atan2(width / 2.0, float(K[0, 0])))
            if state == "part" and abs(bearing) > half and view["bearing"] is not None:
                bearing = view["bearing"]  # its middle is outside the picture: say where the part in it is
            self.objects[letter] = {
                "state": state, "inside": inside, "framed": view["framed"], "covered": view["covered"],
                "behind": behind, "clear": bool(face["visible"]), "bearing": bearing, "distance":
                footprint_distance(float(c2w[0, 3]), float(c2w[1, 3]), obj),
                "height": float(proj.get("height_px") or 0.0) / float(ctx.height)}

    def seen(self, letter: str) -> bool:
        return self.objects[letter]["state"] in ("whole", "part")


def things(row: Dict[str, Any]) -> Dict[str, Thing]:
    refs = [str(o.get("ref") or f"the {o['label']}") for o in row["target_object"]["objects"][:2]]
    names = [short_name(r) for r in refs]
    if len(names) == 2 and names[0] == names[1]:
        names = refs
    return {letter: Thing(r, n) for letter, r, n in zip(("a", "b"), refs, names)}


# ---------------------------------------------------------------------------
# clauses
# ---------------------------------------------------------------------------
def goal(row: Dict[str, Any], T: Dict[str, Thing]) -> str:
    """What the task asks for, as "<something> should ..."."""
    fam, a, b = row["task_type"], T["a"].name, T["b"].name if "b" in T else ""
    p = row["target_region"].get("params") or {}
    if fam == "absolute_positioning":
        return f"{a} should be about {float(p['distance_m']):g} m from me and in view"
    if fam == "screen_occupancy":
        return (f"{a} should be in the picture from top to bottom and fill about "
                f"{round(100 * float(p['occupancy_ratio']))}% of its height")
    if fam == "equidistance":
        return f"{a} and {b} should be equally far from me, both in view"
    if fam == "fov_inclusion":
        return f"{a} and {b} should both be completely in the picture"
    if fam == "occlusion_alignment":
        return f"{a} should be hidden behind {b}, with {b} still in view"
    return f"{a} should appear to the {p['relation']} of {b}"


def unmet(row: Dict[str, Any], V: View, T: Dict[str, Thing]) -> List[str]:
    """The requirements that are not met at this pose, the most basic first, as clauses."""
    fam, out, g, m = row["task_type"], [], V.gates, V.metric
    hidden_role = "a" if fam == "occlusion_alignment" else None
    for letter, o in V.objects.items():
        t = T[letter]
        if o["state"] == "out":
            out.append(f"{t.name} {t.be()} not in the picture")
        elif letter == hidden_role:
            continue
        elif o["state"] == "hidden":
            out.append(f"something blocks my view of {t.name}")
        elif fam == "fov_inclusion" and min(o["inside"], o["framed"]) < WHOLE:
            out.append(f"{t.name} {t.be()} cut off at the edge of the picture")
        elif o["framed"] < 0.5:
            out.append(f"most of {t.name} {t.be()} outside the picture")
        elif not o["clear"]:
            out.append(f"{t.name} cannot be seen clearly enough yet")
    objs = row["target_object"]["objects"]
    for letter, i in (("a", 0), ("b", 1)):
        if g.get(f"reference_{letter}_clearly_visible") is False and V.objects.get(letter, {}).get("state") != "out":
            anchor = (objs[i].get("ref_anchor") or {}).get("label")
            if anchor:
                out.append(f"the {anchor} beside {T[letter].name} cannot be seen clearly")
    if any(o["state"] == "out" or (o["state"] == "hidden" and k != hidden_role) for k, o in V.objects.items()):
        return out[:2]
    a, b = T["a"], T.get("b")
    p = row["target_region"].get("params") or {}
    if fam == "absolute_positioning" and not g["distance"]:
        near = m["distance_m"] < m["required_distance_m"]
        out.append(f"I am still too {'close to' if near else 'far from'} {a.name}, which should be about "
                   f"{float(p['distance_m']):g} m from me")
    elif fam == "screen_occupancy":
        if not g["vertical_contained"]:
            out.append(f"the top or the bottom of {a.name} is cut off")
        if not g["occupancy"]:
            small = m["occupancy"] < m["required_occupancy"]
            out.append(f"{a.name} {a.verb('looks', 'look')} too {'small' if small else 'large'}: {a.it()} should fill "
                       f"about {round(100 * float(p['occupancy_ratio']))}% of the picture's height")
    elif fam == "equidistance" and not g["equidistant"]:
        near, far = (a, b) if m["distance_a_m"] < m["distance_b_m"] else (b, a)
        out.append(f"{near.name} {near.be()} closer to me than {far.name}")
    elif fam == "occlusion_alignment" and not g["target_hidden"]:
        part = (m.get("target_hidden_fraction") or 0.0) >= 0.1
        out.append(f"{b.name} {b.verb('covers', 'cover')} only part of {a.name}" if part else
                   f"{a.name} {a.be()} not behind {b.name} from here")
    elif fam == "projective_relations":
        if not g["relation"]:
            out.append(f"{a.name} {a.be()} not on the {p['relation']} of {b.name} from this side")
        elif not g["margin"]:
            out.append(f"{a.name} and {b.name} are almost in one line, with too little space between them sideways")
        if not g.get("lateral_within_45deg", True):
            out.append(f"{a.name} and {b.name} are more behind each other than side by side")
    return out[:2]


def seen_sentence(t: Thing, o: Dict[str, Any], behind: Optional[Thing], rng: random.Random) -> str:
    n, be = t.ref, t.be()
    if o["state"] == "out":
        return rng.choice([f"{n} {be} not in the picture.", f"I do not see {n}: {t.it()} {be} not in the picture.",
                           f"{n} {be} not in the picture from here.", f"{n} {be} not in the current picture."])
    if o["state"] == "hidden":
        if behind is not None and o["behind"]:
            return rng.choice([f"{n} {be} hidden behind {behind.name}.", f"I cannot see {n}: {behind.name} "
                               f"{behind.verb('covers', 'cover')} {'them' if t.many else 'it'}."])
        return rng.choice([f"I cannot see {n}: something is in front of {'them' if t.many else 'it'}.",
                           f"{n} {be} hidden by something in front of {'them' if t.many else 'it'}."])
    d, s = away(o["distance"]), side(o["bearing"])
    if o["state"] == "whole":
        return rng.choice([
            f"{n} {be} {d}, {s}, and fully visible.", f"I can see all of {n}, {d} and {s}.",
            f"{n} {be} fully visible {s}, {d}.", f"{s}, {d}, {be} {n}, all of {t.it() if not t.many else 'them'} visible.",
            f"I see {n} {s}; {t.it()} {be} {d} and complete in the picture.",
            f"Looking at {n}: {d}, {s}, nothing cut off."])
    return rng.choice([
        f"{n} {be} {d}, {s}, and only partly visible.", f"I can see part of {n}, {d} and {s}.",
        f"{n} {be} partly visible {s}, {d}.", f"{s}, {d}, {be} {n}, but not all of {t.it() if not t.many else 'them'} shows.",
        f"I see {n} {s}; {t.it()} {be} {d} and not complete in the picture.",
        f"Looking at {n}: {d}, {s}, partly out of view."])


def expected(row: Dict[str, Any], now: View, then: View, T: Dict[str, Thing]) -> str:
    """What the move should lead to, as "<something> should ..."."""
    if then.success:
        return goal(row, T)
    notes = []
    for letter, t in T.items():
        a, b = now.objects[letter], then.objects[letter]
        was, will = a["state"], b["state"]
        occluded = row["task_type"] == "occlusion_alignment" and letter == "a"
        if was != will and will == "out":
            notes.append((1, f"{t.name} should leave the picture for the moment"))
        elif was in ("out", "hidden") and will in ("whole", "part"):
            notes.append((0, f"{t.name} should {'come into the picture' if was == 'out' else 'come into view'}"))
        elif was == "part" and will == "whole" and not occluded:
            notes.append((0, f"{t.name} should be completely visible"))
        elif will == "hidden" and was in ("whole", "part"):
            notes.append((0 if occluded else 1, f"{t.name} should be behind {T['b'].name}" if b["behind"] else
                          f"{t.name} should be out of sight for the moment"))
        elif will in ("whole", "part") and was in ("whole", "part"):
            if b["height"] > 1.15 * a["height"]:
                notes.append((2, f"{t.name} should look larger"))
            elif b["height"] < 0.87 * a["height"]:
                notes.append((2, f"{t.name} should look smaller"))
            elif abs(b["bearing"]) + 5 < abs(a["bearing"]):
                notes.append((3, f"{t.name} should be closer to the middle of the picture"))
            elif abs(b["bearing"] - a["bearing"]) >= 5:
                notes.append((3, f"{t.name} should be further to the {'left' if b['bearing'] > a['bearing'] else 'right'}"))
        elif will == "out":
            notes.append((4, f"{t.name} will probably still be outside the picture"))
    notes.sort(key=lambda n: n[0])
    if not notes:
        return "the view should be a little closer to what the task asks for"
    return " and ".join(n for _, n in notes[:2])


def cap(text: str) -> str:
    return text[:1].upper() + text[1:]


MISSING = ("What is still missing: {x}.", "The problem is that {x}.", "Not right yet: {x}.", "{X}.",
           "The view does not meet the task yet because {x}.", "{X}, so I am not done.", "As it stands, {x}.",
           "The task is not met: {x}.")
MOVE = ("I will {x}.", "My move is to {x}.", "So I {x}.", "Now I {x}.", "Next I {x}.", "The plan is to {x}.",
        "To fix this I {x}.", "I should {x}.", "This turn I {x}.")
# where a move that will be blocked was meant to lead: only what the camera can hope for before it moves
HOPE = ("I should get a better view of {x}", "I should have a better angle on {x}", "{x} should be easier to get right",
        "I should be in a better place to look at {x}")
AFTER = ("After that, {x}.", "Then {x}.", "Once there, {x}.", "When the move ends, {x}.", "From there, {x}.",
         "If this works, {x}.", "As a result, {x}.")
STOPPED = ("The last move was stopped by something in the way.", "Something blocked my last move.",
           "I was stopped before the end of my last move.", "My last move ran into something and ended early.")


def fill(template: str, x: str) -> str:
    return template.replace("{x}", x).replace("{X}", cap(x))


def turn_text(row: Dict[str, Any], now: View, then: Optional[View], move: Triple, stopped: bool, rng: random.Random,
              previous: Sequence[int]) -> Tuple[str, List[int]]:
    """(the text, the templates used); no template is used in two turns running.  ``then``: what the move leads to,
    None for a move that gets blocked."""
    T = things(row)
    letters = list(now.objects)
    if len(letters) == 2 and rng.random() < 0.35:
        letters.reverse()
    behind = T.get("b") if row["task_type"] == "occlusion_alignment" else None
    see = [cap(seen_sentence(T[k], now.objects[k], behind if k == "a" else None, rng)) for k in letters]

    def draw(slot: int, templates: Sequence[str]) -> int:
        return rng.choice([i for i in range(len(templates)) if not previous or previous[slot] != i])

    used = [draw(0, MISSING), draw(1, MOVE), draw(2, AFTER)]
    missing = unmet(row, now, T) or ["the view is not quite what the task asks for"]
    parts = ([rng.choice(STOPPED)] if stopped else []) + see + [
        fill(MISSING[used[0]], " and ".join(missing)), fill(MOVE[used[1]], move_words(move)),
        fill(AFTER[used[2]], expected(row, now, then, T) if then is not None else
             rng.choice(HOPE).replace("{x}", " and ".join(t.name for t in T.values())))]
    if len(" ".join(parts).split()) < MIN_WORDS and (then is None or not then.success):
        parts.insert(len(parts) - 2, cap(rng.choice(["in the end ", "to finish, ", "the goal is clear: "])
                                         + goal(row, T)) + ".")
    return " ".join(parts), used


def texts(row: Dict[str, Any], plan: Dict[str, Any], occ: Any) -> List[str]:
    """One text per turn of a plan (delta_demos.plan_task)."""
    rng = random.Random(f"think:{plan['task_id']}")
    poses = [np.asarray(plan["start"], float), *(np.asarray(p, float) for p in plan["poses"])]
    views = [View(row, p, occ) for p in poses]
    blocked = plan["blocked"]["turn"] if plan.get("blocked") else None
    out, used = [], []
    for k, move in enumerate(plan["moves"]):
        text, used = turn_text(row, views[k], None if k == blocked else views[k + 1], tuple(move),
                               blocked is not None and k == blocked + 1, rng, used)
        out.append(text)
    return out


# ---------------------------------------------------------------------------
# the check of the finished texts
# ---------------------------------------------------------------------------
_ORACLE = re.compile(r"\b(?:scores?|rewards?|distances?|d\*|d_star|potential|margins?|thresholds?|tolerances?|optimal|"
                     r"shortest|certificate|oracle|gates?|fraction|clearly_visible|inside_frame|min_area)\b|_", re.I)
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_ALLOWED = re.compile(r"(?:about|than) \d+(?:\.5)? m\b|(?:about|roughly) \d+ degrees\b|about \d+% of (?:its|the picture's) height", re.I)


def scan(text: str, task_description: str) -> List[str]:
    """Findings in one text: words of the scorer, numbers other than the rounded ones, or the exact goal numbers that
    the task text itself gives."""
    out = [f"word:{m.group(0)}" for m in _ORACLE.finditer(text)]
    given = {float(n) for n in _NUMBER.findall(task_description)}
    rest = _ALLOWED.sub(" ", text)
    rest = re.sub(r"about (\d+(?:\.\d+)?) m\b", lambda m: " " if float(m.group(1)) in given else m.group(0), rest)
    out += [f"number:{n}" for n in _NUMBER.findall(rest)]
    return out
