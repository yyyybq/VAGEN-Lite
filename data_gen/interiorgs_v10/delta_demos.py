"""SFT demos for the continuous action (2026-12-28, docs/q38/cont_action_20261228 section 4).

The tasks and scenes are the ones of the old SFT set (rows.jsonl and sft_trajectories.jsonl of a sft-records folder);
the paths are new:

plan     per task: an end pose near the old one that succeeds and still does after small shifts; one arc to it, or, when
         that arc hits something, as few arcs as possible through the poses of the old shortest path; the arcs cut into
         turns of at most 3 units at random places, as many turns as the old demo had; every turn written with 2
         decimals / whole degrees and walked again from the written numbers with the env's own executor.  The tasks
         whose old demo showed a blocked move get one again under the new rule (the camera stops where it is blocked
         and goes on from there), or a plain demo when none can be made.  Writes plans.jsonl and frames.jsonl.
render   every frame of frames.jsonl, in N processes on one card.
records  every plan is played in the env itself (the rendered frames put in the place of the renderer), once per
         format: the user turns are what the env printed, a demo is kept only when it succeeds exactly at its last
         turn in every format.  Writes lf_<format>/ in the layout vagen.q38.sft.lf_data reads.
replay   the finished records alone: every conversation is answered again in a new env; the system prompt, every user
         turn, the pose each picture was rendered at, the end and the success must match.
job      all of it, as the one-card job of pilot_sco.py runs it (--command "delta_demos job"; job_settings.json in the
         folder gives source, scenes_root, train_yaml, workers, renderers and, for a trial, per_family).

Usage: python -m data_gen.interiorgs_v10.delta_demos {plan,records,replay,job} ...
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import random
import sys
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from vagen.envs.active_spatial.delta_action import (KEYS, Arc, Triple, answer_json, cost, displaced, parse_answer,
                                                    run_delta)

UNIT_M, UNIT_DEG = 0.3, 20.0
TURN_UNITS, EPISODE_UNITS = 5.0, 12.0
PLAN_VERSION = "delta_demos_v1"
SEED = "ca1"
END_SAMPLES = 64  # poses drawn around the old end, besides the old end itself
END_RADIUS_M, END_YAW_DEG = 0.3, 20.0
SHAKE_M, SHAKE_DEG = 0.05, 3.0
TOP_ENDS = 5  # the end is drawn among the steadiest TOP_ENDS
MAX_ENDS = 12
CUT_TRIES = 8
MAX_TURN_UNITS = 3.0
CUT_UNITS = 2.94  # rounding the written numbers must not take a turn over MAX_TURN_UNITS
MIN_TURN_UNITS = 0.4
EXTRA_UNITS = 2.0  # a demo may cost this much more than the old shortest path has steps
MOVES = ((1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0))


# ---------------------------------------------------------------------------
# geometry
# ---------------------------------------------------------------------------
def yaw_of(c2w: np.ndarray) -> float:
    """The heading: the angle of the camera's forward axis on the ground, degrees, counter-clockwise."""
    return math.degrees(math.atan2(float(c2w[1, 2]), float(c2w[0, 2])))


def wrap(deg: float) -> float:
    d = (deg + 180.0) % 360.0 - 180.0
    return 180.0 if d == -180.0 else d


def relative(a: np.ndarray, b: np.ndarray) -> Triple:
    """The displacement (forward, right, yaw to the left) that takes pose ``a`` to pose ``b``."""
    d = np.asarray(b, float)[:3, 3] - np.asarray(a, float)[:3, 3]
    return (float(d @ np.asarray(a, float)[:3, 2]), float(d @ np.asarray(a, float)[:3, 0]),
            wrap(yaw_of(b) - yaw_of(a)))


def rounded(values: Triple) -> Triple:
    """The numbers as they are written: metres with 2 decimals, whole degrees (read back from the text itself)."""
    got = parse_answer(answer_json(values))["delta"]
    return got if got is not None else (0.0, 0.0, 0.0)


# ---------------------------------------------------------------------------
# one task
# ---------------------------------------------------------------------------
class Judge:
    """The env's success rule and collision check for one task."""

    def __init__(self, row: Dict[str, Any], detector: Any, occluders: Any):
        self.item, self.detector, self.occ = dict(row), detector, occluders
        self.calls = 0

    def success(self, c2w: np.ndarray) -> bool:
        from vagen.envs.active_spatial import target_visibility as TV

        self.calls += 1
        return bool(TV.score_with_visibility(self.item, np.asarray(c2w, float), self.occ)["success"])

    def check(self, position: np.ndarray, previous: np.ndarray) -> Any:
        return self.detector.check_collision(position=position, previous_position=previous)

    def free(self, c2w: np.ndarray) -> bool:
        p = np.asarray(c2w, float)[:3, 3]
        return not self.check(p.copy(), p.copy()).has_collision

    def run(self, values: Triple, c2w: np.ndarray, turn_units: float = 1e9, left: float = 1e9) -> Any:
        return run_delta(values, c2w, turn_units, left, UNIT_M, UNIT_DEG, self.check)

    def steadiness(self, c2w: np.ndarray) -> float:
        """The share of 12 small shifts (5 cm forward / back / left / right, each at -3 / 0 / +3 degrees) that succeed."""
        hits = 0
        for f, r in MOVES:
            for y in (-SHAKE_DEG, 0.0, SHAKE_DEG):
                hits += self.success(displaced(c2w, (f * SHAKE_M, r * SHAKE_M, y)))
        return hits / 12.0


def end_candidates(judge: Judge, old_end: np.ndarray, rng: random.Random) -> List[Tuple[float, np.ndarray]]:
    """(steadiness, pose) of the poses around the old end that succeed without a collision, in the order to try: the
    TOP_ENDS steadiest shuffled, then the others from steady to unsteady."""
    poses = [np.asarray(old_end, float)]
    for _ in range(END_SAMPLES):
        a, rad = rng.uniform(0.0, 2.0 * math.pi), END_RADIUS_M * math.sqrt(rng.random())
        poses.append(displaced(old_end, (rad * math.cos(a), rad * math.sin(a), rng.uniform(-END_YAW_DEG, END_YAW_DEG))))
    good = [p for p in poses if judge.success(p) and judge.free(p)]
    ranked = sorted(((judge.steadiness(p), rng.random(), i) for i, p in enumerate(good)), reverse=True)
    top, rest = ranked[:TOP_ENDS], ranked[TOP_ENDS:MAX_ENDS]
    rng.shuffle(top)
    return [(s, good[i]) for s, _, i in top + rest]


def merge_arcs(judge: Judge, points: Sequence[np.ndarray]) -> Optional[List[Tuple[np.ndarray, Triple]]]:
    """[(start pose, displacement)] of the arcs from the first to the last point, each to the farthest point that can be
    reached without a collision; None when some point cannot be left."""
    arcs, i = [], 0
    while i < len(points) - 1:
        for j in range(len(points) - 1, i, -1):
            v = relative(points[i], points[j])
            if cost(v, UNIT_M, UNIT_DEG) < 1e-6:
                i = j
                break
            if judge.run(v, points[i]).blocked is None:
                arcs.append((points[i], v))
                i = j
                break
        else:
            return None
    return arcs


def cut(arcs: Sequence[Tuple[np.ndarray, Triple]], n_turns: int, rng: random.Random) -> List[np.ndarray]:
    """The poses where the turns end: every arc cut at random places into pieces of at most CUT_UNITS, about ``n_turns``
    pieces in all (more when the units need it, fewer when the pieces would get tiny)."""
    objs = [Arc(v) for _, v in arcs]
    longest = [a.fraction_within(CUT_UNITS, UNIT_M, UNIT_DEG) for a in objs]
    units = [cost(a.values, UNIT_M, UNIT_DEG) for a in objs]
    count = [max(1, math.ceil(1.0 / f - 1e-9)) for f in longest]
    room = [max(c, int(u / MIN_TURN_UNITS)) for c, u in zip(count, units)]
    while sum(count) < n_turns:
        open_ = [k for k in range(len(objs)) if count[k] < room[k]]
        if not open_:
            break
        count[rng.choices(open_, weights=[units[k] / count[k] for k in open_])[0]] += 1
    ends = []
    for (start, _), arc, f_max, u, n in zip(arcs, objs, longest, units, count):
        f_min = min(1.0 / n, MIN_TURN_UNITS / u) if u > 0 else 1.0 / n
        parts = [1.0 / n] * n
        for _ in range(200):
            draw = [rng.gammavariate(2.0, 1.0) for _ in range(n)]
            cand = [d / sum(draw) for d in draw]
            if all(f_min - 1e-9 <= p <= f_max + 1e-9 for p in cand):
                parts = cand
                break
        t = 0.0
        for k, p in enumerate(parts):
            t = 1.0 if k == n - 1 else t + p
            ends.append(displaced(start, arc.at(t)))
    return ends


def walk(judge: Judge, start: np.ndarray, targets: Sequence[np.ndarray], used: float, limit: float,
         ) -> Tuple[Optional[Dict[str, Any]], str]:
    """The turns towards the targets as written numbers, each measured from where the camera really is:
    ({"moves", "poses" (after each turn), "units"}, reason when it is no demo)."""
    pose, moves, poses, units = np.asarray(start, float), [], [], []
    for k, target in enumerate(targets):
        last = k == len(targets) - 1
        v = rounded(relative(pose, target))
        if v == (0.0, 0.0, 0.0):
            if last:
                return None, "last_turn_is_nothing"
            continue
        run = judge.run(v, pose, TURN_UNITS, EPISODE_UNITS - used)
        if run.blocked is not None:
            return None, "written_turn_blocked"
        if run.truncated or run.charged > MAX_TURN_UNITS + 1e-9:
            return None, "turn_too_long"
        used += run.charged
        if used > limit + 1e-9:
            return None, "too_many_units"
        pose = displaced(pose, run.executed)
        moves.append(v)
        poses.append(pose)
        units.append(run.charged)
        if judge.success(pose) != last:
            return None, "end_not_successful" if last else "success_before_the_end"
    return {"moves": moves, "poses": poses, "units": units}, ""


def plain_demo(judge: Judge, points: Sequence[np.ndarray], ends: Sequence[Tuple[float, np.ndarray]], n_turns: int,
               limit: float, rng: random.Random, why: collections.Counter) -> Optional[Dict[str, Any]]:
    """points: the old path's poses, the start first, the old end last (it is replaced by the new end)."""
    start = np.asarray(points[0], float)
    for steady, end in ends:
        direct = relative(start, end)
        arcs, way = None, "one_arc"
        if judge.run(direct, start).blocked is None and cost(direct, UNIT_M, UNIT_DEG) <= limit:
            arcs = [(start, direct)]
        for attempt in range(2):
            if arcs is None:
                way = "old_path"
                arcs = merge_arcs(judge, [*points[:-1], end])
                if arcs is None:
                    why["no_free_arcs"] += 1
                    break
            for _ in range(CUT_TRIES):
                got, reason = walk(judge, start, cut(arcs, n_turns, rng), 0.0, limit)
                if got is not None:
                    return dict(got, steadiness=round(steady, 4), way=way, arcs=len(arcs), end=end)
                why[reason] += 1
            if way == "old_path":
                break
            arcs = None  # the single arc cannot be cut into a demo: through the old path's poses
    return None


def blocked_demo(judge: Judge, points: Sequence[np.ndarray], ends: Sequence[Tuple[float, np.ndarray]], n_turns: int,
                 rng: random.Random, why: collections.Counter) -> Optional[Dict[str, Any]]:
    """A demo with one blocked move: a plain demo up to one of its turns, there a move that hits something (the way
    straight to the end when that one is blocked, else 0.3-0.9 m forward / back / to a side, the one that points most
    towards the end first), then the way on from where the camera was stopped."""
    base = plain_demo(judge, points, ends, max(1, n_turns - 1), EPISODE_UNITS, rng, why)
    if base is None:
        return None
    poses = [np.asarray(points[0], float), *base["poses"]]
    end = base["poses"][-1]
    direct, side = [], []
    for t in range(len(poses) - 1):
        v = relative(poses[t], end)
        gap = max(math.hypot(v[0], v[1]), 1e-9)
        off = v
        arc = Arc(v)
        v = rounded(arc.at(arc.fraction_within(CUT_UNITS, UNIT_M, UNIT_DEG)))
        if math.hypot(v[0], v[1]) >= 0.15 and judge.run(v, poses[t], TURN_UNITS).blocked is not None:
            direct.append((t, v))
        for f, r in MOVES:
            size = rng.uniform(0.3, 0.9)
            w = rounded((f * size, r * size, 0.0))
            if judge.run(w, poses[t], TURN_UNITS).blocked is not None:
                side.append((round(-(f * off[0] + r * off[1]) / gap, 3), rng.random(), t, w))
    rng.shuffle(direct)
    for t, v in (direct + [(t, w) for _, _, t, w in sorted(side)])[:12]:
        used = sum(base["units"][:t])
        run = judge.run(v, poses[t], TURN_UNITS, EPISODE_UNITS - used)
        if run.blocked is None or run.truncated:
            why["blocked_move_cut"] += 1
            continue
        stop = displaced(poses[t], run.executed)
        if judge.success(stop) or not judge.free(stop):
            why["blocked_stop_unusable"] += 1
            continue
        moved = cost(run.executed, UNIT_M, UNIT_DEG) > 1e-9
        arcs = merge_arcs(judge, ([stop] if moved else []) + poses[t:])
        if arcs is None:
            why["blocked_no_way_on"] += 1
            continue
        used += run.charged
        for _ in range(CUT_TRIES):
            got, reason = walk(judge, stop, cut(arcs, max(1, n_turns - t - 1), rng), used, EPISODE_UNITS)
            if got is not None:
                return {"moves": [*base["moves"][:t], v, *got["moves"]],
                        "poses": [*base["poses"][:t], stop, *got["poses"]],
                        "units": [*base["units"][:t], run.charged, *got["units"]],
                        "steadiness": base["steadiness"], "way": base["way"], "arcs": len(arcs), "end": base["end"],
                        "blocked": {"turn": t, "towards_end": (t, v) in direct, "executed": list(run.executed),
                                    "type": run.blocked.collision_type}}
            why["blocked_" + reason] += 1
    return None


def plan_task(row: Dict[str, Any], old: Dict[str, Any], detector: Any, occluders: Any) -> Dict[str, Any]:
    """The plan of one task (``ok`` False with the reasons when no demo can be made).  ``old``: the old demo's
    {"turns", "actions", "blocked"}."""
    from .release import runtime_poses

    tid = str(row["task_id"])
    rng = random.Random(f"{SEED}:{tid}")
    judge = Judge(row, detector, occluders)
    out: Dict[str, Any] = {"task_id": tid, "scene_id": str(row["scene_id"]), "split": row["split"],
                           "task_type": row["task_type"], "version": PLAN_VERSION, "ok": False,
                           "old_turns": old["turns"], "old_actions": old["actions"], "old_blocked": old["blocked"]}
    points = [np.asarray(p, float) for p in runtime_poses(row)]
    start = points[0]
    out["start_free"] = judge.free(start)
    why: collections.Counter = collections.Counter()
    if judge.success(start):
        why["start_already_succeeds"] += 1
        return dict(out, why=dict(why))
    ends = end_candidates(judge, points[-1], rng)
    if not ends:
        why["no_end_pose"] += 1
        return dict(out, why=dict(why))
    d = len(points) - 1
    plan = None
    if old["blocked"]:
        plan = blocked_demo(judge, points, ends, old["turns"], rng, why)
    if plan is None:
        turns = max(1, old["turns"] - (2 if old["blocked"] else 0))
        plan = plain_demo(judge, points, ends, turns, min(EPISODE_UNITS, d + EXTRA_UNITS), rng, why)
    if plan is None:
        return dict(out, why=dict(why), judged=judge.calls)
    end = plan.pop("end")
    out.update(ok=True, why=dict(why), judged=judge.calls, d=d, moves=[list(v) for v in plan["moves"]],
               units=[round(u, 4) for u in plan["units"]], start=start.tolist(),
               poses=[np.asarray(p).tolist() for p in plan["poses"]], steadiness=plan["steadiness"], way=plan["way"],
               arcs=plan["arcs"], blocked=plan.get("blocked"),
               end_shift=[round(v, 4) for v in relative(points[-1], end)])
    return out


# ---------------------------------------------------------------------------
# plan
# ---------------------------------------------------------------------------
def read_jsonl(path: Any) -> List[Dict[str, Any]]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_source(source: Path) -> List[Tuple[Dict[str, Any], Dict[str, Any]]]:
    """[(task row, {"turns", "actions", "blocked"} of its old demo)] in the old demos' order."""
    rows = {str(r["task_id"]): r for r in read_jsonl(source / "rows.jsonl")}
    out = []
    for t in read_jsonl(source / "sft_trajectories.jsonl"):
        out.append((rows[str(t["source_task_id"])],
                    {"turns": int(t["trajectory_steps"]), "actions": int(t["total_actions"]),
                     "blocked": bool(t.get("blocked_insert"))}))
    return out


def _plan_scene(job: Tuple[str, str, List[Tuple[Dict[str, Any], Dict[str, Any]]]]) -> List[Dict[str, Any]]:
    scenes_root, scene_id, tasks = job
    from vagen.envs.active_spatial import target_visibility as TV

    from .delta_think import texts
    from .scene import load_scene

    t0 = time.time()
    scene = load_scene(Path(scenes_root) / scene_id, scene_id, wall_model="thick")
    occ = TV.OccluderSet.from_detector(scene.detector)
    out = [plan_task(row, old, scene.detector, occ) for row, old in tasks]
    for (row, _), plan in zip(tasks, out):
        if plan["ok"]:
            plan["think"] = texts(row, plan, occ)
    if out:
        out[0]["scene_seconds"] = round(time.time() - t0, 2)
    return out


def frames_of(plan: Dict[str, Any], row: Dict[str, Any], camera_item: Callable[[Dict[str, Any]], Any],
              with_end: bool) -> List[Dict[str, Any]]:
    """The frames a plan needs, in the layout ``pilot render`` reads: one per turn, at the turn's start."""
    poses = [plan["start"], *plan["poses"]]
    return [{"frame_id": f"{plan['task_id']}__c{k}", "kind": "sft", "task_id": plan["task_id"],
             "scene_id": plan["scene_id"], "state_id": f"c{k}", "c2w": poses[k], "camera_item": camera_item(row),
             "overlay": {}} for k in range(len(poses) - (0 if with_end else 1))]


def pick(tasks: List[Any], per_family: Optional[int]) -> List[Any]:
    """A trial: ``per_family`` tasks of every family, spread over the scenes in a fixed random order."""
    if not per_family:
        return tasks
    order = list(range(len(tasks)))
    random.Random(SEED).shuffle(order)
    seen: collections.Counter = collections.Counter()
    keep = set()
    for i in order:
        fam = tasks[i][0]["task_type"]
        if seen[fam] < per_family:
            seen[fam] += 1
            keep.add(i)
    return [t for i, t in enumerate(tasks) if i in keep]


def quantiles(values: Sequence[float]) -> Dict[str, float]:
    if not len(values):
        return {}
    a = np.asarray(values, float)
    out = {f"p{q}": round(float(np.percentile(a, q)), 3) for q in (1, 10, 25, 50, 75, 90, 99)}
    return dict(out, mean=round(float(a.mean()), 3), n=int(a.size))


def plan_report(plans: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    ok = [p for p in plans if p["ok"]]
    per: Dict[str, Any] = {}
    for fam in sorted({p["task_type"] for p in plans}):
        a = [p for p in plans if p["task_type"] == fam]
        per[fam] = {"tasks": len(a), "demos": sum(p["ok"] for p in a),
                    "share": round(sum(p["ok"] for p in a) / len(a), 4)}
    moves = [m for p in ok for m in p["moves"]]
    moving = [math.hypot(m[0], m[1]) > 0 for m in moves]
    units = [u for p in ok for u in p["units"]]

    def off(value: float, step: float) -> bool:
        return abs(value / step - round(value / step)) > 1e-6

    n = max(1, len(moves))
    return {
        "tasks": len(plans), "demos": len(ok), "by_split": dict(collections.Counter(p["split"] for p in ok)),
        "tasks_by_split": dict(collections.Counter(p["split"] for p in plans)), "by_family": per,
        "failed": dict(collections.Counter(max(p["why"], key=p["why"].get) for p in plans if not p["ok"])),
        "start_not_free": sum(not p.get("start_free", True) for p in plans),
        "way": dict(collections.Counter(p["way"] for p in ok)), "arcs": dict(collections.Counter(p["arcs"] for p in ok)),
        "blocked": {"old": sum(p["old_blocked"] for p in plans), "new": sum(bool(p["blocked"]) for p in ok),
                    "towards_end": sum(bool(p["blocked"] and p["blocked"]["towards_end"]) for p in ok),
                    "moved_before_stop": sum(bool(p["blocked"] and any(p["blocked"]["executed"])) for p in ok)},
        "turns": dict(sorted(collections.Counter(len(p["moves"]) for p in ok).items())),
        "turns_mean": round(len(moves) / max(1, len(ok)), 3),
        "old_turns": dict(sorted(collections.Counter(p["old_turns"] for p in ok).items())),
        "old_turns_mean": round(sum(p["old_turns"] for p in ok) / max(1, len(ok)), 3),
        "units_per_turn": quantiles(units), "units_per_demo": quantiles([sum(p["units"]) for p in ok]),
        "old_actions_per_demo": quantiles([p["old_actions"] for p in ok]),
        "forward_m": quantiles([m[0] for m in moves]), "right_m": quantiles([m[1] for m in moves]),
        "yaw_deg": quantiles([m[2] for m in moves]),
        "turns_translation_only": round(sum(a and m[2] == 0 for a, m in zip(moving, moves)) / n, 4),
        "turns_rotation_only": round(sum(not a for a in moving) / n, 4),
        "turns_both": round(sum(a and m[2] != 0 for a, m in zip(moving, moves)) / n, 4),
        "turns_off_old_grid": round(sum(off(math.hypot(m[0], m[1]), UNIT_M) or off(m[2], UNIT_DEG)
                                        for m in moves) / n, 4),
        "steadiness": quantiles([p["steadiness"] for p in ok]),
        "judged_per_task": quantiles([p.get("judged", 0) for p in plans]),
    }


def cmd_plan(args: argparse.Namespace) -> None:
    from .pilot import camera_item

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "plans.jsonl").exists():
        raise SystemExit(f"{out} already holds plans; give a new folder")
    tasks = pick(load_source(Path(args.source)), args.per_family)
    order = {str(r["task_id"]): i for i, (r, _) in enumerate(tasks)}
    by_scene: Dict[str, List[Any]] = collections.defaultdict(list)
    for row, old in tasks:
        by_scene[str(row["scene_id"])].append((row, old))
    jobs = sorted(((args.scenes_root, s, t) for s, t in by_scene.items()), key=lambda j: -len(j[2]))
    plans: List[Dict[str, Any]] = []
    t0 = time.time()
    with Pool(args.workers) as pool:
        for k, res in enumerate(pool.imap_unordered(_plan_scene, jobs), 1):
            plans += res
            if k % 50 == 0 or k == len(jobs):
                print(f"{time.time() - t0:.0f}s scenes {k}/{len(jobs)} tasks {len(plans)} "
                      f"demos {sum(p['ok'] for p in plans)}", flush=True)
    plans.sort(key=lambda p: order[p["task_id"]])
    if len(plans) != len(tasks):
        raise SystemExit(f"{len(plans)} plans for {len(tasks)} tasks")
    rows = {str(r["task_id"]): r for r, _ in tasks}
    with open(out / "plans.jsonl", "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(p) + "\n" for p in plans)
    ends = 0
    with open(out / "frames.jsonl", "w", encoding="utf-8") as fh:
        for p in plans:
            if p["ok"]:
                with_end = random.Random(f"end:{p['task_id']}").random() < args.end_frame_share
                ends += with_end
                fh.writelines(json.dumps(f) + "\n" for f in frames_of(p, rows[p["task_id"]], camera_item, with_end))
    report = dict(plan_report(plans), source=str(args.source), end_frames=ends, seconds=round(time.time() - t0, 1),
                  workers=args.workers, version=PLAN_VERSION)
    (out / "plan_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report))


# ---------------------------------------------------------------------------
# render
# ---------------------------------------------------------------------------
def _render_part(job: Tuple[str, str, int, int]) -> Dict[str, Any]:
    import asyncio

    from .pilot import _render_all

    out, gs_root, k, n = job
    frames = read_jsonl(Path(out) / "frames.jsonl")
    scenes = sorted({f["scene_id"] for f in frames})
    mine = set(scenes[k::n])
    return asyncio.run(_render_all([f for f in frames if f["scene_id"] in mine], gs_root, Path(out) / "frames", 0))


def render(out: Path, gs_root: str, processes: int) -> Dict[str, Any]:
    import multiprocessing as mp

    with mp.get_context("spawn").Pool(processes) as pool:
        parts = pool.map(_render_part, [(str(out), gs_root, k, processes) for k in range(processes)], chunksize=1)
    res = {"rendered": [r for p in parts for r in p["rendered"]], "errors": [e for p in parts for e in p["errors"]]}
    (out / "frames" / "render_manifest.json").write_text(json.dumps(res, indent=1))
    return res


# ---------------------------------------------------------------------------
# records and replay
# ---------------------------------------------------------------------------
ENV_YAML = Path(__file__).resolve().parent / "configs" / "rl_env_v10_S0.yaml"  # the env the RL and the evals use


def make_env(rows_path: Path, scenes_root: str, fmt: str) -> Any:
    """The RL / eval env for one format, over the task rows of ``rows_path``, without a renderer."""
    import yaml

    from vagen.envs.active_spatial.env import ActiveSpatialEnv
    from vagen.envs.active_spatial.env_config import ActiveSpatialEnvConfig

    cfg = dict(yaml.safe_load(ENV_YAML.read_text())["envs"][0]["config"])
    cfg.update(jsonl_path=str(rows_path), gs_root=scenes_root, render_backend=None, r1_legacy_success=False,
               prompt_format_example=fmt)
    known = ActiveSpatialEnvConfig.__dataclass_fields__
    return ActiveSpatialEnv(ActiveSpatialEnvConfig(**{k: v for k, v in cfg.items() if k in known}))


def play(env: Any, index: int, answers: Sequence[str], images: Sequence[Any]) -> Dict[str, Any]:
    """One episode with the given answers; ``images[k]`` is what the env gets as its picture at turn k."""
    shown = {"k": 0}
    env._render_image = lambda: images[min(shown["k"], len(images) - 1)]
    obs, _ = env.reset(seed=index)
    out: Dict[str, Any] = {"system": env.system_prompt(), "users": [], "poses": [], "low_info": 0, "collisions": 0,
                           "units": [], "unreadable": 0, "success_at": None, "done_at": None, "reward": 0.0}
    for k, answer in enumerate(answers):
        out["users"].append(obs["obs_str"])
        out["poses"].append(np.asarray(env.view_engine.get_pose(), float).tolist())
        shown["k"] = k + 1
        obs, reward, done, info = env.step(answer)
        turn = (info.get("metrics") or {}).get("turn_metrics") or {}
        out["reward"] += float(reward)
        out["collisions"] += int(turn.get("collision_count", 0) or 0)
        out["low_info"] += k + 1 < len(answers) and bool(info.get("low_info_frame"))
        out["unreadable"] += not turn.get("action_is_valid", True)
        run = info.get("delta_run") or {}
        out["units"].append(run.get("charged"))
        if info.get("success") and out["success_at"] is None:
            out["success_at"] = k
        if done:
            out["done_at"] = k
            break
    out["poses"].append(np.asarray(env.view_engine.get_pose(), float).tolist())
    return out


def problem(ep: Dict[str, Any], n_turns: int, collisions: int) -> Optional[str]:
    """Why an episode may not become (or stay) a demo; None when it may."""
    if ep["unreadable"]:
        return "unreadable_answer"
    if ep["success_at"] is None:
        return "no_success"
    if ep["success_at"] != n_turns - 1 or ep["done_at"] != n_turns - 1:
        return "ends_at_another_turn"
    if ep["collisions"] != collisions:
        return "collisions_differ"
    return None


def answer_of(plan: Dict[str, Any], k: int, fmt: str) -> str:
    move = answer_json(tuple(plan["moves"][k]))
    return move if fmt == "json_delta" else plan["think"][k] + "\n" + move


def open_frames(folder: Path, task_id: str, n: int, fake: bool) -> List[Any]:
    from PIL import Image

    from .pilot import safe_name

    if fake:
        noise = np.random.default_rng(0).integers(0, 255, (256, 256, 3), dtype=np.uint8)
        return [Image.fromarray(noise)] * n
    out = []
    for k in range(n):
        with Image.open(folder / safe_name(f"{task_id}__c{k}")) as im:
            out.append(im.convert("RGB"))
    return out


def _record_scene(job: Tuple[str, str, str, List[Dict[str, Any]], List[Dict[str, Any]], Sequence[str], bool]
                  ) -> List[Dict[str, Any]]:
    from .delta_think import scan
    from .pilot import safe_name

    out, scenes_root, scene_id, rows, plans, formats, fake = job
    folder = Path(out) / "frames" / "plain"
    path = Path(out) / "work" / f"rows_{scene_id}.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    envs = {fmt: make_env(path, scenes_root, fmt) for fmt in formats}
    res = []
    for i, (row, plan) in enumerate(zip(rows, plans)):
        tid, n = plan["task_id"], len(plan["moves"])
        rec: Dict[str, Any] = {"task_id": tid, "scene_id": scene_id, "split": plan["split"],
                               "task_type": plan["task_type"], "turns": n, "why": None, "messages": {}}
        res.append(rec)
        try:
            images = open_frames(folder, tid, n, fake)
        except (OSError, ValueError) as exc:
            rec["why"] = "missing_picture"
            rec["error"] = f"{type(exc).__name__}: {exc}"
            continue
        rec["images"] = [str(folder / safe_name(f"{tid}__c{k}")) for k in range(n)]
        for fmt, env in envs.items():
            answers = [answer_of(plan, k, fmt) for k in range(n)]
            ep = play(env, i, answers, images)
            rec["why"] = problem(ep, n, int(bool(plan["blocked"])))
            far = max(float(np.abs(np.asarray(a) - np.asarray(b)).max())
                      for a, b in zip(ep["poses"], [plan["start"], *plan["poses"]])) if rec["why"] is None else 0.0
            if far > 1e-6:
                rec["why"] = "pose_differs_from_plan"
            if rec["why"] is None and fmt == "json_delta_think":
                found = [f for text in plan["think"] for f in scan(text, str(row["task_description"]))]
                if found:
                    rec["why"], rec["error"] = "text_leak", str(found[:5])
            if rec["why"]:
                break
            rec["low_info"] = ep["low_info"]
            talk = [{"role": "system", "content": ep["system"]}]
            for user, answer in zip(ep["users"], answers):
                talk += [{"role": "user", "content": user}, {"role": "assistant", "content": answer}]
            rec["messages"][fmt] = talk
    return res


def by_scene(rows: Dict[str, Dict[str, Any]], items: Sequence[Dict[str, Any]]) -> Dict[str, Tuple[List[Any], List[Any]]]:
    out: Dict[str, Tuple[List[Any], List[Any]]] = {}
    for it in items:
        r, p = out.setdefault(it["scene_id"], ([], []))
        r.append(rows[it["task_id"]])
        p.append(it)
    return out


def source_rows(source: Path) -> Dict[str, Dict[str, Any]]:
    return {str(r["task_id"]): r for r in read_jsonl(source / "rows.jsonl")}


SPLIT_FILES = {"train": "trajectory_train", "val": "trajectory_val"}


def make_records(out: Path, source: Path, scenes_root: str, train_yaml: Path, workers: int, formats: Sequence[str],
                 fake: bool) -> Dict[str, Any]:
    t0 = time.time()
    (out / "work").mkdir(exist_ok=True)
    plans = read_jsonl(out / "plans.jsonl")
    order = {p["task_id"]: i for i, p in enumerate(plans)}
    scenes = by_scene(source_rows(source), [p for p in plans if p["ok"]])
    jobs = sorted(((str(out), scenes_root, s, r, p, tuple(formats), fake) for s, (r, p) in scenes.items()),
                  key=lambda j: -len(j[3]))
    recs: List[Dict[str, Any]] = []
    with Pool(workers) as pool:
        for k, part in enumerate(pool.imap_unordered(_record_scene, jobs), 1):
            recs += part
            if k % 100 == 0 or k == len(jobs):
                print(f"{time.time() - t0:.0f}s records: scenes {k}/{len(jobs)} episodes {len(recs)} "
                      f"kept {sum(r['why'] is None for r in recs)}", flush=True)
    recs.sort(key=lambda r: order[r["task_id"]])
    kept = [r for r in recs if r["why"] is None]
    for fmt in formats:
        folder = out / f"lf_{fmt}"
        folder.mkdir()
        info = {}
        for split, name in SPLIT_FILES.items():
            part = [r for r in kept if r["split"] == split]
            with open(folder / f"{name}.jsonl", "w", encoding="utf-8") as fh:
                fh.writelines(json.dumps({"messages": r["messages"][fmt], "images": r["images"]}, ensure_ascii=False)
                              + "\n" for r in part)
            (folder / f"{name}.ids.json").write_text(json.dumps([r["task_id"] for r in part]))
            info[name] = {"file_name": f"{name}.jsonl", "formatting": "sharegpt",
                          "columns": {"messages": "messages", "images": "images"},
                          "tags": {"role_tag": "role", "content_tag": "content", "user_tag": "user",
                                   "assistant_tag": "assistant", "system_tag": "system"}}
        (folder / "dataset_info.json").write_text(json.dumps(info, indent=2) + "\n")
        (folder / "train.yaml").write_text(train_yaml.read_text())
    families = sorted({p["task_type"] for p in plans})
    tasks = collections.Counter(p["task_type"] for p in plans)
    good = collections.Counter(r["task_type"] for r in kept)
    words = [len(t.split()) for p in plans if p["ok"] for t in p.get("think", [])]
    report = {"plans": len(plans), "played": len(recs), "kept": len(kept),
              "kept_by_split": dict(collections.Counter(r["split"] for r in kept)),
              "dropped": dict(collections.Counter(r["why"] for r in recs if r["why"])),
              "dropped_examples": [{k: r.get(k) for k in ("task_id", "why", "error")} for r in recs if r["why"]][:20],
              "share_kept_by_family": {f: round(good[f] / tasks[f], 4) for f in families},
              "low_info_turns": sum(r.get("low_info", 0) for r in kept), "think_words": quantiles(words),
              "start_not_free": sum(not p.get("start_free", True) for p in plans),
              "formats": list(formats), "fake_frames": fake, "seconds": round(time.time() - t0, 1)}
    (out / "records_report.json").write_text(json.dumps(report, indent=1))
    return report


def _replay_scene(job: Tuple[str, str, str, List[Dict[str, Any]], List[Dict[str, Any]], str, bool]
                  ) -> List[Dict[str, Any]]:
    from PIL import Image

    out, scenes_root, scene_id, rows, items, fmt, fake = job
    path = Path(out) / "work" / f"replay_{fmt}_{scene_id}.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    env = make_env(path, scenes_root, fmt)
    res = []
    for i, it in enumerate(items):
        talk, why = it["messages"], None
        users = [m["content"] for m in talk if m["role"] == "user"]
        answers = [m["content"] for m in talk if m["role"] == "assistant"]
        images = open_frames(Path("."), it["task_id"], len(users), True) if fake else \
            [Image.open(p).convert("RGB") for p in it["images"]]
        ep = play(env, i, answers, images)
        if len(images) != len(users) or any(u.count("<image>") != 1 for u in users):
            why = "pictures"
        elif ep["system"] != talk[0]["content"]:
            why = "system_prompt"
        elif ep["users"] != users:
            why = "user_turn"
        elif ep["unreadable"] or ep["success_at"] != len(answers) - 1 or ep["done_at"] != len(answers) - 1:
            why = "end"
        elif any(np.abs(np.asarray(a) - np.asarray(b)).max() > 1e-6 for a, b in zip(ep["poses"], it["rendered_at"])):
            why = "picture_pose"
        res.append({"task_id": it["task_id"], "why": why})
    return res


def replay_records(out: Path, source: Path, scenes_root: str, workers: int, formats: Sequence[str], fake: bool
                   ) -> Dict[str, Any]:
    """Reads the finished folders and frames.jsonl only (not the plans)."""
    from .pilot import safe_name

    t0 = time.time()
    rows = source_rows(source)
    pose_of = {safe_name(f["frame_id"]): f["c2w"] for f in read_jsonl(out / "frames.jsonl")}
    report: Dict[str, Any] = {}
    for fmt in formats:
        items = []
        for name in SPLIT_FILES.values():
            ids = json.loads((out / f"lf_{fmt}" / f"{name}.ids.json").read_text())
            recs = read_jsonl(out / f"lf_{fmt}" / f"{name}.jsonl")
            if len(ids) != len(recs):
                raise SystemExit(f"{fmt} {name}: {len(recs)} records, {len(ids)} ids")
            items += [dict(r, task_id=t, scene_id=str(rows[t]["scene_id"]),
                           rendered_at=[pose_of[Path(p).name] for p in r["images"]]) for t, r in zip(ids, recs)]
        jobs = sorted(((str(out), scenes_root, s, r, it, fmt, fake) for s, (r, it) in by_scene(rows, items).items()),
                      key=lambda j: -len(j[3]))
        with Pool(workers) as pool:
            res = [r for part in pool.imap_unordered(_replay_scene, jobs) for r in part]
        report[fmt] = {"records": len(items), "replayed": len(res), "identical": sum(r["why"] is None for r in res),
                       "different": [r for r in res if r["why"]][:20],
                       "different_by": dict(collections.Counter(r["why"] for r in res if r["why"]))}
    report["seconds"] = round(time.time() - t0, 1)
    (out / "replay_report.json").write_text(json.dumps(report, indent=1))
    return report


MIN_TRAIN, MIN_FAMILY_SHARE = 9000, 0.85


def release(records: Dict[str, Any], replayed: Dict[str, Any], formats: Sequence[str]) -> Dict[str, Any]:
    """The conditions of the task book (section 4): every one must hold before anything is trained."""
    conditions = {
        "every_record_replays_and_succeeds_at_its_last_turn": all(
            replayed[f]["records"] == replayed[f]["identical"] == records["kept"] for f in formats),
        "train_demos_at_least_9000": records["kept_by_split"].get("train", 0) >= MIN_TRAIN,
        "every_start_pose_is_free": records["start_not_free"] == 0,
        "every_family_keeps_85_percent": min(records["share_kept_by_family"].values()) >= MIN_FAMILY_SHARE,
        "real_pictures": not records["fake_frames"]}
    return {"conditions": conditions, "released": all(conditions.values())}


FORMATS = ("json_delta", "json_delta_think")


def cmd_records(args: argparse.Namespace) -> None:
    print(json.dumps(make_records(Path(args.out), Path(args.source), args.scenes_root, Path(args.train_yaml),
                                  args.workers, FORMATS, args.fake_frames)))


def cmd_replay(args: argparse.Namespace) -> None:
    out = Path(args.out)
    rep = replay_records(out, Path(args.source), args.scenes_root, args.workers, FORMATS, args.fake_frames)
    rel = release(json.loads((out / "records_report.json").read_text()), rep, FORMATS)
    (out / "release.json").write_text(json.dumps(rel, indent=1))
    print(json.dumps({"replay": rep, **rel}))


def cmd_job(args: argparse.Namespace) -> None:
    out = Path(args.pilot)
    st = json.loads((out / "job_settings.json").read_text())
    common = argparse.Namespace(source=st["source"], out=str(out), scenes_root=st["scenes_root"],
                                workers=int(st["workers"]), per_family=st.get("per_family"), end_frame_share=0.02,
                                train_yaml=st["train_yaml"], fake_frames=False)
    cmd_plan(common)
    t0 = time.time()
    res = render(out, args.gs_root, int(st["renderers"]))
    print(json.dumps({"rendered": len(res["rendered"]), "render_errors": len(res["errors"]),
                      "first_errors": res["errors"][:3], "seconds": round(time.time() - t0, 1)}), flush=True)
    cmd_records(common)
    cmd_replay(common)


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--source", required=True, help="the old sft-records folder (rows.jsonl, sft_trajectories.jsonl)")
    p.add_argument("--out", required=True)
    p.add_argument("--scenes-root", required=True)
    p.add_argument("--workers", type=int, required=True)
    p.add_argument("--per-family", type=int, default=None, help="a trial with this many tasks of each family")
    p.add_argument("--end-frame-share", type=float, default=0.02, help="share of demos whose end pose is rendered too")
    p.set_defaults(fn=cmd_plan)
    for name, fn in (("records", cmd_records), ("replay", cmd_replay)):
        p = sub.add_parser(name)
        p.add_argument("--source", required=True)
        p.add_argument("--out", required=True, help="the folder of plan")
        p.add_argument("--scenes-root", required=True)
        p.add_argument("--workers", type=int, required=True)
        p.add_argument("--fake-frames", action="store_true", help="a trial before the frames are rendered")
        if name == "records":
            p.add_argument("--train-yaml", required=True, help="the SFT recipe put next to the records")
        p.set_defaults(fn=fn)
    p = sub.add_parser("job")
    p.add_argument("--pilot", required=True)
    p.add_argument("--gs-root", required=True, help="the folder of the scenes' .ply files")
    p.set_defaults(fn=cmd_job)
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main(sys.argv[1:])
