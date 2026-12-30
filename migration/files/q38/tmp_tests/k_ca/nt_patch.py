"""k_ca_nt (2026-12-28): the near-transfer code with the continuous JSON action.  Edits the copy k_ca_nt/src only."""
import sys
from pathlib import Path

N = Path(sys.argv[1]) / "downstream/n"


def edit(name, pairs):
    p = N / name
    t = p.read_text()
    for a, b in pairs:
        if t.count(a) != 1:
            raise SystemExit(f"{name}: {t.count(a)} matches of {a[:70]!r}")
        t = t.replace(a, b)
    p.write_text(t)


edit("n_env.py", [
    ('MAIN = Path("/mnt/umm/users/yinbaiqiao/VAGEN-Lite")\n',
     '# k_ca_nt copy (2026-12-28): the upstream modules come from the branch with the continuous JSON action; the judges it\n'
     '# loads (canonical_task_metrics, families) are the main checkout\'s, target_visibility only gained reward variants\n'
     'MAIN = Path("/mnt/umm/users/yinbaiqiao/VAGEN-Lite-q38-ca")\n'),
    ('def pose_key(pose, grid: float = 0.05):\n',
     'def moved(pose, values):\n'
     '    """(x, y, yaw) after the displacement (forward_m, right_m, yaw_deg) seen from the pose: delta_action.displaced\n'
     '    on the base\'s plane (k_ca_nt copy)."""\n'
     '    x, y, yaw = pose\n'
     '    f, r, t = values\n'
     '    c, s = math.cos(yaw), math.sin(yaw)\n'
     '    return x + f * c + r * s, y + f * s - r * c, yaw + math.radians(t)\n'
     '\n'
     '\n'
     'def pose_key(pose, grid: float = 0.05):\n'),
    ('    # camera A\n    def _place_camera(self) -> None:\n',
     '    def play_delta(self, pose, values, turn_units: float, units_left: float, unit_m: float, unit_deg: float):\n'
     '        """One continuous move (k_ca_nt copy): (new pose, delta_action.DeltaRun); the simulator is left at the new\n'
     '        pose.  Units, the cut at the limit and the samples (at most 5 cm / 5 degrees apart) are the upstream env\'s\n'
     '        own code; the collision is this environment\'s: the robot\'s body at every sample\'s position and heading,\n'
     '        turning in place included, and the base stops at the last free sample."""\n'
     '        import dataclasses\n'
     '\n'
     '        mode = getattr(self, "collision_mode", "robot")\n'
     '        if mode != "robot":\n'
     '            raise ValueError(f"the continuous move has no collision rule {mode!r}")\n'
     '        run = active_spatial("delta_action").run_delta(values, c2w_of(pose), turn_units, units_left, unit_m, unit_deg)\n'
     '        last, here = (0.0, 0.0, 0.0), tuple(pose)\n'
     '        for i, d in enumerate(run.path):\n'
     '            new = moved(pose, d)\n'
     '            self.set_pose(new)\n'
     '            hit = self.collision()\n'
     '            if hit is not None:\n'
     '                self.set_pose(here)\n'
     '                return here, dataclasses.replace(run, executed=last, blocked=hit, path=run.path[:i])\n'
     '            last, here = d, new\n'
     '        return here, run\n'
     '\n'
     '    # camera A\n    def _place_camera(self) -> None:\n'),
])
edit("n_episode.py", [
    ('def turn_feedback(turn_moves, turn_blocked, moved: bool) -> str:\n',
     'def delta_format(cfg) -> bool:\n'
     '    """Whether the validation config asks for the continuous JSON action (k_ca_nt copy); an unknown format name is\n'
     '    refused by the config itself (env_config checks it against prompt.FORMAT_EXAMPLES)."""\n'
     '    name = _cfg_get(cfg, "prompt_format_example", "placeholder")\n'
     '    if name not in N.active_spatial("prompt").FORMAT_EXAMPLES:\n'
     '        raise ValueError(f"unknown prompt_format_example {name!r}")\n'
     '    return N.active_spatial("delta_action").is_delta_format(name)\n'
     '\n'
     '\n'
     'def other_format(rec: dict, delta: bool, seen: list, least: int = 50) -> None:\n'
     '    """Stops the run (SystemExit, no silent zero) when most of the first answers are unreadable and written in the\n'
     '    other action format: the format switch did not match the weights (k_ca_nt copy)."""\n'
     '    marker = "<action>" if delta else "forward_m"\n'
     '    for t in rec.get("turn_log") or []:\n'
     '        seen.append(bool(t.get("parse_error")) and marker in (t.get("reply") or ""))\n'
     '    if len(seen) >= least and sum(seen) > 0.5 * len(seen):\n'
     '        raise SystemExit(f"{sum(seen)} of {len(seen)} answers are unreadable and in the other action format")\n'
     '\n'
     '\n'
     'def turn_feedback(turn_moves, turn_blocked, moved: bool) -> str:\n'),
    ('    best_shaping = shaping(N.box_judge(item, pose))\n    for t in range(max_turns):\n',
     '    best_shaping = shaping(N.box_judge(item, pose))\n'
     '    delta, units = delta_format(cfg), 0.0\n'
     '    for t in range(max_turns):\n'),
    ('        actions, err = parse(reply, cfg, allowed)\n',
     '        values = None\n'
     '        if delta:\n'
     '            D = N.active_spatial("delta_action")\n'
     '            answer = D.parse_answer(reply)\n'
     '            values, err = answer["delta"], answer["parse_error"]\n'
     '            actions = [] if values is None else [D.canonical(values)]\n'
     '        else:\n'
     '            actions, err = parse(reply, cfg, allowed)\n'),
    ('        invalid = 0\n        moves, blocked, start_pose = [], [], pose\n',
     '        invalid = 0\n'
     '        if delta:  # one move, judged where it ends; the rules of env._play_delta_turn\n'
     '            pose, run = scene.play_delta(pose, values, float(cfg.max_actions_per_step), budget - units,\n'
     '                                         float(cfg.step_translation), float(cfg.step_rotation_deg))\n'
     '            units += run.charged\n'
     '            used_up = units >= budget - 1e-6\n'
     '            steps = budget if used_up else min(budget - 1, int(-(-(units - 1e-6) // 1)))\n'
     '            by = "" if run.blocked is None else f"blocked by {scene.owner(run.blocked)}"\n'
     '            blocked_n += run.blocked is not None\n'
     '            j = scene.judge(item, pose)\n'
     '            best_shaping = max(best_shaping, shaping(j))\n'
     '            success = bool(j["success"])\n'
     '            fb = D.delta_feedback(run, by)\n'
     '            rec.update(executed=actions, blocked=[(actions[0], by)] if by else [], pose_after=list(pose), feedback=fb,\n'
     '                       delta_run=dict(run.as_dict(), units_used=round(units, 6)))\n'
     '            turns.append(rec)\n'
     '            if success or used_up:\n'
     '                end = "success" if success else "steps"\n'
     '                break\n'
     '            continue\n'
     '        moves, blocked, start_pose = [], [], pose\n'),
    ('    out = {"instance_id": inst_id(inst), "scene_id": inst["scene_id"], "task_type": item["task_type"],\n'
     '           "success": success,',
     '    out = {"instance_id": inst_id(inst), "scene_id": inst["scene_id"], "task_type": item["task_type"],\n'
     '           "action_format": str(_cfg_get(cfg, "prompt_format_example", "placeholder")),\n'
     '           **({"units_used": round(units, 6)} if delta else {}),\n'
     '           "success": success,'),
    ('    print(f"[n_episode] {len(todo)} episodes, prompt from {args.val_env}, history {\'on\' if args.history else \'off\'}",\n'
     '          flush=True)\n',
     '    delta, seen = delta_format(_W["cfg"]), []\n'
     '    print(f"[n_episode] {len(todo)} episodes, prompt from {args.val_env}, history {\'on\' if args.history else \'off\'}, "\n'
     '          f"action format {_cfg_get(_W[\'cfg\'], \'prompt_format_example\', \'placeholder\')}", flush=True)\n'),
    ('            f.write(json.dumps(rec, default=str) + "\\n")\n            f.flush()\n            print(f"[n_episode]',
     '            f.write(json.dumps(rec, default=str) + "\\n")\n            f.flush()\n            other_format(rec, delta, seen)\n'
     '            print(f"[n_episode]'),
])
print("patched")
