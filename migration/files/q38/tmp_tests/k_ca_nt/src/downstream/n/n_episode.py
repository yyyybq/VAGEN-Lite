#!/usr/bin/env python3
"""N series: episodes of the upstream task in RoboCasa with a VLM answering over a socket (smoke part 2: B on the 20
left / right instances; N1 later).  Run with the simulator Python; the model runs in downstream/n/n_policy_server.py.

    python downstream/n/n_episode.py --instances GEN/instances.jsonl [...] --port 5800 --out OUT [--workers 4] [--limit 20]

The conversation is the main line's validation one (exps/.../interiorgs_v10_train_r11p_20261017/rl_ps0/val_env.yaml,
the RL env RS and RD were trained with), built with the upstream functions loaded by path:
  * system prompt: prompt.system_prompt(**ActiveSpatialEnvConfig(<val config>).system_prompt_arguments(task type));
  * each turn one user message: init_observation_template (first turn) or action_template (with the feedback), the
    image placeholder, "Current camera pose: " + format_pose6_deg(c2w_extrinsic_to_se3(c2w), normalize_zero), the
    task, then format_prompt["no_think"] (the example only on the first turn);
  * history_window_size 1: the model sees the system prompt and the current user message only.  (Corrected
    2026-11-05: this is not the RL models' training input.  RS, RD and the Qwen3 pair were trained with GRPO and
    concat_multi_turn, one sequence per episode, so every call saw all earlier turns, as in SFT.  The main-line
    evaluation's --no-history input is the one here: N3 tier a without history, N3_NOHIST_20261105.md.)
  * --history (the user's task book of 2026-11-06, tier g): every call also carries the episode's earlier turns, as
    the main line's evaluation does by default (data_gen/interiorgs_v10/evaluation.py chat_messages, --history): the
    system prompt, then each earlier turn's user message (its frame where "<image>" stands) and the model's reply as
    it came back (an unreadable one too), then the current user message; the images go with them in order.  The
    user messages are built as above, so each carries the feedback of the turn before, as the env's observation does;
  * a reply is read like the env's strict parser (utils.parse_free_think, parse_actions, check_actions against the
    strafe actions; at most 5 actions); an unreadable reply executes nothing and 3 in a row end the episode;
  * the actions run one by one; a blocked one stays (feedback "<k> of <n> actions executed; blocked: <action>
    (blocked by <thing>)." via the upstream collision_feedback); after every executed action the success rule is
    checked (n_env.Scene.judge) and the episode ends on success; at most max_episode_steps (12) primitive actions
    and 12 turns.
OUT/episodes.jsonl gets one line per episode (success, turns, primitive steps, blocked and invalid counts, the poses,
every reply and its actions, the judge at the end); OUT/frames/<scene>.png the camera-A frame of every turn.
N1 (the user's decision 3 of 2026-10-31): any of the six task types (n_env.Scene.judge with the item's own rule), the
instances of n_gen.py collect (GEN/instances_eval.jsonl, one per line, keyed by instance_id) as well as the smoke's
part files; each episode renders camera A with or without the robot as its instance was made (hide_robot), and also
records the highest upstream shaping score reached (the box judge's, after the start and every executed action) and
the numbers behind the gates at the end.
Each episode runs in its own process forked from the main one (which has the simulator modules imported already):
it writes its record to OUT/rows/<instance>.json and leaves with os._exit, never closing the environment, since
RoboCasa's env.close() and the finalizers that free the same OSMesa context can hang for good (the closed-loop
evaluation saw it, and N1's trial generation in 6 of 12 scenes).  An episode past --timeout seconds (default 900) is
killed and recorded as an error.
"""
from __future__ import annotations

import argparse
import base64
import dataclasses
import io
import json
import multiprocessing as mp
import os
import socket
import struct
import sys
import time
from collections import deque
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import n_env as N  # noqa: E402

VAL_ENV = N.MAIN / "exps/vagen_active_spatial/interiorgs_v10_train_r11p_20261017/rl_ps0/val_env.yaml"
# The Qwen3 models' own: the main line's Qwen3 RL chain (RS = rl_q3s0, RD = rl_q3d; both the same prompt).  Its prompt
# differs from VAL_ENV's in one place, prompt_format_example: action_names (the first turn's format example names real
# actions); the other differences are reward shaping, which an evaluation does not use.  --val-env picks it (N1).
VAL_ENV_QWEN3 = Path("/mnt/umm/users/yinbaiqiao/models_runs/chains/m_qwen3vl8b_formal_rl_20261026/rl_q3d/val_env.yaml")


# --------------------------------------------------------------------------------------- the upstream text
def upstream_config(path: Path = VAL_ENV):
    """(ActiveSpatialEnvConfig with the validation config's fields, the env entry of the yaml)."""
    import yaml

    ec = N.active_spatial("env_config")
    entry = yaml.safe_load(Path(path).read_text())["envs"][0]
    names = {f.name for f in dataclasses.fields(ec.ActiveSpatialEnvConfig)}
    cfg = ec.ActiveSpatialEnvConfig(**{k: v for k, v in entry["config"].items() if k in names})
    return cfg, entry


def system_text(cfg, task_type: str) -> str:
    return N.active_spatial("prompt").system_prompt(**cfg.system_prompt_arguments(task_type))


def user_text(cfg, first: bool, pose, task_prompt: str, feedback: str = "") -> str:
    prompt, utils = N.active_spatial("prompt"), N.active_spatial("utils")
    pose_str = utils.format_pose6_deg(utils.c2w_extrinsic_to_se3(N.c2w_of(pose)),
                                      normalize_zero=bool(cfg.get("pose_normalize_negative_zero", False)))
    obs = f"<image>\nCurrent camera pose: {pose_str}"
    if first:
        text = prompt.init_observation_template(observation=obs, task_prompt=task_prompt, spatial_prior="")
    else:
        text = prompt.action_template(observation=obs, env_feedback=feedback or "Action executed.",
                                      task_prompt=task_prompt)
    fmt = prompt.format_prompt[cfg.prompt_format]
    return text + "\n" + fmt(max_actions_per_step=cfg.max_actions_per_step, action_sep=cfg.action_sep,
                             add_example=first, format_example=cfg.get("prompt_format_example", "placeholder"))


def allowed_actions(cfg) -> set:
    """The action names the env accepts: its action_space preset, without "done" when the config has
    enable_explicit_done false (env.py drops it the same way, so "done" reads as an unknown action name and the turn
    is invalid).  Fixed 2026-11-06: tier gd's Q3RS once replied "done", which this list then let through and
    n_env.apply_action could not play (ValueError: done, an error row); both evaluation configs set it false."""
    utils = N.active_spatial("utils")
    allowed = set(utils.ACTION_SPACE_PRESETS[cfg.action_space])
    if not _cfg_get(cfg, "enable_explicit_done", True):
        allowed.discard("done")
    return allowed


def _cfg_get(cfg, key: str, default):
    try:
        return cfg.get(key, default)
    except AttributeError:
        return getattr(cfg, key, default)


def parse(text: str, cfg, allowed: set):
    """(actions, error) as the env's strict reading: <action>a|b|</action>, known names only, at most 5."""
    utils = N.active_spatial("utils")
    ft = utils.parse_free_think(text or "")
    if not ft["ok"]:
        return [], "missing_action_tag"
    ok, parsed = utils.parse_actions(ft["actions_blob"], sep=cfg.action_sep)
    if not ok:
        return [], "malformed_action_body"
    if not utils.check_actions(parsed, allowed=allowed):
        return [], "unknown_action_name"
    return [a.name for a in parsed[:cfg.max_actions_per_step]], ""


def delta_format(cfg) -> bool:
    """Whether the validation config asks for the continuous JSON action (k_ca_nt copy); an unknown format name is
    refused by the config itself (env_config checks it against prompt.FORMAT_EXAMPLES)."""
    name = _cfg_get(cfg, "prompt_format_example", "placeholder")
    if name not in N.active_spatial("prompt").FORMAT_EXAMPLES:
        raise ValueError(f"unknown prompt_format_example {name!r}")
    return N.active_spatial("delta_action").is_delta_format(name)


def other_format(rec: dict, delta: bool, seen: list, least: int = 50) -> None:
    """Stops the run (SystemExit, no silent zero) when most of the first answers are unreadable and written in the
    other action format: the format switch did not match the weights (k_ca_nt copy)."""
    marker = "<action>" if delta else "forward_m"
    for t in rec.get("turn_log") or []:
        seen.append(bool(t.get("parse_error")) and marker in (t.get("reply") or ""))
    if len(seen) >= least and sum(seen) > 0.5 * len(seen):
        raise SystemExit(f"{sum(seen)} of {len(seen)} answers are unreadable and in the other action format")


def turn_feedback(turn_moves, turn_blocked, moved: bool) -> str:
    """The env's feedback (collision_feedback_detail on): blocked moves listed, else executed / no effect."""
    if turn_blocked:
        return (f"{len(turn_moves) - len(turn_blocked)} of {len(turn_moves)} actions executed; blocked: "
                + "; ".join(f"{a} ({t})" for a, t in turn_blocked) + ".")
    return "Action executed." if moved else "Action had no effect."


def chat(system: str, user: str):
    """Chat-template messages with the image placeholder turned into an image part."""
    parts = []
    for k, piece in enumerate(user.split("<image>")):
        if k:
            parts.append({"type": "image"})
        if piece:
            parts.append({"type": "text", "text": piece})
    return [{"role": "system", "content": [{"type": "text", "text": system}]}, {"role": "user", "content": parts}]


def chat_history(system: str, earlier, user: str):
    """--history: the system prompt, every earlier (user message, reply) of the episode, then the current user
    message; a reply is plain assistant text, as the main line's evaluation passes it."""
    head, current = chat(system, user)
    middle = []
    for u, reply in earlier:
        middle += [chat(system, u)[1], {"role": "assistant", "content": reply}]
    return [head, *middle, current]


# ------------------------------------------------------------------------------------------- the socket
def send_msg(sock, obj) -> None:
    data = json.dumps(obj).encode()
    sock.sendall(struct.pack(">I", len(data)) + data)


def recv_msg(sock):
    head = b""
    while len(head) < 4:
        chunk = sock.recv(4 - len(head))
        if not chunk:
            raise ConnectionError("closed")
        head += chunk
    n = struct.unpack(">I", head)[0]
    buf = b""
    while len(buf) < n:
        chunk = sock.recv(min(1 << 20, n - len(buf)))
        if not chunk:
            raise ConnectionError("closed")
        buf += chunk
    return json.loads(buf)


def png_b64(arr) -> str:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def asker(port: int, host: str = "127.0.0.1"):
    def ask(messages, images, max_new_tokens: int):
        with socket.create_connection((host, port), timeout=600) as s:
            send_msg(s, {"messages": messages, "images": [png_b64(i) for i in images], "max_new_tokens": max_new_tokens})
            ans = recv_msg(s)
        ask.prompt_tokens = ans.get("prompt_tokens")  # the server's count of the last prompt (None from older ones)
        ask.error = ans.get("error")  # the server's exception text when it failed (its reply is then "")
        return ans["reply"]
    ask.prompt_tokens = None
    ask.error = None
    return ask


# ------------------------------------------------------------------------------------------- an episode
def shaping(j: dict) -> float:
    m = j["metric"]
    return float(m.get("shaping_score", m.get("score")) or 0.0)


def run_episode(scene, inst: dict, ask, cfg, entry: dict, history: bool = False) -> dict:
    """One episode (see the module text); returns its record and the frames of every turn.  history: --history."""
    item = inst["item"]
    allowed = allowed_actions(cfg)
    system = system_text(cfg, item["task_type"])
    max_turns = int(entry.get("max_turns", 12))
    budget = int(cfg.max_episode_steps)
    per_turn = int(entry.get("response_length_per_turn", 384))
    pose = tuple(scene.start)
    fb, invalid, steps, success, blocked_n = "", 0, 0, False, 0
    turns, frames, end = [], [], "turns"
    earlier = []
    best_shaping = shaping(N.box_judge(item, pose))
    delta, units = delta_format(cfg), 0.0
    for t in range(max_turns):
        img, _ = scene.render(pose)
        frames.append(img)
        user = user_text(cfg, t == 0, pose, item["task_description"], fb)
        if history:
            reply = ask(chat_history(system, earlier, user), list(frames), per_turn)
        else:
            reply = ask(chat(system, user), [img], per_turn)
        if getattr(ask, "error", None):  # a server failure (out of memory on a long history, say) is not the
            # model's answer: the episode ends as an error row, which run_n3.sh moves aside and plays again (11-06)
            raise RuntimeError(f"server error at turn {t + 1}: {ask.error}")
        if history:
            earlier.append((user, reply))
        values = None
        if delta:
            D = N.active_spatial("delta_action")
            answer = D.parse_answer(reply)
            values, err = answer["delta"], answer["parse_error"]
            actions = [] if values is None else [D.canonical(values)]
        else:
            actions, err = parse(reply, cfg, allowed)
        rec = {"turn": t + 1, "reply": reply, "actions": actions, "parse_error": err, "pose_before": list(pose),
               "prompt_tokens": getattr(ask, "prompt_tokens", None)}
        if not actions:
            invalid += 1
            fb = "Action had no effect."
            turns.append(rec)
            if invalid >= cfg.max_consecutive_invalid_actions:
                end = "invalid"
                break
            continue
        invalid = 0
        if delta:  # one move, judged where it ends; the rules of env._play_delta_turn
            pose, run = scene.play_delta(pose, values, float(cfg.max_actions_per_step), budget - units,
                                         float(cfg.step_translation), float(cfg.step_rotation_deg))
            units += run.charged
            used_up = units >= budget - 1e-6
            steps = budget if used_up else min(budget - 1, int(-(-(units - 1e-6) // 1)))
            by = "" if run.blocked is None else f"blocked by {scene.owner(run.blocked)}"
            blocked_n += run.blocked is not None
            j = scene.judge(item, pose)
            best_shaping = max(best_shaping, shaping(j))
            success = bool(j["success"])
            fb = D.delta_feedback(run, by)
            rec.update(executed=actions, blocked=[(actions[0], by)] if by else [], pose_after=list(pose), feedback=fb,
                       delta_run=dict(run.as_dict(), units_used=round(units, 6)))
            turns.append(rec)
            if success or used_up:
                end = "success" if success else "steps"
                break
            continue
        moves, blocked, start_pose = [], [], pose
        declared_done = False
        for a in actions:
            if a == "done":  # only reachable when the config enables it (allowed_actions); the env ends there
                declared_done = True
                break
            new, hit = scene.try_action(pose, a)
            moves.append(a)
            steps += 1
            if hit is not None:
                blocked.append((a, f"blocked by {scene.owner(hit)}"))
                blocked_n += 1
            else:
                pose = new
                j = scene.judge(item, pose)
                best_shaping = max(best_shaping, shaping(j))
                if j["success"]:
                    success = True
                    break
            if steps >= budget:
                break
        fb = turn_feedback(moves, blocked, pose != start_pose)
        rec.update(executed=moves, blocked=blocked, pose_after=list(pose), feedback=fb)
        turns.append(rec)
        if success:
            end = "success"
            break
        if declared_done:
            end = "done"
            break
        if steps >= budget:
            end = "steps"
            break
    final = scene.judge(item, pose)
    meas = {k: (list(v) if isinstance(v, tuple) else v) for k, v in N.measurements(item, final).items()}
    out = {"instance_id": inst_id(inst), "scene_id": inst["scene_id"], "task_type": item["task_type"],
           "action_format": str(_cfg_get(cfg, "prompt_format_example", "placeholder")),
           **({"units_used": round(units, 6)} if delta else {}),
           "success": success, "end": end, "turns": len(turns), "steps": steps,
           "blocked": blocked_n, "invalid_turns": sum(1 for r in turns if not r["actions"]),
           "max_shaping_score": best_shaping, "final_pose": list(pose),
           "final_judge": {"success": final["success"], "visible": final["visible"],
                           "gates": final["metric"].get("gates"), "measurements": meas,
                           "shaping_score": shaping(final),
                           "margin": final["metric"].get("relation_margin_px"),
                           "lateral_deg": final["lateral"].get("angle_deg")},
           "turn_log": turns}
    original = (inst.get("d3") or {}).get("original_item")
    if original:  # D3 (a) axis (d3_gen.py): does the end pose meet the original question (a wrong-target end)?
        oj = scene.judge(original, pose)
        out["final_judge_original"] = {"success": oj["success"], "gates": oj["metric"].get("gates"),
                                       "shaping_score": shaping(oj)}
    return out, frames


def inst_id(inst: dict) -> str:
    """N1 instances have their own id (several task types per scene); the smoke's had one per scene."""
    return str(inst.get("instance_id") or inst["scene_id"])


def strip_image(frames, size: int = 128):
    from PIL import Image

    sheet = Image.new("RGB", (size * len(frames), size), (255, 255, 255))
    for i, f in enumerate(frames):
        sheet.paste(Image.fromarray(f).resize((size, size)), (i * size, 0))
    return sheet


_W = {}
EPISODE_TIMEOUT = 900.0


def _init(port: int, val_env: Path = VAL_ENV, history: bool = False):
    """In the main process, before any episode is forked: the counter-region fix, the model client, the upstream
    config (val_env), and the simulator modules imported once (the forked episodes start with them)."""
    from downstream.eval import closed_loop

    closed_loop.stable_counter_regions()
    _W["ask"] = asker(port)
    _W["history"] = bool(history)
    _W["cfg"], _W["entry"] = upstream_config(Path(val_env))
    import gymnasium  # noqa: F401
    import mujoco  # noqa: F401
    import robocasa.wrappers.gym_wrapper  # noqa: F401

    import x0_qa  # noqa: F401


def _one(job):
    """One episode in this process (the environment is left open: see the module text)."""
    inst, out = job
    t0 = time.time()
    try:
        scene = N.Scene(inst["task"], inst["seed"], hide_robot=bool(inst.get("hide_robot", False)))
        rec, frames = run_episode(scene, inst, _W["ask"], _W["cfg"], _W["entry"], history=_W.get("history", False))
        (Path(out) / "frames").mkdir(parents=True, exist_ok=True)
        strip_image(frames).save(Path(out) / "frames" / f"{inst_id(inst)}.png")
    except Exception as exc:
        import traceback

        rec = {"instance_id": inst_id(inst), "scene_id": inst.get("scene_id"), "task_type": inst.get("task_type"),
               "error": f"{type(exc).__name__}: {exc}"[:400], "traceback": traceback.format_exc()[-1500:]}
    rec["seconds"] = round(time.time() - t0, 1)
    return rec


def row_file(out, inst) -> Path:
    return Path(out) / "rows" / f"{inst_id(inst)}.json"


def _episode_process(inst, out, run=None) -> None:
    """The forked child: one episode, its record written to OUT/rows/<instance>.json, then os._exit (no close, no
    finalizers)."""
    code = 1
    try:
        rec = (run or _one)((inst, out))
        path = row_file(out, inst)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec, default=str) + "\n")
        os.replace(tmp, path)
        code = 0
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)


def run_all(todo, out, workers: int, timeout: float = EPISODE_TIMEOUT, run=None, poll: float = 0.5):
    """Each instance's episode in its own forked process, at most `workers` at once; yields every record as it is
    done.  A process past `timeout` seconds is killed; an episode without a record (killed, or its process died) gets
    an error record."""
    ctx = mp.get_context("fork")
    queue, running = deque(todo), {}
    while queue or running:
        while queue and len(running) < workers:
            inst = queue.popleft()
            p = ctx.Process(target=_episode_process, args=(inst, str(out), run))
            p.start()
            running[inst_id(inst)] = (inst, p, time.time())
        for iid, (inst, p, t0) in list(running.items()):
            late = time.time() - t0 > timeout
            if p.is_alive() and not late:
                continue
            if p.is_alive():
                p.kill()
            p.join()
            path = row_file(out, inst)
            if path.is_file():
                rec = json.loads(path.read_text())
                path.unlink()
            else:
                why = f"killed after {timeout:.0f} s" if late else f"its process ended with code {p.exitcode}"
                rec = {"instance_id": iid, "scene_id": inst.get("scene_id"), "task_type": inst.get("task_type"),
                       "error": f"no record: {why}", "seconds": round(time.time() - t0, 1)}
            del running[iid]
            yield rec
        if running:
            time.sleep(poll)


def load_instances(paths, limit: int):
    """The smoke's part files ({"task", "seed", "hide_robot", "instance": {...}} per scene) or N1's
    instances_eval.jsonl (one instance per line, with instance_id, task, seed, hide_robot)."""
    out = []
    for p in paths:
        for line in Path(p).read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("instance_id") and r.get("item"):
                    out.append(r)
                elif r.get("instance"):
                    out.append(dict(r["instance"], task=r["task"], seed=r["seed"],
                                    hide_robot=bool(r.get("hide_robot", False))))
    return out[:limit] if limit else out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instances", nargs="+", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--timeout", type=float, default=EPISODE_TIMEOUT, help="seconds an episode may take")
    ap.add_argument("--val-env", type=Path, default=VAL_ENV,
                    help=f"the main line's validation config whose prompt the model sees (Qwen3 models: {VAL_ENV_QWEN3})")
    ap.add_argument("--history", action="store_true",
                    help="every call carries the episode's earlier turns (the main line's evaluation default)")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    done = set()
    if (out / "episodes.jsonl").is_file():
        done = {inst_id(json.loads(x)) for x in (out / "episodes.jsonl").read_text().splitlines() if x.strip()}
    todo = [i for i in load_instances(args.instances, args.limit) if inst_id(i) not in done]
    _init(args.port, args.val_env, args.history)
    delta, seen = delta_format(_W["cfg"]), []
    print(f"[n_episode] {len(todo)} episodes, prompt from {args.val_env}, history {'on' if args.history else 'off'}, "
          f"action format {_cfg_get(_W['cfg'], 'prompt_format_example', 'placeholder')}", flush=True)
    with open(out / "episodes.jsonl", "a") as f:
        for rec in run_all(todo, out, args.workers, args.timeout):
            f.write(json.dumps(rec, default=str) + "\n")
            f.flush()
            other_format(rec, delta, seen)
            print(f"[n_episode] {rec.get('instance_id')}: success={rec.get('success')} turns={rec.get('turns')} "
                  f"({rec.get('seconds')} s) {rec.get('error', '')}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
