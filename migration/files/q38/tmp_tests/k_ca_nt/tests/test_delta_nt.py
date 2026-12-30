"""k_ca_nt: the continuous JSON action in the near-transfer code against the upstream env's own code and texts."""
import json, math, random, sys
from pathlib import Path
import numpy as np
K = Path("/mnt/umm/users/yinbaiqiao/q38/tmp_tests/k_ca_nt/src")
CA = Path("/mnt/umm/users/yinbaiqiao/VAGEN-Lite-q38-ca")
sys.path[:0] = [str(K / "downstream/n"), str(K)]
import n_env as N
import n_episode as E
D = N.active_spatial("delta_action")
P = N.active_spatial("prompt")
assert str(CA) in D.__file__ and str(CA) in P.__file__
LF = Path("/mnt/umm/users/yinbaiqiao/q38/tmp_tests/k_ca/trial4_203510")
EXP = Path("/mnt/umm/users/yinbaiqiao/q38/runs/q38-gbs-rl/s20261019/rl_q38gbs0s1/val_env.yaml")

def env_yaml(tmp, fmt):
    import yaml
    y = yaml.safe_load(EXP.read_text())
    y["envs"][0]["config"]["prompt_format_example"] = fmt
    p = Path(tmp) / f"val_{fmt}.yaml"; p.write_text(yaml.safe_dump(y)); return p

def close(a, b, tol=1e-9): return np.abs(np.asarray(a) - np.asarray(b)).max() < tol

def test_same_displacement_same_pose():
    rng = random.Random(0)
    for _ in range(2000):
        pose = (rng.uniform(-5, 5), rng.uniform(-5, 5), rng.uniform(-7, 7))
        v = (rng.uniform(-2, 2), rng.uniform(-2, 2), rng.uniform(-179, 179))
        assert close(N.c2w_of(N.moved(pose, v)), D.displaced(N.c2w_of(pose), v))

def test_old_actions_are_the_same_moves():
    old = {"move_forward": (.3, 0, 0), "move_backward": (-.3, 0, 0), "move_left": (0, -.3, 0), "move_right": (0, .3, 0),
           "turn_left": (0, 0, 20.), "turn_right": (0, 0, -20.)}
    for a, v in old.items():
        assert close(N.apply_action((1., 2., .7), a), N.moved((1., 2., .7), v)), a

class Fake(N.Scene):
    """The scene without a simulator: walls and a body with an arm, so that turning can hit."""
    def __init__(self, blocks=(), goal=None): self.blocks, self.goal, self.start, self.p, self.log = blocks, goal, (0., 0., 0.), (0., 0., 0.), []
    def set_pose(self, p): self.p = tuple(p); self.log.append(self.p)
    def collision(self):
        x, y, w = self.p
        for hx, hy in ((x, y), (x + .5 * math.cos(w), y + .5 * math.sin(w))):
            for (x0, x1, y0, y1) in self.blocks:
                if x0 < hx < x1 and y0 < hy < y1: return "wall_front"
        return None
    def owner(self, hit): return "wall"
    def render(self, pose=None): return np.zeros((256, 256, 3), np.uint8), None
    def judge(self, item, pose):
        ok = self.goal is not None and all(abs(a - b) < .06 for a, b in zip(pose[:2], self.goal))
        return {"success": ok, "visible": ok, "metric": {"shaping_score": float(ok), "gates": {}}, "lateral": {}}

def test_play_delta():
    s = Fake()
    p, run = s.play_delta((0, 0, 0), (.6, 0, 40.), 5, 12, .3, 20.)
    assert run.charged == 4.0 and not run.truncated and close(p, N.moved((0, 0, 0), (.6, 0, 40.))) and s.p == p
    p, run = s.play_delta((0, 0, 0), (3., 0, 0), 5, 12, .3, 20.)
    assert run.truncated and close(p, (1.5, 0, 0)) and run.charged == 5
    p, run = s.play_delta((0, 0, 0), (3., 0, 0), 5, 2, .3, 20.)
    assert run.limit == "episode" and close(p, (.6, 0, 0))
    s = Fake([(1., 2., -1., 1.)])  # the arm reaches the wall when the base is at 0.5
    p, run = s.play_delta((0, 0, 0), (1.2, 0, 0), 5, 12, .3, 20.)
    assert run.blocked and close(p, (.5, 0, 0), 1e-6) and run.charged == 4.0 and s.p == p
    s = Fake([(-1., 1., .3, 1.)])  # turning in place swings the arm into the wall at asin(.6) = 36.9 degrees
    p, run = s.play_delta((0, 0, 0), (0, 0, 80.), 5, 12, .3, 20.)
    assert run.blocked and 30 <= math.degrees(p[2]) <= 36.9 and p[:2] == (0, 0)
    gaps = [math.degrees(abs(b[2] - a[2])) for a, b in zip(s.log, s.log[1:-1])]
    assert max(gaps) <= 5 + 1e-9
    s.collision_mode = "sphere"
    try: s.play_delta((0, 0, 0), (0, 0, 80.), 5, 12, .3, 20.)
    except ValueError: pass
    else: raise AssertionError

ITEM = {"task_type": "projective_relations", "task_description": "Move so that x."}
def episode(tmp, answers, fmt="json_delta", monkey=None, **scene):
    cfg, entry = E.upstream_config(env_yaml(tmp, fmt))
    said, seen = list(answers), []
    def ask(messages, images, n): seen.append(messages); return said.pop(0) if said else answers[-1]
    s = Fake(**scene)
    return E.run_episode(s, {"item": ITEM, "scene_id": "s", "instance_id": "i"}, ask, cfg, entry, history=True)[0], seen, cfg

def setup_module():
    E.N.box_judge = lambda item, pose: {"metric": {"shaping_score": 0.0}}
    E.N.measurements = lambda item, final: {}

def ans(f, r, y): return "```json\n" + json.dumps({"forward_m": f, "right_m": r, "yaw_deg": y}) + "\n```"

def test_episode_rules(tmp_path):
    r, seen, _ = episode(tmp_path, [ans(.3, 0, 0), ans(.3, 0, 0)], goal=(.6, 0.))
    assert r["success"] and r["turns"] == 2 and r["end"] == "success" and abs(r["units_used"] - 2) < 1e-9 and r["action_format"] == "json_delta"
    r, _, _ = episode(tmp_path, [ans(1.2, 0, 0)], goal=(.6, 0.))  # passes the goal without stopping there
    assert not r["success"] and r["end"] == "steps" and r["turns"] == 3 and abs(r["units_used"] - 12) < 1e-9 and r["steps"] == 12
    r, _, _ = episode(tmp_path, ["<action>move_forward|</action>"])
    assert r["end"] == "invalid" and r["turns"] == 3 and r["invalid_turns"] == 3
    r, seen, _ = episode(tmp_path, [ans(1.2, 0, 0), ans(0, .1, 0)], blocks=[(1., 2., -1., 1.)])
    assert r["blocked"] >= 1 and r["turn_log"][0]["feedback"] == "Only part of the move was executed (forward_m 0.50, right_m 0.00, yaw_deg 0.0): blocked by wall."
    assert r["turn_log"][0]["feedback"] in json.dumps(seen[1])

def test_wrong_format_stops():
    seen = []
    rec = {"turn_log": [{"parse_error": "x", "reply": "<action>move_forward|</action>"}] * 10}
    try:
        for _ in range(6): E.other_format(rec, True, seen)
    except SystemExit: assert len(seen) == 50
    else: raise AssertionError

def test_unknown_format_refused(tmp_path):
    try: cfg, _ = E.upstream_config(env_yaml(tmp_path, "json_dleta")); E.delta_format(cfg)
    except ValueError: pass
    else: raise AssertionError

def test_texts_are_the_demos(tmp_path):
    """System prompt, first turn and later turns read as the SFT demos do (the pose line and the task put in)."""
    import re
    for fmt in ("json_delta", "json_delta_think"):
        cfg, _ = E.upstream_config(env_yaml(tmp_path, fmt))
        n = 0
        for line in list(open(LF / f"lf_{fmt}/trajectory_train.jsonl"))[:80]:
            rec = json.loads(line)
            m = rec.get("messages") or rec.get("conversations")
            role = lambda x: x.get("role") or x.get("from")
            text = lambda x: x.get("content") or x.get("value")
            if role(m[0]) == "system": sys_t, m = text(m[0]), m[1:]
            else: sys_t = rec["system"]
            users = [text(x) for x in m if role(x) in ("user", "human")]
            fam = [f for f in N.FAMILIES if E.system_text(cfg, f) == sys_t]
            assert fam, sys_t[:300]
            pose = re.compile(r"\[tx=[^\]]*\]")
            fb = re.compile(r"Only part of the move was executed[^\n]*|Action executed\.|Action had no effect\.")
            for i, u in enumerate(users):
                if i > 0: task_first = task
                task = re.search(r"(?:Human Instruction|[Tt]ask|Instruction)[^\n]*?: *([^\n]*)", users[0]).group(1)
                mine = E.user_text(cfg, i == 0, (0., 0., 0.), task, (fb.search(u) or [""])[0] if i else "")
                assert pose.sub("P", mine) == pose.sub("P", u), (mine, u)
                n += 1
        assert n > 100
