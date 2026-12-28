"""The continuous action (2026-12-28, vagen/envs/active_spatial/delta_action.py): reading an answer, the arc, the unit
limits, the collision stop, and the switch (prompt_format_example json_delta / json_delta_think) through the prompt,
the env config, the evaluation and the chain."""

import math
import unittest
from types import SimpleNamespace

import numpy as np

from data_gen.interiorgs_v10 import evaluation as E
from data_gen.interiorgs_v10 import release as R
from data_gen.interiorgs_v10 import train_chain as TC
from data_gen.interiorgs_v10 import training_prep as TP
from vagen.envs.active_spatial import delta_action as D
from vagen.envs.active_spatial import prompt as P
from vagen.envs.active_spatial.env_config import ActiveSpatialEnvConfig
from vagen.envs.active_spatial.utils import ViewManipulator

S0 = dict(step_translation=0.3, step_rotation_deg=20.0, action_space="strafe", enable_explicit_done=False,
          max_actions_per_step=5, format_reward=0.0, invalid_format_penalty=-0.1, success_reward=5.0,
          reward_text="actual")
ENV = dict(prompt_format="no_think", step_translation=0.3, step_rotation_deg=20.0, action_space="strafe",
           enable_explicit_done=False, max_actions_per_step=5, max_episode_steps=12, format_reward=0.0,
           invalid_format_penalty=-0.1, success_reward=5.0, prompt_reward_text="actual", max_consecutive_collisions=0)


def fence(body):
    return "```json\n" + body + "\n```"


def camera(yaw_deg=0.0, position=(0.0, 0.0, 1.5)):
    """A level camera (OpenCV axes) looking along +x turned left by yaw_deg about the world's up axis."""
    a = math.radians(yaw_deg)
    out = np.eye(4)
    out[:3, 2] = (math.cos(a), math.sin(a), 0.0)  # forward
    out[:3, 0] = (math.sin(a), -math.cos(a), 0.0)  # right
    out[:3, 1] = (0.0, 0.0, -1.0)  # down
    out[:3, 3] = position
    return out


def heading(c2w):
    return math.degrees(math.atan2(c2w[1, 2], c2w[0, 2]))


class ParseTest(unittest.TestCase):
    def good(self, text, values, missing=False):
        r = D.parse_answer(text)
        self.assertEqual(r["delta"], values, text)
        self.assertEqual(r["delta_missing_key"], missing)
        self.assertEqual(len(r["actions"]), 1)
        self.assertTrue(r["format_correct"])
        self.assertEqual(r["parse_error"], "")
        self.assertEqual(D.values_of(r["actions"][0]), tuple(round(v, 4) for v in values))

    def bad(self, text, error):
        r = D.parse_answer(text)
        self.assertIsNone(r["delta"], text)
        self.assertEqual((r["actions"], r["format_correct"], r["strict_parse_success"]), ([], False, False), text)
        self.assertEqual(r["parse_error"], error, text)

    def test_read(self):
        self.good(fence('{"forward_m": 0.47, "right_m": -0.12, "yaw_deg": 33}'), (0.47, -0.12, 33.0))
        self.good("I see a chair.\n" + fence('{"forward_m": 0.471234, "right_m": 0, "yaw_deg": 7.25}') + "\n",
                  (0.471234, 0.0, 7.25))
        self.good('```json{"yaw_deg": -90, "forward_m": 1e-1, "right_m": 0}```', (0.1, 0.0, -90.0))
        self.good(fence('{"yaw_deg": 12}'), (0.0, 0.0, 12.0), missing=True)
        # only the first fence is read
        two = fence('{"forward_m": 1, "right_m": 0, "yaw_deg": 0}') + "\n" + fence('{"forward_m": 2}')
        self.good(two, (1.0, 0.0, 0.0))
        self.assertTrue(D.parse_answer(two)["multiple_action_tag"])
        self.bad(fence("nonsense") + fence('{"forward_m": 2, "right_m": 0, "yaw_deg": 0}'), "bad_json")

    def test_unreadable(self):
        body = '{"forward_m": 0.4, "right_m": 0, "yaw_deg": 0}'
        self.bad("", "missing_json_fence")
        self.bad(body, "missing_json_fence")  # bare JSON
        self.bad("```\n" + body + "\n```", "missing_json_fence")
        self.bad("```jsonc\n" + body + "\n```", "missing_json_fence")
        self.bad("<action>move_forward|</action>", "missing_json_fence")
        self.bad("```json\n" + body, "unclosed_json_fence")
        self.bad(fence(""), "empty_json")
        self.bad(fence("[0.4, 0, 0]"), "not_an_object")
        self.bad(fence("0.4"), "not_an_object")
        self.bad(fence('{"forward_m": 0.4, "up_m": 1}'), "unknown_key")
        self.bad(fence('{"forward": 0.4}'), "unknown_key")
        self.bad(fence('{"forward_m": 0.4, "forward_m": 0.5}'), "duplicate_key")
        for v in ('"0.4"', "true", "null", "NaN", "Infinity", "-Infinity", "1e999", "[1]", "1" + "0" * 400):
            self.bad(fence('{"forward_m": %s, "right_m": 0, "yaw_deg": 0}' % v), "not_a_number")
        self.bad(fence('{"forward_m": 0, "right_m": 0.0, "yaw_deg": -0.0}'), "all_zero")
        self.bad(fence("{}"), "all_zero")
        self.bad(fence('{"forward_m": .4}'), "bad_json")
        self.bad(fence("{'forward_m': 0.4}"), "bad_json")
        self.bad(fence('{"forward_m": 0.4,}'), "bad_json")
        self.assertTrue(D.parse_answer("```json\n" + body)["truncated_before_action"])
        self.assertTrue(D.parse_answer(body)["missing_action_tag"])

    def test_tool_call_as_before(self):
        r = D.parse_answer("<tool_call>" + fence('{"forward_m": 1, "right_m": 0, "yaw_deg": 0}') + "</tool_call>")
        self.assertEqual((len(r["actions"]), r["format_correct"], r["parse_error"]), (1, False, "tool_call_protocol"))

    def test_written_answer_reads_back(self):
        for v, want in (((0.474, -0.121, 33.4), (0.47, -0.12, 33.0)), ((-0.001, 1.5, -7.0), (0.0, 1.5, -7.0))):
            text = D.answer_json(v)
            self.assertNotIn("-0,", text)
            self.good(text, want)
        self.assertEqual(D.answer_json((0.5, -0.1, 20)),
                         '```json\n{"forward_m": 0.5, "right_m": -0.1, "yaw_deg": 20}\n```')


class ArcTest(unittest.TestCase):
    def test_end_is_the_request_and_the_speed_is_constant(self):
        for v in ((1.0, 0.0, 0.0), (0.0, 0.0, 77.0), (0.6, -0.4, 90.0), (-0.3, 0.2, -170.0), (0.5, 0.0, 180.0),
                  (0.4, 0.1, 1e-9)):
            arc = D.Arc(v)
            self.assertEqual(arc.at(1.0), v)
            self.assertEqual(arc.at(0.0), (0.0, 0.0, 0.0))
            np.testing.assert_allclose(arc.at(1.0 - 1e-12), v, atol=1e-6)
            pts = np.array([arc.at(i / 1000.0) for i in range(1001)])
            steps = np.hypot(*np.diff(pts[:, :2], axis=0).T)
            np.testing.assert_allclose(steps, steps[0], atol=1e-9)
            np.testing.assert_allclose(steps.sum(), arc.length, atol=1e-5)
            np.testing.assert_allclose(np.diff(pts[:, 2]), v[2] / 1000.0, atol=1e-9)

    def test_quarter_circle(self):
        # turning 90 degrees left while going to (1, -1): a quarter circle of radius 1 about (0, left 1)
        arc = D.Arc((1.0, -1.0, 90.0))
        self.assertAlmostEqual(arc.length, math.pi / 2)
        f, r, y = arc.at(0.5)
        self.assertAlmostEqual(f, math.sin(math.pi / 4))
        self.assertAlmostEqual(-r, 1.0 - math.cos(math.pi / 4))
        self.assertAlmostEqual(y, 45.0)

    def test_displaced_signs_match_the_old_actions(self):
        start = camera(30.0, (1.0, 2.0, 1.5))
        for name, v in (("move_forward", (0.3, 0, 0)), ("move_backward", (-0.3, 0, 0)), ("move_right", (0, 0.3, 0)),
                        ("move_left", (0, -0.3, 0)), ("turn_left", (0, 0, 20.0)), ("turn_right", (0, 0, -20.0))):
            vm = ViewManipulator(step_translation=0.3, step_rotation_deg=20.0, world_up_axis="Z")
            vm.reset(start.copy())
            vm.step(name)
            np.testing.assert_allclose(D.displaced(start, v), vm.get_pose(), atol=1e-12, err_msg=name)
        self.assertAlmostEqual(heading(D.displaced(start, (0, 0, 20.0))), 50.0)

    def test_displacement_is_relative_to_the_start_heading(self):
        got = D.displaced(camera(90.0), (0.5, 0.2, 45.0))
        np.testing.assert_allclose(got[:3, 3], (0.2, 0.5, 1.5), atol=1e-12)
        self.assertAlmostEqual(heading(got), 135.0)


class UnitsTest(unittest.TestCase):
    def run_free(self, v, turn=5.0, left=12.0):
        return D.run_delta(v, camera(), turn, left, 0.3, 20.0)

    def test_whole_request(self):
        r = self.run_free((0.3, 0.4, 40.0))
        self.assertEqual((r.executed, r.truncated, r.blocked), ((0.3, 0.4, 40.0), False, None))
        self.assertAlmostEqual(r.charged, 0.5 / 0.3 + 2.0)
        self.assertEqual(D.delta_feedback(r), "Action executed.")

    def test_exact_limit_is_not_cut(self):
        for v in ((1.5, 0.0, 0.0), (0.0, 0.0, 100.0), (0.9, 0.0, -40.0)):
            r = self.run_free(v)
            self.assertEqual((r.executed, r.truncated), (v, False))
            self.assertAlmostEqual(r.charged, 5.0)

    def test_straight_line_cut(self):
        r = self.run_free((3.0, 0.0, 0.0))
        np.testing.assert_allclose(r.executed, (1.5, 0, 0), atol=1e-6)
        self.assertEqual((r.truncated, r.limit, r.charged), (True, "turn", 5.0))
        self.assertEqual(D.delta_feedback(r), "Only part of the move was executed (forward_m 1.50, right_m 0.00, "
                                              "yaw_deg 0.0): the unit limit was reached.")

    def test_turn_in_place_cut(self):
        r = self.run_free((0.0, 0.0, -720.0))
        np.testing.assert_allclose(r.executed, (0, 0, -100.0), atol=1e-6)
        r = self.run_free((0.0, 0.0, 90.0), left=2.0)
        np.testing.assert_allclose(r.executed, (0, 0, 40.0), atol=1e-6)
        self.assertEqual((r.limit, r.charged), ("episode", 2.0))

    def test_arc_cut_lies_on_the_arc(self):
        for v in ((2.0, 1.0, 120.0), (5.0, 0.0, 179.0), (0.2, -3.0, -60.0), (1.0, 0.0, 700.0), (1e9, 0.0, 10.0)):
            r = self.run_free(v)
            self.assertTrue(r.truncated)
            self.assertLessEqual(D.cost(r.executed, 0.3, 20.0), 5.0 + 1e-6)
            self.assertGreater(D.cost(r.executed, 0.3, 20.0), 5.0 - 1e-4)
            arc = D.Arc(v)
            t = arc.fraction_within(5.0, 0.3, 20.0)
            np.testing.assert_allclose(arc.at(t), r.executed, atol=1e-9)
            dense = [arc.at(t * i / 2000.0) for i in range(2001)]  # nothing earlier on the arc is over the limit
            self.assertLessEqual(max(D.cost(p, 0.3, 20.0) for p in dense), 5.0 + 1e-6)

    def test_nothing_left(self):
        r = self.run_free((1.0, 0.0, 0.0), left=0.0)
        self.assertEqual((r.executed, r.charged, r.truncated), ((0.0, 0.0, 0.0), 0.0, True))


class CollisionTest(unittest.TestCase):
    @staticmethod
    def wall(x, calls=None):
        def check(position, previous):
            if calls is not None:
                calls.append((position.copy(), previous.copy()))
            return SimpleNamespace(has_collision=bool(position[0] > x), collision_type="wall")
        return check

    def test_stops_at_the_last_free_sample(self):
        calls = []
        r = D.run_delta((1.0, 0.0, 40.0), camera(), 12.0, 12.0, 0.3, 20.0, self.wall(0.5, calls))
        self.assertIsNotNone(r.blocked)
        end = D.displaced(camera(), r.executed)
        self.assertLessEqual(end[0, 3], 0.5)
        self.assertGreater(end[0, 3], 0.44)
        self.assertGreater(r.executed[2], 10.0)  # the turn stops with it
        self.assertLess(r.executed[2], 30.0)
        self.assertAlmostEqual(r.charged, 1.0 / 0.3 + 2.0)  # charged as requested
        steps = [np.linalg.norm(a - b) for a, b in calls]
        self.assertLessEqual(max(steps), 0.05 + 1e-9)
        np.testing.assert_allclose(calls[0][1], (0, 0, 1.5))
        for (_, prev), (pos, _) in zip(calls[1:], calls[:-1]):
            np.testing.assert_allclose(prev, pos)
        self.assertIn("blocked by wall.", D.delta_feedback(r, "blocked by wall"))
        self.assertEqual(D.delta_feedback(r, "blocked by wall").count("yaw_deg"), 1)

    def test_blocked_at_once(self):
        r = D.run_delta((0.6, 0.0, 0.0), camera(), 5.0, 12.0, 0.3, 20.0, self.wall(0.01))
        self.assertEqual((r.executed, r.path), ((0.0, 0.0, 0.0), []))
        self.assertAlmostEqual(r.charged, 2.0)

    def test_cut_then_blocked(self):
        r = D.run_delta((3.0, 0.0, 0.0), camera(), 5.0, 12.0, 0.3, 20.0, self.wall(1.0))
        self.assertTrue(r.truncated and r.blocked is not None)
        self.assertEqual(r.charged, 5.0)
        self.assertTrue(D.delta_feedback(r, "blocked by wall").endswith("blocked by wall."))
        r = D.run_delta((3.0, 0.0, 0.0), camera(), 5.0, 12.0, 0.3, 20.0, self.wall(2.0))  # the wall is past the cut
        self.assertIsNone(r.blocked)

    def test_turning_in_place_uses_the_position_only(self):
        r = D.run_delta((0.0, 0.0, 90.0), camera(), 5.0, 12.0, 0.3, 20.0, self.wall(0.5))
        self.assertEqual((r.executed, r.blocked), ((0.0, 0.0, 90.0), None))
        self.assertEqual(len(r.path), 18)

    def test_samples_of_a_free_path(self):
        r = D.run_delta((0.3, 0.0, 20.0), camera(), 5.0, 12.0, 0.3, 20.0, self.wall(9.0))
        self.assertEqual(r.path[-1], (0.3, 0.0, 20.0))
        turns = np.diff([0.0] + [p[2] for p in r.path])
        self.assertLessEqual(max(turns), 5.0 + 1e-9)


class SwitchTest(unittest.TestCase):
    def test_prompts(self):
        for fmt in D.DELTA_FORMATS:
            for t in ("projective_relations", "fov_inclusion"):
                text = P.system_prompt(format="no_think", task_type=t, format_example=fmt, **S0)
                for old in ("turn_left", "move_forward", "<action>", "turn_right", "move_left", "|"):
                    self.assertNotIn(old, text)
                self.assertIn("Response format: " + P.DELTA_FORMAT_LINES[fmt] + "\n", text)
                self.assertIn("0.30 meters", text)
                self.assertIn("20.0 degrees", text)
                self.assertIn("5 units per response", text)
            first = P.format_prompt["no_think"](max_actions_per_step=5, action_sep="|", add_example=True,
                                                format_example=fmt)
            self.assertIn(P.DELTA_EXAMPLES[fmt], first)
            other = [f for f in P.FORMAT_EXAMPLES if P.action_format_line("|", 5, f) in first]
            self.assertEqual(other, [fmt])
            self.assertIsNotNone(D.parse_answer(P.DELTA_EXAMPLES[fmt])["delta"])
            with self.assertRaises(ValueError):
                P.system_prompt(format="free_think", task_type="fov_inclusion", format_example=fmt, **S0)

    def test_config_refuses(self):
        for fmt in D.DELTA_FORMATS:
            ActiveSpatialEnvConfig(**ENV, prompt_format_example=fmt)
        with self.assertRaises(ValueError):
            ActiveSpatialEnvConfig(**ENV, prompt_format_example="json")
        for bad in (dict(lenient_parse=True), dict(enable_explicit_done=True), dict(prompt_format="free_think"),
                    dict(max_actions_per_step=9), dict(prompt_reward_text="legacy")):
            with self.assertRaises(ValueError, msg=str(bad)):
                ActiveSpatialEnvConfig(**dict(ENV, **bad), prompt_format_example="json_delta")

    def test_env_and_sft_export_agree(self):
        export = {"prompt_format": "no_think", "max_actions_per_turn": 5,
                  "system_prompt": dict(S0, max_consecutive_collisions=0)}
        for fmt in D.DELTA_FORMATS:
            policy = {"sft": {"export": dict(export, format_example=fmt)}}
            env = dict(ENV)
            for t in ("projective_relations", "occlusion_alignment"):
                self.assertEqual(TP.env_system_prompt(dict(env, prompt_format_example=fmt), t),
                                 R.protocol_system_prompt(t, policy))
            self.assertEqual(TP.prompt_mismatches(dict(env, prompt_format_example=fmt), ["fov_inclusion"], policy), [])
            self.assertNotEqual(TP.prompt_mismatches(dict(env, prompt_format_example="action_names"),
                                                     ["fov_inclusion"], policy), [])

    def test_chain_never_takes_the_format_on_trust(self):
        opts = ["--format-example", "json_delta"]
        self.assertEqual(TC.eval_options_for(opts, "json_delta"), opts)
        self.assertEqual(TC.eval_options_for([], "json_delta_think"), ["--format-example", "json_delta_think"])
        for trained in (None, "action_names", "json_delta_think"):
            with self.assertRaises(TC.ChainError):
                TC.eval_options_for(opts, trained)

    def test_unreadable_forms(self):
        rows = [{"trajectory": [{"answer": fence('{"forward_m": 1}'), "valid": True, "delta": {}},
                                {"answer": '{"forward_m": 1}', "valid": False},
                                {"answer": fence('{"a": 1}'), "valid": False}]}]
        self.assertEqual(E.unreadable_forms(rows), {"missing_json_fence": 1, "unknown_key": 1})
        self.assertEqual(E.unreadable_form("go"), "no_action_tag")


class Chain(unittest.TestCase):
    @staticmethod
    def log(entropies):
        return "\n".join(f"step:{i} - actor/entropy:{v} - actor/kl_loss:0.0" for i, v in enumerate(entropies, 1))

    def test_entropy_rise_guard(self):
        from data_gen.interiorgs_v10.train_chain import guard_reason as guard

        g = {"kl_max": 1.0, "entropy_rise_max": 0.3, "entropy_window": 5}
        self.assertIsNone(guard(self.log([0.8, 0.8, 0.8] + [1.05] * 9), g))   # high, but not risen
        self.assertIsNone(guard(self.log([0.8, 0.8, 0.8] + [1.2] * 4), g))    # four updates only
        self.assertIsNone(guard(self.log([0.8, 0.8, 0.8] + [1.2] * 4 + [1.0]), g))
        self.assertIn("above its start", guard(self.log([0.8, 0.8, 0.8] + [1.2] * 5), g))
        self.assertIsNone(guard(self.log([0.8, 0.8, 0.8] + [1.2] * 5), {"kl_max": 1.0}))  # off unless given
        self.assertIn("entropy above 0.3", guard(self.log([0.4] * 5), {"kl_max": 1.0, "entropy_max": 0.3}))

    def test_formats_of_llamafactory_records(self):
        import json
        import tempfile
        from pathlib import Path

        from data_gen.interiorgs_v10.training_prep import sft_format_examples
        from vagen.envs.active_spatial import prompt as P

        with tempfile.TemporaryDirectory() as tmp:
            for fmt in ("json_delta", "json_delta_think", "action_names"):
                f = Path(tmp) / f"{fmt}.jsonl"
                f.write_text(json.dumps({"messages": [{"role": "system", "content": "s"}, {
                    "role": "user", "content": "<image>\n" + P.action_format_line("|", 5, fmt)}]}) + "\n")
                self.assertEqual(sft_format_examples([f]), [] if fmt == "action_names" else [fmt])

    def test_wrong_format_never_ends_as_zero(self):
        import json
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace

        from data_gen.interiorgs_v10.training_prep import sft_task_ids
        from vagen.envs.active_spatial import prompt as P

        bad, old = fence('{"forward_m": 1}'), "<action>move_forward|</action>"
        for fmt, answer in (("action_names", bad), (None, bad), ("json_delta", old), ("json_delta_think", old)):
            seen = [0, 0]
            row = {"trajectory": [{"answer": answer, "valid": False}] * 10}
            for _ in range(4):
                E.stop_on_other_format(row, fmt, seen)
            with self.assertRaises(SystemExit):
                E.stop_on_other_format(row, fmt, seen)
        for fmt, answer in (("action_names", old), ("json_delta", bad)):  # merely unreadable: the run goes on
            E.stop_on_other_format({"trajectory": [{"answer": answer, "valid": False}] * 99}, fmt, [0, 0])
        with tempfile.TemporaryDirectory() as tmp:
            def record(name, fmt):
                f = Path(tmp) / name
                f.parent.mkdir(exist_ok=True)
                f.write_text(json.dumps({"messages": [{"role": "user", "content":
                                                       P.action_format_line("|", 5, fmt)}]}) + "\n")
                return f

            f = record("lf/trajectory_train.jsonl", "json_delta")
            chain = SimpleNamespace(sft_dir=Path(tmp), lf_dir=lambda g: Path(tmp) / "lf", sft_groups=lambda: groups)
            groups = {"g": "lf/trajectory_train.jsonl"}
            self.assertEqual(TC.Chain.sft_format_example(chain), "json_delta")
            record("other.jsonl", "json_delta_think")
            for wrong in ("no_such_file.jsonl", "other.jsonl"):
                groups = {"g": wrong}
                self.assertRaises(TC.ChainError, TC.Chain.sft_format_example, chain)
            self.assertRaises(SystemExit, sft_task_ids, f)  # no ids beside it: never an empty overlap check
            f.with_name("trajectory_train.ids.json").write_text('["t1"]')
            self.assertEqual(sft_task_ids(f), {"t1"})

    def test_unreadable_share(self):
        import json
        import tempfile
        from pathlib import Path

        from data_gen.interiorgs_v10.train_chain import ChainError, unreadable_share

        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "results.jsonl"
            f.write_text("\n".join(json.dumps({"trajectory": [{"valid": v} for v in vs]}) for vs in ([True] * 3, [False])))
            self.assertEqual(unreadable_share(Path(tmp)), 0.25)
            f.write_text(json.dumps({"success": True}))
            self.assertRaises(ChainError, unreadable_share, Path(tmp))


if __name__ == "__main__":
    unittest.main()
