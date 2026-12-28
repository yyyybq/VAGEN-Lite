"""The demos of the continuous action: cutting, written numbers, the text before the move, the checks."""
import math
import random
import unittest

import numpy as np

from data_gen.interiorgs_v10 import delta_demos as D
from data_gen.interiorgs_v10 import delta_think as T
from vagen.envs.active_spatial.delta_action import Arc, answer_json, cost, displaced, parse_answer


def pose(x, y, yaw):
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2] = (s, -c, 0.0), (0.0, 0.0, -1.0), (c, s, 0.0)
    m[:3, 3] = (x, y, 1.5)
    return m


class Geometry(unittest.TestCase):
    def test_relative_is_the_inverse_of_displaced(self):
        rng = random.Random(1)
        for _ in range(200):
            a = pose(rng.uniform(-3, 3), rng.uniform(-3, 3), rng.uniform(-180, 180))
            v = (rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-170, 170))
            np.testing.assert_allclose(D.relative(a, displaced(a, v)), v, atol=1e-9)

    def test_yaw_left_is_positive(self):
        self.assertAlmostEqual(D.relative(pose(0, 0, 10), pose(0, 0, 45))[2], 35.0)
        self.assertAlmostEqual(D.relative(pose(0, 0, 170), pose(0, 0, -170))[2], 20.0)

    def test_cut_ends_where_the_arcs_end_and_keeps_every_turn_small(self):
        rng = random.Random(2)
        for _ in range(200):
            a, v = pose(0, 0, rng.uniform(-180, 180)), (rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-90, 90))
            total = cost(v, D.UNIT_M, D.UNIT_DEG)
            n = rng.randint(1, 6)
            targets = D.cut([(a, v)], n, rng)
            np.testing.assert_allclose(targets[-1], displaced(a, v), atol=1e-9)
            here = a
            for t in targets:
                self.assertLessEqual(cost(D.relative(here, t), D.UNIT_M, D.UNIT_DEG), D.CUT_UNITS + 1e-6)
                here = t
            self.assertGreaterEqual(len(targets), math.ceil(total / D.MAX_TURN_UNITS))


class WhatThePictureShows(unittest.TestCase):
    """Cases of the independent review of 2026-12-28: a camera 1.2 m up that looks along +x (left = +y)."""

    def state(self, lo, hi, others=(), walls=()):
        from vagen.envs.active_spatial import target_visibility as TV

        c2w = np.eye(4)
        c2w[:3, :3] = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
        c2w[:3, 3] = (0.0, 0.0, 1.2)
        occ = TV.OccluderSet.from_boxes([("x", "sofa", lo, hi)] + [(f"o{i}", "table", a, b) for i, (a, b) in
                                                                      enumerate(others)], walls)
        obj = {"id": "x", "bbox_min": lo, "bbox_max": hi}
        K = np.array([[222.0, 0.0, 128.0], [0.0, 222.0, 128.0], [0.0, 0.0, 1.0]])
        view = T.shown(c2w, obj, occ, K, 256, 256)
        clear = TV.object_visibility(c2w, obj, occ, K, 256, 256)["visible"]
        return T.state_of(view["framed"], view["covered"], 1.0, clear)

    def test_large_things_close_by(self):
        self.assertEqual(self.state((0.1, 0.4, 0.0), (2.1, 1.3, 0.8)), "part")     # was "not in the picture"
        self.assertNotEqual(self.state((-0.82, 0.68, 0.0), (1.18, 1.58, 0.8)), "hidden")  # nothing in between
        self.assertEqual(self.state((-0.5, 0.6, 0.0), (3.0, 1.2, 2.0)), "part")    # was "fully visible"

    def test_covered_small_and_behind(self):
        self.assertEqual(self.state((2.5, -1.0, 0.0), (3.4, 1.0, 0.8), [((1.8, -1.0, 0.0), (2.0, 0.0, 1.1))]), "part")
        self.assertEqual(self.state((3.5, -0.1, 0.9), (3.7, 0.1, 1.2)), "whole")   # small, but all of it
        self.assertEqual(self.state((3.5, -0.4, 0.0), (4.0, 0.4, 0.8), [((1.5, -1.0, 0.0), (1.7, 1.0, 1.9))]), "hidden")
        self.assertEqual(self.state((3.5, -0.4, 0.0), (4.0, 0.4, 0.8), (), [((2.0, -2.0), (2.0, 2.0))]), "hidden")
        self.assertEqual(self.state((-3.0, -0.4, 0.0), (-2.0, 0.4, 0.8)), "out")


class Answers(unittest.TestCase):
    def test_the_written_answer_reads_back_as_the_planned_move(self):
        plan = {"moves": [(0.47, -0.12, 33.0), (-0.05, 0.0, -7.0)], "think": ["I see it.", "Now closer."]}
        for fmt in D.FORMATS:
            for k, move in enumerate(plan["moves"]):
                got = parse_answer(D.answer_of(plan, k, fmt))
                self.assertFalse(got["parse_error"])
                self.assertEqual(tuple(got["delta"]), move)
        self.assertEqual(D.answer_of(plan, 0, "json_delta"), answer_json((0.47, -0.12, 33.0)))
        self.assertTrue(D.answer_of(plan, 0, "json_delta_think").startswith("I see it.\n```json"))

    def test_problem(self):
        ok = {"unreadable": 0, "success_at": 1, "done_at": 1, "collisions": 0}
        self.assertIsNone(D.problem(ok, 2, 0))
        self.assertEqual(D.problem(dict(ok, success_at=None), 2, 0), "no_success")
        self.assertEqual(D.problem(dict(ok, success_at=0, done_at=0), 2, 0), "ends_at_another_turn")
        self.assertEqual(D.problem(ok, 2, 1), "collisions_differ")
        self.assertEqual(D.problem(dict(ok, unreadable=1), 2, 0), "unreadable_answer")

    def test_release_needs_every_condition(self):
        rec = {"kept": 9500, "kept_by_split": {"train": 9000, "val": 500}, "share_kept_by_family": {"a": 0.9, "b": 0.85},
               "fake_frames": False, "start_not_free": 0}
        rep = {f: {"records": 9500, "identical": 9500} for f in D.FORMATS}
        self.assertTrue(D.release(rec, rep, D.FORMATS)["released"])
        self.assertFalse(D.release(dict(rec, kept_by_split={"train": 8999}), rep, D.FORMATS)["released"])
        self.assertFalse(D.release(dict(rec, share_kept_by_family={"a": 0.849}), rep, D.FORMATS)["released"])
        self.assertFalse(D.release(dict(rec, fake_frames=True), rep, D.FORMATS)["released"])
        self.assertFalse(D.release(dict(rec, start_not_free=1), rep, D.FORMATS)["released"])
        self.assertFalse(D.release(rec, dict(rep, json_delta={"records": 9500, "identical": 9499}),
                                   D.FORMATS)["released"])


class Words(unittest.TestCase):
    def test_sides(self):
        self.assertEqual(T.side(3.0), "straight ahead")
        self.assertEqual(T.side(28.0), "roughly 30 degrees to the left")
        self.assertEqual(T.side(-12.0), "roughly 10 degrees to the right")

    def test_move_words_follow_the_signs(self):
        self.assertEqual(T.move_words((0.6, 0.0, 20.0)), "move forward about 0.5 m and turn about 20 degrees to the left")
        self.assertEqual(T.move_words((-0.3, 0.0, -30.0)), "move back a short way and turn about 30 degrees to the right")
        self.assertEqual(T.move_words((0.1, -0.9, 0.0)), "move left about 1 m and go forward a little")

    def test_scan(self):
        self.assertEqual(T.scan("The chair is about 2.5 m away, roughly 30 degrees to the left.", "x"), [])
        self.assertEqual(T.scan("It should be about 1.8 m from me.", "a spot about 1.8 meters away"), [])
        self.assertTrue(T.scan("It should be about 1.8 m from me.", "a spot about 2.0 meters away"))
        self.assertTrue(T.scan("The distance is too large.", "x"))
        self.assertTrue(T.scan("The occupancy_ratio gate fails.", "x"))
        self.assertTrue(T.scan("It is 2.37 m away.", "x"))

    def test_an_object_out_of_the_picture_has_no_direction(self):
        rng = random.Random(0)
        thing = T.Thing("the chair next to the desk", "the chair")
        for state in ("out", "hidden"):
            for _ in range(20):
                text = T.seen_sentence(thing, {"state": state, "bearing": 40.0, "distance": 2.0}, None, rng)
                self.assertNotRegex(text, r"\d|left|right|ahead|away")


if __name__ == "__main__":
    unittest.main()
