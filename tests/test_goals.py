import json
import unittest

from lsp.goals import MotionGoal, PathTarget
from lsp.iteration import PathTarget as LegacyTarget

SIZE = (1000, 400)


class MotionGoalTests(unittest.TestCase):
    def test_each_version_must_cross_half_the_frame_itself(self):
        # The two versions finish 80% apart but each moves only 40%.
        for end, direction in ((0.1, "left"), (0.9, "right")):
            report = MotionGoal.crossing(direction).check(
                [(0.5, 0.5), (end, 0.5)], size=SIZE
            )
            self.assertFalse(report["passed"])
            self.assertAlmostEqual(report["span_x"], 0.4)
        for direction, end in (
            ("right", (1, 0.5)),
            ("left", (0, 0.5)),
            ("up", (0.5, 0)),
            ("down", (0.5, 1)),
        ):
            goal = MotionGoal.crossing(direction)
            self.assertTrue(goal.check([(0.5, 0.5), end], size=SIZE)["passed"])
            self.assertFalse(goal.check([end, (0.5, 0.5)], size=SIZE)["passed"])

    def test_travel_span_and_direction_are_separate(self):
        jitter = [(0.5, 0.3), (0.6, 0.3)] * 20
        goal = MotionGoal.crossing("right")
        report = goal.check(jitter, size=SIZE)
        self.assertGreater(report["travel_px"], 3000)
        self.assertAlmostEqual(report["span_x"], 0.1)
        self.assertFalse(report["passed"])
        reverse = goal.check(
            [(0.5, 0.2), (0.9, 0.2), (0.2, 0.2), (0.51, 0.2)], size=SIZE
        )
        self.assertAlmostEqual(reverse["span_x"], 0.7)
        self.assertEqual(reverse["direction_x"], "right")
        self.assertFalse(reverse["passed"])
        loop = MotionGoal(min_span_y=0.5).check(
            [(0.4, 0.2), (0.4, 0.8), (0.4, 0.2)], size=SIZE
        )
        self.assertTrue(loop["passed"])
        self.assertEqual(loop["direction_y"], "stationary")

    def test_offscreen_and_missing_points_cannot_inflate_span_or_travel(self):
        goal = MotionGoal(min_span_x=0.5)
        report = goal.check(
            [(0.25, 0.5), (1e20, 0.1), (0.5, -1), None, (0.375, 0.5)], size=SIZE
        )
        self.assertFalse(report["passed"])
        self.assertEqual(report["span_x"], 0.125)
        self.assertEqual(report["travel_px"], 0)
        self.assertEqual(report["visible_frames"], 2)
        self.assertFalse(goal.check([None, None], size=SIZE)["passed"])
        self.assertFalse(
            MotionGoal.crossing("right").check([None, (0, 0.5), None], size=SIZE)[
                "passed"
            ]
        )

    def test_targets_use_absolute_clock_and_missing_hits_have_no_error_value(self):
        self.assertIs(PathTarget, LegacyTarget)
        goal = MotionGoal(
            targets=(
                PathTarget(frame=12, xy=(0.25, 0.5), tolerance_px=0),
                PathTarget(seconds=1, xy=(0.5, 0.5), tolerance_px=100),
            )
        )
        actual = [[0.25, 0.5], [0.5, 0.75]]
        report = goal.check(actual, start=12, fps=13, size=SIZE)
        self.assertEqual(report["kind"], "observed")
        self.assertTrue(report["passed"])
        self.assertEqual(
            report["targets"][1], {"frame": 13, "error_px": 100, "passed": True}
        )
        for track in (
            [None, actual[1]],
            [actual[0], None],
            [actual[0]],
            [(1.1, 0.5), actual[1]],
        ):
            report = goal.check(track, start=12, fps=13, size=SIZE)
            self.assertFalse(report["passed"])
            self.assertIn(None, [t["error_px"] for t in report["targets"]])
            json.dumps(report, allow_nan=False)
        self.assertFalse(goal.check(actual, start=13, fps=13, size=SIZE)["passed"])

    def test_plan_samples_frames_without_counting_between_frame_excursions(self):
        path = [(0, 0.1, 0.5), (0.5, 0.9, 0.5), (1, 0.1, 0.5)]
        goal = MotionGoal(
            min_span_x=0.7,
            targets=(PathTarget(frame=6, xy=(0.9, 0.5), tolerance_px=0),),
        )
        with self.assertRaisesRegex(ValueError, "span_x"):
            goal.require_path(path, frames=2, size=SIZE, start=5)
        report = goal.require_path(path, frames=3, size=SIZE, start=5)
        self.assertTrue(report["passed"])
        self.assertEqual(report["kind"], "planned")
        self.assertFalse(goal.check([(0.1, 0.5)] * 3, size=SIZE, start=5)["passed"])
        with self.assertRaisesRegex(ValueError, "frame 6"):
            goal.require_path(path, frames=3, size=SIZE, start=6)

    def test_strict_validation(self):
        for bad in (
            {},
            {"min_span_x": 0},
            {"min_span_y": True},
            {"direction": "north"},
            {"targets": ()},
            {"min_span_x": 1.2},
            {"min_span_x": "0.5"},
            {"direction": "left", "unknown": 1},
        ):
            with self.assertRaises(ValueError):
                MotionGoal(**bad)
        with self.assertRaises(ValueError):
            MotionGoal.crossing(None)
        goal = MotionGoal.crossing("up")
        for path in (
            [],
            [(0, 0, 0)],
            [(0, 1, 1), (0, 0, 0), (1, 0, 0)],
            [(0, 0, 1), (1, 0, -10001)],
        ):
            with self.assertRaises(ValueError):
                goal.require_path(path, frames=2, size=SIZE)
        for points in ([], [(True, 0)], [(0, float("nan"))], [(0.5,)]):
            with self.assertRaises(ValueError):
                goal.check(points, size=SIZE)
        for bad in ({"fps": 0}, {"start": False}, {"start": -1}, {"size": (0, 1)}):
            with self.assertRaises(ValueError):
                goal.check([(0.5, 0.5)], **({"size": SIZE} | bad))

    def test_clipped_path_uses_only_in_frame_samples(self):
        goal = MotionGoal.crossing("right")
        report = goal.require_path([(0, -0.5, 0.2), (1, 1.5, 0.2)], frames=5, size=SIZE)
        self.assertEqual(report["visible_frames"], 3)
        self.assertEqual(report["span_x"], 1)
        self.assertEqual(report["travel_px"], SIZE[0])
        with self.assertRaisesRegex(ValueError, "planned motion failed"):
            goal.require_path([(0, -1e4, 0.2), (1, 1e4, 0.2)], frames=3, size=SIZE)
        target = PathTarget(frame=0, xy=(0.0, 0.0), tolerance_px=1)
        with self.assertRaises(ValueError):
            MotionGoal(targets=(target,) * 346)
