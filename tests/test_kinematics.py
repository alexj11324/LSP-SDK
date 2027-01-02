import math
import unittest

from lsp.motion import (
    collision,
    kinematics,
    orientation,
    plan_inertia,
    plan_path,
    plan_rebound,
    plan_waypoints,
    retime,
    synchronize,
)


class KinematicsTests(unittest.TestCase):
    def test_waypoints_hit_exact_frames_and_acceleration_is_per_second(self):
        keys = [(0, 0.1, 0.6), (0.5, 0.4, 0.5), (2, 0.7, 0.5)]
        path = plan_waypoints(
            keys, unit="seconds", fps=4, accelerations=[(0, 0), (0, 0.8)]
        )
        self.assertEqual(len(path), 9)
        self.assertEqual(path[2], (0.25, 0.4, 0.5))
        self.assertEqual(path[-1], (1, 0.7, 0.5))
        self.assertAlmostEqual(path[5][2], 0.5 - 0.8 * 1.5**2 / 8)
        self.assertEqual(
            path,
            plan_waypoints(
                [(0, 0.1, 0.6), (2, 0.4, 0.5), (8, 0.7, 0.5)],
                fps=4,
                accelerations=[(0, 0), (0, 0.8)],
            ),
        )

    def test_reject_ambiguous_time_and_between_sample_escape(self):
        for ticks in (
            [],
            [0],
            [1, 2],
            [0, 1, 1],
            [0, 3, 2],
            [0, 345],
            [0, True],
            [0, 1.5],
        ):
            with self.subTest(ticks=ticks), self.assertRaises(ValueError):
                plan_waypoints([(t, 0, 0) for t in ticks])
        with self.assertRaises(ValueError):
            plan_waypoints([(0, 0, 0), (0.01, 1, 1)], unit="seconds")
        for acc in [(0, 5), (-5, 0)]:
            with self.assertRaises(ValueError):
                plan_waypoints(
                    [(0, 0.5, 0.5), (1, 0.5, 0.5)], fps=1, accelerations=[acc]
                )
        with self.assertRaises(ValueError):
            plan_waypoints([(0, 0, 0), (1, 1, 1)], accelerations=[])

    def test_synchronized_contact_with_sparse_events(self):
        paths = synchronize(
            [
                (0, {"a": (0, 0.4), "b": (1, 0.4)}),
                (0.25, {"a": (0.2, 0.3)}),
                (0.5, {"a": (0.5, 0.4), "b": (0.5, 0.4)}),
                (1, {"a": (0.2, 0.4), "b": (0.8, 0.4)}),
            ],
            unit="seconds",
        )
        self.assertEqual(paths["a"][12], paths["b"][12])
        self.assertEqual(paths["a"][6], (0.25, 0.2, 0.3))
        self.assertAlmostEqual(paths["b"][6][1], 0.75)
        with self.assertRaises(ValueError):
            synchronize([(0, {"a": (0, 0)}), (1, {"b": (0, 0)})])

    def test_inertial_continuation_and_impact(self):
        v1, v2 = collision((0.3, 0.1), (0, 0), (4, 0), masses=(2, 1), restitution=0.5)
        self.assertAlmostEqual(2 * v1[0] + v2[0], 0.6)
        self.assertAlmostEqual(v2[0] - v1[0], 0.15)
        self.assertEqual((v1[1], v2[1]), (0.1, 0))
        self.assertEqual(collision(v1, v2, (1, 0)), (v1, v2))
        after = plan_inertia((0.5, 0.5), v1, 5, fps=4, acceleration=(0, 0.2))
        self.assertAlmostEqual(after[-1][1], 0.65)
        self.assertAlmostEqual(after[-1][2], 0.7)
        wall, _ = collision(
            (0.2, 0.1), (0, 0), (1, 0), masses=(1, None), restitution=0.5
        )
        rebound = plan_rebound(
            (0.3, 0.4), (0.5, 0.5), contact_frame=1, frames=3, fps=1, restitution=0.5
        )
        for a, b in zip(plan_inertia((0.5, 0.5), wall, 2, fps=1)[-1], rebound[-1]):
            self.assertAlmostEqual(a, b)

    def test_source_indices_hold_reverse_ramp_and_fractional_playback(self):
        self.assertEqual(retime(5, speed=2), (0, 2, 4))
        self.assertEqual(retime(3, speed=-0.5), (2, 1.5, 1, 0.5, 0))
        self.assertEqual(retime(6, start=1, speed=[0, 1, 2, -1]), (1, 1, 2, 4, 3))
        self.assertEqual(retime(3, speed=0, start=2, frames=2), (2, 2))
        self.assertEqual(retime(4, speed=0.1)[-1], 3)
        for kwargs in (
            {"speed": [1, -2]},
            {"speed": 2, "frames": 3},
            {"start": -1},
            {"speed": [1], "frames": 3},
            {"speed": math.nan},
        ):
            with self.assertRaises(ValueError):
                retime(3, **kwargs)

    def test_heading_is_independent_of_motion_in_display_pixels(self):
        headings = orientation(350, 4, fps=2, angular_velocity=[20, 0, -180])
        self.assertEqual(headings, (350, 360, 360, 270))
        path = plan_waypoints([(0, 0, 0), (1, 0.25, 0.5), (2, 0.25, 0.5), (3, 0, 0.5)])
        motion = kinematics(
            path, size=(100, 100), pixel_aspect=2, fps=2, headings=headings
        )
        self.assertAlmostEqual(motion[0].speed, math.sqrt(2) * 100)
        self.assertEqual(motion[0].direction, 45)
        self.assertEqual(motion[0].slip, 55)
        self.assertEqual(motion[1], (0, None, None))
        self.assertEqual(motion[2], (100, 180, -180))
        self.assertEqual(motion[3], (100, 180, -90))
        straight = plan_path((0.1, 0.7), (0.9, 0.7), 124)
        self.assertTrue(
            all(s.direction == 0 for s in kinematics(straight, size=(1920, 1080)))
        )
        still = plan_path((0.7, 0.4), (0.7, 0.4))
        self.assertTrue(all(s.speed == 0 for s in kinematics(still, size=(640, 480))))

    def test_invalid_kinematic_inputs(self):
        for call in (
            lambda: collision((1, 0), (0, 0), (0, 0)),
            lambda: collision((1, 0), (0, 0), (1, 0), masses=(1, -1)),
            lambda: plan_inertia((1, 0), (1, 0), 2),
            lambda: orientation(0, 5, angular_velocity=[1, 2]),
            lambda: orientation(0, 5, fps=0),
            lambda: kinematics([(0, 0, 0), (1, 1, 1)], size=(1, 0)),
            lambda: kinematics([(0, 0, 0), (1, 1, 1)], size=(1, 1), headings=[90]),
        ):
            with self.assertRaises(ValueError):
                call()

    def test_offscreen_centers_reenter_without_clamping(self):
        keys = [(0, 0.25, 0.5), (2, -0.25, 0.5), (4, 0.25, 0.5)]
        with self.assertRaises(ValueError):
            plan_waypoints(keys)
        path = plan_waypoints(keys, framing="clip")
        self.assertEqual(path[2], (0.5, -0.25, 0.5))
        self.assertEqual(path[-1], (1, 0.25, 0.5))
        self.assertEqual(
            synchronize([(i, {"a": (x, y)}) for i, x, y in keys], framing="clip")["a"],
            path,
        )
        self.assertEqual(
            plan_inertia((-0.25, 0.5), (0.5, 0), 3, fps=2, framing="clip")[-1],
            path[-1],
        )
        motion = kinematics(path, size=(100, 100), headings=orientation(0, 5))
        self.assertEqual(motion[2], (600, 0, 0))
        self.assertEqual(motion[1], (600, 180, -180))
        arc = plan_waypoints(
            [(0, 0.5, 0.5), (2, 0.5, 0.5)],
            fps=2,
            accelerations=[(0, 8)],
            framing="clip",
        )
        self.assertEqual(arc[1][2], -0.5)

    def test_offscreen_rebound_still_respects_floor(self):
        args = {
            "start": (0.5, 0.8),
            "contact": (-0.25, 1.2),
            "frames": 5,
            "contact_frame": 2,
            "ground_y": 1.3,
            "restitution": 1,
            "fps": 1,
        }
        with self.assertRaises(ValueError):
            plan_rebound(**args)
        path = plan_rebound(**args, framing="clip")
        self.assertEqual(path[2][1:], (-0.25, 1.2))
        self.assertTrue(all(p[2] <= 1.3 for p in path))
        self.assertAlmostEqual(path[-1][2], 1.0)
        with self.assertRaises(ValueError):
            plan_rebound(**(args | {"ground_y": 1.1}), framing="clip")

    def test_clip_keeps_time_and_magnitude_bounds(self):
        for value in (math.inf, math.nan, -10001, 10001):
            with self.subTest(value=value), self.assertRaises(ValueError):
                plan_path((0, 0), (value, 0), framing="clip")
            with self.assertRaises(ValueError):
                kinematics([(0, 0, 0), (1, 0, value)], size=(1, 1))
        with self.assertRaises(ValueError):
            plan_waypoints(
                [(0, 0, 0), (1, 0, 0)],
                fps=1,
                accelerations=[(0, 90000)],
                framing="clip",
            )
        with self.assertRaises(ValueError):
            plan_path((0, 0), (1, 1), framing="unbounded")
        for end in (2, 1 + 1e-12):
            with self.assertRaises(ValueError):
                kinematics([(0, 0, 0), (end, 0, 1)], size=(1, 1))
