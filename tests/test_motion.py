import itertools
import unittest

from lsp import MODELS, Inputs
from lsp.motion import plan_path, plan_rebound, track_centroids


class MotionTests(unittest.TestCase):
    def test_move_ball_constant_velocity(self):
        path = plan_path((0.22, 0.54), (0.78, 0.54))
        inputs = Inputs(
            prompt="ball", target_region=(0.35, 0.25, 0.65, 0.75), path=path
        )
        self.assertEqual(len(inputs.path), MODELS["wan"].frames)
        self.assertEqual(path[0], (0, 0.22, 0.54))
        self.assertEqual(path[-1], (1, 0.78, 0.54))
        for a, b in itertools.pairwise(path):
            self.assertAlmostEqual(b[0] - a[0], 1 / 16)
            self.assertAlmostEqual(b[1] - a[1], 0.035)
            self.assertAlmostEqual(b[2] - a[2], 0)

    def test_acceleration_preserves_endpoints(self):
        path = plan_path((0.25, 0.5), (0.75, 0.5), 5, acceleration=(0, 2))
        self.assertEqual(path[0], (0, 0.25, 0.5))
        self.assertEqual(path[2], (0.5, 0.5, 0.25))
        self.assertEqual(path[-1], (1, 0.75, 0.5))
        for a, b, c in zip(path, path[1:], path[2:]):
            self.assertAlmostEqual((c[2] - 2 * b[2] + a[2]) / 0.25**2, 2)

    def test_rebound_on_third_second(self):
        start, contact = (0.82, 0.67), (0.12, 0.13)
        path = plan_rebound(start, contact, contact_frame=72, gravity=0.12)
        self.assertEqual(len(path), 124)
        self.assertEqual(path[0], (0, *start))
        self.assertEqual(path[72], (72 / 123, *contact))
        self.assertEqual(min(y for _, _, y in path), contact[1])
        self.assertEqual(path[-1][0], 1)
        self.assertEqual(
            Inputs(prompt="ball", target_region=(0.7, 0.6, 0.9, 0.8), path=path).path,
            path,
        )
        left, hit, right = path[71:74]
        self.assertAlmostEqual(right[1] - hit[1], -0.65 * (hit[1] - left[1]))
        self.assertAlmostEqual((right[2] - 2 * hit[2] + left[2]) * 24**2, 0.12)

    def test_oblique_rebound_preserves_tangent(self):
        path = plan_rebound(
            (0.2, 0.4),
            (0.5, 0.5),
            contact_frame=1,
            frames=3,
            normal=(2, 2),
            restitution=0.5,
        )
        # Incoming (0.3, 0.1) = normal (0.2, 0.2) + tangent (0.1, -0.1).
        self.assertAlmostEqual(path[-1][1], 0.5)
        self.assertAlmostEqual(path[-1][2], 0.3)

    def test_floor_impact_halfway_between_frames(self):
        for gravity, floor, expected in [(0.2, 0.575, 0.55), (0, 0.55, 0.525)]:
            with self.subTest(gravity=gravity):
                path = plan_rebound(
                    (0.5, 0.5 if gravity else 0.4),
                    (0.4, 0.5),
                    contact_frame=1,
                    frames=3,
                    fps=1,
                    gravity=gravity,
                    ground_y=floor,
                    restitution=0.5,
                )
                self.assertAlmostEqual(path[2][2], expected)

    def test_diminishing_floor_bounces_and_sliding(self):
        for e in (0, 0.5, 1):
            path = plan_rebound(
                (0.3, 0.8),
                (0.5, 0.8),
                contact_frame=8,
                frames=22,
                fps=4,
                gravity=0.8,
                ground_y=0.8,
                restitution=e,
            )
            for i, (_, x, y) in enumerate(path[8:]):
                self.assertAlmostEqual(x, 0.5 - i * e * 0.025)
                self.assertLessEqual(y, 0.8)
            if e == 0:
                self.assertTrue(all(y == 0.8 for _, _, y in path[8:]))
            elif e == 1:
                self.assertAlmostEqual(path[12][2], 0.4)
                self.assertAlmostEqual(path[20][2], 0.4)
            else:
                self.assertAlmostEqual(path[10][2], 0.7)
                self.assertAlmostEqual(path[13][2], 0.775)
                self.assertTrue(all(y == 0.8 for _, _, y in path[16:]))

    def test_rebound_rejects_invalid_parameters_and_offscreen_arcs(self):
        for options in (
            {"frames": 125},
            {"frames": 4.5},
            {"frames": 2},
            {"contact_frame": 0},
            {"contact_frame": 123},
            {"contact_frame": True},
            {"fps": 0},
            {"fps": float("nan")},
            {"gravity": -1},
            {"gravity": float("inf")},
            {"normal": (0, 0)},
            {"normal": (0, float("nan"))},
            {"restitution": -0.1},
            {"restitution": 1.1},
            {"ground_y": 1.1},
            {"ground_y": 0.25},
            {"ground_y": float("inf")},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                plan_rebound((0.5, 0.5), (0.4, 0.4), **{"contact_frame": 72, **options})
        for start, contact, gravity in (
            ((0.2, 0.2), (0.9, 0.9), 0),
            ((0.5, 0.1), (0.5, 0.1), 1),
            ((0.5, 0.44), (0.5, 0.04), 0.4),
            ((float("inf"), 0.5), (0.4, 0.5), 0),
        ):
            with (
                self.subTest(start=start, contact=contact),
                self.assertRaises(ValueError),
            ):
                plan_rebound(
                    start, contact, contact_frame=1, frames=3, fps=1, gravity=gravity
                )

    def test_pan_removed_before_planning_and_restored_after(self):
        masks = [
            [[1, 0, 0, 0], [0, 0, 0, 0]],
            [[0, 0, 0, 0], [0, 1, 0, 0]],
            [[0, 0, 0, 1], [0, 0, 0, 0]],
        ]
        offsets = [(0, 0), (0.25, 0.5), (0.75, 0)]
        track = track_centroids(masks, camera_offsets=offsets)
        self.assertEqual(track, ((0.125, 0.25),) * 3)
        path = plan_path(track[0], track[-1], 3, camera_offsets=offsets)
        self.assertEqual(tuple(p[1:] for p in path), track_centroids(masks))

    def test_soft_mask_weights_pixel_centers(self):
        self.assertEqual(track_centroids([[[0.25, 0.75]]]), ((0.625, 0.5),))

    def test_invalid_masks_and_motion(self):
        for masks in ([], [[1]], [[[0]]], [[[1]], [[0]]], [[[-1]]], [[[float("nan")]]]):
            with self.subTest(masks=masks), self.assertRaises(ValueError):
                track_centroids(masks)
        with self.assertRaises(ValueError):
            track_centroids([[[1]]], camera_offsets=[(0, float("inf"))])
        for kwargs in (
            {"frames": 1},
            {"frames": 125},
            {"frames": 2.5},
            {"acceleration": (0, 5)},
            {"acceleration": (float("nan"), 0)},
            {"camera_offsets": [(0, 0)]},
            {"camera_offsets": [(0.6, 0)] * 17},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                plan_path((0.5, 0.5), (0.5, 0.5), **kwargs)
