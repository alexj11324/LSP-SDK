import itertools
import unittest

from lsp import MODELS, Inputs
from lsp.motion import plan_path, track_centroids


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
