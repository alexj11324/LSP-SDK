import json
from unittest import TestCase

import numpy as np

from lsp.analysis import analyze
from lsp.spatial import Camera
from lsp.world import WorldScene


class WorldTests(TestCase):
    def setUp(self):
        self.rgb = np.zeros((5, 9, 13, 3), np.uint8)
        self.camera = Camera((13, 9), [[4, 0, 6.5], [0, 4, 4.5], [0, 0, 1]])
        self.depth = np.full(self.rgb.shape[:3], 4.0, np.float32)
        self.mask = np.zeros_like(self.depth)
        self.mask[:, 3:6, 5:8] = 1

    def world(self, cameras=None, **masks):
        analysis = analyze(self.rgb, subjects=masks or {"item": self.mask}, fps=30)
        return WorldScene(
            analysis, cameras or [self.camera] * 5, self.depth, units="cm"
        )

    def test_translated_camera_cancels_image_motion_then_subject_moves(self):
        self.mask[1:] = np.roll(self.mask[1:], -1, axis=2)
        self.mask[2:] = np.roll(self.mask[2:], 2, axis=1)
        moved = self.camera.translate([1, 0, 0])
        world = self.world([self.camera, moved, moved, moved, moved])
        track = world.find("item")
        np.testing.assert_allclose(
            track.positions[:3], [[0, 0, 4], [0, 0, 4], [0, 2, 4]], atol=1e-12
        )
        np.testing.assert_allclose(
            track.directions[1:3], [[0, 0, 0], [0, 1, 0]], atol=1e-12
        )
        np.testing.assert_allclose(track.bounds[0], [[-1, -1, 4], [1, 1, 4]])
        self.assertTrue(world.describe()["camera_translation_observed"])

    def test_holes_outliers_and_cuts_do_not_create_motion(self):
        self.depth[0, 4, 6] = 800.0
        self.mask[0, 0, 12] = 1
        self.depth[1] = 0
        self.depth[1, 4, 6] = np.nan
        self.mask[2] = 0
        self.rgb[4] = 255
        world = self.world()
        track = world.find("item")
        np.testing.assert_array_equal(track.valid, [True, False, False, True, True])
        np.testing.assert_allclose(track.bounds[0], [[-1, -1, 4], [1, 1, 4]])
        self.assertTrue(np.isnan(track.directions).all())
        report = world.describe()
        json.dumps(report, allow_nan=False)
        self.assertEqual(report["units"], "cm")
        self.assertEqual(report["cuts"], [4])
        self.assertEqual(
            report["tracks"]["item"]["frames_by_status"],
            {"observed": 3, "missing_depth": 1, "not_visible": 1},
        )
        self.assertIsNone(report["samples"][1]["objects"]["item"]["position"])

    def test_depth_order_uses_exclusive_pixels_and_camera_axis(self):
        other = np.roll(self.mask, 2, axis=2)
        other[1] = self.mask[1]
        self.depth[0, :, :7] = 2
        self.depth[0, :, 7] = 100
        self.depth[2, :, 8:] = 2
        world = self.world([self.camera.turn(yaw=90)] * 5, a=self.mask, b=other)
        self.assertEqual(world.occlusions, ((("a", "b"),), (), (("b", "a"),), (), ()))
        self.assertEqual(world.find("a").status[1], "ambiguous_overlap")
        self.assertEqual(world.find("a").camera_z[0], 2)
        self.assertAlmostEqual(world.find("a").positions[0, 0], 2)
        self.assertEqual(world.overlaps[1], (("a", "b"),))
        samples = world.describe()["samples"]
        self.assertEqual(
            [s["near_to_far"] for s in samples[:4]],
            [[["a"], ["b"]], [], [["b"], ["a"]], [["a", "b"]]],
        )

    def test_rotation_and_repetition_are_not_new_camera_centers(self):
        self.depth[:] = np.nan
        world = self.world(
            [self.camera.turn(yaw=i * 10) for i in range(5)],
            x=self.mask,
            y=self.mask * 0.8,
        )
        report = world.describe(max_frames=2, max_tracks=1)
        self.assertFalse(report["camera_translation_observed"])
        self.assertEqual([s["frame"] for s in report["samples"]], [0, 4])
        self.assertEqual(report["omitted_tracks"], 1)
        self.assertIsNone(report["tracks"]["x"]["observed_bounds"])
        json.dumps(report, allow_nan=False)
        with self.assertRaises(KeyError):
            world.find("never detected")

    def test_rejects_relative_depth_and_unregistered_data(self):
        analysis = analyze(self.rgb, depth=self.mask)
        cameras = [self.camera] * 5
        for depth in (
            self.mask,
            self.depth[:-1],
            -self.depth,
            self.depth * np.inf,
            self.depth.astype(bool),
        ):
            with self.assertRaises(ValueError):
                WorldScene(analysis, cameras, depth, units="m")
        for views, units in [
            (cameras[:-1], "cm"),
            ([Camera.from_fov((9, 13), 60)] * 5, "cm"),
            (cameras, " "),
        ]:
            with self.assertRaises(ValueError):
                WorldScene(analysis, views, self.depth, units=units)
