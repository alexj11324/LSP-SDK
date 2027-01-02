import unittest
from importlib.util import find_spec

if find_spec("numpy") is None:
    raise unittest.SkipTest("camera calibration requires NumPy")

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from lsp.calibration import fit_camera
from lsp.spatial import Camera, triangulate


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(3)
        self.first = Camera.from_fov((960, 540), 73).turn(-25, 5).translate((3, -2, 1))
        self.target = Camera(
            (1280, 720),
            [[850, 10, 614], [0, 900, 354], [0, 0, 1]],
            self.first.turn(-5, 2, 4)
            .translate((0.6, -0.2, 0.3), local=True)
            .camera_to_world,
        )
        self.camera = Camera(self.target.size, self.target.intrinsics)
        self.ref_uv = self.rng.uniform(0.25, 0.75, (60, 2))
        self.depth = self.rng.uniform(4, 11, 60)
        self.xyz = self.first.unproject(self.ref_uv, self.depth)
        self.uv, _ = self.target.project(self.xyz)

    def test_registers_depth_anchors_in_the_reference_world_frame(self):
        self.xyz.flags.writeable = self.uv.flags.writeable = False
        fit = fit_camera(self.camera, self.xyz[:6], self.uv[:6])
        self.assertIsInstance(fit.camera, Camera)
        assert_allclose(
            fit.camera.camera_to_world, self.target.camera_to_world, atol=1e-9
        )
        self.assertEqual(fit.camera.size, self.target.size)
        assert_array_equal(fit.camera.intrinsics, self.target.intrinsics)
        self.assertEqual(fit.inlier_fraction, 1.0)
        self.assertLess(fit.rms_px, 1e-8)
        recovered = triangulate(
            [self.first, fit.camera], [self.ref_uv[-1], self.uv[-1]]
        )
        assert_allclose(recovered, self.xyz[-1], atol=1e-8)

    def test_noisy_observations_and_wrong_matches(self):
        uv = self.uv + self.rng.normal(0, 0.25, self.uv.shape) / self.target.size
        uv[::3] = self.rng.uniform(0, 1, uv[::3].shape)
        fit = fit_camera(self.camera, self.xyz, uv, max_error_px=1.5)
        expected = np.arange(len(uv)) % 3 != 0
        assert_array_equal(fit.inliers, expected)
        self.assertAlmostEqual(fit.inlier_fraction, 2 / 3)
        pixels = (fit.camera.project(self.xyz)[0] - uv) * self.target.size
        assert_allclose(fit.errors_px, np.linalg.norm(pixels, axis=1))
        self.assertAlmostEqual(
            fit.rms_px, np.sqrt((pixels[expected] ** 2).sum(1).mean())
        )
        self.assertLess(fit.rms_px, 0.45)
        assert_allclose(fit.camera.position, self.target.position, atol=0.005)
        assert_allclose(fit.camera.rotation, self.target.rotation, atol=0.001)

    def test_units_are_inherited_from_landmarks(self):
        for scale in (1e-10, 1000, 1e10):
            fit = fit_camera(self.camera, self.xyz * scale, self.uv)
            assert_allclose(
                fit.camera.position / scale, self.target.position, atol=1e-9
            )
            assert_allclose(fit.camera.rotation, self.target.rotation, atol=1e-9)

    def test_observations_behind_the_camera_have_no_finite_pixel_error(self):
        xyz = self.xyz.copy()
        xyz[:3] = 2 * self.target.position - xyz[:3]
        fit = fit_camera(self.camera, xyz, self.uv)
        self.assertTrue(np.isinf(fit.errors_px[:3]).all())
        self.assertFalse(fit.inliers[:3].any())
        self.assertTrue(fit.inliers[3:].all())
        self.assertLess(fit.rms_px, 1e-8)

    def test_rejects_degenerate_geometry_and_unreliable_matches(self):
        plane = self.first.unproject(self.ref_uv, 6)
        plane_with_outliers = plane.copy()
        plane_with_outliers[::4] += (1, 1, 1)
        line = self.first.unproject(np.full_like(self.ref_uv, 0.5), self.depth)
        behind = self.target.position * 2 - self.xyz
        for xyz, uv in (
            (plane, self.target.project(plane)[0]),
            (plane_with_outliers, self.target.project(plane)[0]),
            (line, self.target.project(line)[0]),
            (behind, self.uv),
            (self.xyz, self.rng.uniform(size=self.uv.shape)),
            (self.xyz, np.repeat(self.uv[:1], len(self.uv), axis=0)),
        ):
            with self.subTest(points=xyz[0]), self.assertRaises(ValueError):
                fit_camera(self.camera, xyz, uv)

    def test_rejects_invalid_input_before_fitting(self):
        for xyz, uv, threshold in (
            (self.xyz[:5], self.uv[:5], 2),
            (self.xyz[:, :2], self.uv, 2),
            (self.xyz, self.uv[1:], 2),
            (self.xyz, self.uv * np.nan, 2),
            (self.xyz, self.uv + 1, 2),
            (self.xyz, self.uv, True),
            (self.xyz, self.uv, 0),
            (self.xyz, self.uv, np.inf),
        ):
            with self.subTest(threshold=threshold), self.assertRaises(ValueError):
                fit_camera(self.camera, xyz, uv, max_error_px=threshold)
