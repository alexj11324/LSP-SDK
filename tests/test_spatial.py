import unittest
from importlib.util import find_spec

if find_spec("numpy") is None:
    raise unittest.SkipTest("calibrated cameras require NumPy")

import numpy as np
from numpy.testing import assert_allclose

from lsp.spatial import Camera, camera_path, project_track, triangulate


class SpatialTests(unittest.TestCase):
    def setUp(self):
        self.camera = Camera.from_fov((8, 4), 90)

    def test_pixel_centers_with_axial_depth_and_nonpositive_depth(self):
        camera = self.camera
        uv = np.array([[0.5 / 8, 0.5 / 4], [7.5 / 8, 3.5 / 4]])
        assert_allclose(camera.unproject(uv, 4), [[-3.5, -1.5, 4], [3.5, 1.5, 4]])
        points = np.array([[1, 0, -1], [1, 0, 0], [3, 0, 1]])
        image, z = camera.project(points)
        assert_allclose(z, [-1, 0, 1])
        self.assertTrue(np.isnan(image[:2]).all())
        assert_allclose(image[2], [2, 0.5])

    def test_skewed_intrinsics_and_rigid_pose_round_trip_a_grid(self):
        pose = self.camera.turn(yaw=-25, pitch=17, roll=9).translate((3, -1, 2))
        k = np.array([[400, 12, 320], [0, 410, 230], [0, 0, 1]])
        camera = Camera((640, 480), k, pose.camera_to_world)
        uv = np.random.default_rng(4).uniform(size=(2, 5, 2))
        depth = np.array([[2], [4]])
        world = camera.unproject(uv, depth)
        predicted, z = camera.project(world)
        assert_allclose(predicted, uv, atol=1e-12)
        assert_allclose(z, np.broadcast_to(depth, (2, 5)))
        assert_allclose(
            camera.unproject((0.5, 230 / 480), 1), pose.position + pose.rotation[:, 2]
        )

    def test_true_yaw_changes_view_and_translation_produces_parallax(self):
        camera = self.camera
        right = camera.turn(yaw=45)
        uv, z = right.project([2, 0, 2])
        assert_allclose(uv, [0.5, 0.5])
        self.assertAlmostEqual(float(z), np.sqrt(8))
        assert_allclose(right.position, camera.position)
        assert_allclose(
            right.translate([0, 0, 1], local=True).position, [2**-0.5, 0, 2**-0.5]
        )
        assert_allclose(camera.turn(pitch=45).project([0, -2, 2])[0], [0.5, 0.5])
        assert_allclose(camera.turn(roll=90).rotation[:, 0], [0, 1, 0], atol=1e-14)
        shifted = camera.translate([1, 0, 0])
        assert_allclose(shifted.project([[0, 0, 2], [0, 0, 4]])[0][:, 0], [0.25, 0.375])

    def test_orbit_keeps_anchor_and_distance_but_moves_the_eye(self):
        anchor = np.array([2, -1, 4])
        camera = self.camera.look_at(anchor)
        turned = camera.orbit(anchor, yaw=75, pitch=-10)
        self.assertGreater(np.linalg.norm(turned.position - camera.position), 1)
        uv, z = turned.project(anchor)
        assert_allclose(uv, [0.5, 0.5])
        self.assertAlmostEqual(float(z), np.linalg.norm(anchor))
        self.assertAlmostEqual(np.linalg.norm(turned.position - anchor), float(z))
        assert_allclose(turned.rotation.T @ turned.rotation, np.eye(3), atol=1e-12)

    def test_sparse_poses_follow_short_arc_across_angle_wrap_and_at_half_turn(self):
        a = self.camera.turn(170)
        b = self.camera.turn(-170).translate([2, 4, 0])
        path = camera_path([(0, a), (4, b), (5, self.camera)], range(6))
        self.assertIs(path[4], b)
        assert_allclose(path[2].position, [1, 2, 0])
        assert_allclose(path[2].rotation, self.camera.turn(180).rotation, atol=1e-12)
        assert_allclose(path[1].rotation, self.camera.turn(175).rotation, atol=1e-12)
        (mid,) = camera_path([(0, self.camera), (2, self.camera.turn(180))], [1])
        assert_allclose(mid.rotation, self.camera.turn(90).rotation, atol=1e-12)

    def test_projected_scale_frustum_and_occlusion_use_the_tracked_pixel(self):
        depth = np.full((5, 4, 8), np.inf)
        depth[1, 2, 5] = 3
        depth[2, 2, 4] = 3.99
        points = [(0, 0, 2), (1, 0, 4), (0, 0, 4), (-5, 0, 4), (0, 0, -2)]
        track = project_track(
            [self.camera] * 5, points, size=(1, 1), depth=depth, tolerance=0.02
        )
        assert_allclose(track.size[:2], [[0.25, 0.5], [0.125, 0.25]])
        self.assertEqual(track.in_frame.tolist(), [True, True, True, False, False])
        self.assertEqual(track.occluded.tolist(), [False, True, False, False, False])
        self.assertEqual(track.visible.tolist(), [True, False, True, False, False])

    def test_triangulation_uses_baseline_and_rejects_parallel_rays(self):
        cameras = [self.camera, self.camera.translate([1, 0, 0])]
        assert_allclose(
            triangulate(cameras, [[0.5, 0.5], [0.375, 0.5]]), [0, 0, 4], atol=1e-12
        )
        for pair, uv in (
            (cameras, [[0.5, 0.5], [0.5, 0.5]]),
            (cameras, [[0.5, 0.5], [0.625, 0.5]]),
            ([self.camera, self.camera.turn(15)], [[0.5, 0.5]] * 2),
        ):
            with self.assertRaises(ValueError):
                triangulate(pair, uv)

    def test_invalid_calibration_and_tracks(self):
        cam = self.camera
        for invalid in (
            lambda: Camera.from_fov((8, 4), 180),
            lambda: Camera.from_fov((0, 4), 60),
            lambda: Camera((8, 4), np.eye(3), np.diag([-1, 1, 1, 1])),
            lambda: Camera((8, 4), np.eye(3), np.diag([1, 1, 2, 1])),
            lambda: Camera((8, 4), np.diag([1, 0, 1])),
            lambda: cam.turn(yaw=np.nan),
            lambda: cam.unproject([0, 0], 0),
            lambda: cam.look_at((0, -1, 0)),
            lambda: camera_path([(0, cam), (0, cam)], [0]),
            lambda: camera_path([(0, cam), (2, cam)], [3]),
            lambda: project_track([cam], (0, 0, 1), depth=np.zeros((1, 4, 8))),
            lambda: project_track([cam], 1),
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                invalid()
