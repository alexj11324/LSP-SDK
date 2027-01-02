import unittest
from importlib.util import find_spec

if find_spec("torch") is None:
    raise unittest.SkipTest("camera controls require PyTorch")

import torch

from lsp.optics import CameraPath
from lsp.scene import _edit_temporal_taps


class OpticsTests(unittest.TestCase):
    def test_follow_zoom_and_stabilize_reuse_the_input_clock(self):
        path = CameraPath(3)
        drift = [(0, 0), (1 / 17, 1 / 9), (2 / 17, 2 / 9)]
        centers = [(0.5 + dx, 0.5 + dy) for dx, dy in drift]
        x = torch.zeros(1, 1, 3, 9, 17)
        for i in range(3):
            x[0, 0, i, 4 + i, 8 + i] = 1
        stable = path.stabilize(drift).editor()(x, 0)
        torch.testing.assert_close(stable, x[:, :, :1].expand_as(x))
        framed = path.follow(centers, target=(6.5 / 17, 3.5 / 9)).lens(
            50 + 50 * path.time
        )
        out = framed.editor()(x, 0)
        torch.testing.assert_close(out[0, 0, :, 3, 6], torch.ones(3))
        self.assertAlmostEqual(out[0, 0, 2, 3, 7].item(), 0.5, places=5)
        self.assertTrue(torch.equal(path.editor()(x, 0), x))

    def test_pan_tracks_taps_by_source_time_and_reports_canvas_edges(self):
        from torch.nn.functional import pad

        missing = torch.ones(4, 8, 16, dtype=torch.bool)
        path = CameraPath(4)
        edit = path.pan(3 * path.time / 16, -1 / 8).editor(missing=missing)
        x = torch.zeros(1, 1, 3, 8, 16)
        x[..., 4, 6] = 1
        stem = torch.nn.Conv3d(1, 1, 3, bias=False, padding=(0, 1, 1))
        with torch.no_grad():
            stem.weight.zero_()
            stem.weight[:, :, :, 1, 1] = 1
        actual = _edit_temporal_taps(stem, x, edit, offset=1)
        target = torch.zeros_like(x)
        for i in range(3):
            target[0, 0, i, 3, 7 + i] = 1
            self.assertTrue(missing[i + 1, :, : i + 1].all())
            self.assertTrue(missing[i + 1, -1].all())
            self.assertFalse(missing[i + 1, :-1, i + 1 :].any())
        torch.testing.assert_close(actual, stem(pad(target, (0, 0, 0, 0, 2, 0))))
        self.assertTrue(missing[0].all())

    def test_parallax_reveals_background_and_nearest_plane_wins(self):
        x = torch.ones(1, 2, 1, 8, 16, dtype=torch.bfloat16)
        x[..., 4:8] = 9
        depth = torch.zeros(1, 8, 16)
        depth[..., 4:8] = 1
        missing = torch.empty_like(depth, dtype=torch.bool)
        edit = CameraPath(1).orbit(0.25, pivot=0).editor(depth, missing=missing)
        expected = torch.ones_like(x)
        expected[..., 8:12] = 9
        torch.testing.assert_close(edit(x, 0), expected)
        self.assertTrue(torch.equal(missing, depth.bool()))
        missing.zero_()
        torch.testing.assert_close(edit(x, 0, delay=2), expected)
        self.assertFalse(missing.any())

    def test_dolly_scales_near_more_and_pullback_marks_unsupported_pixels(self):
        x = torch.arange(9.0).expand(1, 1, 2, 5, 9)
        depth = torch.zeros(2, 5, 9)
        depth[1] = 1
        path = CameraPath(2)
        out = path.dolly(0.5).editor(depth)(x, 0)
        self.assertAlmostEqual(out[0, 0, 1, 2, 8].item(), 6, places=5)
        self.assertGreater(out[0, 0, 0, 2, 8].item(), 7)
        missing = torch.empty_like(depth, dtype=torch.bool)
        path.zoom(0.5).editor(missing=missing)(x, 0)
        self.assertTrue(missing[:, :, 0].all())
        self.assertFalse(missing[:, 2, 2:7].any())

    def test_rack_focus_blurs_only_its_own_plane(self):
        x = torch.zeros(1, 1, 2, 8, 16)
        x[..., 4, 4] = 1
        x[..., 8:] = 10
        x[..., 4, 12] = 11
        depth = torch.zeros(2, 8, 16)
        depth[..., 8:] = 1
        path = CameraPath(2)
        out = path.focus(path.time, blur=1).editor(depth)(x, 0)
        torch.testing.assert_close(out[:, :, 0, :, :8], x[:, :, 0, :, :8])
        torch.testing.assert_close(out[:, :, 1, :, 8:], x[:, :, 1, :, 8:])
        self.assertAlmostEqual(out[0, 0, 1, 4, 4].item(), 1 / 9)
        self.assertAlmostEqual(out[0, 0, 0, 4, 12].item(), 10 + 1 / 9, places=5)
        self.assertAlmostEqual(out[0, 0, 0, 4, 8].item(), 10, places=5)
        self.assertEqual(out[0, 0, 1, 4, 7].item(), 0)

    def test_invalid_paths_and_unaligned_maps(self):
        path = CameraPath(2)
        for invalid in (
            lambda: path.orbit(0.1).editor(),
            lambda: path.focus(0.5).editor(),
            lambda: path.dolly(0.3).editor(),
            lambda: path.dolly(1),
            lambda: path.pan([0]),
            lambda: path.lens(0),
            lambda: path.zoom(float("inf")),
            lambda: path.stabilize([(0, 0)]),
            lambda: path.follow([(0.5, 0.5), (1.2, 0)]),
            lambda: path.focus(0.5, -1),
            lambda: path.editor(torch.full((2, 4, 4), float("nan"))),
            lambda: path.editor(missing=torch.ones(2, 4, 4)),
            lambda: path.editor(torch.ones(2, 4, 4))(torch.zeros(1, 1, 2, 4, 8), 0),
            lambda: path.editor()(torch.zeros(1, 1, 2, 4, 4), 1),
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                invalid()
