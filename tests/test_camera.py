import unittest
from importlib.util import find_spec

if find_spec("torch") is None:
    raise unittest.SkipTest("camera edits require PyTorch")

import torch

from lsp.camera import _continue_edges, reframe


class CameraTests(unittest.TestCase):
    def test_hidden_lines_extend_from_either_side_without_copying_moving_pixels(self):
        plate = torch.full((3, 64, 384), 0.15)
        plate[:, 28:34, :168] = 0.85
        known = torch.ones(1, 64, 384, dtype=torch.bool)
        known[:, :, 168:293] = False
        plate[:, :, 168:293] = torch.nan
        for turn in range(4):
            a, b = (x.rot90(turn, (-2, -1)) for x in (plate, known))
            updated, valid = _continue_edges(a, b, ~b)
            self.assertTrue(torch.equal(updated[:, b[0]], a[:, b[0]]))
            support = valid.rot90(-turn, (-2, -1))[0]
            self.assertTrue(support[28:34, 168:197].all())
            self.assertFalse(support[:, 210:255].any())
            self.assertFalse(support[:15, 168:293].any())
            self.assertFalse(support[28:34, 280:293].any())
            values = updated.rot90(-turn, (-2, -1))[:, 28:34, 168:197]
            torch.testing.assert_close(values, torch.full_like(values, 0.85))
        _, valid = _continue_edges(plate, known, torch.zeros_like(known))
        self.assertTrue(torch.equal(known, valid))

    def test_a_single_bright_point_is_not_a_line(self):
        plate = torch.full((3, 48, 256), 0.13)
        plate[:, 20, 119] = 1
        known = torch.ones(1, 48, 256, dtype=torch.bool)
        known[:, :, 120:] = False
        _, valid = _continue_edges(plate, known, ~known)
        self.assertTrue(torch.equal(known, valid))

    def test_projection_connects_a_bar_when_the_subject_hides_it_in_every_frame(self):
        import numpy as np

        from lsp.camera import background_taps, encoder_camera

        mask = torch.zeros(5, 96, 384)
        mask[:, 16:80, 128:192] = 1
        frames = np.zeros((5, 96, 384, 3), dtype=np.uint8)
        frames[:, 45:52, 192:] = 255
        frames[:, 16:80, 128:192, 0] = 255
        stem = torch.nn.Conv3d(3, 1, 3, bias=False)
        with torch.no_grad():
            stem.weight.zero_()
            stem.weight[0, 1, :, 1, 1] = 1
        exposure = torch.zeros(2, *mask.shape, dtype=torch.bool)
        project = encoder_camera(
            mask,
            torch.ones_like(mask),
            [(0.05, 0)] * len(mask),
            background=background_taps(frames, mask, stem),
            exposure=exposure,
        )
        response = (torch.from_numpy(frames[..., 1]).float() / 255 - 0.456) / 0.224
        projected = project[0](response[None, None], 0)
        self.assertTrue((projected[0, 0, :, 48, 198:222] > 2).all())
        self.assertFalse(exposure[0, :, 48, 198:222].any())
        self.assertTrue((projected[0, 0, :, 48, 140:190] < 0).all())

    def test_causal_windows_and_zero_motion(self):
        grid = torch.randn(1, 24, 37, 3, 11, dtype=torch.bfloat16)
        original = grid.clone()
        mask = torch.zeros(124, 48, 176)
        depth = torch.ones_like(mask)
        path = torch.zeros(124, 2)
        self.assertTrue(torch.equal(reframe(grid, mask, depth, path), original))
        path[[16, 17, 21, 123], 0] = 1 / 11
        # A single hair crosses a patch at the start of the F18..21 window.
        mask[18, 23, 64] = 1
        out = reframe(grid, mask, depth, path)
        still = [i for i in range(37) if i not in (4, 5, 6, 36)]
        self.assertTrue(torch.equal(out[:, :, still], original[:, :, still]))
        for i in (4, 5, 6, 36):
            torch.testing.assert_close(out[:, :, i, :, 9], original[:, :, i, :, 8])
        self.assertTrue(torch.equal(out[:, :, 6, 1, 4], original[:, :, 6, 1, 4]))
        torch.testing.assert_close(out[:, :, 5, 1, 4], original[:, :, 5, 1, 3])
        self.assertTrue(torch.equal(grid, original))

    def test_occlusion_and_disocclusion(self):
        grid = torch.ones(1, 24, 1, 5, 24)
        grid[..., 6:10] = 7
        grid[..., 15:17] = 100
        mask = torch.zeros(1, 80, 384)
        mask[..., 15 * 16 : 17 * 16] = 1
        depth = torch.zeros_like(mask)
        depth[..., 6 * 16 : 10 * 16] = 1
        out = reframe(grid, mask, depth, [(4 / 24, 0)])
        expected = torch.ones_like(grid)
        expected[..., 10:14] = 7
        expected[..., 15:17] = 100
        torch.testing.assert_close(out, expected, atol=2e-5, rtol=0)

    def test_near_and_far_travel_down_and_right(self):
        grid = torch.zeros(1, 24, 1, 16, 32)
        grid[..., 4, 4] = grid[..., 4, 20] = 1
        mask = torch.zeros(1, 256, 512)
        depth = torch.zeros_like(mask)
        depth[..., 256:] = 1
        out = reframe(grid, mask, depth, [(5 / 32, 5 / 16)])
        self.assertGreater(out[0, 0, 0, 5, 5], 0.90)
        self.assertEqual(out[0, 0, 0, 9, 25], 1)
        self.assertLess(out[0, 0, 0, 4, 20].abs(), 0.01)

    def test_subpatch_texture_and_guard(self):
        grid = torch.zeros(1, 24, 1, 3, 20)
        grid[..., 1::4] = grid[..., 2::4] = 1
        mask = torch.zeros(1, 48, 320)
        mask[..., 16 * 8 : 16 * 9] = 1
        depth = torch.ones_like(mask)
        out = reframe(grid, mask, depth, [(0.5 / 20, 0)])
        # Cubic sampling keeps more contrast than linear interpolation.
        self.assertGreater(out[..., 2].mean() - out[..., 4].mean(), 1.2)
        guarded = reframe(grid, mask, depth, [(1 / 20, 0)])
        self.assertLess(guarded[..., 7].mean().item(), 0.3)
        self.assertTrue(torch.equal(reframe(grid, depth, depth, [(0.1, 0)]), grid))

    def test_does_not_transport_a_foreground_halo_into_open_sky(self):
        grid = torch.zeros(1, 24, 1, 5, 24)
        grid[..., 10] = 100
        grid[..., 11] = 7
        mask = torch.zeros(1, 80, 384)
        mask[..., 160:176] = 1
        out = reframe(grid, mask, torch.ones_like(mask), [(5 / 24, 0)])
        self.assertTrue(torch.equal(out[..., 10], grid[..., 10]))
        self.assertFalse(out[..., 14:].any())

    def test_invalid_maps_or_path(self):
        grid = torch.zeros(1, 24, 1, 2, 3)
        mask = torch.zeros(1, 32, 48)
        for field in (mask[:, :16], mask + 1.1, mask + torch.nan):
            with self.assertRaises(ValueError):
                reframe(grid, field, mask, [(0, 0)])
        for path in ([], [(0, torch.inf)]):
            with self.assertRaises(ValueError):
                reframe(grid, mask, mask, path)
