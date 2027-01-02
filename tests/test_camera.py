import unittest
from importlib.util import find_spec

if find_spec("torch") is None:
    raise unittest.SkipTest("camera edits require PyTorch")

import torch

from lsp.camera import background_taps, encoder_camera, reframe


class CameraTests(unittest.TestCase):
    def test_persistently_hidden_lines_remain_unobserved(self):
        import numpy as np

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
        background = background_taps(frames, mask, stem)
        self.assertFalse(background[0][:, 16:80, 128:192].any())
        project = encoder_camera(
            mask,
            torch.ones_like(mask),
            [(0.05, 0)] * len(mask),
            background=background,
            exposure=exposure,
        )
        response = (torch.from_numpy(frames[..., 1]).float() / 255 - 0.456) / 0.224
        projected = project[0](response[None, None], 0)
        self.assertTrue(exposure[0, :, 48, 198:208].all())
        self.assertFalse(exposure[0, :, 48, 225:].any())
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

    def test_encoder_camera_casts_background_taps_dtype_and_device(self):
        mask = torch.zeros(3, 16, 32)
        mask[:, 4:12, 10:18] = 1
        depth = torch.ones_like(mask)
        reliable = torch.ones(1, 16, 32, dtype=torch.bool)
        # Background taps in bfloat16 must cast cleanly to float32 inside encoder_camera.
        taps = tuple(
            torch.full((1, 4, 16, 32), 2.5, dtype=torch.bfloat16) for _ in range(3)
        )
        edits = encoder_camera(
            mask, depth, [(0.05, 0.0)] * 3, background=(reliable, taps)
        )
        features = torch.zeros(1, 4, 3, 16, 32, dtype=torch.float32)
        out = edits[0](features, 0)
        self.assertEqual(out.dtype, torch.float32)
        self.assertTrue(torch.isfinite(out).all())
        # Reference with float32 taps must match closely.
        taps_f32 = tuple(t.float() for t in taps)
        ref = encoder_camera(
            mask, depth, [(0.05, 0.0)] * 3, background=(reliable, taps_f32)
        )[0](features, 0)
        torch.testing.assert_close(out, ref)

    def test_reframe_near_border_object_does_not_smear_into_exposed_edge(self):
        grid = torch.ones(1, 24, 1, 5, 24)
        # Near-plane object touching the left border (cols 0..3) with value 50.
        grid[..., :4] = 50.0
        mask = torch.zeros(1, 80, 384)
        depth = torch.zeros_like(mask)
        depth[..., : 4 * 16] = 1.0
        out = reframe(grid, mask, depth, [(6 / 24, 0.0)])
        # Newly exposed left border must show far background (1.0), not smeared near plane (50.0).
        torch.testing.assert_close(out[..., :5], torch.ones_like(out[..., :5]))
        # The near object itself shifts cleanly right to cols 6..9.
        torch.testing.assert_close(
            out[..., 6:10], torch.full_like(out[..., 6:10], 50.0), atol=1e-4, rtol=0
        )

    def test_invalid_maps_or_path(self):
        grid = torch.zeros(1, 24, 1, 2, 3)
        mask = torch.zeros(1, 32, 48)
        for field in (mask[:, :16], mask + 1.1, mask + torch.nan):
            with self.assertRaises(ValueError):
                reframe(grid, field, mask, [(0, 0)])
        for path in ([], [(0, torch.inf)]):
            with self.assertRaises(ValueError):
                reframe(grid, mask, mask, path)
