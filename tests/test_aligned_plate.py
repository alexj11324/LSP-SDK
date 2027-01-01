import unittest
from importlib.util import find_spec

if find_spec("torch") is None:
    raise unittest.SkipTest("aligned background recovery requires PyTorch")

import torch
import torch.nn.functional as F

from lsp.camera import background_taps
from lsp.scene import _pixel_stats


class AlignedPlateTests(unittest.TestCase):
    def setUp(self):
        self.stem = torch.nn.Conv3d(3, 2, 3, bias=False)
        with torch.no_grad():
            self.stem.weight.zero_()
            self.stem.weight[0, 1, :, 1, 1] = torch.tensor([1, 3, 7])
            self.stem.weight[1, 2, :, 0, 2] = torch.tensor([2, 5, 9])
        self.frames = torch.zeros(7, 32, 64, 3, dtype=torch.uint8)
        self.mask = torch.zeros(7, 32, 64)

    def test_camera_relative_occlusion_recovery_matches_clean_frames_per_tap(self):
        shifts = [(0, 0), (5, 2), (-6, -1), (8, 1), (-9, 2), (3, -4), (7, 3)]
        clean = self.frames.clone()
        for i, (dx, dy) in enumerate(shifts):
            clean[i, 12 + dy : 20 + dy, 30 + dx : 34 + dx, 1:] = 255
            if i >= 4:
                self.mask[i, 10 + dy : 22 + dy, 28 + dx : 36 + dx] = 1
        observed = clean.clone()
        observed[self.mask.bool()] = 170
        provider = background_taps(
            observed.numpy(),
            self.mask,
            self.stem,
            offsets=[(x / 64, y / 32) for x, y in shifts],
        )
        pixels = clean.permute(0, 3, 1, 2).float()[:, :, None] / 255
        mean, std = _pixel_stats(pixels)
        for delay in range(3):
            valid, tap = provider(delay, 4, 3)
            self.assertEqual(valid.shape, (3, 1, 32, 64))
            self.assertTrue(valid[:, 0][self.mask[4:].bool()].all())
            expected = F.conv2d(
                ((pixels[4:] - mean) / std).squeeze(2),
                self.stem.weight[:, :, 2 - delay],
                padding=1,
            )
            good = valid.expand_as(tap)
            torch.testing.assert_close(tap[good], expected[good])
            self.assertFalse(tap.requires_grad)
            torch.testing.assert_close(provider(delay, 5, 1)[1], tap[1:2])

    def test_unseen_strips_and_partly_sampled_pixels_cannot_supply_texture(self):
        self.frames.fill_(180)
        offsets = [(0, 0)] * 2 + [(8.5 / 64, -3.5 / 32)] * 5
        provider = background_taps(
            self.frames.numpy(), self.mask, self.stem, offsets=offsets
        )
        valid, taps = provider(0, 0, 7)
        self.assertTrue(taps.isfinite().all())
        # Only two observations exist in the first camera's right and top strips.
        self.assertFalse(valid[0, :, :, -10:].any())
        self.assertFalse(valid[0, :, :5].any())
        self.assertTrue(valid[0, :, 5:, :-10].all())
        # Reprojection leaves a different edge unsupported, plus the stem radius.
        self.assertFalse(valid[-1, :, :, :10].any())
        self.assertFalse(valid[-1, :, -5:].any())
        self.assertTrue(valid[-1, :, 8:22, 15:54].all())

    def test_even_subtolerance_padding_and_fully_offscreen_views_are_invalid(self):
        offsets = [(0, 0)] * 5 + [(1e-8, 0), (-1.25, 0)]
        provider = background_taps(
            self.frames.numpy(), self.mask, self.stem, offsets=offsets
        )
        valid, taps = provider(0, 5, 2)
        self.assertFalse(valid[0, :, :, :2].any())
        self.assertTrue(valid[0, :, :, 2:].all())
        self.assertFalse(valid[1].any())
        self.assertTrue(taps.isfinite().all())

    def test_zero_drift_matches_static_reflected_taps_and_rejects_outliers(self):
        self.stem.spatial_padding_mode = "reflect"
        self.frames[:, :, ::2] = 100
        self.frames[0, :, 10:15] = 220
        self.frames[:3, :, 30:34] = 255
        static, taps = background_taps(self.frames.numpy(), self.mask, self.stem)
        provider = background_taps(
            self.frames.numpy(), self.mask, self.stem, offsets=torch.zeros(7, 2)
        )
        self.assertTrue(static[0, :, 11].all())
        self.assertFalse(static[0, :, 31].any())
        for delay, expected in enumerate(taps):
            valid, actual = provider(delay, 2, 1)
            self.assertTrue(torch.equal(valid[0], static))
            torch.testing.assert_close(actual, expected)

    def test_bad_tracks_and_chunks_fail_early(self):
        frames = self.frames.numpy()
        for bad in ([(0, 0)] * 6, [(0.1, 0)] * 7, [(0, 0)] * 6 + [(0, float("nan"))]):
            with self.assertRaises(ValueError):
                background_taps(frames, self.mask, self.stem, offsets=bad)
        provider = background_taps(
            frames, self.mask, self.stem, offsets=torch.zeros(7, 2)
        )
        for chunk in ((3, 0, 1), (0, -1, 1), (0, 0, 0), (2, 5, 3)):
            with self.assertRaises(ValueError):
                provider(*chunk)
