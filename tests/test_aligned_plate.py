import unittest
from importlib.util import find_spec
from unittest.mock import patch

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

    def test_sum_matches_frozen_causal_conv_at_reflected_edges(self):
        stem = torch.nn.Conv3d(3, 5, 3).eval().requires_grad_(False)
        stem.spatial_padding_mode = "reflect"
        image = torch.randint(0, 256, (32, 64, 3), dtype=torch.uint8)
        frames = image.expand(7, -1, -1, -1)
        valid, taps = background_taps(frames.numpy(), self.mask, stem)
        self.assertTrue(valid.all())
        pixels = frames.permute(3, 0, 1, 2)[None].float()
        mean, std = _pixel_stats(pixels)
        native = stem(
            F.pad((pixels / 255 - mean) / std, (1, 1, 1, 1, 0, 0), mode="reflect")
        )
        torch.testing.assert_close(
            sum(taps) + stem.bias[None, :, None, None], native[:, :, 0]
        )

    def test_median_is_taken_after_frozen_channel_mixing(self):
        # The two inputs have different median donors. Each observed sum but one
        # is identical, unlike the sum of the two independent input medians.
        self.frames[:3, :, :, :2] = torch.tensor([80, 96])
        self.frames[3:6, :, :, :2] = torch.tensor([96, 80])
        self.frames[6, :, :, :2] = 80
        original = self.frames.clone()
        stem = torch.nn.Conv3d(3, 7, 3)
        with torch.no_grad():
            stem.weight.zero_()
            stem.bias.fill_(19)
            for delay in range(3):
                stem.weight[:, :2, 2 - delay, 1, 1] = (delay + 1) * torch.tensor(
                    [0.229, 0.224]
                )
        weights = stem.weight.clone()
        with patch("lsp.scene._STEM_CHUNK_ELEMENTS", self.mask.numel() * 2):
            valid, taps = background_taps(self.frames.numpy(), self.mask, stem)
        self.assertTrue(valid.all())
        for delay, tap in enumerate(taps):
            expected = (176 / 255 - 0.485 - 0.456) * (delay + 1)
            torch.testing.assert_close(tap, torch.full((1, 7, 32, 64), expected))
            self.assertFalse(tap.requires_grad)
        self.assertTrue(torch.equal(original, self.frames))
        self.assertTrue(torch.equal(weights, stem.weight))

    def test_only_unmodified_inputs_enter_stem_and_only_features_move(self):
        from lsp.transport import _translate

        stem = torch.nn.Conv3d(3, 5, 3, bias=False)
        stem.spatial_padding_mode = "reflect"
        self.frames[:, :, 4:8, 1] = 224
        self.mask[0, :, 4:8] = 1
        offsets = [(0, 0)] * 6 + [(1.5 / 64, 0)]
        pixels = self.frames.permute(0, 3, 1, 2).float()[:, :, None]
        mean, std = _pixel_stats(pixels)
        expected = F.pad(
            ((pixels / 255 - mean) / std).squeeze(2), (1, 1, 1, 1), mode="reflect"
        )
        with (
            patch.object(F, "conv2d", wraps=F.conv2d) as conv,
            patch("lsp.transport._translate", wraps=_translate) as move,
        ):
            provider = background_taps(
                self.frames.numpy(), self.mask, stem, offsets=offsets
            )
            self.assertEqual(conv.call_count, 3)
            for delay, call in enumerate(conv.call_args_list):
                torch.testing.assert_close(call.args[0], expected, rtol=0, atol=0)
                self.assertTrue(torch.equal(call.args[1], stem.weight[:, :, 2 - delay]))
            valid, first = provider(0, 0, 1)
            snapshot = first.clone()
            first.zero_()
            self.assertTrue(torch.equal(provider(0, 0, 1)[1], snapshot))
            valid, tap = provider(0, 6, 1)
            self.assertFalse(valid[..., -1].any())
            self.assertTrue(valid[..., 16:48].all())
            self.assertEqual(tap.shape, (1, 5, 32, 64))
            self.assertEqual(conv.call_count, 3)
            self.assertEqual(
                {call.args[0].shape[1] for call in move.call_args_list}, {1, 5}
            )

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
