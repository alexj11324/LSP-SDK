from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch
import torch.nn.functional as F
from PIL import Image

from lsp.appearance import grade
from lsp.scene import _h3_stem_tiles, _pixel_stats


class AppearanceTests(TestCase):
    def setUp(self):
        self.frames = [Image.new("RGB", (9, 5), (80, 96, 128)) for _ in range(5)]
        self.mask = torch.ones(5, 5, 9)
        self.stem = torch.nn.Conv3d(3, 4, 3)

    def test_reference_matches_feature_statistics_without_rewriting_images(self):
        reference = Image.new("RGB", (3, 2), (200, 50, 80))
        source_bytes = [frame.tobytes() for frame in self.frames]
        ref_bytes = reference.tobytes()
        weights = self.stem.weight.detach().clone()
        mask = self.mask.clone()
        mask[:, :, 3:] = 0
        features = torch.randn(1, 4, 5, 5, 9)
        original = features.clone()
        ref = (
            torch.tensor([200, 50, 80]).view(1, 3, 1, 1, 1).expand(1, 3, 1, 2, 3) / 255
        )
        mean, std = _pixel_stats(ref)
        for reflect in (False, True):
            self.stem.spatial_padding_mode = "reflect" if reflect else "zeros"
            editors = grade(
                self.frames,
                self.stem,
                mask=mask,
                reference=reference,
                reference_mix=[0, 1, 1, 1, 1],
            )
            padded = F.pad(
                (ref - mean) / std,
                (1, 1, 1, 1, 0, 0),
                mode="reflect" if reflect else "constant",
            )
            for delay, edit in enumerate(editors):
                # One unmodified reference frame at this delay, all other inputs absent.
                raw = F.pad(padded, (0, 0, 0, 0, 2 - delay, delay))
                expected = self.stem(raw).mean((2, 3, 4)) - self.stem.bias
                with patch("torch.nn.functional.conv3d", side_effect=AssertionError):
                    out = edit(features, 0)
                    tail = edit(features[:, :, 2:], 2)
                torch.testing.assert_close(out[:, :, 2:], tail)
                torch.testing.assert_close(out[:, :, 2, :, :3].mean((2, 3)), expected)
                self.assertTrue(torch.equal(out[:, :, 0], features[:, :, 0]))
                self.assertTrue(torch.equal(out[..., 3:], features[..., 3:]))
                torch.testing.assert_close(
                    out[..., 0] - out[..., 1], features[..., 0] - features[..., 1]
                )
        self.assertTrue(torch.equal(features, original))
        self.assertTrue(torch.equal(weights, self.stem.weight))
        self.assertEqual(source_bytes, [frame.tobytes() for frame in self.frames])
        self.assertEqual(ref_bytes, reference.tobytes())

    def test_grade_uses_actual_incoming_features_without_reading_source_pixels(self):
        mask = self.mask.clone()
        mask[..., 1] = 0.25
        x = torch.randn(1, 4, 5, 5, 9)
        mean, std = _pixel_stats(self.stem.weight)
        zero = (
            self.stem.weight.detach()[:, :, 2].sum((2, 3)) @ (mean / std).reshape(3)
        ).view(1, 4, 1, 1, 1)
        with (
            patch.object(Image.Image, "convert", side_effect=AssertionError),
            patch.object(Image.Image, "tobytes", side_effect=AssertionError),
            patch("torch.nn.functional.conv3d", side_effect=AssertionError),
        ):
            edit = grade(self.frames, self.stem, mask=mask, exposure=1)[0]
            torch.testing.assert_close(edit(x, 0), x * (1 + mask) + mask * zero)
            # True black (response = -zero) stays fixed under multiplicative exposure;
            # ImageNet mid-gray (response = 0) brightens by +zero (+1 stop).
            black = -zero.expand_as(x)
            torch.testing.assert_close(edit(black, 0), black)
            torch.testing.assert_close(
                edit(torch.zeros_like(x), 0), mask.expand_as(x) * zero
            )

    def test_exposure_matches_photometric_linear_rgb_including_dark_objects(self):
        torch.manual_seed(7)
        stem = torch.nn.Conv3d(3, 8, 3, bias=False)
        stem.spatial_padding_mode = "reflect"
        # Include dark maroon (like a dark red car), midtone, and pure black.
        rgb = torch.zeros(1, 3, 5, 5, 9)
        rgb[:, :, :, :2, :] = torch.tensor([51, 13, 13]).view(1, 3, 1, 1, 1) / 255.0
        rgb[:, :, :, 2:4, :] = torch.tensor([120, 115, 110]).view(1, 3, 1, 1, 1) / 255.0
        # Row 4 stays pure black (0, 0, 0).
        mean, std = _pixel_stats(rgb)
        norm = (rgb - mean) / std
        from lsp.scene import _edit_temporal_taps

        for ev in (-1.0, 0.5, 1.0):
            with (
                patch.object(Image.Image, "convert", side_effect=AssertionError),
                patch.object(Image.Image, "tobytes", side_effect=AssertionError),
            ):
                editors = grade(self.frames, stem, mask=self.mask, exposure=ev)
            edited = _edit_temporal_taps(stem, norm, editors, delta_only=False)
            target_norm = (rgb * (2.0**ev) - mean) / std
            expected = _edit_temporal_taps(
                stem, target_norm, lambda t, _off: t, delta_only=False
            )
            torch.testing.assert_close(edited, expected, atol=1e-4, rtol=1e-4)

        # Positive-luminance filter confirms dark maroon gets brighter at +1 EV
        # rather than collapsing toward black.
        luma_stem = torch.nn.Conv3d(3, 1, 3, bias=False)
        luma_stem.spatial_padding_mode = "reflect"
        with torch.no_grad():
            luma_stem.weight.zero_()
            luma_stem.weight[0, :, 2, 1, 1] = torch.tensor([1.0, 1.0, 1.0])
        base = _edit_temporal_taps(luma_stem, norm, lambda t, _off: t, delta_only=False)
        brighter = _edit_temporal_taps(
            luma_stem,
            norm,
            grade(self.frames, luma_stem, mask=self.mask, exposure=1.0),
            delta_only=False,
        )
        darker = _edit_temporal_taps(
            luma_stem,
            norm,
            grade(self.frames, luma_stem, mask=self.mask, exposure=-1.0),
            delta_only=False,
        )
        self.assertTrue((brighter[:, :, :, :2, :] > base[:, :, :, :2, :]).all())
        self.assertTrue((darker[:, :, :, :2, :] < base[:, :, :, :2, :]).all())
        torch.testing.assert_close(
            brighter[:, :, :, 4:, :], base[:, :, :, 4:, :], atol=1e-5, rtol=1e-5
        )

    def test_h3_clip_reset_and_short_tail_use_global_source_offsets(self):
        stem = self.stem
        stem.spatial_padding_mode = "reflect"
        vae = SimpleNamespace(
            encoder=SimpleNamespace(conv_in=stem),
            config=SimpleNamespace(clip_length=4),
            use_tiling=False,
        )
        pixels = torch.randn(1, 3, 5, 5, 9)
        mask = torch.zeros_like(self.mask)
        mask[-1] = 1
        edits = grade(self.frames, stem, mask=mask, exposure=[0, 0, 0, 0, 1])
        original = pixels.clone()
        first, last = list(_h3_stem_tiles(vae, pixels, edits, True))
        self.assertTrue(torch.equal(pixels, original))
        self.assertEqual((first[1], last[1]), (4, 5))
        self.assertFalse(first[0].any())
        self.assertTrue(last[0].any())
        # One real frame in the last clip, so only its current tap contributes.
        current = F.conv3d(
            F.pad(pixels[:, :, -1:], (1, 1, 1, 1, 0, 0), mode="reflect"),
            stem.weight[:, :, 2:],
        )
        mean, std = _pixel_stats(stem.weight)
        zero = (
            stem.weight.detach()[:, :, 2].sum((2, 3)) @ (mean / std).reshape(3)
        ).view(1, -1, 1, 1, 1)
        torch.testing.assert_close(last[0], (current + zero).expand_as(last[0]))

    def test_spotlight_and_per_frame_controls(self):
        stem = torch.nn.Conv3d(3, 3, 3, bias=False)
        with torch.no_grad():
            stem.weight.zero_()
            stem.weight[:, :, 2, 1, 1] = torch.eye(3)
        frames = [Image.new("RGB", (9, 5), (70, 70, 70))] * 3
        edit = grade(
            frames,
            stem,
            mask=self.mask[:3],
            light_position=[(0.5, 0.5), (0.5 / 9, 0.5), (0, 0)],
            light_ev=[1, 1, 0],
            light_radius=0.2,
            exposure=[0, 0, 0.5],
        )[0]
        # Verify both bright (+1) and dark negative (-1.5) normalized features brighten at spotlight center.
        for fill in (1.0, -1.5):
            features = torch.full((1, 3, 3, 5, 9), fill)
            result = edit(features, 0)
            self.assertTrue((result[0, :, 0, 2, 4] > result[0, :, 0, 2, 5]).all())
            torch.testing.assert_close(result[0, :, 0, 2, 5], result[0, :, 2, 2, 5])
            torch.testing.assert_close(result[0, :, 0, 2, 4], result[0, :, 1, 2, 0])
            self.assertTrue((features == fill).all())

    def test_gain_and_opponent_selectivity_use_frozen_filters(self):
        stem = torch.nn.Conv3d(3, 3, 3, bias=False)
        with torch.no_grad():
            stem.weight.zero_()
            stem.weight[:, :, 2, 1, 1] = torch.tensor(
                [[1, 1, 1], [1, -1, 0], [0, 0, 1.0]]
            )
        mean, std = _pixel_stats(stem.weight)
        zero = stem.weight.detach()[:, :, 2].sum((2, 3)) @ (mean / std).reshape(3)
        features = torch.ones(1, 3, 5, 5, 9)
        edit = grade(
            self.frames,
            stem,
            mask=self.mask,
            rgb_gain=[(1, 2, 3)] + [(1, 1, 1)] * 4,
            saturation=[1, 0, 1, 1, 1],
        )[0]
        result = edit(features, 0)
        torch.testing.assert_close(
            result[0, :, 0, 0, 0], (1.0 + zero) * torch.tensor([2.0, 1.5, 3.0]) - zero
        )
        torch.testing.assert_close(
            result[0, :, 1, 0, 0], (1.0 + zero) * torch.tensor([1.0, 0.0, 1 / 3]) - zero
        )
        self.assertTrue(torch.equal(result[:, :, 2:], features[:, :, 2:]))
        for tap in grade(self.frames, self.stem, mask=self.mask):
            original = torch.randn(1, 4, 5, 5, 9)
            self.assertTrue(torch.equal(tap(original, 0), original))

    def test_invalid_controls_and_offsets(self):
        for bad in [
            {"exposure": float("nan")},
            {"saturation": -1},
            {"rgb_gain": [1, 2]},
            {"light_radius": 0},
            {"light_position": (1.1, 0)},
            {"light_ev": [1, 2]},
            {"reference_mix": 1.1},
            {"reference_mix": 0.5},
            {"reference": Image.new("L", (5, 5))},
            {"reference": "not an image"},
            {"mask": self.mask[1:]},
            {"mask": self.mask * float("nan")},
            {"mask": self.mask * 2},
        ]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                grade(self.frames, self.stem, **{"mask": self.mask, **bad})
        edit = grade(self.frames, self.stem, mask=self.mask)[0]
        with self.assertRaises(ValueError):
            edit(torch.zeros(1, 4, 2, 5, 9), 4)
