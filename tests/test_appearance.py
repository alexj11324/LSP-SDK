from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch
import torch.nn.functional as F
from PIL import Image

from lsp.appearance import grade
from lsp.scene import _edit_temporal_taps, _h3_stem_tiles, _pixel_stats


class AppearanceTests(TestCase):
    def setUp(self):
        self.frames = [Image.new("RGB", (9, 5), (80, 96, 128)) for _ in range(5)]
        self.mask = torch.ones(5, 5, 9)
        self.stem = torch.nn.Conv3d(3, 4, 3)

    def test_reference_matches_causal_stem_across_chunks_and_edges(self):
        reference = Image.new("RGB", (3, 2), (200, 50, 80))
        mask = self.mask.clone()
        mask[:, :, 2:] = 0
        mask[1, :, :2] = 0.5
        mix = torch.tensor([0, 1, 0, 0, 1.0])
        base = (
            torch.tensor([80, 96, 128]).view(1, 3, 1, 1, 1).expand(1, 3, 5, 5, 9) / 255
        )
        mean, std = _pixel_stats(base)
        for reflect in (False, True):
            self.stem.spatial_padding_mode = "reflect" if reflect else "zeros"
            editors = grade(
                self.frames,
                self.stem,
                mask=mask,
                reference=reference,
                reference_mix=mix,
            )
            with patch("lsp.scene._STEM_CHUNK_ELEMENTS", 4 * 5 * 9):
                actual = _edit_temporal_taps(self.stem, (base - mean) / std, editors)
            # Full-strength matches the flat reference. Compare a direct causal convolution.
            target = torch.tensor([200, 50, 80]).view(1, 3, 1, 1, 1) / 255
            expected = torch.lerp(base, target, mask * mix[:, None, None])
            pixels = (expected - mean) / std
            pixels = F.pad(
                pixels, (1, 1, 1, 1, 0, 0), mode="reflect" if reflect else "constant"
            )
            direct = self.stem(F.pad(pixels, (0, 0, 0, 0, 2, 0)))
            torch.testing.assert_close(actual, direct)

    def test_h3_clip_reset_and_short_tail_use_global_source_offsets(self):
        stem = self.stem
        stem.spatial_padding_mode = "reflect"
        vae = SimpleNamespace(
            encoder=SimpleNamespace(conv_in=stem),
            config=SimpleNamespace(clip_length=4),
            use_tiling=False,
        )
        pixels = torch.zeros(1, 3, 5, 5, 9)
        mask = torch.zeros_like(self.mask)
        mask[-1] = 1
        edits = grade(self.frames, stem, mask=mask, exposure=[0, 0, 0, 0, 1])
        first, last = list(_h3_stem_tiles(vae, pixels, edits, True))
        self.assertEqual((first[1], last[1]), (4, 5))
        self.assertFalse(first[0].any())
        self.assertTrue(last[0].any())
        # One real frame in the last clip, so only its current tap contributes.
        current = edits[0](torch.zeros(1, 4, 1, 5, 9), 4)
        torch.testing.assert_close(last[0], current.expand_as(last[0]))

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
        features = torch.zeros(1, 3, 3, 5, 9)
        result = edit(features, 0)
        self.assertTrue((result[0, :, 0, 2, 4] > result[0, :, 0, 2, 5]).all())
        torch.testing.assert_close(result[0, :, 0, 2, 5], result[0, :, 2, 2, 5])
        torch.testing.assert_close(result[0, :, 0, 2, 4], result[0, :, 1, 2, 0])
        self.assertFalse(features.any())

    def test_color_saturation_and_neutral_edits(self):
        stem = torch.nn.Conv3d(3, 3, 3, bias=False)
        with torch.no_grad():
            stem.weight.zero_()
            stem.weight[:, :, 2, 1, 1] = torch.eye(3)
        features = torch.zeros(1, 3, 5, 5, 9)
        edit = grade(
            self.frames,
            stem,
            mask=self.mask,
            rgb_gain=[(1, 0, 0)] + [(1, 1, 1)] * 4,
            saturation=[1, 0, 1, 1, 1],
        )[0]
        result = edit(features, 0)
        _, std = _pixel_stats(result)
        rgb = result * std + torch.tensor([80, 96, 128]).view(1, 3, 1, 1, 1) / 255
        torch.testing.assert_close(rgb[0, :, 0, 0, 0], torch.tensor([80.0, 0, 0]) / 255)
        gray = rgb[0, :, 1, 0, 0]
        torch.testing.assert_close(gray, gray[0].expand_as(gray))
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
