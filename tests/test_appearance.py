import itertools
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch
import torch.nn.functional as F
from PIL import Image

from lsp.appearance import _inward_feather, grade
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
        mean, std = _pixel_stats(stem.weight.double())
        mean_v = mean.reshape(3)
        std_v = std.reshape(3)
        w_mat = stem.weight.detach().double()[:, :, 2, 1, 1]
        luma = torch.tensor([0.2126, 0.7152, 0.0722], dtype=torch.float64)
        features = torch.ones(1, 3, 5, 5, 9)
        edit = grade(
            self.frames,
            stem,
            mask=self.mask,
            rgb_gain=[(1, 2, 3)] + [(1, 1, 1)] * 4,
            saturation=[1, 0, 1, 1, 1],
        )[0]
        result = edit(features, 0)
        # Frame 0: exact linear RGB gain diag(1, 2, 3) conjugated into ImageNet space.
        m0 = torch.diag(torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64))
        a0 = (1.0 / std_v)[:, None] * m0 * std_v[None, :]
        b0 = (m0 @ mean_v - mean_v) / std_v
        expected0 = (
            w_mat @ a0 @ torch.linalg.inv(w_mat) @ torch.ones(3, dtype=torch.float64)
            + w_mat @ b0
        ).float()
        torch.testing.assert_close(result[0, :, 0, 0, 0], expected0)
        # Frame 1: exact Rec.709 desaturation (saturation=0).
        m1 = torch.ones((3, 1), dtype=torch.float64) * luma[None, :]
        a1 = (1.0 / std_v)[:, None] * m1 * std_v[None, :]
        b1 = (m1 @ mean_v - mean_v) / std_v
        expected1 = (
            w_mat @ a1 @ torch.linalg.inv(w_mat) @ torch.ones(3, dtype=torch.float64)
            + w_mat @ b1
        ).float()
        torch.testing.assert_close(result[0, :, 1, 0, 0], expected1)
        # Frames 2: are neutral -> bit-for-bit unchanged.
        self.assertTrue(torch.equal(result[:, :, 2:], features[:, :, 2:]))
        for tap in grade(self.frames, self.stem, mask=self.mask):
            original = torch.randn(1, 4, 5, 5, 9)
            self.assertTrue(torch.equal(tap(original, 0), original))

    def test_128ch_reflect_stem_exact_linear_rgb_without_pixel_reads(self):
        from lsp.scene import _edit_temporal_taps

        torch.manual_seed(19)
        stem = torch.nn.Conv3d(3, 128, 3, bias=False).requires_grad_(False)
        stem.spatial_padding_mode = "reflect"
        frames = [Image.new("RGB", (9, 5), (128, 128, 128)) for _ in range(5)]
        mask = torch.ones(5, 5, 9)
        mean, std = _pixel_stats(stem.weight)

        # 1. Neutral gray (128, 128, 128) stays neutral gray under saturation=0.0 and 2.0.
        gray_rgb = torch.full((1, 3, 5, 5, 9), 128.0 / 255.0)
        gray_norm = (gray_rgb - mean) / std
        gray_base = _edit_temporal_taps(
            stem, gray_norm, lambda t, _off: t, delta_only=False
        )
        for sat in (0.0, 2.0):
            with (
                patch.object(Image.Image, "convert", side_effect=AssertionError),
                patch.object(Image.Image, "tobytes", side_effect=AssertionError),
            ):
                editors = grade(frames, stem, mask=mask, saturation=sat)
            edited = _edit_temporal_taps(stem, gray_norm, editors, delta_only=False)
            max_err = float((edited - gray_base).abs().max())
            self.assertLess(max_err, 1e-3)

        # 2. Pure blue (0, 0, 255) is uncorrupted by rgb_gain=(2, 1, 1).
        blue_rgb = torch.zeros(1, 3, 5, 5, 9)
        blue_rgb[:, 2] = 1.0
        blue_norm = (blue_rgb - mean) / std
        blue_base = _edit_temporal_taps(
            stem, blue_norm, lambda t, _off: t, delta_only=False
        )
        with (
            patch.object(Image.Image, "convert", side_effect=AssertionError),
            patch.object(Image.Image, "tobytes", side_effect=AssertionError),
        ):
            gain_editors = grade(frames, stem, mask=mask, rgb_gain=(2.0, 1.0, 1.0))
        blue_edited = _edit_temporal_taps(
            stem, blue_norm, gain_editors, delta_only=False
        )
        self.assertLess(float((blue_edited - blue_base).abs().max()), 1e-3)

        # 3. Mixed RGB colors under combined exposure + saturation + rgb_gain match exact linear RGB.
        mixed_rgb = torch.rand(1, 3, 5, 5, 9)
        mixed_norm = (mixed_rgb - mean) / std
        luma = torch.tensor([0.2126, 0.7152, 0.0722]).view(1, 3, 1, 1, 1)
        sat_val = 0.35
        gain_vec = torch.tensor([1.4, 0.85, 1.15]).view(1, 3, 1, 1, 1)
        ev_val = 0.5
        gray_y = (mixed_rgb * luma).sum(dim=1, keepdim=True)
        target_rgb = (
            (2.0**ev_val) * gain_vec * (sat_val * mixed_rgb + (1.0 - sat_val) * gray_y)
        )
        target_norm = (target_rgb - mean) / std
        expected = _edit_temporal_taps(
            stem, target_norm, lambda t, _off: t, delta_only=False
        )
        with (
            patch.object(Image.Image, "convert", side_effect=AssertionError),
            patch.object(Image.Image, "tobytes", side_effect=AssertionError),
        ):
            combo_editors = grade(
                frames,
                stem,
                mask=mask,
                exposure=ev_val,
                saturation=sat_val,
                rgb_gain=(1.4, 0.85, 1.15),
            )
        actual = _edit_temporal_taps(stem, mixed_norm, combo_editors, delta_only=False)
        self.assertLess(float((actual - expected).abs().max()), 1e-3)

        # Verify edit() never invokes conv3d or reads source pixels at execution time.
        raw_taps = torch.randn(1, 128, 5, 5, 9)
        with (
            patch.object(Image.Image, "convert", side_effect=AssertionError),
            patch.object(Image.Image, "tobytes", side_effect=AssertionError),
            patch("torch.nn.functional.conv3d", side_effect=AssertionError),
        ):
            out = combo_editors[0](raw_taps, 0)
        self.assertEqual(out.shape, raw_taps.shape)
        self.assertTrue(torch.isfinite(out).all())

    def test_inward_feather_has_zero_outside_bleed_smooth_ramp_and_tiny_mask_fallback(
        self,
    ):
        frames = [Image.new("RGB", (32, 32), (80, 96, 128)) for _ in range(3)]
        stem = torch.nn.Conv3d(3, 4, 3, bias=False)
        mask = torch.zeros(3, 32, 32)
        # Frame 0: standard 16x16 interior region.
        mask[0, 8:24, 8:24] = 1.0
        # Frame 1: tiny 3x3 region where 2*blurred - 1 collapses -> must fall back cleanly.
        mask[1, 14:17, 14:17] = 1.0
        # Frame 2: empty mask (all zeros) stays strictly zero.

        # Direct check on _inward_feather invariants.
        from lsp.appearance import _gaussian_kernel_1d

        kernel = _gaussian_kernel_1d(2.0)
        alpha_eff = _inward_feather(mask[:, None], kernel)
        self.assertTrue((alpha_eff >= 0.0).all())
        self.assertTrue((alpha_eff <= mask[:, None]).all())
        # Strictly zero everywhere outside mask == 0 (ZERO outward bleed).
        self.assertTrue((alpha_eff[mask[:, None] == 0] == 0.0).all())
        # Frame 0: smooth inward ramp from edge (row 8) -> 2px inward (row 10) -> center (row 16).
        edge_val = float(alpha_eff[0, 0, 8, 16])
        mid_val = float(alpha_eff[0, 0, 10, 16])
        core_val = float(alpha_eff[0, 0, 16, 16])
        self.assertLess(edge_val, 0.4)
        self.assertGreater(mid_val, edge_val + 0.2)
        self.assertGreater(core_val, 0.99)
        # Frame 1: tiny 3x3 mask does NOT vanish and stays strictly <= alpha.
        tiny_center = float(alpha_eff[1, 0, 15, 15])
        self.assertGreater(tiny_center, 0.1)
        self.assertLessEqual(tiny_center, 1.0)
        # Frame 2: empty mask stays strictly zero.
        self.assertTrue((alpha_eff[2] == 0.0).all())

        # End-to-end grade(..., feather=2.0): zero pixel reads, zero conv3d, zero outside bleed.
        features = torch.randn(1, 4, 3, 32, 32)
        with (
            patch.object(Image.Image, "convert", side_effect=AssertionError),
            patch.object(Image.Image, "tobytes", side_effect=AssertionError),
            patch("torch.nn.functional.conv3d", side_effect=AssertionError),
        ):
            editors_feathered = grade(
                frames, stem, mask=mask, exposure=1.0, feather=2.0
            )
            out_f = editors_feathered[0](features, 0)
            editors_hard = grade(frames, stem, mask=mask, exposure=1.0, feather=0.0)
            out_h = editors_hard[0](features, 0)
            editors_default = grade(frames, stem, mask=mask, exposure=1.0)
            out_d = editors_default[0](features, 0)

        # feather=0.0 is bit-identical to default.
        self.assertTrue(torch.equal(out_h, out_d))
        # Outside mask == 0 is bit-identical to untouched features (ZERO outward bleed).
        outside = (mask == 0)[None, None].expand_as(features)
        self.assertTrue(torch.equal(out_f[outside], features[outside]))
        # At boundary pixel (0, 8, 16), feathered delta is strictly smaller than hard step delta.
        diff_f = (out_f - features).abs().mean(dim=1)
        diff_h = (out_h - features).abs().mean(dim=1)
        self.assertLess(float(diff_f[0, 0, 8, 16]), 0.5 * float(diff_h[0, 0, 8, 16]))
        # Deep interior (0, 16, 16) matches full grade closely.
        torch.testing.assert_close(
            out_f[0, :, 0, 16, 16], out_h[0, :, 0, 16, 16], atol=1e-2, rtol=1e-2
        )
        # Tiny mask center on frame 1 is still visibly graded (not wiped to 0).
        self.assertGreater(
            float(diff_f[0, 1, 15, 15]), 0.05 * float(diff_h[0, 1, 15, 15])
        )

        # Strictly monotonic peak across box sizes 1..10 (zero threshold cliff at 4x4 -> 5x5!).
        peaks = []
        for side in range(1, 11):
            box = torch.zeros(1, 1, 32, 32)
            s0 = 16 - side // 2
            box[0, 0, s0 : s0 + side, s0 : s0 + side] = 1.0
            feathered_box = _inward_feather(box, kernel)
            self.assertTrue((feathered_box[box == 0] == 0.0).all())
            self.assertTrue((feathered_box <= box).all())
            peaks.append(float(feathered_box.max()))
        for prev, curr in itertools.pairwise(peaks):
            self.assertGreater(curr, prev)

        # Scale-invariant & strictly linear across soft opacities 0.1..1.0 (zero cliff at 0.68 -> 0.69!).
        base_box = torch.zeros(1, 1, 32, 32)
        base_box[0, 0, 10:22, 10:22] = 1.0
        unit_eff = _inward_feather(base_box, kernel)
        prev_peak = 0.0
        for op in (0.1, 0.3, 0.5, 0.68, 0.69, 0.85, 1.0):
            scaled_eff = _inward_feather(base_box * op, kernel)
            torch.testing.assert_close(scaled_eff, unit_eff * op, atol=1e-6, rtol=1e-6)
            curr_peak = float(scaled_eff.max())
            self.assertGreater(curr_peak, prev_peak)
            prev_peak = curr_peak

        # Sub-epsilon feather=1e-50 is a finite no-op (no float32 underflow / NaN).
        tiny_sigma_out = grade(frames, stem, mask=mask, exposure=1.0, feather=1e-50)[0](
            features, 0
        )
        self.assertTrue(torch.isfinite(tiny_sigma_out).all())
        self.assertTrue(torch.equal(tiny_sigma_out, out_h))

    def test_highlight_rolloff_rank_deficient_and_low_channel_stems(self):
        from lsp.scene import _edit_temporal_taps

        torch.manual_seed(31)
        frames = [Image.new("RGB", (15, 25), (128, 128, 128)) for _ in range(5)]
        mask = torch.ones(5, 25, 15)
        maroon = torch.tensor([51.0, 13.0, 13.0]) / 255.0
        bright = torch.tensor([220.0, 220.0, 220.0]) / 255.0
        white = torch.tensor([1.0, 1.0, 1.0])
        rgb = torch.zeros(1, 3, 5, 25, 15)
        rgb[:, :, :, 5:10, :] = maroon.view(1, 3, 1, 1, 1)
        rgb[:, :, :, 10:15, :] = (
            torch.tensor([128.0, 128.0, 128.0]).view(1, 3, 1, 1, 1) / 255.0
        )
        rgb[:, :, :, 15:20, :] = bright.view(1, 3, 1, 1, 1)
        rgb[:, :, :, 20:25, :] = white.view(1, 3, 1, 1, 1)
        mean, std = _pixel_stats(rgb)
        mean_v = mean.reshape(3)
        std_v = std.reshape(3)
        norm = (rgb - mean) / std
        padded = F.pad(norm, (1, 1, 1, 1, 0, 0), mode="reflect")

        # 1. c_out=3 1x1 center-tap stem (FakeH3VAE geometry)
        stem_1x1 = torch.nn.Conv3d(3, 3, 3, bias=False).requires_grad_(False)
        stem_1x1.spatial_padding_mode = "reflect"
        with torch.no_grad():
            stem_1x1.weight.zero_()
            stem_1x1.weight[:, :, 2, 1, 1] = torch.eye(3)

        # 2. c_out=8 random 3x3 stem (< 27 channels)
        stem_8 = torch.nn.Conv3d(3, 8, 3, bias=False).requires_grad_(False)
        stem_8.spatial_padding_mode = "reflect"

        # 3. Rank-deficient 128-ch stem (2D-inflated: only center spatial tap populated, rank 3)
        stem_128_rd = torch.nn.Conv3d(3, 128, 3, bias=False).requires_grad_(False)
        stem_128_rd.spatial_padding_mode = "reflect"
        with torch.no_grad():
            stem_128_rd.weight.zero_()
            stem_128_rd.weight[:, :, 2, 1, 1] = torch.randn(128, 3)

        for label, stem in (
            ("1x1_c3", stem_1x1),
            ("rand_c8", stem_8),
            ("rank_def_c128", stem_128_rd),
        ):
            with self.subTest(stem=label):
                tap0 = F.conv3d(padded, stem.weight[:, :, 2:3])
                k_sum = stem.weight[:, :, 2].detach().double().sum((2, 3))
                rgb_proj = torch.linalg.pinv(k_sum, rcond=1e-6).float()
                with (
                    patch.object(Image.Image, "convert", side_effect=AssertionError),
                    patch.object(Image.Image, "tobytes", side_effect=AssertionError),
                    patch("torch.nn.functional.conv3d", side_effect=AssertionError),
                ):
                    out0 = grade(
                        frames, stem, mask=mask, exposure=1.0, highlight_rolloff=True
                    )[0](tap0, 0)
                u_bar = torch.einsum("rc,cthw->trhw", rgb_proj, out0[0])
                rec = (u_bar * std_v.view(1, 3, 1, 1) + mean_v.view(1, 3, 1, 1))[
                    2, :, :, 7
                ]
                torch.testing.assert_close(
                    rec[:, 2], torch.zeros(3), atol=1e-4, rtol=1e-4
                )
                maroon_ratio = (rec[:, 7] / maroon).mean().item()
                self.assertGreater(maroon_ratio, 1.75)
                self.assertLess(maroon_ratio, 1.95)
                bright_255 = (rec[:, 17] * 255.0).mean().item()
                self.assertGreater(bright_255, 225.0)
                self.assertLess(bright_255, 245.0)
                torch.testing.assert_close(rec[:, 22], white, atol=1e-4, rtol=1e-4)

        # 4. c_out=1 luma_stem: pure black & pure white fixed points, strong maroon lift, bright capped.
        luma_stem = torch.nn.Conv3d(3, 1, 3, bias=False).requires_grad_(False)
        luma_stem.spatial_padding_mode = "reflect"
        with torch.no_grad():
            luma_stem.weight.zero_()
            luma_stem.weight[0, :, 2, 1, 1] = torch.tensor([1.0, 1.0, 1.0])
        base_l = _edit_temporal_taps(
            luma_stem, norm, lambda t, _off: t, delta_only=False
        )
        roll_l = _edit_temporal_taps(
            luma_stem,
            norm,
            grade(frames, luma_stem, mask=mask, exposure=1.0, highlight_rolloff=True),
            delta_only=False,
        )
        lin_l = _edit_temporal_taps(
            luma_stem,
            norm,
            grade(frames, luma_stem, mask=mask, exposure=1.0, highlight_rolloff=False),
            delta_only=False,
        )
        # Pure black (row 2) and pure white (row 22) remain fixed points on c_out=1!
        torch.testing.assert_close(
            roll_l[:, :, :, 2, 7], base_l[:, :, :, 2, 7], atol=1e-4, rtol=1e-4
        )
        torch.testing.assert_close(
            roll_l[:, :, :, 22, 7], base_l[:, :, :, 22, 7], atol=1e-4, rtol=1e-4
        )
        # Dark maroon (row 7) strongly lifted (well above base), bright highlight (row 17) lifted less than linear!
        self.assertGreater(
            float(roll_l[0, 0, 2, 7, 7]), float(base_l[0, 0, 2, 7, 7]) + 0.5
        )
        self.assertGreater(float(roll_l[0, 0, 2, 17, 7]), float(base_l[0, 0, 2, 17, 7]))
        self.assertLess(
            float(roll_l[0, 0, 2, 17, 7]), float(lin_l[0, 0, 2, 17, 7]) - 1.0
        )

    def test_highlight_rolloff_128ch_reflect_stem_fixed_points_and_latent_only(self):
        from lsp.scene import _edit_temporal_taps

        torch.manual_seed(23)
        stem = torch.nn.Conv3d(3, 128, 3, bias=False).requires_grad_(False)
        stem.spatial_padding_mode = "reflect"
        frames = [Image.new("RGB", (15, 25), (128, 128, 128)) for _ in range(5)]
        mask = torch.ones(5, 25, 15)
        mean, std = _pixel_stats(stem.weight)
        mean_v = mean.reshape(3)
        std_v = std.reshape(3)

        # 5 horizontal bands of 5 rows each so center rows (2, 7, 12, 17, 22) have clean 3x3 patches:
        # 0: pure black, 1: dark maroon, 2: midtone gray, 3: bright highlight, 4: pure white.
        rgb = torch.zeros(1, 3, 5, 25, 15)
        maroon = torch.tensor([51.0, 13.0, 13.0]) / 255.0
        midgray = torch.tensor([128.0, 128.0, 128.0]) / 255.0
        bright = torch.tensor([220.0, 220.0, 220.0]) / 255.0
        white = torch.tensor([1.0, 1.0, 1.0])
        rgb[:, :, :, 5:10, :] = maroon.view(1, 3, 1, 1, 1)
        rgb[:, :, :, 10:15, :] = midgray.view(1, 3, 1, 1, 1)
        rgb[:, :, :, 15:20, :] = bright.view(1, 3, 1, 1, 1)
        rgb[:, :, :, 20:25, :] = white.view(1, 3, 1, 1, 1)
        norm = (rgb - mean) / std

        # Compute exact tap-0 stem response and decode edited features back to linear RGB via k_pinv.
        padded = F.pad(norm, (1, 1, 1, 1, 0, 0), mode="reflect")
        tap0 = F.conv3d(padded, stem.weight[:, :, 2:3])
        k_pinv0 = torch.linalg.pinv(
            stem.weight[:, :, 2].detach().double().reshape(128, 27), rcond=1e-6
        )
        rgb_proj = k_pinv0.reshape(3, 9, 128).mean(dim=1).float()

        def decode_rgb(feat_chunk):
            # feat_chunk: (1, 128, T, H, W) -> (T, 3, H, W) linear RGB
            u_bar = torch.einsum("rc,cthw->trhw", rgb_proj, feat_chunk[0])
            return u_bar * std_v.view(1, 3, 1, 1) + mean_v.view(1, 3, 1, 1)

        with (
            patch.object(Image.Image, "convert", side_effect=AssertionError),
            patch.object(Image.Image, "tobytes", side_effect=AssertionError),
            patch("torch.nn.functional.conv3d", side_effect=AssertionError),
        ):
            editors_pos = grade(
                frames, stem, mask=mask, exposure=1.0, highlight_rolloff=True
            )
            edited_tap0 = editors_pos[0](tap0, 0)
            editors_neg_roll = grade(
                frames, stem, mask=mask, exposure=-1.0, highlight_rolloff=True
            )
            editors_neg_lin = grade(
                frames, stem, mask=mask, exposure=-1.0, highlight_rolloff=False
            )
            neg_roll_out = editors_neg_roll[0](tap0, 0)
            neg_lin_out = editors_neg_lin[0](tap0, 0)

        rec = decode_rgb(edited_tap0)[2, :, :, 7]  # frame 2, center col 7 -> (3, 25)
        # 1. Pure black (row 2): exact fixed point 0.0 unchanged.
        torch.testing.assert_close(rec[:, 2], torch.zeros(3), atol=1e-4, rtol=1e-4)
        # 2. Dark maroon (row 7): strong positive lift (~+84.7% at +1 EV).
        maroon_ratio = (rec[:, 7] / maroon).mean().item()
        self.assertGreater(maroon_ratio, 1.75)
        self.assertLess(maroon_ratio, 1.95)
        # 3. Bright highlight (row 17, 220/255): gently lifted without clipping (< 245/255).
        bright_out_255 = (rec[:, 17] * 255.0).mean().item()
        self.assertGreater(bright_out_255, 225.0)
        self.assertLess(bright_out_255, 245.0)
        # 4. Pure white (row 22, 255/255): exact fixed point 1.0 (zero blowout / flare).
        torch.testing.assert_close(rec[:, 22], white, atol=1e-4, rtol=1e-4)
        # 5. Darkening (ev < 0): exact linear scaling unchanged (bit-identical).
        self.assertTrue(torch.equal(neg_roll_out, neg_lin_out))

        # Full 3-tap temporal check matches expected per-band rational exposure shoulder.
        luma_w = torch.tensor([0.2126, 0.7152, 0.0722]).view(1, 3, 1, 1, 1)
        y_in = (rgb * luma_w).sum(dim=1, keepdim=True)
        f_eff = 2.0 / (1.0 + 1.0 * y_in)
        expected_norm = (rgb * f_eff - mean) / std
        expected_full = _edit_temporal_taps(
            stem, expected_norm, lambda t, _off: t, delta_only=False
        )
        actual_full = _edit_temporal_taps(stem, norm, editors_pos, delta_only=False)
        # Check center rows of all 5 bands across full 3-tap causal convolution.
        for row in (2, 7, 12, 17, 22):
            torch.testing.assert_close(
                actual_full[:, :, :, row, 2:-2],
                expected_full[:, :, :, row, 2:-2],
                atol=1e-3,
                rtol=1e-3,
            )

        # Mixed spatial spotlight (ev=-0.5 + light_ev=+2.0): rolloff applies only where factor > 1.
        with (
            patch.object(Image.Image, "convert", side_effect=AssertionError),
            patch.object(Image.Image, "tobytes", side_effect=AssertionError),
            patch("torch.nn.functional.conv3d", side_effect=AssertionError),
        ):
            spot_edit = grade(
                frames,
                stem,
                mask=mask,
                exposure=-0.5,
                light_ev=2.0,
                light_position=(0.5, 0.9),
                light_radius=0.08,
                highlight_rolloff=True,
            )[0]
            spot_out = spot_edit(tap0, 0)
        spot_rec = decode_rgb(spot_out)[2]
        # Inside the spotlight on the white band (row 22, col 7), white stays clamped at 1.0.
        torch.testing.assert_close(spot_rec[:, 22, 7], white, atol=2e-3, rtol=2e-3)
        # Far outside the spotlight on the white band (row 22, col 0 -> ev < 0), exact linear darkening applies.
        expected_dark = 2.0 ** (-0.5 + 2.0 / (1.0 + ((-7.0 / 25.0) / 0.08) ** 2))
        self.assertLess(float(spot_rec[:, 22, 0].mean()), 0.85)
        torch.testing.assert_close(
            spot_rec[:, 22, 0],
            torch.full((3,), expected_dark),
            atol=2e-3,
            rtol=2e-3,
        )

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
            {"feather": -0.1},
            {"feather": float("nan")},
            {"feather": float("inf")},
            {"feather": 65.0},
            {"feather": True},
            {"feather": "2.0"},
            {"highlight_rolloff": 1},
            {"highlight_rolloff": "true"},
            {"highlight_rolloff": None},
        ]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                grade(self.frames, self.stem, **{"mask": self.mask, **bad})
        edit = grade(self.frames, self.stem, mask=self.mask)[0]
        with self.assertRaises(ValueError):
            edit(torch.zeros(1, 4, 2, 5, 9), 4)
