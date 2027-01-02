"""Offline checks against full decodes of a small H3 with the native time layout."""

import unittest

import diffusers
import numpy as np
import torch

from lsp import MODELS
from lsp.camera import subject_mask
from lsp.refine import (
    RefineStage,
    detail_loss,
    edge_loss,
    motion_loss,
    refine_region,
    refine_stages,
)
from lsp.scene import Sample, decode


@unittest.skipUnless(hasattr(diffusers, "AutoencoderKLMiniMaxH3"), "requires H3")
class LocalFeedbackTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(937)
        self.vae = diffusers.AutoencoderKLMiniMaxH3(
            block_out_channels=(4,) * 4,
            norm_num_groups=1,
            layers_per_block=1,
            spatial_downsample_factors=(2,) * 4,
            temporal_downsample_factors=(1, 2, 2, 1),
            decoder_num_layers=1,
            decoder_num_attention_heads=1,
            decoder_attention_head_dim=8,
            decoder_ffn_mult=1,
            latents_mean=tuple(i / 24 for i in range(24)),
            latents_std=tuple(1 + i / 24 for i in range(24)),
        )
        with torch.no_grad():
            block = self.vae.decoder.transformer_blocks[0]
            block.scale1.fill_(0.3)
            block.scale2.fill_(0.1)
        model = MODELS["minimax-h3"]
        self.sample = Sample(
            model, torch.randn(model.grid_shape((384, 256)), dtype=torch.bfloat16)
        )
        self.mask = torch.zeros(124, 256, 384, dtype=torch.bool)
        self.target = np.zeros((*self.mask.shape, 3), dtype=np.uint8)

    def test_public_scene_updates_only_latents_and_returns_the_direct_decode(self):
        import lsp

        self.mask[52:55, 60:87, 110:130] = True
        self.target[..., 0] = 191
        scene = lsp.analyze(self.target, device="cpu")
        self.vae.disable_tiling()
        result = scene.render(vae=self.vae, feedback=self.mask)
        evidence = result.metrics["feedback"]
        self.assertGreater(evidence["iterations"], 0)
        self.assertLess(evidence["after_mse"], evidence["before_mse"])
        self.assertGreater(evidence["max_abs_delta"], 0)
        self.assertEqual(
            result.metrics["encoder"]["weights_before"],
            result.metrics["encoder"]["weights_after"],
        )
        np.testing.assert_array_equal(
            np.asarray(result.frames), np.asarray(decode(self.vae, result.sample))
        )
        self.assertTrue((self.target[..., 0] == 191).all())
        self.assertFalse(self.target[..., 1:].any())

    def test_middle_overlap_and_disjoint_windows_match_full_decode(self):
        self.mask[51:53, 34:57, 120:156] = True
        self.mask[70, 20:40, 100:127] = True
        self.mask[123, 50:55, 15:45] = True
        before = self.sample.grid.clone()
        with torch.inference_mode():
            result, report = refine_region(
                self.vae, self.sample, self.target, self.mask.clone()
            )
            self.assertTrue(torch.is_inference_mode_enabled())
        self.assertTrue(report["applied"])
        self.assertLess(report["after_mse"], report["before_mse"])
        self.assertEqual(report["frames"], 4)
        self.assertLessEqual(report["max_abs_delta"], 0.04)
        self.assertTrue(torch.equal(before, self.sample.grid))
        locked = ~subject_mask(self.mask.float())
        self.assertTrue(torch.equal(before[:, :, locked], result.grid[:, :, locked]))
        self.assertFalse(self.vae.training)
        self.assertFalse(self.vae.is_gradient_checkpointing)
        self.assertTrue(
            all(not p.requires_grad and p.grad is None for p in self.vae.parameters())
        )
        for sample, key in ((self.sample, "before_mse"), (result, "after_mse")):
            actual = np.asarray(decode(self.vae, sample))[self.mask.numpy()]
            self.assertAlmostEqual(
                report[key], np.square(actual.astype(float) / 255).mean(), places=12
            )

    def test_explicit_cell_and_keep_best(self):
        self.mask[46, 32:64, 32:64] = True
        editable = torch.zeros(self.sample.grid.shape[2:], dtype=torch.bool)
        editable[13, 2, 2] = True
        with torch.no_grad():
            result, report = refine_region(
                self.vae, self.sample, self.target, self.mask, editable=editable
            )
        self.assertTrue(report["applied"])
        self.assertTrue(
            torch.equal(self.sample.grid[:, :, ~editable], result.grid[:, :, ~editable])
        )
        self.target[46] = np.asarray(decode(self.vae, self.sample)[46])
        result, report = refine_region(self.vae, self.sample, self.target, self.mask)
        self.assertIs(result, self.sample)
        self.assertFalse(report["applied"])
        self.assertEqual(report["before_mse"], 0)
        self.assertEqual(report["iterations"], 0)
        self.target[46, 39, 39, 1] ^= 1
        result, report = refine_region(
            self.vae, self.sample, self.target, self.mask, iterations=1, max_delta=1
        )
        self.assertIs(result, self.sample)
        self.assertGreater(report["before_mse"], 0)
        self.assertEqual(report["before_mse"], report["after_mse"])
        self.assertEqual(report["max_abs_delta"], 0)

    def test_invalid_selection(self):
        for bad in (self.mask, self.mask.byte(), self.mask[:17]):
            with self.assertRaisesRegex(ValueError, "pixel mask"):
                refine_region(self.vae, self.sample, self.target, bad)
        self.mask[20] = True
        for bad in (
            self.mask,
            torch.zeros(self.sample.grid.shape[2:], dtype=torch.bool),
        ):
            with self.assertRaisesRegex(ValueError, "editable"):
                refine_region(
                    self.vae, self.sample, self.target, self.mask, editable=bad
                )
        with self.assertRaisesRegex(ValueError, "reference"):
            refine_region(self.vae, self.sample, self.target[:1], self.mask)

    def test_refine_stages_chunks_h3_decode_matches_full_loss_and_clears_cache(self):
        from unittest.mock import patch

        self.vae.eval().requires_grad_(False)
        # Cover the cross-fade + cross-chunk motion boundary at frames 15..24 (chunks 0 & 1).
        self.mask[15:24, 32:64, 32:64] = True
        self.target[..., 0] = 200
        self.target[..., 2] = 60
        editable = torch.zeros(self.sample.grid.shape[2:], dtype=torch.bool)
        editable[4:7, 2:4, 2:4] = True
        protect = torch.zeros_like(editable)
        protect[4, 2, 2] = True

        # Reference full-decode loss at step 0 for exact parity check.
        with torch.no_grad():
            mean = torch.tensor(self.vae.config.latents_mean).view(1, -1, 1, 1, 1)
            std = torch.tensor(self.vae.config.latents_std).view_as(mean)
            full_dec = self.vae.decode(
                self.sample.grid.float() * std + mean, return_dict=False
            )[0]
            p_mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1, 1)
            p_std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1, 1)
            full_pix = (full_dec.float() * p_std + p_mean).clamp(0, 1)
            full_ref = (
                torch.from_numpy(self.target).float().permute(3, 0, 1, 2)[None] / 255.0
            )
            expected_step0 = float(
                (
                    detail_loss(full_pix, full_ref, self.mask) * 1.0
                    + motion_loss(full_pix, full_ref, self.mask) * 0.5
                    + edge_loss(full_pix, full_ref, self.mask) * 0.25
                ).item()
            )

        decoded_token_counts = []
        orig_decode = self.vae.decode

        def spy_decode(z, return_dict=False):
            decoded_token_counts.append(z.shape[2])
            return orig_decode(z, return_dict=return_dict)

        stage = RefineStage(
            name="chunked-h3",
            steps=2,
            lr=0.05,
            max_delta=0.04,
            mask=self.mask,
            editable=editable,
            weights={"detail": 1.0, "motion": 0.5, "edge": 0.25, "delta_l2": 0.01},
        )
        emptied = []
        with (
            patch.object(self.vae, "decode", side_effect=spy_decode),
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.empty_cache", side_effect=lambda: emptied.append(True)),
        ):
            refined, report = refine_stages(
                self.vae, self.sample, self.target, [stage], protect=protect
            )

        # NEVER decoded all 37 tokens at once; every call was <= 12 tokens (1-2 clips)!
        self.assertGreater(len(decoded_token_counts), 0)
        self.assertTrue(
            all(t <= 12 for t in decoded_token_counts), decoded_token_counts
        )
        # Step-0 chunked composite loss matches exact full-decode loss (including frame 16->17 boundary!).
        self.assertAlmostEqual(
            report["stages"][0]["before_loss"], expected_step0, places=5
        )
        self.assertTrue(report["applied"])
        self.assertLess(
            report["stages"][0]["after_loss"], report["stages"][0]["before_loss"]
        )
        # Protected and non-editable cells remain bit-for-bit untouched.
        allowed = editable & ~protect
        self.assertTrue(
            torch.equal(refined.grid[:, :, ~allowed], self.sample.grid[:, :, ~allowed])
        )
        self.assertTrue(
            torch.equal(refined.grid[:, :, protect], self.sample.grid[:, :, protect])
        )
        self.assertGreaterEqual(len(emptied), 1)
