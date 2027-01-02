"""Offline checks against full decodes of a small H3 with the native time layout."""

import unittest

import diffusers
import numpy as np
import torch

from lsp import MODELS
from lsp.camera import subject_mask
from lsp.refine import refine_region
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
