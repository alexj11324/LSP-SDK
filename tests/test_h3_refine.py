"""Offline H3 decoder feedback through a small, randomly initialized VAE."""

import unittest
from types import SimpleNamespace

import diffusers
import numpy as np
import torch
from PIL import Image

from lsp import MODELS, Inputs, Runtime
from lsp.ops import region_mask
from lsp.refine import decoder_refine, red_loss, refine_return
from lsp.scene import Sample, decode


@unittest.skipUnless(
    hasattr(diffusers, "AutoencoderKLMiniMaxH3"), "requires H3-capable Diffusers"
)
class H3RefineTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(8191)
        model = MODELS["minimax-h3"]
        self.runtime = Runtime.local(model.id, model.revision)
        # Preserve all seven overlapping clips and two spatial tiles at lower resolution.
        self.vae = (
            diffusers.AutoencoderKLMiniMaxH3(
                block_out_channels=(4, 4),
                norm_num_groups=1,
                layers_per_block=1,
                spatial_downsample_factors=(2, 1),
                temporal_downsample_factors=(2, 2),
                decoder_num_layers=1,
                decoder_num_attention_heads=1,
                decoder_attention_head_dim=8,
                decoder_ffn_mult=1,
                latents_mean=tuple(i / 24 for i in range(24)),
                latents_std=tuple(1 + i / 24 for i in range(24)),
            )
            .eval()
            .requires_grad_(False)
        )
        self.vae.enable_tiling(32, 32, 8, 8)
        # The default zero residual scales would bypass attention and the MLP.
        block = self.vae.decoder.transformer_blocks[0]
        block.scale1.fill_(0.3)
        block.scale2.fill_(0.1)
        self.runtime.adapter.pipe = SimpleNamespace(vae=self.vae)
        self.inputs = Inputs(
            prompt="test",
            target_region=(0.3, 0.3, 0.7, 0.7),
            path=((0.0, 0.6, 0.3), (1.0, 0.3, 0.6)),
        )

    def test_checkpointed_feedback_matches_native_rgb_and_reduces_loss(self):
        vae = self.vae
        original_decoder = vae.decoder
        scores = []

        def loss(rgb, mask):
            if not scores:
                torch.testing.assert_close(rgb, reference, rtol=0, atol=0)
                self.assertTrue(torch.equal(mask, region_mask(reference, self.inputs)))
            value = red_loss(rgb, mask)
            scores.append(value.item())
            return value

        adjust = decoder_refine(self.runtime, loss, iterations=2, max_delta=0.04)
        with torch.inference_mode():
            x = torch.randn(1, 24, 37, 16, 24, dtype=torch.bfloat16)
            before = x.clone()
            mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1)
            std = torch.tensor(vae.config.latents_std).view_as(mean)
            decoded = vae.decode(x.float() * std + mean).sample
            reference = (
                decoded * torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1, 1)
                + torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1, 1)
            ).clamp(0, 1)
            self.assertEqual(reference.shape, (1, 3, 124, 32, 48))
            # Each of the 14 tile projections must run again during backward.
            projections = []
            with vae.decoder.proj_in.register_forward_pre_hook(
                lambda _layer, _args: projections.append(None)
            ):
                y = adjust(x, 0, 0, self.inputs)
            self.assertGreaterEqual(len(projections), 2 * 14 * len(scores))
            self.assertTrue(torch.is_inference_mode_enabled())
            self.assertTrue(torch.equal(x, before))
            self.assertFalse(y.requires_grad)
            self.assertFalse(((y != x) & ~region_mask(x, self.inputs)).any())
            self.assertLessEqual((y.float() - x.float()).abs().max(), 0.04)
        self.assertEqual(len(scores), 2)
        self.assertLess(scores[-1], scores[0])
        self.assertIs(vae.decoder, original_decoder)
        self.assertFalse(vae.is_gradient_checkpointing)
        self.assertTrue(all(p.grad is None for p in vae.parameters()))

    def test_rejects_wrong_grid_and_precision(self):
        adjust = decoder_refine(self.runtime, red_loss)
        x = torch.zeros(1, 24, 37, 16, 24)
        for invalid in (x[:, :16], x[:, :, :5], x[..., :16]):
            with self.assertRaisesRegex(ValueError, "layout"):
                adjust(invalid, 0, 0, self.inputs)
        self.vae.decoder.bfloat16()
        with self.assertRaisesRegex(ValueError, "configuration"):
            adjust(x, 0, 0, self.inputs)

    def _return_vae(self):
        vae = diffusers.AutoencoderKLMiniMaxH3.from_config(
            self.vae.config,
            block_out_channels=(4,) * 4,
            spatial_downsample_factors=(2,) * 4,
            temporal_downsample_factors=(1, 2, 2, 1),
        )
        with torch.no_grad():
            block = vae.decoder.transformer_blocks[0]
            block.scale1.fill_(0.3)
            block.scale2.fill_(0.1)
        return vae

    def test_return_scores_match_full_decode_and_only_last_token_changes(self):
        vae = self._return_vae()
        model = MODELS["minimax-h3"]
        shape = model.grid_shape((384, 256))
        with torch.inference_mode():
            sample = Sample(model, torch.randn(shape, dtype=torch.bfloat16))
            initial = sample.grid.clone()
            reference = [Image.new("RGB", sample.size, "red")] * 120 + [
                Image.new("RGB", sample.size, (40 * i, 90, 50)) for i in range(4)
            ]
            # Each tail decode is two tiles. A full decode would need fourteen.
            projections = []
            with vae.decoder.proj_in.register_forward_pre_hook(
                lambda _layer, _args: projections.append(None)
            ):
                result, report = refine_return(vae, sample, reference)
            self.assertTrue(torch.is_inference_mode_enabled())
            self.assertEqual(len(projections), 2 * (2 * 2 + 1))
            self.assertEqual(result.grid.dtype, sample.grid.dtype)
            self.assertTrue(torch.equal(sample.grid, initial))
            self.assertTrue(torch.equal(result.grid[:, :, :-1], initial[:, :, :-1]))
            delta = (result.grid.float() - initial.float()).abs().max().item()
            self.assertGreater(delta, 0)
            self.assertLessEqual(delta, 0.04)
            self.assertEqual(report["max_abs_delta"], delta)
            self.assertTrue(report["applied"])
            self.assertEqual(report["iterations"], 2)
            self.assertEqual(report["frames"], 4)
            self.assertFalse(vae.is_gradient_checkpointing)
            self.assertFalse(vae.training)
            self.assertTrue(
                all(not p.requires_grad and p.grad is None for p in vae.parameters())
            )
            before = decode(vae, sample)
            after = decode(vae, result)
            target = np.asarray(reference[-4:], dtype=float)
            for clip, key in ((before, "before_mse"), (after, "after_mse")):
                error = np.asarray(clip[-4:], dtype=float) - target
                self.assertAlmostEqual(
                    report[key], np.square(error / 255).mean(), places=12
                )
            self.assertLess(report["after_mse"], report["before_mse"])
            for i in range(103):
                self.assertEqual(before[i].tobytes(), after[i].tobytes())

    def test_return_keeps_a_matching_or_better_original(self):
        vae = self._return_vae()
        model = MODELS["minimax-h3"]
        sample = Sample(model, torch.randn(model.grid_shape((384, 256))))
        target = np.asarray(decode(vae, sample)[-1:]).copy()
        with torch.no_grad():
            result, report = refine_return(vae, sample, target, frames=1)
            self.assertIs(result, sample)
            self.assertEqual(report["before_mse"], 0)
            self.assertEqual(report["iterations"], 0)
            # A large step towards a one-pixel mismatch overshoots its target.
            target[0, 0, 0, 0] ^= 1
            result, report = refine_return(
                vae, sample, target, frames=1, iterations=1, max_delta=1
            )
            self.assertIs(result, sample)
            self.assertFalse(report["applied"])
            self.assertGreater(report["before_mse"], 0)
            self.assertEqual(report["before_mse"], report["after_mse"])
            self.assertEqual(report["max_abs_delta"], 0)

    def test_return_rejects_invalid_references_and_limits(self):
        model = MODELS["minimax-h3"]
        sample = Sample(model, torch.zeros(model.grid_shape((384, 256))))
        target = [Image.new("RGB", sample.size)] * 4
        for options in (
            {"frames": True},
            {"frames": 5},
            {"iterations": 0},
            {"max_delta": float("nan")},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                refine_return(self.vae, sample, target, **options)
        for invalid in (
            target[:2],
            [Image.new("RGB", (16, 16))] * 4,
            np.asarray(target).astype(float),
        ):
            with self.assertRaisesRegex(ValueError, "reference"):
                refine_return(self.vae, sample, invalid)
        with self.assertRaisesRegex(ValueError, "layout"):
            refine_return(self.vae, sample, target)
