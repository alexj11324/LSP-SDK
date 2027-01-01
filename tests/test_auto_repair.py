"""Offline H3 repair using a disturbed latent and two untouched decoder outputs."""

import hashlib
import json
import unittest
from unittest.mock import patch

import diffusers
import numpy as np
import torch

from lsp import MODELS
from lsp.repair import auto_repair, detect_artifacts, repair_release
from lsp.scene import Sample, decode


@unittest.skipUnless(hasattr(diffusers, "AutoencoderKLMiniMaxH3"), "requires H3")
class AutoRepairTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        cls.enterClassContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(937)
        cls.vae = diffusers.AutoencoderKLMiniMaxH3(
            block_out_channels=(4,) * 4,
            norm_num_groups=1,
            layers_per_block=1,
            spatial_downsample_factors=(2,) * 4,
            temporal_downsample_factors=(1, 2, 2, 1),
            decoder_num_layers=1,
            decoder_num_attention_heads=1,
            decoder_attention_head_dim=8,
            decoder_ffn_mult=1,
            latents_mean=(0.0,) * 24,
            latents_std=(1.0,) * 24,
        )
        # Enable the tiny fixture's attention so distant locked cells can see spill.
        with torch.no_grad():
            block = cls.vae.decoder.transformer_blocks[0]
            block.scale1.fill_(0.3)
            block.scale2.fill_(0.1)
        model = MODELS["minimax-h3"]
        grid = torch.zeros(model.grid_shape((384, 256)))
        cls.reference = np.asarray(decode(cls.vae, Sample(model, grid)))
        grid[:, :, 13, 3:13, 5:19].normal_(std=10)
        cls.sample = Sample(model, grid)
        cls.rgb = np.asarray(decode(cls.vae, cls.sample))
        cls.shape = cls.rgb.shape[:3]

    def test_only_improved_cells_survive_full_decoder_review(self):
        original = self.sample.grid.clone()
        reference = self.reference.copy()
        weights = [p.detach().clone() for p in self.vae.parameters()]
        observed = []

        def observe(vae, sample):
            frames = decode(vae, sample)
            observed.append((sample, frames, np.asarray(frames)))
            return frames

        with (
            torch.inference_mode(),
            patch("lsp.scene.decode", side_effect=observe),
            patch.object(self.vae, "encode", side_effect=AssertionError("RGB encoded")),
        ):
            result, report = auto_repair(self.vae, self.sample, reference)
        json.dumps(report, allow_nan=False)
        self.assertTrue(report["applied"], report)
        self.assertEqual(len(observed), 2)
        self.assertIs(observed[0][0], self.sample)
        self.assertIs(observed[1][0], result)
        for _, frames, snapshot in observed:
            np.testing.assert_array_equal(np.asarray(frames), snapshot)
        np.testing.assert_array_equal(reference, self.reference)
        self.assertTrue(torch.equal(original, self.sample.grid))
        for p, saved in zip(self.vae.parameters(), weights):
            self.assertTrue(torch.equal(p, saved))
            self.assertFalse(p.requires_grad)
            self.assertIsNone(p.grad)

        # Independently check the fixed objective and the H3 write boundary.
        t, y, x = np.nonzero(detect_artifacts(self.rgb)["flicker"].numpy())
        target = reference[t, y, x].astype(float)
        distances = [
            np.abs(self.rgb[t + dt, y, x] - target).max(-1) / 255 for dt in (-1, 0, 1)
        ]
        selected = np.zeros(self.shape, dtype=bool)
        selected[t, y, x] = (
            (distances[0] <= 0.06) & (distances[1] >= 0.12) & (distances[2] <= 0.06)
        )
        self.assertEqual(
            report["selection_sha256"], hashlib.sha256(selected).hexdigest()
        )
        self.assertEqual(report["selected_pixels"], selected.sum())
        editable = repair_release(selected).bool()
        self.assertTrue(
            torch.equal(original[:, :, ~editable], result.grid[:, :, ~editable])
        )
        self.assertLessEqual(report["max_abs_delta"], 0.04)
        for key, (_, _, rgb) in zip(("before", "after"), observed):
            mse = np.square(
                (rgb[selected].astype(float) - reference[selected]) / 255
            ).mean()
            self.assertAlmostEqual(report[key + "_mse"], mse, places=12)
        self.assertLess(report["after_mse"], report["before_mse"])
        self.assertLess(report["after_flicker_mse"], report["before_flicker_mse"])
        self.assertLessEqual(report["after"]["clip_mse"], report["before"]["clip_mse"])
        self.assertLessEqual(
            report["after"]["confirmed"], report["before"]["confirmed"]
        )

    def test_noop_on_matching_reference_or_no_measurable_improvement(self):
        for reference, options, reason in (
            (self.rgb, {}, "no_confirmed_flicker"),
            (self.reference, {"max_delta": 1e-12}, "no_improvement"),
        ):
            result, report = auto_repair(self.vae, self.sample, reference, **options)
            self.assertEqual(report["reason"], reason)
            self.assertIs(result, self.sample)
            self.assertFalse(report["applied"])
            self.assertEqual(report["before"], report["after"])

    def test_moving_a_spike_to_another_clip_is_not_a_repair(self):
        moved = Sample(self.sample.model, self.sample.grid.roll(10, 2))
        fit = {"applied": True, "iterations": 1}
        with patch("lsp.refine.refine_region", return_value=(moved, fit)):
            result, report = auto_repair(self.vae, self.sample, self.reference)
        self.assertEqual(report["reason"], "new_flicker")
        self.assertIs(result, self.sample)
        self.assertLess(report["candidate"]["mse"], report["before_mse"])

    def test_spill_is_rejected_even_when_local_loss_improves(self):
        protect = torch.zeros(self.shape, dtype=torch.bool)
        protect[35] = True
        result, report = auto_repair(
            self.vae, self.sample, self.reference, protect=protect
        )
        self.assertIs(result, self.sample)
        self.assertEqual(report["reason"], "protected_output_changed")
        self.assertLess(report["candidate"]["mse"], report["before_mse"])
        self.assertEqual(report["before_mse"], report["after_mse"])
        self.assertEqual(report["max_abs_delta"], 0)

    def test_motion_ghosts_and_shared_cells_are_never_targets(self):
        source = torch.zeros(self.shape, dtype=torch.bool)
        source[:, 64:96, 32:64] = True
        path = ((0, 0.75, 0.5), (1, 0.75, 0.5))
        with patch(
            "lsp.refine.refine_region", side_effect=AssertionError("unsafe fit")
        ):
            result, report = auto_repair(
                self.vae, self.sample, self.rgb, source=source, path=path
            )
            self.assertIs(result, self.sample)
            self.assertEqual(report["before"]["ghost"], int(source.sum()))
            self.assertEqual(report["reason"], "no_confirmed_flicker")
            for name in ("subject", "expected", "occluder", "protect"):
                mask = torch.zeros(self.shape, dtype=torch.bool)
                mask[43:47] = True
                result, report = auto_repair(
                    self.vae, self.sample, self.reference, **{name: mask}
                )
                self.assertIs(result, self.sample)
                self.assertEqual(report["before"]["confirmed"], 0, name)
            mask.zero_()
            mask[43, ::16, ::16] = True
            result, report = auto_repair(
                self.vae, self.sample, self.reference, protect=mask
            )
            self.assertIs(result, self.sample)
            self.assertEqual(report["reason"], "protected_cells")

    def test_invalid_evidence_fails_before_decode(self):
        mask = torch.zeros(self.shape, dtype=torch.bool)
        with patch.object(self.vae, "decode", side_effect=AssertionError("inference")):
            for options in (
                {"protect": mask.byte()},
                {"subject": mask[:1]},
                {"source": mask},
                {"path": ()},
                {"threshold": float("nan")},
                {"iterations": 0},
                {"max_delta": 2},
            ):
                with self.assertRaises(ValueError):
                    auto_repair(self.vae, self.sample, self.reference, **options)
            with self.assertRaisesRegex(ValueError, "reference"):
                auto_repair(self.vae, self.sample, self.reference[:1])
