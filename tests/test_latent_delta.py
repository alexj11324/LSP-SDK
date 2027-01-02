"""Offline tests for multi-stage Adam refinement, sparse latent deltas, and human-feedback repair."""

import json
import os
import stat
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

from lsp import MODELS
from lsp.contracts import ShotProgram
from lsp.memory import (
    LatentDelta,
    SceneMemory,
    _latent_bool_mask,
    apply_delta,
    extract_delta,
    stitch_shots,
)
from lsp.ops import frame_end
from lsp.refine import (
    RefineStage,
    _project_pixel_mask_to_latent,
    color_loss,
    detail_loss,
    edge_loss,
    motion_loss,
    refine_stages,
)
from lsp.repair import FeedbackPatch, plan_feedback_repair
from lsp.scene import Sample


class _MockH3VAE(torch.nn.Module):
    """Lightweight differentiable H3-compatible decoder for fast CPU tests."""

    def __init__(self, out_hw=(32, 48)):
        super().__init__()
        self.out_hw = out_hw
        self.dtype = torch.float32
        self.device = torch.device("cpu")
        self.config = SimpleNamespace(
            latent_channels=24,
            latents_mean=[0.0] * 24,
            latents_std=[1.0] * 24,
        )
        # Map 24 latent channels -> 3 RGB channels cleanly with a smooth local conv.
        self.proj = torch.nn.Conv3d(24, 3, kernel_size=1, bias=True)
        with torch.no_grad():
            self.proj.weight.zero_()
            self.proj.weight[0, 0] = 0.8
            self.proj.weight[1, 1] = 0.8
            self.proj.weight[2, 2] = 0.8
            self.proj.bias.zero_()
        self.decode_calls = 0

    def decode(self, z, return_dict=False):
        self.decode_calls += 1
        y = self.proj(z)
        # Expand 37 latent slices -> 124 frames and out_hw spatially via differentiable trilinear.
        y = F.interpolate(
            y, size=(124, *self.out_hw), mode="trilinear", align_corners=False
        )
        # Keep inside H3 ImageNet-normalized range so (y * pixel_std + pixel_mean) stays in (0, 1).
        out = torch.tanh(y) * 1.5
        return (out,)


class _MockWanVAE(torch.nn.Module):
    """Lightweight differentiable Wan-compatible decoder for fast CPU tests."""

    def __init__(self):
        super().__init__()
        self.dtype = torch.float32
        self.device = torch.device("cpu")
        self.config = SimpleNamespace(
            z_dim=16,
            latents_mean=[0.0] * 16,
            latents_std=[1.0] * 16,
        )
        self.proj = torch.nn.Conv3d(16, 3, kernel_size=1, bias=False)
        with torch.no_grad():
            self.proj.weight.zero_()
            self.proj.weight[0, 0] = 0.7
            self.proj.weight[1, 1] = 0.7
            self.proj.weight[2, 2] = 0.7

    def decode(self, z, return_dict=False):
        y = F.interpolate(
            self.proj(z), size=(17, 32, 48), mode="trilinear", align_corners=False
        )
        return (torch.tanh(y),)


class ComposableLossTests(unittest.TestCase):
    def test_loss_primitives_respect_masks_and_differentiate_cleanly(self):
        ref = torch.zeros(1, 3, 4, 8, 8)
        ref[:, 0, :, :, :4] = 0.9
        ref[:, 2, :, :, 4:] = 0.8
        ref[:, 1, 2:, :, :] = 0.4

        mask = torch.zeros(4, 8, 8, dtype=torch.bool)
        mask[:, 2:6, 2:6] = True

        # Exact match inside mask, huge difference outside mask -> every loss is strictly 0.
        outside_diff = ref.clone()
        outside_diff[:, :, :, 0, 0] = 1.0 - outside_diff[:, :, :, 0, 0]
        outside_diff.requires_grad_(True)
        for fn in (detail_loss, motion_loss, edge_loss, color_loss):
            val = fn(outside_diff, ref, mask)
            self.assertEqual(val.ndim, 0)
            self.assertAlmostEqual(val.item(), 0.0, places=7)

        # Perturb inside mask -> positive loss and nonzero gradients only inside mask.
        perturbed = (ref * 0.5 + 0.1).detach().clone().requires_grad_(True)
        for fn in (detail_loss, motion_loss, edge_loss, color_loss):
            if perturbed.grad is not None:
                perturbed.grad.zero_()
            val = fn(perturbed, ref, mask)
            self.assertGreater(val.item(), 0.0, fn.__name__)
            val.backward()
            self.assertTrue(torch.isfinite(perturbed.grad).all())
            self.assertTrue((perturbed.grad[:, :, mask].abs() > 0).any(), fn.__name__)
            self.assertFalse((perturbed.grad[:, :, ~mask] != 0).any(), fn.__name__)

        # Edge loss is invariant to uniform brightness shifts; motion loss to static offsets.
        shifted = (ref * 0.5 + 0.2).clamp(0, 1)
        static_offset = (ref * 0.5 + 0.1).clamp(0, 1)
        self.assertAlmostEqual(
            motion_loss(ref * 0.5 + 0.1, ref * 0.5 + 0.25, mask).item(), 0.0, places=6
        )
        self.assertAlmostEqual(
            edge_loss(shifted, (shifted + 0.1).clamp(0, 1), mask).item(), 0.0, places=6
        )
        # Single-frame motion loss returns differentiable zero.
        single = ref[:, :, :1].detach().clone().requires_grad_(True)
        zero_motion = motion_loss(single, static_offset[:, :, :1])
        self.assertTrue(zero_motion.requires_grad)
        self.assertEqual(zero_motion.item(), 0.0)

    def test_loss_primitives_reject_invalid_inputs(self):
        ref = torch.zeros(1, 3, 2, 4, 4)
        for bad_decoded in (
            ref + 2.0,
            ref - 0.5,
            ref * float("nan"),
            ref[:, :2],
            torch.zeros(1, 3, 2, 4, 4, dtype=torch.uint8),
        ):
            with self.assertRaises(ValueError):
                detail_loss(bad_decoded, ref)
        with self.assertRaises(ValueError):
            detail_loss(ref, ref, torch.zeros(2, 4, 4, dtype=torch.bool))
        with self.assertRaises(ValueError):
            edge_loss(ref, ref, torch.ones(2, 3, 4, dtype=torch.bool))


class MultiStageRefineTests(unittest.TestCase):
    def setUp(self):
        self.model = MODELS["minimax-h3"]
        self.vae = _MockH3VAE(out_hw=(32, 48)).eval().requires_grad_(False)
        torch.manual_seed(7)
        self.sample = Sample(self.model, torch.randn(1, 24, 37, 16, 24) * 0.2)
        # Create a target reference with separated red/blue paint halves and temporal ramp.
        ref = torch.zeros(1, 3, 124, 32, 48)
        ref[:, 0, :, :, :24] = 0.85
        ref[:, 2, :, :, 24:] = 0.80
        ramp = torch.linspace(0.1, 0.5, 124).view(1, 1, 124, 1, 1)
        ref[:, 1] = ramp[:, 0]
        self.reference = ref

    def test_two_stage_adam_reduces_composite_loss_and_respects_protect(self):
        editable1 = torch.zeros(37, 16, 24, dtype=torch.bool)
        editable1[8:16, 4:12, 8:16] = True
        editable2 = torch.zeros(37, 16, 24, dtype=torch.bool)
        editable2[10:14, 6:10, 10:14] = True

        protect = torch.zeros(37, 16, 24, dtype=torch.bool)
        protect[10:14, 6:8, 10:12] = True  # cuts straight into both stages

        mask1 = torch.zeros(124, 32, 48, dtype=torch.bool)
        mask1[25:55, 8:24, 16:32] = True
        mask2 = torch.zeros(124, 32, 48, dtype=torch.bool)
        mask2[34:46, 12:20, 20:28] = True

        stages = [
            RefineStage(
                name="paint-boundary",
                steps=10,
                lr=0.05,
                max_delta=0.15,
                mask=mask1,
                editable=editable1,
                weights={"color": 1.0, "edge": 0.5, "delta_l2": 0.01},
            ),
            RefineStage(
                name="brush-bristles",
                steps=10,
                lr=0.04,
                max_delta=0.10,
                mask=mask2,
                editable=editable2,
                weights={"detail": 1.0, "edge": 0.5, "motion": 0.5},
            ),
        ]

        initial_grid = self.sample.grid.clone()
        weights_before = [p.detach().clone() for p in self.vae.parameters()]

        with torch.inference_mode():
            refined, report = refine_stages(
                self.vae, self.sample, self.reference, stages, protect=protect
            )
            self.assertTrue(torch.is_inference_mode_enabled())

        json.dumps(report, allow_nan=False)
        self.assertTrue(report["applied"])
        self.assertEqual(len(report["stages"]), 2)
        for stage, srep in zip(stages, report["stages"]):
            self.assertTrue(srep["applied"], srep)
            self.assertEqual(srep["reason"], "improved")
            self.assertEqual(len(srep["loss_curve"]), stage.steps + 1)
            self.assertLess(srep["after_loss"], srep["before_loss"])
            self.assertGreater(srep["changed_cells"], 0)
            self.assertLessEqual(srep["max_abs_delta"], stage.max_delta + 1e-6)

        # Original sample and frozen VAE weights remain untouched.
        self.assertTrue(torch.equal(self.sample.grid, initial_grid))
        for p, saved in zip(self.vae.parameters(), weights_before):
            self.assertTrue(torch.equal(p, saved))
            self.assertFalse(p.requires_grad)
            self.assertIsNone(p.grad)
        self.assertFalse(self.vae.training)

        # Protected cells and cells outside union(editable1, editable2) are bit-for-bit identical.
        allowed = (editable1 | editable2) & ~protect
        self.assertTrue(
            torch.equal(refined.grid[:, :, ~allowed], initial_grid[:, :, ~allowed])
        )
        self.assertTrue(
            torch.equal(refined.grid[:, :, protect], initial_grid[:, :, protect])
        )
        self.assertGreater(report["changed_cells"], 0)
        self.assertLessEqual(report["changed_cells"], int(allowed.count_nonzero()))

    def test_pixel_protect_and_custom_loss_fn_and_bfloat16(self):
        bf16_sample = Sample(self.model, self.sample.grid.to(torch.bfloat16))
        pixel_protect = torch.zeros(124, 32, 48, dtype=torch.bool)
        pixel_protect[:, :16, :] = True

        stage = RefineStage(
            name="custom-lower-half",
            steps=8,
            lr=0.05,
            max_delta=0.2,
            weights={},
            loss_fn=lambda dec, ref, m: (
                ((dec - ref).square() * m).sum() / (3 * m.sum())
            ),
        )
        refined, report = refine_stages(
            self.vae, bf16_sample, self.reference, [stage], protect=pixel_protect
        )
        self.assertTrue(report["applied"])
        self.assertEqual(refined.grid.dtype, torch.bfloat16)
        self.assertLessEqual(report["stages"][0]["max_abs_delta"], 0.2 + 1e-6)
        # Upper half of latent grid (rows 0..7) is protected via pixel_protect projection.
        self.assertTrue(
            torch.equal(refined.grid[:, :, :, :8, :], bf16_sample.grid[:, :, :, :8, :])
        )

    def test_rejects_non_improving_updates_and_fully_protected_stages(self):
        # Reference matches current decode -> zero loss at step 0, no improvement possible.
        with torch.no_grad():
            decoded = self.vae.decode(self.sample.grid, return_dict=False)[0]
            pixel_mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1, 1)
            pixel_std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1, 1)
            exact_ref = (decoded * pixel_std + pixel_mean).clamp(0, 1)

        stage_noop = RefineStage(name="already-exact", steps=4, lr=0.05, max_delta=0.1)
        result, report = refine_stages(self.vae, self.sample, exact_ref, [stage_noop])
        self.assertIs(result, self.sample)
        self.assertFalse(report["applied"])
        self.assertEqual(report["changed_cells"], 0)
        self.assertEqual(report["max_abs_delta"], 0.0)
        self.assertEqual(report["stages"][0]["reason"], "no_improvement")

        # Adversarial loss that strictly increases away from 0: keep_best rejects update.
        calls = {"n": 0}

        def worsening_loss(dec, ref, m):
            calls["n"] += 1
            base = detail_loss(dec, ref, m)
            return base + (0.0 if calls["n"] == 1 else 5.0)

        stage_bad = RefineStage(
            name="overshoot",
            steps=3,
            lr=0.1,
            max_delta=0.1,
            weights={},
            loss_fn=worsening_loss,
        )
        result, report = refine_stages(
            self.vae, self.sample, self.reference, [stage_bad]
        )
        self.assertIs(result, self.sample)
        self.assertFalse(report["applied"])
        self.assertEqual(report["stages"][0]["reason"], "no_improvement")

        # Fully protected editable region skips stage cleanly without touching VAE decode.
        editable = torch.zeros(37, 16, 24, dtype=torch.bool)
        editable[2, 2, 2] = True
        protect = editable.clone()
        before_calls = self.vae.decode_calls
        result, report = refine_stages(
            self.vae,
            self.sample,
            self.reference,
            [RefineStage(name="blocked", steps=4, editable=editable)],
            protect=protect,
        )
        self.assertIs(result, self.sample)
        self.assertFalse(report["applied"])
        self.assertEqual(report["stages"][0]["reason"], "protected_cells")
        self.assertEqual(self.vae.decode_calls, before_calls)

    def test_keep_best_selects_intermediate_minimum_and_accepts_uint8_reference(self):
        import numpy as np

        # Loss dips on step 1 then rebounds strongly on step 2+ -> keep_best picks step 1.
        step_counter = {"i": 0}

        def rebound_loss(dec, ref, m):
            idx = step_counter["i"]
            step_counter["i"] += 1
            base = detail_loss(dec, ref, m)
            if idx == 1:
                return base * 0.25
            if idx >= 2:
                return base + 2.0
            return base

        ref_uint8 = (
            (self.reference[0].permute(1, 2, 3, 0) * 255)
            .round()
            .to(torch.uint8)
            .numpy()
        )
        self.assertEqual(ref_uint8.dtype, np.uint8)
        stage = RefineStage(
            name="rebound",
            steps=3,
            lr=0.05,
            max_delta=0.1,
            weights={},
            loss_fn=rebound_loss,
        )
        refined, report = refine_stages(self.vae, self.sample, ref_uint8, [stage])
        self.assertTrue(report["applied"])
        srep = report["stages"][0]
        self.assertEqual(srep["best_step"], 1)
        self.assertLess(srep["after_loss"], srep["before_loss"])
        self.assertLess(srep["after_loss"], srep["loss_curve"][-1])
        self.assertIsNot(refined, self.sample)

    def test_enforces_frozen_eval_vae_and_valid_stage_contracts(self):
        stage = RefineStage(name="s1", steps=2, lr=0.01, max_delta=0.05)

        # Training mode rejected before decode.
        self.vae.train()
        before_calls = self.vae.decode_calls
        with self.assertRaisesRegex(ValueError, "frozen"):
            refine_stages(self.vae, self.sample, self.reference, [stage])
        self.assertEqual(self.vae.decode_calls, before_calls)
        self.vae.eval()

        # Trainable parameter rejected before decode.
        self.vae.proj.weight.requires_grad_(True)
        with self.assertRaisesRegex(ValueError, "frozen"):
            refine_stages(self.vae, self.sample, self.reference, [stage])
        self.assertEqual(self.vae.decode_calls, before_calls)
        self.vae.requires_grad_(False)

        with self.assertRaises(TypeError):
            refine_stages(object(), self.sample, self.reference, [stage])

        for bad in (
            {"name": " "},
            {"name": "ok", "steps": 0},
            {"name": "ok", "steps": 65},
            {"name": "ok", "steps": True},
            {"name": "ok", "lr": 0.0},
            {"name": "ok", "lr": float("nan")},
            {"name": "ok", "max_delta": 1.5},
            {"name": "ok", "weights": {"bogus": 1.0}},
            {"name": "ok", "weights": {"detail": -0.1}},
            {"name": "ok", "weights": {}},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                RefineStage(**bad)

    def test_wan_sample_multi_stage_refinement(self):
        wan = MODELS["wan"]
        vae = _MockWanVAE().eval().requires_grad_(False)
        sample = Sample(wan, torch.zeros(1, 16, 5, 32, 48))
        ref = torch.full((1, 3, 17, 32, 48), 0.75)
        stage = RefineStage(
            name="wan-brighten",
            steps=6,
            lr=0.08,
            max_delta=0.2,
            weights={"detail": 1.0, "color": 0.5},
        )
        refined, report = refine_stages(vae, sample, ref, [stage])
        self.assertIsNot(refined, sample)
        self.assertEqual(refined.grid.shape, sample.grid.shape)
        self.assertTrue(report["applied"])
        self.assertLess(
            report["stages"][0]["after_loss"], report["stages"][0]["before_loss"]
        )


class LatentDeltaTransferTests(unittest.TestCase):
    def setUp(self):
        self.model = MODELS["minimax-h3"]
        torch.manual_seed(11)
        self.before = Sample(self.model, torch.randn(1, 24, 37, 16, 24))
        after_grid = self.before.grid.clone()
        # Small sub-threshold noise across whole clip + localized strong edit on frames 10..14.
        after_grid += 0.005
        after_grid[:, :, 10:14, 4:8, 6:10] += 0.45
        after_grid[:, :, 25:28, 1:3, 1:3] += 0.30
        self.after = Sample(self.model, after_grid)

    def test_extract_sparse_delta_and_apply_with_offset_and_protect(self):
        mask = torch.zeros(37, 16, 24, dtype=torch.bool)
        mask[10:14, 4:8, 6:10] = True
        delta = extract_delta(
            self.before,
            self.after,
            mask=mask,
            frames=(10, 14),
            threshold=0.02,
            note="cup-and-ball wrist fix",
        )
        expected_cells = 4 * 4 * 4
        self.assertEqual(delta.source_frames, (10, 14))
        self.assertEqual(delta.changed_cells, expected_cells)
        self.assertEqual(delta.total_cells, 37 * 16 * 24)
        self.assertAlmostEqual(
            delta.changed_fraction, expected_cells / (37 * 16 * 24), places=12
        )
        self.assertAlmostEqual(delta.max_abs_delta, 0.455, places=5)
        self.assertFalse((delta.delta[:, :, :10] != 0).any())
        self.assertFalse((delta.delta[:, :, 14:] != 0).any())

        # Apply onto a different run at a shifted temporal offset with a protect mask.
        target = Sample(self.model, torch.zeros_like(self.before.grid))
        protect = torch.zeros(37, 16, 24, dtype=torch.bool)
        protect[20:22, 4:6, 6:8] = (
            True  # blocks 2 * 2 * 2 = 8 cells in target span 20..24
        )

        transferred, report = apply_delta(
            target, delta, target_frame=20, strength=0.5, protect=protect
        )
        json.dumps(report, allow_nan=False)
        self.assertTrue(report["applied"])
        self.assertEqual(report["source_frames"], [10, 14])
        self.assertEqual(report["target_frames"], [20, 24])
        self.assertEqual(report["protected_blocked_cells"], 8)
        self.assertEqual(report["changed_cells"], expected_cells - 8)
        self.assertEqual(report["outside_changed_cells"], 0)
        self.assertAlmostEqual(report["max_abs_delta"], 0.455 * 0.5, places=5)

        # Protected cells and cells outside target span stay strictly zero.
        self.assertTrue((transferred.grid[:, :, protect] == 0).all())
        self.assertTrue((transferred.grid[:, :, :20] == 0).all())
        self.assertTrue((transferred.grid[:, :, 24:] == 0).all())
        # Target sample was not mutated.
        self.assertTrue((target.grid == 0).all())

        # Spot check an unblocked cell inside target span [20:24, 6:8, 8:10].
        torch.testing.assert_close(
            transferred.grid[:, :, 22, 6, 8],
            delta.delta[:, :, 12, 6, 8] * 0.5,
        )

    def test_pixel_mask_extract_and_full_protect_and_bfloat16_apply(self):
        # H3 pixel mask for frame 17 (slice 5) at pixel box [0:16, 0:16] -> latent cell (5, 0, 0).
        px_mask = torch.zeros(124, 256, 384, dtype=torch.bool)
        px_mask[17, 0:16, 0:16] = True
        after_grid = self.before.grid.clone()
        after_grid[:, :, 5, 0, 0] += 0.5
        after_grid[:, :, 5, 1, 1] += 0.5
        after = Sample(self.model, after_grid)

        delta = extract_delta(self.before, after, mask=px_mask, threshold=0.01)
        self.assertEqual(delta.changed_cells, 1)

        # Full pixel protection blocks the single cell cleanly.
        target_bf16 = Sample(self.model, self.before.grid.to(torch.bfloat16))
        blocked, rep_blocked = apply_delta(target_bf16, delta, protect=px_mask)
        self.assertFalse(rep_blocked["applied"])
        self.assertEqual(rep_blocked["changed_cells"], 0)
        self.assertEqual(rep_blocked["outside_changed_cells"], 0)
        self.assertEqual(rep_blocked["protected_blocked_cells"], 1)
        self.assertTrue(torch.equal(blocked.grid, target_bf16.grid))

        # Without protection, bf16 target preserves dtype and changes only cell (5, 0, 0).
        applied, rep = apply_delta(target_bf16, delta, strength=1.0)
        self.assertTrue(rep["applied"])
        self.assertEqual(applied.grid.dtype, torch.bfloat16)
        self.assertEqual(rep["changed_cells"], 1)
        self.assertEqual(rep["outside_changed_cells"], 0)

    def test_save_and_load_with_permissions_digest_and_tamper_rejection(self):
        delta = extract_delta(
            self.before, self.after, frames=(10, 14), threshold=0.05, note="pass-3"
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "wrist_fix.safetensors"
            digest = delta.save(path)
            self.assertEqual(len(digest), 64)
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)

            # O_EXCL refuses overwriting existing file.
            with self.assertRaises(FileExistsError):
                delta.save(path)

            # Verified load round-trips identically.
            loaded = LatentDelta.load(path, expected_digest=digest)
            self.assertEqual(loaded.model, delta.model)
            self.assertEqual(loaded.source_frames, delta.source_frames)
            self.assertEqual(loaded.changed_cells, delta.changed_cells)
            self.assertEqual(loaded.total_cells, delta.total_cells)
            self.assertEqual(loaded.note, "pass-3")
            torch.testing.assert_close(loaded.delta, delta.delta, rtol=0, atol=0)

            # Wrong digest rejected.
            with self.assertRaisesRegex(ValueError, "tampered|untrusted"):
                LatentDelta.load(path, expected_digest="0" * 64)

            # Symlink rejected.
            link = Path(tmp) / "link.safetensors"
            link.symlink_to(path)
            with self.assertRaisesRegex(ValueError, "regular"):
                LatentDelta.load(link, expected_digest=digest)

            # Byte tamper rejected both with expected_digest and via metadata cross-check.
            tampered = Path(tmp) / "tampered.safetensors"
            raw = bytearray(path.read_bytes())
            raw[-1] ^= 0xFF
            tampered.write_bytes(bytes(raw))
            with self.assertRaisesRegex(ValueError, "tampered|untrusted"):
                LatentDelta.load(tampered, expected_digest=digest)

            # Tampering tensor data without updating metadata fails consistency check.
            zeroed_payload = Path(tmp) / "meta_mismatch.safetensors"
            header_len = int.from_bytes(path.read_bytes()[:8], "little")
            header_bytes = path.read_bytes()[: 8 + header_len]
            payload_len = len(path.read_bytes()) - len(header_bytes)
            zeroed_payload.write_bytes(header_bytes + bytes(payload_len))
            with self.assertRaisesRegex(ValueError, "metadata"):
                LatentDelta.load(zeroed_payload)

    def test_rejects_mismatched_models_and_invalid_arguments(self):
        wan = Sample(MODELS["wan"], torch.zeros(1, 16, 5, 32, 48))
        delta = extract_delta(self.before, self.after, frames=(10, 14), threshold=0.05)
        with self.assertRaises(ValueError):
            extract_delta(self.before, wan)
        with self.assertRaises(ValueError):
            extract_delta(self.before, self.after, frames=(14, 10))
        with self.assertRaises(ValueError):
            extract_delta(self.before, self.after, threshold=-0.1)
        with self.assertRaises(ValueError):
            apply_delta(wan, delta)
        with self.assertRaises(ValueError):
            apply_delta(self.before, delta, target_frame=35)
        with self.assertRaises(ValueError):
            apply_delta(self.before, delta, strength=-1.0)
        with self.assertRaises(ValueError):
            apply_delta(self.before, delta, strength=float("nan"))

    def test_scene_memory_and_delta_reject_symlinks_non_regular_and_toctou(self):
        delta = extract_delta(
            self.before, self.after, frames=(10, 14), threshold=0.05, note="nofollow"
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Directory masquerading as a delta file is rejected via S_ISREG.
            fake_dir = root / "not_a_file.safetensors"
            fake_dir.mkdir()
            with self.assertRaisesRegex(ValueError, "regular"):
                LatentDelta.load(fake_dir)

            # LatentDelta.load opens the file once with O_NOFOLLOW (never via safe_open).
            delta_path = root / "delta.safetensors"
            digest = delta.save(delta_path)
            opened_flags = []
            real_open = os.open

            def spy_open(p, flags, *args, **kwargs):
                if Path(p) == delta_path:
                    opened_flags.append(flags)
                return real_open(p, flags, *args, **kwargs)

            with (
                patch("os.open", side_effect=spy_open),
                patch(
                    "safetensors.safe_open",
                    side_effect=AssertionError("must deserialize from raw buffer"),
                ),
            ):
                loaded = LatentDelta.load(delta_path, expected_digest=digest)
            self.assertEqual(loaded.note, "nofollow")
            self.assertEqual(len(opened_flags), 1)
            nofollow = getattr(os, "O_NOFOLLOW", 0)
            if nofollow:
                self.assertTrue(opened_flags[0] & nofollow)

            # SceneMemory.load: single-read in-memory deserialization (never re-opens via safe_open).
            memory = SceneMemory()
            memory.save("shot", self.before, note="ok")
            snap = root / "snap"
            memory.dump(snap, names=["shot"])
            with patch(
                "safetensors.safe_open",
                side_effect=AssertionError("must not re-open via safe_open"),
            ):
                restored = SceneMemory.load(snap)
            self.assertEqual(restored.names, ("shot",))

            # Symlink memory.json rejected.
            manifest = snap / "memory.json"
            real_manifest = root / "real_memory.json"
            manifest.rename(real_manifest)
            manifest.symlink_to(real_manifest)
            with self.assertRaisesRegex(ValueError, "manifest"):
                SceneMemory.load(snap)
            manifest.unlink()
            real_manifest.rename(manifest)

            # Symlink 0.safetensors rejected.
            sample_file = snap / "0.safetensors"
            real_sample = root / "real_0.safetensors"
            sample_file.rename(real_sample)
            sample_file.symlink_to(real_sample)
            with self.assertRaisesRegex(ValueError, "missing or changed"):
                SceneMemory.load(snap)
            sample_file.unlink()

            # Directory masquerading as 0.safetensors rejected via S_ISREG.
            sample_file.mkdir()
            with self.assertRaisesRegex(ValueError, "missing or changed"):
                SceneMemory.load(snap)

    def test_variable_native_h3_durations_across_refine_memory_and_repair(self):
        # 10.1s (243 frames -> 72 video latents) and 14.4s (345 frames -> 102 video latents).
        for frames, latent_t in ((243, 72), (345, 102)):
            with self.subTest(frames=frames, latent_t=latent_t):
                h3_var = MODELS["minimax-h3"].model_copy(update={"frames": frames})

                # 1. refine._project_pixel_mask_to_latent handles both full-res (subject_mask)
                #    and downscaled spatial resolutions (frame_end causal windows).
                px_full = torch.zeros((frames, 256, 384), dtype=torch.bool)
                px_full[-1, :16, :16] = True
                proj_full = _project_pixel_mask_to_latent(
                    px_full, h3_var, (latent_t, 16, 24)
                )
                self.assertEqual(proj_full.shape, (latent_t, 16, 24))
                self.assertTrue(proj_full[-1, 0, 0].item())
                self.assertEqual(int(proj_full.count_nonzero().item()), 1)

                px_small = torch.zeros((frames, 32, 48), dtype=torch.bool)
                px_small[0, :2, :2] = True
                px_small[-1, -2:, -2:] = True
                proj_small = _project_pixel_mask_to_latent(
                    px_small, h3_var, (latent_t, 16, 24)
                )
                self.assertEqual(proj_small.shape, (latent_t, 16, 24))
                self.assertTrue(proj_small[0, 0, 0].item())
                self.assertTrue(proj_small[-1, -1, -1].item())

                # 2. LatentDelta supports variable H3 durations end-to-end (including save/load).
                grid = torch.zeros((1, 24, latent_t, 16, 24), dtype=torch.float32)
                grid[:, :, latent_t - 2 :, 2:4, 3:5] = 0.25
                delta = LatentDelta(
                    model=h3_var,
                    delta=grid,
                    source_frames=(latent_t - 2, latent_t),
                    note=f"h3-{frames}",
                )
                self.assertEqual(delta.changed_cells, 2 * 2 * 2)
                with tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp) / f"delta_{frames}.safetensors"
                    digest = delta.save(path)
                    loaded = LatentDelta.load(path, expected_digest=digest)
                self.assertEqual(loaded.model, h3_var)
                self.assertEqual(loaded.changed_cells, 8)
                torch.testing.assert_close(loaded.delta, delta.delta, rtol=0, atol=0)

                # 3. _latent_bool_mask maps variable-duration H3 pixel mask onto (latent_t, H, W).
                fake_sample = SimpleNamespace(
                    model=h3_var,
                    grid=grid,
                    size=(384, 256),
                )
                lat_mask = _latent_bool_mask(px_full, fake_sample, "protect")
                self.assertEqual(lat_mask.shape, (latent_t, 16, 24))
                self.assertTrue(lat_mask[-1, 0, 0].item())

                # 4. stitch_shots supports variable native H3 durations.
                shot_a = list(range(frames))
                shot_b = list(range(1000, 1000 + frames))
                cont = ShotProgram(op="continue", overlap=22)
                stitched = stitch_shots(shot_a, [(cont, shot_b)])
                self.assertEqual(len(stitched), 2 * frames - 22)

                # 5. plan_feedback_repair maps variable native H3 durations cleanly.
                patch_spec = FeedbackPatch(
                    frame_span=(frames - 5, frames),
                    region_xyxy=(0.0, 0.0, 0.25, 0.25),
                    defect="tail_artifact",
                    instruction="Repair tail frames cleanly.",
                )
                plan = plan_feedback_repair((frames, 256, 384), [patch_spec], fps=24)
                self.assertTrue(plan["actionable"])
                self.assertEqual(plan["latent_shape"], [latent_t, 16, 24])
                self.assertIn(latent_t - 1, plan["latent_slices"])

        # Reject invalid non-17n+5 and out-of-range (>345) lengths in stitch_shots.
        for bad_len in (123, 242, 346, 362):
            with self.assertRaises(ValueError):
                stitch_shots(list(range(bad_len)), [])


class HumanFeedbackRepairTests(unittest.TestCase):
    def test_maps_patches_to_h3_latent_slices_and_respects_protect_and_margin(self):
        shape = (124, 256, 384)
        patches = [
            FeedbackPatch(
                frame_span=(17, 26),
                region_xyxy=(0.25, 0.25, 0.5, 0.5),
                defect="unpainted_roof_edge",
                instruction="Brush has not touched this edge yet; extend blue paint cleanly.",
                strength=0.85,
                protect_margin_px=16,
            ),
            FeedbackPatch(
                frame_span=(50, 56),
                region_xyxy=(0.5, 0.5, 0.75, 0.75),
                defect="wrist_blur",
                instruction="Sharpen cuff boundary around the wrist.",
                strength=0.65,
            ),
        ]
        # Protect a pixel strip right next to patch 1's left boundary (x=95 is 1px left of x=96).
        protect = torch.zeros(shape, dtype=torch.bool)
        protect[17:26, 64:128, 92:96] = True

        plan = plan_feedback_repair(shape, patches, protect=protect, fps=24)
        self.assertTrue(plan["human_intervention"])
        self.assertTrue(plan["actionable"])
        self.assertEqual(plan["reason"], "ready")
        self.assertIsNone(plan["notice"])
        self.assertEqual(plan["latent_shape"], [37, 16, 24])

        # Verify JSON serializability of audit fields.
        audit = {k: v for k, v in plan.items() if k not in ("release", "editable_mask")}
        json.dumps(audit, allow_nan=False)

        # Frames [17, 26) map exactly to H3 slices 5 (f17), 6 (f18..21), 7 (f22..25).
        self.assertEqual(plan["patches"][0]["latent_t_indices"], [5, 6, 7])
        # protect_margin_px=16 dilates x=92..96 to x=112, vetoing latent x column 6 (px 96..111)!
        release = plan["release"]
        self.assertEqual(release.dtype, torch.float32)
        self.assertEqual(release.shape, (37, 16, 24))
        self.assertTrue((release[5:8, 4:8, 6] == 0.0).all())
        self.assertTrue((release[5:8, 4:8, 7:12] == 0.85).all())
        self.assertGreater(plan["patches"][0]["protected_blocked_cells"], 0)
        self.assertGreater(plan["protected_cells"], 0)

        # Patch 2 frames [50, 56): frame_end(14)=50, frame_end(15)=51, frame_end(16)=55 -> slices 14, 15, 16.
        self.assertEqual(plan["patches"][1]["latent_t_indices"], [14, 15, 16])
        self.assertTrue((release[14:17, 8:12, 12:18] == 0.65).all())

        # Release integrates directly into Sample.guide without error.
        sample = Sample(MODELS["minimax-h3"], torch.zeros(1, 24, 37, 16, 24))
        hook = sample.guide(release, seed=42)
        out = hook(torch.ones_like(sample.grid), 0, 0.9, None)
        self.assertEqual(out.shape, sample.grid.shape)

        # Check affected frame spans match the H3 windows of active latent slices.
        for start, stop in plan["affected_frame_spans"]:
            self.assertLess(start, stop)
            self.assertLessEqual(stop, 124)
        self.assertIn([17, 26], plan["affected_frame_spans"])
        self.assertIn(
            [frame_end(13) + 1, frame_end(16) + 1], plan["affected_frame_spans"]
        )

    def test_fails_closed_with_empty_region_notice_when_fully_protected(self):
        shape = (124, 256, 384)
        patch = FeedbackPatch(
            frame_span=(17, 22),
            region_xyxy=(0.25, 0.25, 0.5, 0.5),
            defect="covered_edge",
            instruction="Attempt repair on locked foreground.",
            strength=0.9,
        )
        protect = torch.zeros(shape, dtype=torch.bool)
        protect[17:22, 64:128, 96:192] = True

        plan = plan_feedback_repair(shape, [patch], protect=protect)
        self.assertTrue(plan["human_intervention"])
        self.assertFalse(plan["actionable"])
        self.assertEqual(plan["reason"], "empty_editable_region")
        self.assertIsInstance(plan["notice"], str)
        self.assertTrue(len(plan["notice"]) > 0)
        self.assertEqual(plan["editable_cells"], 0)
        self.assertGreater(plan["protected_cells"], 0)
        self.assertGreater(plan["protected_blocked_cells"], 0)
        self.assertEqual(plan["release"].sum().item(), 0.0)
        self.assertEqual(plan["latent_slices"], [])
        self.assertEqual(plan["affected_frame_spans"], [])
        self.assertTrue(plan["patches"][0]["empty"])

    def test_native_hd_resolution_overlap_strengths_and_latent_protect(self):
        shape = (124, 768, 1344)
        p1 = FeedbackPatch(
            frame_span=(0, 5),
            region_xyxy=(0.0, 0.0, 0.5, 0.5),
            defect="broad_smudge",
            instruction="Soft clean pass over upper-left quadrant.",
            strength=0.4,
        )
        p2 = FeedbackPatch(
            frame_span=(0, 1),
            region_xyxy=(0.0, 0.0, 0.25, 0.25),
            defect="sharp_seam",
            instruction="Stronger release right at the top-left seam.",
            strength=0.9,
            protect_margin_px=16,
        )
        latent_protect = torch.zeros(37, 48, 84, dtype=torch.bool)
        latent_protect[0, 0, 0] = True
        plan = plan_feedback_repair(shape, [p1, p2], protect=latent_protect, fps=24)
        self.assertTrue(plan["actionable"])
        self.assertEqual(plan["latent_shape"], [37, 48, 84])
        rel = plan["release"]
        # Protected cell (0, 0, 0) stays 0.0; overlap away from margin gets max(0.4, 0.9) = 0.9.
        self.assertEqual(rel[0, 0, 0].item(), 0.0)
        self.assertAlmostEqual(rel[0, 5, 5].item(), 0.9, places=6)
        self.assertAlmostEqual(rel[1, 5, 5].item(), 0.4, places=6)
        # Adjacent cell (0, 1, 1) was dilated by p2's margin so only p1's 0.4 applies there.
        self.assertAlmostEqual(rel[0, 1, 1].item(), 0.4, places=6)

    def test_rejects_invalid_feedback_patches_and_shapes(self):
        for bad in (
            {
                "frame_span": (10, 10),
                "region_xyxy": (0.0, 0.0, 0.5, 0.5),
                "defect": "d",
                "instruction": "i",
            },
            {
                "frame_span": (-1, 5),
                "region_xyxy": (0.0, 0.0, 0.5, 0.5),
                "defect": "d",
                "instruction": "i",
            },
            {
                "frame_span": (0, 5),
                "region_xyxy": (0.5, 0.0, 0.5, 0.5),
                "defect": "d",
                "instruction": "i",
            },
            {
                "frame_span": (0, 5),
                "region_xyxy": (0.0, 0.0, 0.5, 0.5),
                "defect": " ",
                "instruction": "i",
            },
            {
                "frame_span": (0, 5),
                "region_xyxy": (0.0, 0.0, 0.5, 0.5),
                "defect": "d",
                "instruction": "i",
                "strength": 0.0,
            },
            {
                "frame_span": (0, 5),
                "region_xyxy": (0.0, 0.0, 0.5, 0.5),
                "defect": "d",
                "instruction": "i",
                "protect_margin_px": -1,
            },
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                FeedbackPatch(**bad)

        valid = FeedbackPatch(
            frame_span=(0, 5),
            region_xyxy=(0.0, 0.0, 0.5, 0.5),
            defect="edge",
            instruction="fix edge",
        )
        for bad_shape in ((100, 256, 384), (124, 250, 384), (124, 256)):
            with self.assertRaises(ValueError):
                plan_feedback_repair(bad_shape, [valid])
        with self.assertRaises(ValueError):
            plan_feedback_repair((124, 256, 384), [])
        with self.assertRaises(ValueError):
            plan_feedback_repair(
                (124, 256, 384),
                [
                    FeedbackPatch(
                        frame_span=(120, 125),
                        region_xyxy=(0.0, 0.0, 0.5, 0.5),
                        defect="edge",
                        instruction="past end",
                    )
                ],
            )
        with self.assertRaises(ValueError):
            plan_feedback_repair(
                (124, 256, 384),
                [valid],
                protect=torch.zeros(124, 256, 384, dtype=torch.float32),
            )


if __name__ == "__main__":
    unittest.main()
