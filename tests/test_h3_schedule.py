"""Offline tests for continuous spatio-temporal g(t, h, w) scheduling,
drift alignment, bidirectional latent-time hole completion, and latent splicing.
"""

import os
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

if __package__:
    from . import test_h3_pipeline as pipeline
    from . import test_h3_text as text
else:
    import test_h3_pipeline as pipeline
    import test_h3_text as text

HAS_TORCH = find_spec("torch") is not None

if HAS_TORCH:
    import torch

    from lsp import MODELS
    from lsp.latent import (
        Capture,
        align_drift,
        complete_holes,
        hole_release,
        reinject,
        scheduled_guide,
        splice_latents,
    )
    from lsp.ops import align_drift as ops_align_drift
    from lsp.ops import frame_end, intervene, time_at
    from lsp.regions import (
        moving_envelope,
        patch_schedule,
        release_map,
        resolve_schedule_grids,
        schedule_map,
        temporal_ramp,
        time_ramp,
        validate_schedule,
    )
    from lsp.scene import Sample, compose

if pipeline.HAS_H3:
    from diffusers import MiniMaxH3ModularPipeline
    from diffusers.modular_pipelines import insert_step_callback
    from diffusers.modular_pipelines.minimax_h3.before_denoise import (
        patchify_video_latents,
    )
    from diffusers.modular_pipelines.minimax_h3.modular_blocks_minimax_h3 import (
        MiniMaxH3Blocks,
    )
    from PIL import Image

    from lsp import Capability, Inputs, Request, Runtime
    from lsp.h3 import SchedulePlan, generate, scheduled_context
    from lsp.h3_attention import (
        _MAX_HISTORY,
        _MAX_PATCH_TOKENS,
        temporal_attention,
        trajectory_attention,
    )


@unittest.skipUnless(HAS_TORCH, "requires torch")
class ScheduleRegionsTests(unittest.TestCase):
    def test_validate_patch_and_resolve_schedule_grids(self):
        # Full H3 1344x768 cell grid (37, 48, 84) -> patch grid (37, 24, 42).
        full = torch.zeros(37, 48, 84, dtype=torch.float64)
        full[0, 0:2, 0:2] = torch.tensor([[0.0, 0.4], [0.8, 0.0]])
        full[5, 2:4, 4:6] = 1.0
        validated = validate_schedule(full, shape=(37, 48, 84))
        self.assertEqual(validated.dtype, torch.float32)

        p_max = patch_schedule(full, reduce="max")
        p_mean = patch_schedule(full, reduce="mean")
        self.assertEqual(p_max.shape, (37, 24, 42))
        self.assertEqual(p_mean.shape, (37, 24, 42))
        self.assertAlmostEqual(float(p_max[0, 0, 0]), 0.8, places=6)
        self.assertAlmostEqual(float(p_mean[0, 0, 0]), 0.3, places=6)
        self.assertEqual(float(p_max[5, 1, 2]), 1.0)
        self.assertEqual(float(p_mean[5, 1, 2]), 1.0)
        # Both reductions preserve g_patch == 0 <=> all 4 cells == 0.
        self.assertTrue(torch.equal(p_max == 0, p_mean == 0))

        cell_from_cell, patch_from_cell = resolve_schedule_grids(
            full, (37, 48, 84), reduce="mean"
        )
        torch.testing.assert_close(cell_from_cell, validated)
        torch.testing.assert_close(patch_from_cell, p_mean)

        cell_from_patch, patch_from_patch = resolve_schedule_grids(
            p_max, (37, 48, 84), reduce="mean"
        )
        self.assertEqual(cell_from_patch.shape, (37, 48, 84))
        torch.testing.assert_close(patch_from_patch, p_max)
        torch.testing.assert_close(
            cell_from_patch[0, 0:2, 0:2], torch.full((2, 2), 0.8)
        )

        for bad in (
            torch.zeros(37, 48),
            torch.zeros(37, 48, 84, dtype=torch.int32),
            torch.full((37, 48, 84), -0.1),
            torch.full((37, 48, 84), 1.1),
            torch.full((37, 48, 84), float("nan")),
            torch.full((37, 48, 84), float("inf")),
        ):
            with self.assertRaises(ValueError):
                validate_schedule(bad)
        with self.assertRaises(ValueError):
            patch_schedule(torch.zeros(37, 15, 24))
        with self.assertRaises(ValueError):
            patch_schedule(torch.zeros(37, 16, 24), reduce="median")
        with self.assertRaises(ValueError):
            resolve_schedule_grids(torch.zeros(37, 10, 10), (37, 16, 24))

    def test_temporal_ramp_modes_and_broadcast(self):
        lin = temporal_ramp(11, start=2, stop=6, low=0.2, high=1.0, kind="linear")
        self.assertEqual(lin.shape, (11, 1, 1))
        torch.testing.assert_close(
            lin[:, 0, 0],
            torch.tensor([0.2, 0.2, 0.2, 0.4, 0.6, 0.8, 1.0, 1.0, 1.0, 1.0, 1.0]),
        )
        cos = temporal_ramp(
            11, start=2, stop=6, low=0.0, high=1.0, kind="cosine", shape=(4, 6)
        )
        self.assertEqual(cos.shape, (11, 4, 6))
        self.assertAlmostEqual(float(cos[4, 0, 0]), 0.5, places=6)
        smooth = temporal_ramp(
            11, start=2, stop=6, low=0.0, high=1.0, kind="smoothstep", reverse=True
        )
        self.assertAlmostEqual(float(smooth[2, 0, 0]), 1.0, places=6)
        self.assertAlmostEqual(float(smooth[4, 0, 0]), 0.5, places=6)
        self.assertAlmostEqual(float(smooth[6, 0, 0]), 0.0, places=6)
        step = temporal_ramp(5, start=2, stop=2, low=0.0, high=0.75)
        torch.testing.assert_close(
            step[:, 0, 0], torch.tensor([0.0, 0.0, 0.75, 0.75, 0.75])
        )
        with self.assertRaises(ValueError):
            temporal_ramp(5, start=4, stop=2)
        with self.assertRaises(ValueError):
            temporal_ramp(5, start=0, stop=5, kind="cubic")

    def test_moving_envelope_waypoints_centers_boxes_and_feather(self):
        env = moving_envelope(
            (5, 16, 24),
            path=((0.0, 0.2, 0.5), (1.0, 0.8, 0.5)),
            radius=0.15,
            value=0.9,
            base=0.1,
            feather=0.1,
        )
        self.assertEqual(env.shape, (5, 16, 24))
        # Center of mass moves left -> right over time.
        self.assertGreater(float(env[0, 8, 4]), float(env[0, 8, 19]))
        self.assertGreater(float(env[-1, 8, 19]), float(env[-1, 8, 4]))
        self.assertAlmostEqual(float(env.max()), 0.9, places=5)
        self.assertAlmostEqual(float(env.min()), 0.1, places=5)
        interior = (env > 0.101) & (env < 0.899)
        self.assertTrue(interior.any())

        # Per-frame centers with elliptical radius and active frame window.
        centers = [(0.5, 0.5)] * 4
        ell = moving_envelope(
            (4, 16, 24),
            centers,
            radius=(0.2, 0.1),
            frames=(1, 3),
        )
        self.assertTrue((ell[0] == 0).all())
        self.assertTrue((ell[3] == 0).all())
        self.assertTrue((ell[1:3] > 0).any())

        # Per-frame normalized boxes.
        boxes = [(0.0, 0.0, 0.5, 0.5), (0.5, 0.5, 1.0, 1.0)]
        box_env = moving_envelope((2, 8, 12), boxes, value=0.8, base=0.0)
        self.assertTrue((box_env[0, :4, :6] == 0.8).all())
        self.assertTrue((box_env[0, 4:, 6:] == 0.0).all())
        self.assertTrue((box_env[1, 4:, 6:] == 0.8).all())
        self.assertTrue((box_env[1, :4, :6] == 0.0).all())

        with self.assertRaises(ValueError):
            moving_envelope((2, 8, 12), [(0.5, 0.5), (0.5, 0.5)])  # missing radius
        with self.assertRaises(ValueError):
            moving_envelope((2, 8, 12), [(0.5, 0.5, 0.5, 1.0), (0.0, 0.0, 1.0, 1.0)])
        with self.assertRaises(ValueError):
            moving_envelope(
                (2, 8, 12), ((0.0, 0.5, 0.5), (1.0, 0.5, 0.5)), radius=0.1, feather=-0.1
            )

    def test_schedule_map_composition_and_patch_reduction(self):
        env = moving_envelope(
            (37, 16, 24),
            ((0.0, 0.25, 0.5), (1.0, 0.75, 0.5)),
            radius=0.2,
            value=1.0,
            base=0.0,
        )
        ramp = temporal_ramp(37, start=5, stop=15, low=0.0, high=1.0)
        composed = schedule_map(
            (37, 16, 24),
            base=0.2,
            layers=[env, ("min", torch.full((37, 16, 24), 0.8))],
            temporal=ramp,
            reduce="mean",
        )
        self.assertEqual(composed.shape, (37, 8, 12))
        self.assertTrue((composed[:6] == 0).all())
        self.assertLessEqual(float(composed.max()), 0.8 + 1e-6)
        self.assertGreater(float(composed[-1].max()), 0.5)

    def test_hole_release_single_multi_and_inward_feather(self):
        single = hole_release(37, (7, 23))
        self.assertEqual(single.shape, (37, 1, 1))
        self.assertTrue((single[:7] == 0).all())
        self.assertTrue((single[7:23] == 1).all())
        self.assertTrue((single[23:] == 0).all())

        multi = hole_release(37, [(4, 11), (19, 25)], shape=(16, 24), strength=0.8)
        self.assertEqual(multi.shape, (37, 16, 24))
        self.assertTrue((multi[:4] == 0).all())
        torch.testing.assert_close(multi[4:11], torch.full((7, 16, 24), 0.8))
        self.assertTrue((multi[11:19] == 0).all())
        torch.testing.assert_close(multi[19:25], torch.full((6, 16, 24), 0.8))
        self.assertTrue((multi[25:] == 0).all())

        feathered = hole_release(
            37, [(4, 11), (19, 25)], shape=(1, 24, 37, 16, 24), feather=2, strength=0.9
        )
        self.assertEqual(feathered.shape, (37, 16, 24))
        # Anchors stay strictly 0 even with feather > 0.
        self.assertTrue((feathered[:4] == 0).all())
        self.assertTrue((feathered[11:19] == 0).all())
        self.assertTrue((feathered[25:] == 0).all())
        # Inward ramp: 1/3, 2/3, 1.0, 1.0, 1.0, 2/3, 1/3 scaled by 0.9.
        expected_h1 = torch.tensor([0.3, 0.6, 0.9, 0.9, 0.9, 0.6, 0.3])
        torch.testing.assert_close(feathered[4:11, 0, 0], expected_h1)
        expected_h2 = torch.tensor([0.3, 0.6, 0.9, 0.9, 0.6, 0.3])
        torch.testing.assert_close(feathered[19:25, 0, 0], expected_h2)

        for bad in (
            (0, 10),
            (20, 37),
            (10, 10),
            (15, 10),
            [(4, 11), (11, 19)],  # touching leaves no interior anchor
            [(4, 12), (10, 19)],  # overlapping
            [(19, 25), (4, 11)],  # out of order
            [],
        ):
            with self.assertRaises(ValueError):
                hole_release(37, bad)
        with self.assertRaises(ValueError):
            hole_release(37, (7, 23), strength=0.0)
        with self.assertRaises(ValueError):
            hole_release(37, (7, 23), feather=-1)
        with self.assertRaises(ValueError):
            hole_release(2, (0, 1))
        with self.assertRaises(ValueError):
            hole_release(37, (7, 23), shape=(20, 16, 24))


@unittest.skipUnless(HAS_TORCH, "requires torch")
class DriftAlignmentAndSpliceTests(unittest.TestCase):
    def test_align_drift_reduces_anchor_mean_std_drift(self):
        self.assertIs(align_drift, ops_align_drift)
        gen = torch.Generator().manual_seed(11)
        draft = torch.randn((1, 24, 10, 8, 12), generator=gen)
        scale = torch.linspace(0.7, 1.4, 24).view(1, 24, 1, 1, 1)
        shift = torch.linspace(-0.8, 0.8, 24).view(1, 24, 1, 1, 1)
        drifted = draft * scale + shift
        # Add a local content edit outside the anchor frames.
        drifted[:, :, 4:7, 2:6, 3:9] += 2.0

        anchor_mask = torch.zeros(10, 8, 12, dtype=torch.bool)
        anchor_mask[:3] = True
        anchor_mask[7:] = True

        before_mean_err = (
            (drifted[:, :, anchor_mask].mean(-1) - draft[:, :, anchor_mask].mean(-1))
            .abs()
            .max()
        )
        before_std_err = (
            (
                drifted[:, :, anchor_mask].std(-1, correction=0)
                - draft[:, :, anchor_mask].std(-1, correction=0)
            )
            .abs()
            .max()
        )
        self.assertGreater(float(before_mean_err), 0.5)
        self.assertGreater(float(before_std_err), 0.2)

        aligned = align_drift(drifted, draft, mask=anchor_mask)
        after_mean_err = (
            (aligned[:, :, anchor_mask].mean(-1) - draft[:, :, anchor_mask].mean(-1))
            .abs()
            .max()
        )
        after_std_err = (
            (
                aligned[:, :, anchor_mask].std(-1, correction=0)
                - draft[:, :, anchor_mask].std(-1, correction=0)
            )
            .abs()
            .max()
        )
        self.assertLess(float(after_mean_err), 1e-5)
        self.assertLess(float(after_std_err), 1e-5)
        # Local edit outside anchor mask survives global affine alignment.
        self.assertGreater(
            float(
                (aligned[:, :, 4:7, 2:6, 3:9] - draft[:, :, 4:7, 2:6, 3:9]).abs().mean()
            ),
            1.0,
        )

        # Mean-only mode leaves std unchanged and fixes mean.
        mean_only = align_drift(drifted, draft, mask=anchor_mask, mode="mean")
        self.assertLess(
            float(
                (
                    mean_only[:, :, anchor_mask].mean(-1)
                    - draft[:, :, anchor_mask].mean(-1)
                )
                .abs()
                .max()
            ),
            1e-5,
        )
        torch.testing.assert_close(
            mean_only[:, :, anchor_mask].std(-1, correction=0),
            drifted[:, :, anchor_mask].std(-1, correction=0),
        )

        # Strength 0 returns an exact copy without mutating input.
        unchanged = align_drift(drifted, draft, mask=anchor_mask, strength=0.0)
        self.assertTrue(torch.equal(unchanged, drifted))
        self.assertIsNot(unchanged, drifted)

        # Per-frame mode aligns every frame independently.
        frame_shift = torch.arange(10, dtype=torch.float32).view(1, 1, 10, 1, 1) * 0.2
        pf_aligned = align_drift(draft + frame_shift, draft, per_frame=True)
        torch.testing.assert_close(pf_aligned, draft, atol=1e-5, rtol=1e-5)

        # Degenerate constant channel (std == 0) remains finite and aligns mean.
        const_draft = torch.full((1, 4, 3, 4, 4), 2.5)
        const_new = torch.full((1, 4, 3, 4, 4), -1.0)
        const_aligned = align_drift(const_new, const_draft)
        torch.testing.assert_close(const_aligned, const_draft)

        # Validation failures.
        with self.assertRaises(ValueError):
            align_drift(drifted, draft, mask=torch.zeros(10, 8, 12, dtype=torch.bool))
        with self.assertRaises(ValueError):
            align_drift(drifted, draft, mask=anchor_mask, per_frame=True)
        with self.assertRaises(ValueError):
            align_drift(drifted, draft[:, :1])
        with self.assertRaises(ValueError):
            align_drift(drifted, draft, mode="invalid")
        with self.assertRaises(ValueError):
            align_drift(drifted, draft, strength=1.5)

    def test_splice_latents_time_space_samples_and_boundaries(self):
        base = torch.zeros(1, 24, 37, 16, 24)
        patch = torch.arange(base.numel(), dtype=torch.float32).reshape(base.shape)

        # Multi-hole temporal splicing.
        out = splice_latents(base, patch, [(4, 11), (19, 25)])
        self.assertTrue((base == 0).all())  # base never mutated in-place
        self.assertTrue((out[:, :, :4] == 0).all())
        self.assertTrue(torch.equal(out[:, :, 4:11], patch[:, :, 4:11]))
        self.assertTrue((out[:, :, 11:19] == 0).all())
        self.assertTrue(torch.equal(out[:, :, 19:25], patch[:, :, 19:25]))
        self.assertTrue((out[:, :, 25:] == 0).all())

        # Three temporal spans as a tuple must NOT be confused with a 3D (t, y, x) span.
        tri = splice_latents(base, patch, ((1, 3), (10, 12), (30, 35)))
        self.assertTrue(torch.equal(tri[:, :, 1:3], patch[:, :, 1:3]))
        self.assertTrue(torch.equal(tri[:, :, 10:12], patch[:, :, 10:12]))
        self.assertTrue(torch.equal(tri[:, :, 30:35], patch[:, :, 30:35]))
        self.assertTrue((tri[:, :, 3:10] == 0).all())
        self.assertTrue((tri[:, :, 12:30] == 0).all())

        # Spatio-temporal slice forms: 6-tuple box and (t, y, x) slice tuple.
        box = splice_latents(base, patch, (7, 23, 2, 10, 4, 20))
        box_slice = splice_latents(
            base, patch, (slice(7, 23), slice(2, 10), slice(4, 20))
        )
        self.assertTrue(torch.equal(box, box_slice))
        self.assertTrue(
            torch.equal(box[:, :, 7:23, 2:10, 4:20], patch[:, :, 7:23, 2:10, 4:20])
        )
        mask = torch.zeros(37, 16, 24, dtype=torch.bool)
        mask[7:23, 2:10, 4:20] = True
        self.assertTrue((box[:, :, ~mask] == 0).all())

        # Sample support preserves model contract.
        model = MODELS["minimax-h3"]
        s_base = Sample(model, base)
        s_patch = Sample(model, patch)
        s_out = splice_latents(s_base, s_patch, (7, 23))
        self.assertIsInstance(s_out, Sample)
        self.assertEqual(s_out.model, model)
        self.assertTrue(torch.equal(s_out.grid[:, :, 7:23], patch[:, :, 7:23]))
        self.assertTrue((s_out.grid[:, :, :7] == 0).all())
        self.assertTrue((s_out.grid[:, :, 23:] == 0).all())

        # Fail-closed boundary and contract checks.
        for bad_spans in (
            [],
            (-1, 5),
            (5, 5),
            (10, 5),
            (0, 38),
            (False, True),
            slice(0, 10, 2),
            (0, 5, 0, 17, 0, 10),
            (0, 5, 0, 8, 0, 25),
            [((0, 5), (0, 8), slice(0, 10, 2))],
        ):
            with self.assertRaises(ValueError):
                splice_latents(base, patch, bad_spans)
        with self.assertRaises(ValueError):
            splice_latents(base, patch[:, :1], (0, 5))
        with self.assertRaises(ValueError):
            splice_latents(base, patch.double(), (0, 5))
        bad_patch = patch.clone()
        bad_patch[0, 0, 7, 0, 0] = float("nan")
        with self.assertRaises(ValueError):
            splice_latents(base, bad_patch, (7, 23))
        with self.assertRaises(TypeError):
            splice_latents(s_base, patch, (7, 23))

    def test_reinject_rejects_symlinks_and_non_regular_files(self):
        from lsp import Capability, Inputs, Request

        req = Request(
            capability=Capability(
                schema_id="lsp.capability/v1",
                id="latent",
                version="0.1.0",
                sdk="0.1.0",
                model=MODELS["qwen-image"],
                steps=4,
                program={"op": "renoise", "start": 1, "stop": 4, "strength": 1.0},
            ),
            inputs=Inputs(prompt="test", target_region=(0, 0, 1, 1)),
            seed=7,
            max_inference_steps=4,
        )
        grid = torch.ones(req.latent_shape)
        capture = Capture(req, step=1)
        capture(grid, 1, 0.5, req.inputs)
        with tempfile.TemporaryDirectory() as folder:
            real_path = Path(folder) / "real.safetensors"
            link_path = Path(folder) / "link.safetensors"
            digest = capture.save(real_path)
            os.symlink(real_path, link_path)
            with self.assertRaises(OSError):
                reinject(link_path, request=req, expected_digest=digest)
            with self.assertRaises((OSError, ValueError)):
                reinject(Path(folder), request=req, expected_digest=digest)
            # Regular file loads cleanly with the verified digest.
            restore = reinject(real_path, request=req, expected_digest=digest)
            self.assertTrue(
                torch.equal(
                    restore(torch.zeros_like(grid), 1, 0.5, req.inputs),
                    grid,
                )
            )

    def test_variable_h3_duration_time_at(self):
        for frames in (37, 42, 72, 102):
            self.assertEqual(time_at(0, frames), 0.0)
            self.assertEqual(time_at(frames - 1, frames), 1.0)
            self.assertAlmostEqual(
                time_at(5, frames), frame_end(5) / frame_end(frames - 1), places=7
            )
            # Explicit clock overrides auto detection cleanly.
            self.assertAlmostEqual(
                time_at(5, frames, clock="h3_latent"),
                frame_end(5) / frame_end(frames - 1),
                places=7,
            )
            self.assertAlmostEqual(
                time_at(5, frames, clock="uniform"), 5 / (frames - 1), places=7
            )
        # Non-H3 frame counts keep linear spacing under auto, and h3_latent works explicitly.
        self.assertAlmostEqual(time_at(2, 5), 0.5, places=7)
        self.assertAlmostEqual(
            time_at(2, 5, clock="h3_latent"), frame_end(2) / frame_end(4), places=7
        )
        self.assertAlmostEqual(time_at(20, 40), 20 / 39, places=7)
        self.assertAlmostEqual(time_at(1, 107), 1 / 106, places=7)
        with self.assertRaises(ValueError):
            time_at(0, 37, clock="invalid")

    def test_time_ramp_preserves_locked_cells_and_caps_below_before(self):
        levels = torch.ones(37, 4, 4, dtype=torch.float32)
        levels[:, :2, :2] = 0.0  # locked subject
        levels[:, 2:, :2] = 0.15  # softly-held region below default before=0.3
        ramped = time_ramp(levels, {"frame": 60, "ramp": 10})
        # Locked cells stay strictly 0.0 across all frames (never unlocked to before=0.3).
        self.assertTrue((ramped[:, :2, :2] == 0.0).all())
        # Regions with target < before stay capped at target (never raised to before=0.3).
        torch.testing.assert_close(ramped[:, 2:, :2], torch.full((37, 2, 2), 0.15))
        # Active target=1.0 cells start at before=0.3 before frame 60 and reach 1.0 after.
        torch.testing.assert_close(ramped[0, 2:, 2:], torch.full((2, 2), 0.3))
        torch.testing.assert_close(ramped[-1, 2:, 2:], torch.ones(2, 2))

        # release_map with locked subject + default before=0.3 also preserves locks.
        labels = torch.zeros(5, 32, 64, dtype=torch.uint8)
        labels[:, :, :32] = 1
        out = release_map(
            labels,
            {"bg": 0, "subject": 1},
            [{"region": "all", "noise": 1}, {"region": "subject", "noise": 0}],
            change={"frame": 3, "ramp": 4},
        )
        self.assertTrue((out[:, :, :2] == 0.0).all())
        self.assertTrue((out[0, :, 2:] == 0.3).all())

    def test_ops_renoise_variance_preserving_and_bounded(self):
        from lsp import Capability, Inputs
        from lsp.contracts import Program

        cap = Capability(
            schema_id="lsp.capability/v1",
            id="vp-renoise",
            version="0.1.0",
            sdk="0.1.0",
            model=MODELS["wan"],
            steps=10,
            program=Program(op="renoise", start=0, stop=10, strength=0.6),
        )
        inputs = Inputs(prompt="test", target_region=(0.0, 0.0, 1.0, 1.0))

        for scale in (0.5, 1.0, 2.5):
            gen_x = torch.Generator().manual_seed(17)
            x0 = torch.randn((1, 8, 5, 16, 24), generator=gen_x) * scale
            energy_before = float(x0.square().mean())
            x = x0.clone()
            gen = torch.Generator().manual_seed(99)
            for _ in range(10):
                nxt = intervene(x, inputs, cap.program, 0.5, gen)
                delta = float((nxt - x).abs().mean())
                self.assertGreater(delta, 0.0)
                self.assertLess(delta, 2.0 * scale)
                x = nxt
            energy_after = float(x.square().mean())
            # 10 repeated renoise steps preserve variance without (1 - sigma)^k decay.
            self.assertAlmostEqual(energy_after / energy_before, 1.0, delta=0.12)

        # sigma == 0 is exact no-op; invalid sigma fails closed.
        x_small = torch.randn(1, 4, 5, 8, 8)
        self.assertTrue(
            torch.equal(
                intervene(
                    x_small, inputs, cap.program, 0.0, torch.Generator().manual_seed(1)
                ),
                x_small,
            )
        )
        for bad_sigma in (-0.1, 1.1, float("nan"), True):
            with self.assertRaises(ValueError):
                intervene(
                    x_small,
                    inputs,
                    cap.program,
                    bad_sigma,
                    torch.Generator().manual_seed(1),
                )

    def test_semantic_appearance_fails_closed_when_zero_steps_released(self):
        from lsp.semantic import Appearance

        # Under H3 shift=12 with steps=20, strength=0.65 only releases at step >= 6
        # (post-step sigma <= shift_threshold(0.65) starting at i=6 -> sigmas[7]).
        with self.assertRaisesRegex(ValueError, "no active released"):
            Appearance("A red ball.", steps=20, start=0, stop=5).region(
                "red", strength=0.65
            )
        with self.assertRaisesRegex(ValueError, "no active released"):
            Appearance("A red ball.", steps=20, start=0, stop=5).region(
                "red", strength=0.2
            )
        # Window [0, 10) includes released steps 6..9 -> compiles cleanly.
        plan = (
            Appearance("A red ball.", steps=20, start=0, stop=10)
            .region("red", strength=0.65)
            .compile((124, 64, 64))
        )
        self.assertEqual(plan.steps, 20)


@unittest.skipUnless(pipeline.HAS_H3, "requires Diffusers with MiniMax-H3")
class H3ScheduleTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(7)
        cap = Capability.load(
            Path(__file__).resolve().parents[1] / "examples/minimax-h3"
        ).model_dump()
        cap.update(steps=4, attention=None)
        cap["program"].update(start=0, stop=4)
        self.cap = Capability.model_validate(cap)
        self.shape = self.cap.model.grid_shape((384, 256))
        self.source = Sample(self.cap.model, torch.randn(self.shape))

    def setup_pipe(self, keyframes=False):
        images = {}
        if keyframes:
            images = {
                "first_frame": Image.new("RGB", (384, 256)),
                "last_frame": Image.new("RGB", (384, 256), "white"),
            }
        self.runtime = Runtime.local(
            self.cap.model.id, self.cap.model.revision, **images
        )
        workflow = "fl2va" if keyframes else "t2va"
        blocks = MiniMaxH3Blocks().get_workflow(workflow)
        blocks.sub_blocks.pop("decode.audio")
        self.runtime.adapter.pipe = self.pipe = pipe = MiniMaxH3ModularPipeline(
            blocks=blocks
        )
        insert_step_callback(pipe)
        pipe.set_progress_bar_config(disable=True)
        parts = text.H3TextTests.pipeline(self, workflow)
        for name in (
            "scheduler",
            "audio_scheduler",
            "transformer",
            "tokenizer",
            "processor",
            "text_encoder",
        ):
            setattr(pipe, name, getattr(parts, name))
        pipe.vae = pipeline.Decoder()
        pipe.vae.encode = lambda x, **kw: (
            SimpleNamespace(
                sample=lambda generator: x[:, :1, :, ::16, ::16].repeat(1, 24, 1, 1, 1)
            ),
        )
        self.inputs = []
        self.raw_step_outputs = []

        def capture(model, args, kwargs):
            times = kwargs["timestep"][kwargs["timestep_indices"]]
            self.inputs.append(
                (
                    kwargs["hidden_states"][0].clone(),
                    kwargs["audio_hidden_states"][0].clone(),
                    kwargs["video_indices"].clone(),
                    times.clone(),
                    kwargs["timestep"].clone(),
                )
            )

        orig_step = pipe.scheduler.step

        def record(prediction, t, sample, **kwargs):
            result = orig_step(prediction, t, sample, **kwargs)
            self.raw_step_outputs.append(result[0].clone())
            return result

        self.enterContext(
            pipe.transformer.register_forward_pre_hook(capture, with_kwargs=True)
        )
        self.enterContext(patch.object(pipe.scheduler, "step", record))

    def make_request(self, seed=42):
        return Request(
            capability=self.cap,
            inputs=Inputs(prompt="A red ball.", target_region=(0, 0, 0.5, 0.5)),
            seed=seed,
            max_inference_steps=self.cap.steps,
        )

    def run_hook(self, hook, seed=42):
        self.inputs.clear()
        self.raw_step_outputs.clear()
        return self.runtime.run(
            self.cap,
            inputs={"prompt": "A red ball.", "target_region": [0, 0, 0.5, 0.5]},
            seed=seed,
            budget={"max_inference_steps": self.cap.steps},
            hook=hook,
            capture=True,
        )

    def baseline(self, seed=42):
        self.run_hook(lambda x, i, sigma, _: x + 1 if sigma == 0 else x, seed=seed)
        return self.inputs[0]

    def pack(self, grid):
        return patchify_video_latents(grid, self.pipe.patch_size)

    def test_continuous_g_per_patch_timesteps_initial_mix_and_scaled_updates(self):
        self.setup_pipe()
        noise_rows, audio0, _, _, _ = self.baseline()
        sigmas = self.pipe.scheduler.sigmas
        timesteps = self.pipe.scheduler.timesteps

        g = torch.ones(self.shape[2:])
        g[0] = 0.0  # locked
        g[1] = 0.25
        g[2] = 0.5
        g[3] = 0.75
        g[4, 0, 0] = 0.0  # single locked cell inside a g=1.0 patch

        hook = scheduled_guide(self.source, g, seed=42, reduce="max")
        result = self.run_hook(hook)

        src_rows = self.pack(self.source.grid)
        anchor_t = float(self.pipe.keyframe_noise_aug)
        fixed_rows = src_rows * anchor_t + noise_rows * (1.0 - anchor_t)
        frame_size = 8 * 12  # 96 patches per frame

        # Audio stream untouched on step 0.
        self.assertTrue(torch.equal(audio0, self.inputs[0][1]))

        # Step 0 initial mix: (1 - g) * old + g * noise for g > 0, clean anchor for g == 0.
        rows0 = self.inputs[0][0]
        torch.testing.assert_close(
            rows0[:frame_size], fixed_rows[:frame_size], atol=0, rtol=0
        )
        for idx, weight in ((1, 0.25), (2, 0.5), (3, 0.75), (5, 1.0)):
            sl = slice(idx * frame_size, (idx + 1) * frame_size)
            expected = (1.0 - weight) * src_rows[sl] + weight * noise_rows[sl]
            torch.testing.assert_close(rows0[sl], expected, atol=1e-6, rtol=1e-6)
        # Single locked cell in frame 4 patch 0 conservatively locks the whole 2x2 patch.
        torch.testing.assert_close(
            rows0[4 * frame_size], fixed_rows[4 * frame_size], atol=0, rtol=0
        )

        # Every step receives exact per-patch DiT timesteps time_p = 1 - g_p * s.
        for i, (rows, _, video, times, _) in enumerate(self.inputs):
            s = float(sigmas[i])
            t_global = float(timesteps[i])
            clean_t = max(t_global, anchor_t)
            # Frame 0 (g == 0): clamped to clean bound.
            torch.testing.assert_close(
                times[video[:frame_size]],
                torch.full((frame_size,), clean_t),
            )
            # Frames 1, 2, 3 (continuous g): time_p = 1 - g_p * s.
            for idx, weight in ((1, 0.25), (2, 0.5), (3, 0.75)):
                sl = slice(idx * frame_size, (idx + 1) * frame_size)
                expected_t = min(clean_t, 1.0 - weight * s)
                torch.testing.assert_close(
                    times[video[sl]],
                    torch.full((frame_size,), expected_t),
                    atol=1e-6,
                    rtol=1e-6,
                )
            # Frame 4 patch 0 touched a locked cell -> conservatively locked to clean_t.
            self.assertAlmostEqual(
                float(times[video[4 * frame_size]]), clean_t, places=6
            )
            # Verify scaled update fed into the next step matches z_prev + g * (z_model_next - z_prev).
            if i + 1 < len(self.inputs):
                next_rows = self.inputs[i + 1][0]
                model_next = self.raw_step_outputs[i]
                torch.testing.assert_close(
                    next_rows[:frame_size], fixed_rows[:frame_size], atol=0, rtol=0
                )
                for idx, weight in ((1, 0.25), (2, 0.5), (3, 0.75), (5, 1.0)):
                    sl = slice(idx * frame_size, (idx + 1) * frame_size)
                    expected_next = rows[sl] + weight * (model_next[sl] - rows[sl])
                    torch.testing.assert_close(
                        next_rows[sl], expected_next, atol=1e-5, rtol=1e-5
                    )

        # Final g == 0 cells (including conservatively locked 2x2 patch in frame 4) are bit-for-bit source.
        locked = g == 0
        locked[4, :2, :2] = True
        self.assertTrue(
            torch.equal(
                result.sample.grid[:, :, locked], self.source.grid[:, :, locked]
            )
        )
        info = result.metrics["anchor_start"]
        self.assertEqual(info["locked_patches"], frame_size + 1)
        self.assertEqual(info["partial_patches"], 3 * frame_size)
        self.assertEqual(len(info["steps"]), self.cap.steps)
        self.assertFalse(hasattr(self.pipe, "_lsp_clean_rows"))
        self.assertFalse(hasattr(self.pipe, "_lsp_schedule_active"))

    def test_oracle_velocity_closed_form_continuous_g(self):
        self.setup_pipe()
        noise_rows = self.baseline()[0]
        target_grid = torch.randn(self.shape)
        target_rows = self.pack(target_grid)
        oracle_v = (target_rows - noise_rows)[None]

        def constant_velocity(_module, _args, output):
            video_out, audio_out = output
            return (oracle_v.to(video_out.dtype), audio_out)

        g = torch.ones(self.shape[2:])
        levels = [0.0, 0.25, 0.5, 0.75, 1.0]
        for idx, weight in enumerate(levels):
            g[idx] = weight

        with self.pipe.transformer.register_forward_hook(constant_velocity):
            result = self.run_hook(scheduled_guide(self.source, g, seed=42))

        for idx, weight in enumerate(levels):
            expected = (1.0 - weight) * self.source.grid[
                :, :, idx
            ] + weight * target_grid[:, :, idx]
            torch.testing.assert_close(
                result.sample.grid[:, :, idx], expected, atol=1e-5, rtol=1e-5
            )
        # g == 0 is exact bit-for-bit equality.
        self.assertTrue(
            torch.equal(result.sample.grid[:, :, 0], self.source.grid[:, :, 0])
        )

    def test_standalone_scheduled_context_and_fl2va_prefix_isolation(self):
        self.setup_pipe(keyframes=True)
        base_rows, base_audio, base_video, base_times, _ = self.baseline()
        frame_size = 8 * 12
        prefix_rows = 2 * frame_size  # first_frame + last_frame

        g = torch.ones(self.shape[2:])
        g[:2] = 0.0
        g[2:4] = 0.4
        plan = SchedulePlan(self.source, g, seed=42)
        req = self.make_request(seed=42)
        info = {}
        final_latents = {}

        def capture_final(pipe, i, t, values):
            if i == self.cap.steps - 1:
                final_latents["grid"] = values["latents"].clone()
            return {}

        self.inputs.clear()
        with scheduled_context(self.pipe, req, plan, info):
            generate(
                self.pipe,
                req,
                capture_final,
                first_frame=self.runtime.adapter.keyframes["first_frame"],
                last_frame=self.runtime.adapter.keyframes["last_frame"],
            )

        # Condition keyframes and their timesteps stay strictly isolated on every step.
        for packed, _, video, times, _ in self.inputs:
            self.assertTrue(torch.equal(packed[:prefix_rows], base_rows[:prefix_rows]))
            self.assertTrue(
                torch.equal(
                    times[video[:prefix_rows]], base_times[base_video[:prefix_rows]]
                )
            )
        self.assertTrue(torch.equal(self.inputs[0][1], base_audio))

        # Generated g == 0 frames match source bit-for-bit, g == 0.4 frames got continuous clock.
        self.assertTrue(
            torch.equal(final_latents["grid"][:, :, :2], self.source.grid[:, :, :2])
        )
        s0 = float(self.pipe.scheduler.sigmas[0])
        gen_video0 = self.inputs[0][2][prefix_rows:]
        torch.testing.assert_close(
            self.inputs[0][3][gen_video0[2 * frame_size : 4 * frame_size]],
            torch.full((2 * frame_size,), 1.0 - 0.4 * s0),
        )
        self.assertEqual(len(info["steps"]), self.cap.steps)
        self.assertFalse(hasattr(self.pipe, "_lsp_clean_rows"))
        self.assertFalse(hasattr(self.pipe, "_lsp_schedule_active"))

    def test_timestep_bins_and_patch_grid_mean_reduction(self):
        self.setup_pipe()
        # Smooth 37-level gradient across frames.
        grad = torch.linspace(0.0, 1.0, 37)[:, None, None].expand(37, 8, 12).clone()
        hook = scheduled_guide(self.source, grad, seed=42, timestep_bins=5)
        result = self.run_hook(hook)

        # Video timesteps are quantized to at most 5 distinct levels (+1 audio timestep).
        for *_, unique_ts in self.inputs:
            self.assertLessEqual(int(unique_ts.numel()), 6)
        self.assertTrue(
            torch.equal(result.sample.grid[:, :, 0], self.source.grid[:, :, 0])
        )

        # Mean reduction on a non-uniform active 2x2 patch gives patch_g = 0.25 -> time_p = 1 - 0.25 * s,
        # while a patch touching a locked (0) cell is conservatively locked to clean_t.
        cell_g = torch.zeros(self.shape[2:])
        cell_g[5, 0:2, 0:2] = torch.tensor([[0.1, 0.3], [0.3, 0.3]])
        cell_g[5, 0:2, 2:4] = torch.tensor([[0.0, 1.0], [1.0, 1.0]])
        cell_g[6:] = 1.0
        self.run_hook(scheduled_guide(self.source, cell_g, seed=42, reduce="mean"))
        video0 = self.inputs[0][2]
        times0 = self.inputs[0][3]
        s0 = float(self.pipe.scheduler.sigmas[0])
        clean_t = float(self.pipe.keyframe_noise_aug)
        self.assertAlmostEqual(float(times0[video0[5 * 96]]), 1.0 - 0.25 * s0, places=6)
        self.assertAlmostEqual(float(times0[video0[5 * 96 + 1]]), clean_t, places=6)

    def test_binary_schedule_matches_clean_context_exactly(self):
        self.setup_pipe()
        binary = torch.ones(self.shape[2:])
        binary[:3] = 0.0
        binary[-2:] = 0.0
        ref = self.run_hook(self.source.guide(binary, seed=42, clean=True))
        actual = self.run_hook(scheduled_guide(self.source, binary, seed=42))
        torch.testing.assert_close(
            actual.sample.grid, ref.sample.grid, atol=1e-6, rtol=1e-6
        )

    def test_late_start_preserves_original_draw_and_mixes_at_sigma_start(self):
        self.setup_pipe()
        self.cap = self.cap.model_copy(
            update={"program": self.cap.program.model_copy(update={"start": 1})}
        )
        noise_rows = self.baseline()[0]
        g = torch.ones(self.shape[2:])
        g[0] = 0.0
        g[1] = 0.5
        result = self.run_hook(scheduled_guide(self.source, g, seed=42))
        s1 = float(self.pipe.scheduler.sigmas[1])
        src_rows = self.pack(self.source.grid)
        frame_size = 8 * 12

        # Step 0 ran unmodified on original noise.
        self.assertTrue(torch.equal(self.inputs[0][0], noise_rows))
        # Step 1 (program.start) mixes at g * s1 and assigns time_p = 1 - g * s1.
        expected_f1 = (1.0 - 0.5 * s1) * src_rows[frame_size : 2 * frame_size] + (
            0.5 * s1
        ) * noise_rows[frame_size : 2 * frame_size]
        torch.testing.assert_close(
            self.inputs[1][0][frame_size : 2 * frame_size],
            expected_f1,
            atol=1e-5,
            rtol=1e-5,
        )
        video1, times1 = self.inputs[1][2], self.inputs[1][3]
        torch.testing.assert_close(
            times1[video1[frame_size : 2 * frame_size]],
            torch.full((frame_size,), 1.0 - 0.5 * s1),
            atol=1e-6,
            rtol=1e-6,
        )
        self.assertTrue(
            torch.equal(result.sample.grid[:, :, 0], self.source.grid[:, :, 0])
        )
        self.assertEqual(result.metrics["anchor_start"]["step"], 1)
        self.assertEqual(len(result.metrics["anchor_start"]["steps"]), 3)

    def test_scheduled_drift_alignment_reduces_anchor_drift(self):
        self.setup_pipe()

        # Inject a systematic positive velocity drift so unaligned output drifts strongly.
        def biased_output(_module, _args, output):
            video_out, audio_out = output
            return (video_out * 2.5 + 3.0, audio_out)

        g = torch.full(self.shape[2:], 0.3)
        g[:3] = 0.0
        g[10:20] = 1.0
        bg_mask = (g > 0) & (g < 1)

        with self.pipe.transformer.register_forward_hook(biased_output):
            unaligned = self.run_hook(
                scheduled_guide(self.source, g, seed=42, align_drift=False)
            )
            aligned = self.run_hook(
                scheduled_guide(
                    self.source,
                    g,
                    seed=42,
                    align_drift=True,
                    align_mask=bg_mask,
                )
            )

        def channel_drift(grid, mask):
            mean_d = (
                (grid[:, :, mask].mean(-1) - self.source.grid[:, :, mask].mean(-1))
                .abs()
                .mean()
            )
            std_d = (
                (
                    grid[:, :, mask].std(-1, correction=0)
                    - self.source.grid[:, :, mask].std(-1, correction=0)
                )
                .abs()
                .mean()
            )
            return float(mean_d), float(std_d)

        un_mean, un_std = channel_drift(unaligned.sample.grid, bg_mask)
        al_mean, al_std = channel_drift(aligned.sample.grid, bg_mask)
        self.assertGreater(un_mean, 0.2)
        self.assertGreater(un_std, 0.05)
        self.assertLess(al_mean, 1e-4)
        self.assertLess(al_std, 1e-4)
        self.assertLess(al_mean, un_mean * 0.01)
        self.assertLess(al_std, un_std * 0.05)
        # Locked cells remain bit-for-bit identical even with drift alignment active.
        self.assertTrue(
            torch.equal(aligned.sample.grid[:, :, :3], self.source.grid[:, :, :3])
        )

    def test_single_and_multi_hole_bidirectional_completion(self):
        self.setup_pipe()
        frame_size = 8 * 12

        # Single interior hole (7, 23) with inward feather=1.
        single_hook = complete_holes(self.source, (7, 23), seed=42, feather=1)
        self.assertEqual(single_hook.holes, ((7, 23),))
        single_res = self.run_hook(single_hook)
        self.assertTrue(
            torch.equal(single_res.sample.grid[:, :, :7], self.source.grid[:, :, :7])
        )
        self.assertTrue(
            torch.equal(single_res.sample.grid[:, :, 23:], self.source.grid[:, :, 23:])
        )
        self.assertFalse(
            torch.equal(
                single_res.sample.grid[:, :, 7:23], self.source.grid[:, :, 7:23]
            )
        )
        # Feathered hole boundary frame 7 gets g=0.5 clock at step 0; locked prefix/suffix get clean_t.
        video0, times0 = self.inputs[0][2], self.inputs[0][3]
        s0 = float(self.pipe.scheduler.sigmas[0])
        clean_t = float(self.pipe.keyframe_noise_aug)
        torch.testing.assert_close(
            times0[video0[: 7 * frame_size]], torch.full((7 * frame_size,), clean_t)
        )
        torch.testing.assert_close(
            times0[video0[23 * frame_size :]],
            torch.full((14 * frame_size,), clean_t),
        )
        torch.testing.assert_close(
            times0[video0[7 * frame_size : 8 * frame_size]],
            torch.full((frame_size,), 1.0 - 0.5 * s0),
        )

        # Multi-hole bidirectional completion [(4, 11), (19, 25)] preserves prefix + middle + suffix.
        multi_hook = complete_holes(self.source, [(4, 11), (19, 25)], seed=42)
        multi_res = self.run_hook(multi_hook)
        grid = multi_res.sample.grid
        self.assertTrue(torch.equal(grid[:, :, :4], self.source.grid[:, :, :4]))
        self.assertTrue(torch.equal(grid[:, :, 11:19], self.source.grid[:, :, 11:19]))
        self.assertTrue(torch.equal(grid[:, :, 25:], self.source.grid[:, :, 25:]))
        self.assertFalse(torch.equal(grid[:, :, 4:11], self.source.grid[:, :, 4:11]))
        self.assertFalse(torch.equal(grid[:, :, 19:25], self.source.grid[:, :, 19:25]))
        # Splicing only the two completed holes onto source reproduces the full result bit-for-bit.
        spliced = splice_latents(self.source, multi_res.sample, [(4, 11), (19, 25)])
        self.assertTrue(torch.equal(spliced.grid, grid))

        # Spatial mask inside holes keeps cells outside mask locked even during hole frames.
        spatial = torch.zeros(16, 24, dtype=torch.bool)
        spatial[4:12, 6:18] = True
        masked_hook = complete_holes(
            self.source, (7, 15), seed=42, spatial_mask=spatial
        )
        masked_res = self.run_hook(masked_hook)
        self.assertTrue(
            torch.equal(
                masked_res.sample.grid[:, :, 7:15, ~spatial],
                self.source.grid[:, :, 7:15, ~spatial],
            )
        )
        self.assertFalse(
            torch.equal(
                masked_res.sample.grid[:, :, 7:15, spatial],
                self.source.grid[:, :, 7:15, spatial],
            )
        )

        # Non-continuous threshold clean mode works too.
        thresh_hook = complete_holes(
            self.source, (7, 15), seed=42, continuous=False, clean=True
        )
        thresh_res = self.run_hook(thresh_hook)
        self.assertTrue(
            torch.equal(thresh_res.sample.grid[:, :, :7], self.source.grid[:, :, :7])
        )
        self.assertTrue(
            torch.equal(thresh_res.sample.grid[:, :, 15:], self.source.grid[:, :, 15:])
        )

    def test_cleanup_after_interruption_and_fail_closed_validation(self):
        self.setup_pipe()
        g = hole_release(37, (7, 23), shape=(16, 24))
        hook = scheduled_guide(self.source, g, seed=42)

        def abort(*args):
            raise RuntimeError("interrupted")

        with (
            self.assertLogs("diffusers.modular_pipelines.modular_pipeline", "ERROR"),
            self.assertRaisesRegex(RuntimeError, "interrupted"),
        ):
            self.run_hook(compose(hook, abort))
        self.assertFalse(hasattr(self.pipe, "_lsp_clean_rows"))
        self.assertFalse(hasattr(self.pipe, "_lsp_schedule_active"))
        self.assertIsNone(hook.post)
        # Hook and pipe remain cleanly reusable after interruption.
        recovered = self.run_hook(hook)
        self.assertTrue(
            torch.equal(recovered.sample.grid[:, :, :7], self.source.grid[:, :, :7])
        )

        # Direct scheduled_context cleans up scheduler.step and pipe attributes on error.
        plan = SchedulePlan(self.source, g, seed=42)
        req = self.make_request(seed=42)
        step_before = self.pipe.scheduler.step
        with (
            self.assertRaisesRegex(RuntimeError, "boom"),
            scheduled_context(self.pipe, req, plan, {}),
        ):
            raise RuntimeError("boom")
        self.assertIs(self.pipe.scheduler.step, step_before)
        self.assertFalse(hasattr(self.pipe, "_lsp_clean_rows"))
        self.assertFalse(hasattr(self.pipe, "_lsp_schedule_active"))

        # Validation failures.
        with self.assertRaisesRegex(ValueError, "request seed"):
            self.run_hook(scheduled_guide(self.source, g, seed=43))
        with self.assertRaises(ValueError):
            SchedulePlan(self.source, g, seed=42, timestep_bins=1)
        with self.assertRaises(ValueError):
            SchedulePlan(
                self.source,
                g,
                seed=42,
                align_drift=False,
                align_mask=torch.ones(self.shape[2:], dtype=torch.bool),
            )
        with (
            self.assertRaises(RuntimeError),
            scheduled_context(self.pipe, req, plan, {}),
            scheduled_context(self.pipe, req, plan, {}),
        ):
            pass

    def test_fractional_schedule_with_trajectory_and_temporal_attention(self):
        self.setup_pipe()
        g = torch.ones(self.shape[2:])
        g[0] = 0.0  # locked clean anchor
        g[1:4] = 0.5  # fractional continuous schedule
        g[4:7] = 0.25  # second distinct fractional level

        mask = torch.zeros(37, 8, 12, dtype=torch.bool)
        mask[0, 1, 2] = True
        mask[2, 3, 4] = True
        mask[5, 4, 6] = True

        with (
            trajectory_attention(
                self.pipe,
                layers=(0,),
                start=0,
                stop=2,
                keys=[(0, 1, 2)],
                path=[(0.2, 0.3), (0.8, 0.7)],
                sigma_patch=1.5,
                strength=1.5,
                history=1,
            ) as traj_events,
            temporal_attention(
                self.pipe,
                layers=(1,),
                start=0,
                stop=2,
                mask=mask,
                bias=1.5,
                history=1,
            ),
        ):
            result = self.run_hook(scheduled_guide(self.source, g, seed=42))

        self.assertEqual(len(traj_events), 2)
        self.assertTrue(all(e.active_queries > 0 for e in traj_events))
        self.assertEqual(
            set(result.metrics["attention_events"]),
            {(0, 0), (0, 1), (1, 0), (1, 1)},
        )
        self.assertTrue(
            torch.equal(result.sample.grid[:, :, 0], self.source.grid[:, :, 0])
        )
        self.assertFalse(hasattr(self.pipe, "_lsp_expected_times"))
        self.assertFalse(hasattr(self.pipe, "_lsp_clean_rows"))
        self.assertFalse(hasattr(self.pipe, "_lsp_schedule_active"))

        # Tampering with a patch timestep after scheduled_context still fails closed.
        def tamper(_module, _args, kwargs):
            times = kwargs["timestep"][kwargs["timestep_indices"]]
            video = kwargs["video_indices"]
            times[video[96]] = times[video[0]]
            kwargs["timestep"], kwargs["timestep_indices"] = torch.unique(
                times, sorted=True, return_inverse=True
            )

        with (
            self.assertLogs("diffusers.modular_pipelines.modular_pipeline", "ERROR"),
            self.assertRaisesRegex(ValueError, "unexpected MiniMax-H3 video timestep"),
            self.pipe.transformer.register_forward_pre_hook(tamper, with_kwargs=True),
            temporal_attention(
                self.pipe,
                layers=(0,),
                start=0,
                stop=1,
                mask=mask,
                bias=1.0,
            ),
        ):
            self.run_hook(scheduled_guide(self.source, g, seed=42))
        self.assertFalse(hasattr(self.pipe, "_lsp_expected_times"))
        self.assertFalse(hasattr(self.pipe, "_lsp_clean_rows"))
        self.assertFalse(hasattr(self.pipe, "_lsp_schedule_active"))

    def test_complete_holes_per_frame_drift_alignment_on_locked_frames(self):
        self.setup_pipe()

        def frame_drifting_output(_module, _args, output):
            video_out, audio_out = output
            # Inject strong frame-varying offset across generated patches.
            drift = torch.linspace(
                1.0, 5.0, video_out.shape[1], device=video_out.device
            )
            return (video_out * 2.0 + drift[None, :, None], audio_out)

        holes = [(4, 11), (19, 25)]
        with self.pipe.transformer.register_forward_hook(frame_drifting_output):
            unaligned = self.run_hook(
                complete_holes(self.source, holes, seed=42, align_drift=False)
            )
            aligned = self.run_hook(
                complete_holes(
                    self.source,
                    holes,
                    seed=42,
                    align_drift=True,
                    align_per_frame=True,
                )
            )

        # Prefix, interior anchor, and suffix remain bit-for-bit identical.
        self.assertTrue(
            torch.equal(aligned.sample.grid[:, :, :4], self.source.grid[:, :, :4])
        )
        self.assertTrue(
            torch.equal(aligned.sample.grid[:, :, 11:19], self.source.grid[:, :, 11:19])
        )
        self.assertTrue(
            torch.equal(aligned.sample.grid[:, :, 25:], self.source.grid[:, :, 25:])
        )
        # Per-frame drift inside both holes is reduced strongly without clamping editable content.
        for start, stop in holes:
            un_err = (
                (
                    unaligned.sample.grid[:, :, start:stop].mean(dim=(3, 4))
                    - self.source.grid[:, :, start:stop].mean(dim=(3, 4))
                )
                .abs()
                .mean()
            )
            al_err = (
                (
                    aligned.sample.grid[:, :, start:stop].mean(dim=(3, 4))
                    - self.source.grid[:, :, start:stop].mean(dim=(3, 4))
                )
                .abs()
                .mean()
            )
            self.assertGreater(float(un_err), 0.5)
            self.assertLess(float(al_err), float(un_err) * 0.1)

    def test_align_drift_corrects_exact_2_mean_and_1p5_std_from_pre_clamp_locked_cells(
        self,
    ):
        self.setup_pipe()
        # Use a 2-step run so we can inject exact +2.0 mean / 1.5x std drift on final z_model_next.
        self.cap = self.cap.model_copy(
            update={
                "steps": 2,
                "program": self.cap.program.model_copy(update={"start": 0, "stop": 2}),
            }
        )
        # Editable frames carry a genuine +3.0 content signal relative to source that must survive!
        true_target = self.source.grid.clone()
        true_target[:, :, 10:20] = self.source.grid[:, :, 10:20] + 3.0
        target_rows = self.pack(true_target)
        orig_step = self.pipe.scheduler.step

        def drifted_step(prediction, t, sample, **kwargs):
            res = orig_step(prediction, t, sample, **kwargs)
            # On every step, synthesize a clean target + global 1.5x std / +2.0 mean drift!
            drifted = target_rows.to(res[0].dtype) * 1.5 + 2.0
            if isinstance(res, tuple):
                return (drifted, *res[1:])
            return type(res)(prev_sample=drifted)

        g = torch.zeros(self.shape[2:])
        g[10:20] = 1.0
        locked_mask = g == 0

        with patch.object(self.pipe.scheduler, "step", drifted_step):
            unaligned = self.run_hook(
                scheduled_guide(self.source, g, seed=42, align_drift=False)
            )
            aligned_default = self.run_hook(
                scheduled_guide(self.source, g, seed=42, align_drift=True)
            )
            aligned_explicit = self.run_hook(
                scheduled_guide(
                    self.source,
                    g,
                    seed=42,
                    align_drift=True,
                    align_mask=locked_mask,
                )
            )

        # Unaligned suffers the full +2.0 mean / 1.5x std drift on editable frames 10:20.
        un_err = float(
            (unaligned.sample.grid[:, :, 10:20] - true_target[:, :, 10:20]).abs().mean()
        )
        self.assertGreater(un_err, 2.0)

        # Both align_mask=None (uses locked cells' pre-clamp z_model_next) and
        # align_mask=locked_mask recover true_target (including its +3.0 genuine edit!) to < 1e-4.
        for res in (aligned_default, aligned_explicit):
            torch.testing.assert_close(
                res.sample.grid[:, :, 10:20],
                true_target[:, :, 10:20],
                atol=1e-4,
                rtol=1e-4,
            )
            self.assertTrue(
                torch.equal(
                    res.sample.grid[:, :, locked_mask],
                    self.source.grid[:, :, locked_mask],
                )
            )

        # When align_mask=None and NO locked cells exist, align_drift skips cleanly (never fights edits).
        all_editable = torch.full(self.shape[2:], 0.5)
        with patch.object(self.pipe.scheduler, "step", drifted_step):
            no_lock_unaligned = self.run_hook(
                scheduled_guide(self.source, all_editable, seed=42, align_drift=False)
            )
            no_lock_aligned = self.run_hook(
                scheduled_guide(self.source, all_editable, seed=42, align_drift=True)
            )
        self.assertTrue(
            torch.equal(no_lock_aligned.sample.grid, no_lock_unaligned.sample.grid)
        )

    def test_scheduled_context_guards_ref2va_stochastic_and_parks_before_alloc(self):
        self.setup_pipe()
        g = hole_release(37, (7, 23), shape=(16, 24))
        plan = SchedulePlan(self.source, g, seed=42)
        req = self.make_request(seed=42)

        # Ref2VA (pipe.transformer is None) raises ValueError, not AttributeError.
        saved_tr = self.pipe.transformer
        self.pipe.transformer = None
        try:
            with (
                self.assertRaisesRegex(ValueError, "pipe.transformer"),
                scheduled_context(self.pipe, req, plan, {}),
            ):
                pass
        finally:
            self.pipe.transformer = saved_tr

        # stochastic_sampling=True raises ValueError.
        from diffusers import MiniMaxH3Scheduler

        with (
            patch.object(
                self.pipe,
                "scheduler",
                MiniMaxH3Scheduler(shift=12.0, stochastic_sampling=True),
            ),
            self.assertRaisesRegex(ValueError, "stochastic_sampling"),
            scheduled_context(self.pipe, req, plan, {}),
        ):
            pass

        # _lsp_enter_phase("dit") is called before prepare allocates on each step.
        phases = []
        self.pipe._lsp_enter_phase = lambda phase: phases.append(phase)
        try:
            self.run_hook(scheduled_guide(self.source, g, seed=42))
        finally:
            del self.pipe._lsp_enter_phase
        self.assertEqual(phases, ["dit"] * self.cap.steps)

        # Also works when combined with a partial spatial_mask inside holes.
        spatial = torch.zeros(16, 24, dtype=torch.bool)
        spatial[2:14, 4:20] = True
        masked = self.run_hook(
            complete_holes(
                self.source,
                (7, 15),
                seed=42,
                spatial_mask=spatial,
                align_drift=True,
                align_per_frame=True,
            )
        )
        self.assertTrue(
            torch.equal(
                masked.sample.grid[:, :, 7:15, ~spatial],
                self.source.grid[:, :, 7:15, ~spatial],
            )
        )

    def test_attention_supports_extended_h3_duration_limits(self):
        self.setup_pipe()
        self.assertEqual(_MAX_PATCH_TOKENS, 102 * 24 * 42)
        self.assertEqual(_MAX_HISTORY, 101)

        # 10s (72 latent frames) and 14.38s (102 latent frames) masks/history validate cleanly.
        mask_102 = torch.zeros(102, 24, 42, dtype=torch.bool)
        mask_102[0, 0, 0] = True
        mask_102[101, 0, 0] = True
        with (
            self.assertRaisesRegex(RuntimeError, "missing"),
            temporal_attention(
                self.pipe,
                layers=(0,),
                start=0,
                stop=1,
                mask=mask_102,
                bias=1.0,
                history=101,
            ),
        ):
            pass
        with (
            self.assertRaisesRegex(RuntimeError, "missing"),
            trajectory_attention(
                self.pipe,
                layers=(0,),
                start=0,
                stop=1,
                keys=[(0, 0, 0), (100, 0, 0)],
                path=[(0.0, 0.0), (1.0, 1.0)],
                sigma_patch=1.0,
                strength=1.0,
                history=101,
                shape=(102, 24, 42),
            ),
        ):
            pass
        # Exceeding 102 latent frames or history=101 is still rejected.
        with (
            self.assertRaises(ValueError),
            temporal_attention(
                self.pipe,
                layers=(0,),
                start=0,
                stop=1,
                mask=torch.ones(103, 24, 42, dtype=torch.bool),
                bias=1.0,
                history=1,
            ),
        ):
            pass
        with (
            self.assertRaises(ValueError),
            trajectory_attention(
                self.pipe,
                layers=(0,),
                start=0,
                stop=1,
                keys=[(0, 0, 0)],
                path=[(0.0, 0.0), (1.0, 1.0)],
                sigma_patch=1.0,
                strength=1.0,
                history=102,
            ),
        ):
            pass


if __name__ == "__main__":
    unittest.main()
