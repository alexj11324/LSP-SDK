"""Offline tests for mid-denoising lookahead search, checkpoint forking, and guarded iteration."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from lsp import MODELS, Capability, Inputs, Request, Runtime
from lsp.iteration import Candidate, Evaluation, iterate

HAS_TORCH = find_spec("torch") is not None

if __package__:
    from . import test_h3_anchor as anchor
else:
    import test_h3_anchor as anchor

if HAS_TORCH:
    import torch

    from lsp.scene import compose
    from lsp.search import (
        BranchVariation,
        LookaheadSearch,
        SearchDecision,
        SearchTrial,
        branch_candidates,
        flow_preview_x0,
        make_x0_preview,
        vary_noise,
    )

if anchor.pipeline.HAS_H3:
    from safetensors.torch import load as load_safetensors

    from lsp.checkpoint import fork_checkpoint, pause, resume

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "qwen-image"


@unittest.skipUnless(HAS_TORCH, "requires torch")
class VaryNoiseTests(unittest.TestCase):
    def test_outside_mask_bit_for_bit_identical_and_deterministic(self):
        z = torch.randn(1, 4, 3, 6, 6, dtype=torch.float32)
        z_copy = z.clone()
        mask = torch.zeros(1, 1, 3, 6, 6, dtype=torch.bool)
        mask[:, :, 1, 2:4, 2:4] = True

        torch.manual_seed(111)
        first = vary_noise(z, mask=mask, count=8, seed=42, strength=0.15, sigma=0.6)
        torch.manual_seed(999)
        second = vary_noise(z, mask=mask, count=8, seed=42, strength=0.15, sigma=0.6)
        shorter = vary_noise(z, mask=mask, count=3, seed=42, strength=0.15, sigma=0.6)
        other_seed = vary_noise(
            z, mask=mask, count=3, seed=43, strength=0.15, sigma=0.6
        )

        self.assertTrue(torch.equal(z, z_copy))
        self.assertEqual(len(first), 8)
        expanded = mask.expand_as(z)
        for a, b in zip(first, second, strict=True):
            self.assertTrue(torch.equal(a, b))
            self.assertTrue(torch.equal(a[~expanded], z[~expanded]))
            self.assertFalse(torch.equal(a[expanded], z[expanded]))
        # Per-trial generators are independent of count.
        for a, b in zip(first[:3], shorter, strict=True):
            self.assertTrue(torch.equal(a, b))
        for a, b in zip(first[:3], other_seed, strict=True):
            self.assertFalse(torch.equal(a[expanded], b[expanded]))
        # Distinct trials differ inside mask.
        self.assertFalse(torch.equal(first[0][expanded], first[1][expanded]))

    def test_supports_thw_audio_and_bfloat16_masks_without_drift(self):
        z_bf16 = torch.randn(1, 4, 2, 4, 4, dtype=torch.bfloat16)
        thw_mask = torch.zeros(2, 4, 4, dtype=torch.bool)
        thw_mask[0, 1:3, 1:3] = True
        cands = vary_noise(z_bf16, mask=thw_mask, count=2, seed=7, strength=0.2)
        expanded = thw_mask.view(1, 1, 2, 4, 4).expand_as(z_bf16)
        for cand in cands:
            self.assertEqual(cand.dtype, torch.bfloat16)
            self.assertTrue(torch.equal(cand[~expanded], z_bf16[~expanded]))
            self.assertFalse(torch.equal(cand[expanded], z_bf16[expanded]))

        audio = torch.randn(2, 32, 16, dtype=torch.float32)
        audio_mask = torch.zeros(2, 16, dtype=torch.bool)
        audio_mask[:, 4:10] = True
        audio_cands = vary_noise(audio, mask=audio_mask, count=2, seed=9, strength=0.2)
        audio_exp = audio_mask.unsqueeze(1).expand_as(audio)
        for cand in audio_cands:
            self.assertTrue(torch.equal(cand[~audio_exp], audio[~audio_exp]))
            self.assertFalse(torch.equal(cand[audio_exp], audio[audio_exp]))

    def test_sigma_scales_perturbation_and_zero_sigma_preserves_z(self):
        z = torch.randn(1, 4, 2, 4, 4)
        mask = torch.ones(2, 4, 4, dtype=torch.bool)
        zero = vary_noise(z, mask=mask, count=2, seed=5, strength=0.2, sigma=0.0)
        for cand in zero:
            self.assertTrue(torch.equal(cand, z))
        small = vary_noise(z, mask=mask, count=1, seed=5, strength=0.2, sigma=0.2)[0]
        large = vary_noise(z, mask=mask, count=1, seed=5, strength=0.2, sigma=0.9)[0]
        self.assertLess((small - z).abs().mean(), (large - z).abs().mean())

    def test_rejects_invalid_inputs(self):
        z = torch.randn(1, 4, 2, 4, 4)
        mask = torch.ones(2, 4, 4, dtype=torch.bool)
        for kwargs in (
            {"mask": torch.ones(2, 4, 4, dtype=torch.float32)},
            {"mask": torch.zeros(2, 4, 4, dtype=torch.bool)},
            {"mask": torch.ones(2, 3, 4, dtype=torch.bool)},
            {"count": 0},
            {"count": True},
            {"seed": -1},
            {"seed": True},
            {"strength": 0.0},
            {"strength": 1.5},
            {"strength": float("nan")},
            {"sigma": -0.1},
            {"sigma": 1.1},
            {"sigma": True},
        ):
            opts = {"mask": mask, "count": 2, "seed": 1} | kwargs
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                vary_noise(z, **opts)
        bad_z = z.clone()
        bad_z[0, 0, 0, 0, 0] = float("nan")
        with self.assertRaises(ValueError):
            vary_noise(bad_z, mask=mask, count=1, seed=1)


@unittest.skipUnless(HAS_TORCH, "requires torch")
class FlowPreviewTests(unittest.TestCase):
    def test_flow_preview_x0_noise_and_data_directions(self):
        z = torch.tensor([[[[[2.0, -1.0]]]]])
        v = torch.tensor([[[[[0.5, 4.0]]]]])
        x0_noise = flow_preview_x0(z, v, 0.4, direction="noise")
        torch.testing.assert_close(x0_noise, z - 0.4 * v)

        x0_data = flow_preview_x0(z, v, 0.4, direction="data")
        torch.testing.assert_close(x0_data, z + 0.4 * v)

        # Infer direction fail-closed from model or scheduler.
        torch.testing.assert_close(
            flow_preview_x0(z, v, 0.4, model=MODELS["minimax-h3"]), x0_data
        )
        torch.testing.assert_close(
            flow_preview_x0(z, v, 0.4, model="minimax-h3"), x0_data
        )
        torch.testing.assert_close(
            flow_preview_x0(z, v, 0.4, scheduler="MiniMaxH3Scheduler"), x0_data
        )
        torch.testing.assert_close(
            flow_preview_x0(z, v, 0.4, model=MODELS["qwen-image"]), x0_noise
        )
        torch.testing.assert_close(
            flow_preview_x0(z, v, 0.4, scheduler="FlowMatchEulerDiscreteScheduler"),
            x0_noise,
        )

        sigma_tensor = torch.tensor([[[[[0.25, 0.75]]]]])
        torch.testing.assert_close(
            flow_preview_x0(z, v, sigma_tensor, direction="noise"),
            z - sigma_tensor * v,
        )

        # Verify bf16 computes cleanly and preserves dtype.
        z_bf16 = z.bfloat16()
        v_bf16 = v.bfloat16()
        out = flow_preview_x0(z_bf16, v_bf16, 0.5, direction="noise")
        self.assertEqual(out.dtype, torch.bfloat16)

        preview = make_x0_preview(
            lambda cand, step, sigma: cand * 0.5,
            direction="noise",
            decode_fn=lambda x0: float(x0.mean()),
        )
        self.assertAlmostEqual(preview(z, 3, 0.4), float((z - 0.4 * (z * 0.5)).mean()))

        h3_preview = make_x0_preview(
            lambda cand, step, sigma: cand * 0.5,
            model=MODELS["minimax-h3"],
        )
        torch.testing.assert_close(h3_preview(z, 3, 0.4), z + 0.4 * (z * 0.5))

    def test_flow_preview_rejects_invalid_inputs(self):
        z = torch.ones(1, 2, 1, 2, 2)
        v = torch.ones(1, 2, 1, 2, 2)
        # Fail closed when neither direction nor model/scheduler is supplied.
        with self.assertRaisesRegex(ValueError, "direction is required"):
            flow_preview_x0(z, v, 0.5)
        with self.assertRaisesRegex(ValueError, "direction is required"):
            make_x0_preview(lambda cand, step, sigma: cand)
        # Fail closed on conflicting direction vs model/scheduler or unknown model/scheduler.
        with self.assertRaisesRegex(ValueError, "conflicts"):
            flow_preview_x0(z, v, 0.5, direction="noise", model=MODELS["minimax-h3"])
        with self.assertRaisesRegex(ValueError, "conflicting"):
            flow_preview_x0(
                z,
                v,
                0.5,
                model=MODELS["minimax-h3"],
                scheduler="FlowMatchEulerDiscreteScheduler",
            )
        with self.assertRaisesRegex(ValueError, "cannot infer"):
            flow_preview_x0(z, v, 0.5, model=MODELS["wan"])
        with self.assertRaisesRegex(ValueError, "cannot infer"):
            flow_preview_x0(z, v, 0.5, scheduler="UniPCMultistepScheduler")
        with self.assertRaises(ValueError):
            flow_preview_x0(z, v[:, :1], 0.5, direction="noise")
        with self.assertRaises(ValueError):
            flow_preview_x0(z, v, 1.5, direction="noise")
        with self.assertRaises(ValueError):
            flow_preview_x0(z, v, -0.1, direction="noise")
        with self.assertRaises(ValueError):
            flow_preview_x0(z, v, True, direction="noise")
        with self.assertRaises(ValueError):
            flow_preview_x0(z, v, 0.5, direction="other")
        with self.assertRaises(ValueError):
            flow_preview_x0(z, v, torch.tensor([0.2, 0.3, 0.4]), direction="noise")


@unittest.skipUnless(HAS_TORCH, "requires torch")
class SearchContractTests(unittest.TestCase):
    def test_decision_json_round_trip_and_invariants(self):
        decision = SearchDecision(
            step=4,
            sigma=0.65,
            current_score=0.5,
            candidate_scores=(None, 0.51, 0.62),
            rejected_regressions=(1,),
            selected_index=3,
            gain=0.12,
            min_gain=0.018,
            budget_used=4,
            trials=(
                SearchTrial(
                    index=1, seed=11, score=None, passed_guard=False, delta=0.1
                ),
                SearchTrial(index=2, seed=12, score=0.51, passed_guard=True, delta=0.1),
                SearchTrial(index=3, seed=13, score=0.62, passed_guard=True, delta=0.1),
            ),
        )
        raw = decision.model_dump_json()
        parsed = SearchDecision.model_validate_json(raw)
        self.assertEqual(parsed, decision)
        self.assertEqual(parsed.mode, "mid_sampling")

        # Cannot select a rejected regression or a score <= current_score + min_gain.
        with self.assertRaises(ValueError):
            SearchDecision(
                step=4,
                sigma=0.5,
                current_score=0.5,
                candidate_scores=(None, 0.6),
                rejected_regressions=(1,),
                selected_index=1,
                gain=0.1,
                min_gain=0.018,
                budget_used=3,
            )
        with self.assertRaises(ValueError):
            SearchDecision(
                step=4,
                sigma=0.5,
                current_score=0.5,
                candidate_scores=(0.518,),
                rejected_regressions=(),
                selected_index=1,
                gain=0.018,
                min_gain=0.018,
                budget_used=2,
            )
        with self.assertRaises(ValueError):
            SearchDecision(
                step=4,
                sigma=0.5,
                current_score=0.5,
                candidate_scores=(0.51,),
                rejected_regressions=(),
                selected_index=0,
                gain=0.01,
                min_gain=0.018,
                budget_used=2,
            )


@unittest.skipUnless(HAS_TORCH, "requires torch")
class LookaheadSearchTests(unittest.TestCase):
    def setUp(self):
        self.z = torch.zeros(1, 2, 2, 4, 4, dtype=torch.float32)
        self.z[:, :, :, :2, :] = 3.5
        self.mask = torch.zeros(2, 4, 4, dtype=torch.bool)
        self.mask[1, 2:, 2:] = True
        self.expanded = self.mask.view(1, 1, 2, 4, 4).expand_as(self.z)

    def test_switches_only_above_min_gain_and_refuses_regressions(self):
        # Craft a sequence of scores for baseline + 4 trials.
        scores = iter([0.500, 0.450, 0.510, 0.518, 0.518])
        search = LookaheadSearch(
            search_steps=(2,),
            trials=4,
            mask=self.mask,
            preview=lambda cand, step, sigma: cand,
            scorer=lambda prev: next(scores),
            min_gain=0.018,
            max_evaluations=10,
            seed=42,
            strength=0.2,
        )
        out, decision = search.search_step(self.z, step=2, sigma=0.6)
        self.assertTrue(torch.equal(out, self.z))
        self.assertEqual(decision.selected_index, 0)
        self.assertEqual(decision.gain, 0.0)
        self.assertEqual(decision.candidate_scores, (0.450, 0.510, 0.518, 0.518))
        self.assertEqual(decision.budget_used, 5)
        self.assertEqual(search.evaluations_used, 5)

        # Now provide a candidate strictly above top + min_gain (and a tie).
        search.reset()
        scores = iter([0.500, 0.515, 0.550, 0.550, 0.520])
        out2, decision2 = search.search_step(self.z, step=2, sigma=0.6)
        self.assertEqual(decision2.selected_index, 2)
        self.assertAlmostEqual(decision2.gain, 0.050)
        self.assertTrue(torch.equal(out2[~self.expanded], self.z[~self.expanded]))
        self.assertFalse(torch.equal(out2[self.expanded], self.z[self.expanded]))
        self.assertEqual(len(search.decisions), 1)

    def test_regression_guard_skips_scorer_and_records_rejections(self):
        # Trial 1 and 3 fail guard; trial 2 passes with big gain; trial 4 passes with smaller gain.
        preview_idx = {"n": 0}
        scored_tags = []

        def preview(cand, step, sigma):
            idx = preview_idx["n"]
            preview_idx["n"] += 1
            # Mutate input clone to verify LookaheadSearch isolates candidate tensors.
            cand.fill_(-999.0)
            return idx

        def guard(cand_prev, base_prev):
            self.assertEqual(base_prev, 0)
            return cand_prev not in (1, 3)

        def scorer(prev):
            scored_tags.append(prev)
            return {0: 0.4, 2: 0.65, 4: 0.5}[prev]

        search = LookaheadSearch(
            search_steps=(3,),
            trials=4,
            mask=self.mask,
            preview=preview,
            scorer=scorer,
            regression_guard=guard,
            min_gain=0.018,
            max_evaluations=10,
            seed=7,
            strength=0.2,
        )
        out, decision = search.search_step(self.z, step=3, sigma=0.7)
        self.assertEqual(scored_tags, [0, 2, 4])
        self.assertEqual(decision.rejected_regressions, (1, 3))
        self.assertEqual(decision.candidate_scores, (None, 0.65, None, 0.5))
        self.assertEqual(decision.selected_index, 2)
        self.assertAlmostEqual(decision.gain, 0.25)
        self.assertTrue(torch.equal(out[~self.expanded], self.z[~self.expanded]))
        # Original tensor was not corrupted by preview's in-place fill.
        self.assertEqual(float(self.z[0, 0, 0, 0, 0]), 3.5)

    def test_budget_limits_and_multi_step_progression(self):
        # Target value inside mask is +2.0; each step moves closer if a trial improves it.
        target = torch.full_like(self.z, 2.0)
        preview_calls = []

        def preview(cand, step, sigma):
            preview_calls.append(step)
            return cand

        def scorer(cand):
            return -float((cand[self.expanded] - target[self.expanded]).pow(2).mean())

        search = LookaheadSearch(
            search_steps=(1, 3, 5),
            trials=4,
            mask=self.mask,
            preview=preview,
            scorer=scorer,
            min_gain=0.001,
            max_evaluations=7,  # step 1: 5 evals (1+4), step 3: 2 evals (1+1), step 5: 0 evals
            seed=123,
            strength=0.35,
        )
        # Non-search step uses zero budget.
        z0, d0 = search.search_step(self.z, step=0, sigma=0.9)
        self.assertIsNone(d0)
        self.assertTrue(torch.equal(z0, self.z))
        self.assertEqual(search.evaluations_used, 0)

        z1, d1 = search.search_step(z0, step=1, sigma=0.8)
        self.assertIsNotNone(d1)
        self.assertEqual(d1.budget_used, 5)
        self.assertEqual(len(d1.candidate_scores), 4)

        z3, d3 = search.search_step(z1, step=3, sigma=0.6)
        self.assertIsNotNone(d3)
        self.assertEqual(d3.budget_used, 2)
        self.assertEqual(len(d3.candidate_scores), 1)

        # Budget exhausted -> step 5 skipped without spending evals.
        z5, d5 = search.search_step(z3, step=5, sigma=0.4)
        self.assertIsNone(d5)
        self.assertTrue(torch.equal(z5, z3))
        self.assertEqual(len(preview_calls), 7)
        self.assertEqual(search.evaluations_used, 7)
        self.assertEqual(search.remaining_budget, 0)
        self.assertTrue(torch.equal(z5[~self.expanded], self.z[~self.expanded]))
        # Multi-step score is monotonically non-decreasing.
        self.assertGreaterEqual(scorer(z3), scorer(z1))
        self.assertGreaterEqual(scorer(z1), scorer(self.z))

    def test_remaining_budget_of_one_does_not_waste_baseline_eval(self):
        calls = 0

        def preview(cand, step, sigma):
            nonlocal calls
            calls += 1
            return cand

        search = LookaheadSearch(
            search_steps=(1, 2),
            trials=3,
            mask=self.mask,
            preview=preview,
            scorer=lambda _: 0.0,
            max_evaluations=5,  # step 1 takes 1+3=4; step 2 has remaining=1 (<2)
            seed=1,
        )
        _, d1 = search.search_step(self.z, step=1, sigma=0.5)
        _, d2 = search.search_step(self.z, step=2, sigma=0.5)
        self.assertEqual(d1.budget_used, 4)
        self.assertIsNone(d2)
        self.assertEqual(calls, 4)
        self.assertEqual(search.remaining_budget, 1)

    def test_dynamic_callable_mask_and_invalid_guard_or_scorer(self):
        search = LookaheadSearch(
            search_steps=(1,),
            trials=2,
            mask=lambda z, step, sigma, inputs: self.mask,
            preview=lambda cand, step, sigma: cand,
            scorer=lambda _: 1.0,
            regression_guard=lambda c, b: 1,  # non-bool must fail closed
            max_evaluations=5,
            seed=1,
        )
        with self.assertRaises(TypeError):
            search.search_step(self.z, step=1, sigma=0.5)

        bad_scorer = LookaheadSearch(
            search_steps=(1,),
            trials=2,
            mask=self.mask,
            preview=lambda cand, step, sigma: cand,
            scorer=lambda _: float("nan"),
            max_evaluations=5,
            seed=1,
        )
        with self.assertRaises(ValueError):
            bad_scorer.search_step(self.z, step=1, sigma=0.5)

    def test_constructor_validation(self):
        base = {
            "search_steps": (1,),
            "trials": 2,
            "mask": self.mask,
            "preview": lambda c, s, sig: c,
            "scorer": lambda _: 0.0,
            "max_evaluations": 4,
            "seed": 1,
        }
        for bad in (
            {"search_steps": ()},
            {"search_steps": (1, 1)},
            {"search_steps": (-1,)},
            {"search_steps": (True,)},
            {"trials": 0},
            {"mask": torch.zeros(2, 4, 4, dtype=torch.bool)},
            {"max_evaluations": 0},
            {"min_gain": -0.01},
            {"strength": 0.0},
            {"seed": -5},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                LookaheadSearch(**(base | bad))
        for bad in (
            {"mask": "not-a-mask"},
            {"preview": 123},
            {"scorer": None},
            {"regression_guard": "not-callable"},
        ):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                LookaheadSearch(**(base | bad))


@unittest.skipUnless(
    all(find_spec(pkg) for pkg in ("torch", "transformers", "diffusers")),
    "CPU runtime test requires the gpu extra",
)
class RuntimeLookaheadHookTests(unittest.TestCase):
    def setUp(self):
        cap_data = Capability.load(EXAMPLE.parent / "wan").model_dump()
        cap_data["steps"] = 6
        cap_data["program"].update(start=0, stop=6, strength=0.5)
        self.cap = Capability.model_validate(cap_data)
        self.inputs = Inputs(prompt="A red ball.", target_region=(0.25, 0.25, 0.5, 0.5))
        self.request = Request(
            capability=self.cap,
            inputs=self.inputs,
            seed=42,
            max_inference_steps=6,
        )
        self.shape = self.request.latent_shape  # (1, 16, 5, 32, 48)

    def _make_runtime(self):
        shape = self.shape

        class MockVideoAdapter:
            model = self.cap.model
            scheduler = type(
                "UniPCMultistepScheduler",
                (),
                {
                    "config": SimpleNamespace(use_flow_sigmas=True),
                    "sigmas": [1.0, 0.9, 0.75, 0.55, 0.35, 0.15, 0.0],
                    "last_sample": None,
                    "lower_order_nums": 0,
                },
            )()

            def __init__(self):
                self.components = {"layer": torch.nn.Linear(1, 1)}
                self.initial = None

            def load(self):
                return self

            def generate(self, request, callback):
                gen = torch.Generator().manual_seed(request.seed)
                latents = torch.randn(shape, generator=gen, dtype=torch.float32)
                self.initial = latents.clone()
                for i in range(request.capability.steps):
                    self.scheduler.step_index = i + 1
                    updates = callback(self, i, None, {"latents": latents})
                    latents = updates.get("latents", latents)
                return [float(latents.mean())] * request.capability.model.frames

        adapter = MockVideoAdapter()
        return Runtime(adapter), adapter

    def test_runtime_execute_with_lookahead_hook_trace_and_mask_immutability(self):
        runtime, adapter = self._make_runtime()
        mask = torch.zeros(self.shape[2:], dtype=torch.bool)
        mask[2:4, 8:16, 12:20] = True
        expanded = mask.view(1, 1, *self.shape[2:]).expand(self.shape)

        # Objective: push masked cells toward +3.0 via 1-step flow_preview_x0.
        target = torch.full(self.shape, 3.0)
        preview = make_x0_preview(
            lambda cand, step, sigma: torch.zeros_like(cand), direction="noise"
        )

        def scorer(x0):
            return -float((x0[expanded] - target[expanded]).pow(2).mean())

        search = LookaheadSearch(
            search_steps=(1, 3),
            trials=6,
            mask=mask,
            preview=preview,
            scorer=scorer,
            regression_guard=lambda c, b: bool(torch.isfinite(c).all()),
            min_gain=0.005,
            max_evaluations=14,
            seed=77,
            strength=0.3,
        )
        result = runtime.execute(self.request, hook=search, capture=True)
        self.assertEqual(len(search.decisions), 2)
        self.assertEqual([d.step for d in search.decisions], [1, 3])
        self.assertTrue(all(d.mode == "mid_sampling" for d in search.decisions))
        self.assertEqual(search.evaluations_used, 14)
        self.assertTrue(any(d.selected_index > 0 for d in search.decisions))

        # Non-search steps must have delta == 0; outside mask must stay bit-for-bit equal.
        events = {e["step"]: e["delta"] for e in result.metrics["events"]}
        for step in (0, 2, 4, 5):
            self.assertEqual(events[step], 0.0)
        for d in search.decisions:
            if d.selected_index > 0:
                self.assertGreater(events[d.step], 0.0)
            else:
                self.assertEqual(events[d.step], 0.0)
        self.assertTrue(
            torch.equal(result.sample.grid[~expanded], adapter.initial[~expanded])
        )
        self.assertFalse(
            torch.equal(result.sample.grid[expanded], adapter.initial[expanded])
        )

    def test_composed_hook_keeps_baseline_when_search_rejects_all_candidates(self):
        runtime, adapter = self._make_runtime()
        mask = torch.zeros(self.shape[2:], dtype=torch.bool)
        mask[1, 0:4, 0:4] = True
        expanded = mask.view(1, 1, *self.shape[2:]).expand(self.shape)

        def base_edit(grid, step, sigma, inputs):
            if step == 0:
                out = grid.clone()
                out[:, :, 0, 0, 0] += 1.0
                return out
            return grid

        search = LookaheadSearch(
            search_steps=(2,),
            trials=4,
            mask=mask,
            preview=lambda cand, step, sigma: cand,
            scorer=lambda _: 10.0,
            regression_guard=lambda c, b: False,  # reject every candidate
            min_gain=0.018,
            max_evaluations=5,
            seed=99,
            strength=0.2,
        )
        result = runtime.execute(
            self.request, hook=compose(base_edit, search), capture=True
        )
        self.assertEqual(len(search.decisions), 1)
        d = search.decisions[0]
        self.assertEqual(d.selected_index, 0)
        self.assertEqual(d.rejected_regressions, (1, 2, 3, 4))
        self.assertEqual(d.candidate_scores, (None, None, None, None))
        self.assertTrue(
            torch.equal(result.sample.grid[expanded], adapter.initial[expanded])
        )


@unittest.skipUnless(anchor.pipeline.HAS_H3, "requires Diffusers with MiniMax-H3")
class CheckpointForkAndBranchTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = self.tmp / "base.safetensors"
        self.cap = Capability(
            schema_id="lsp.capability/v1",
            id="branch-search",
            version="0.1.0",
            sdk="0.1.0",
            model=MODELS["minimax-h3"],
            steps=4,
            program={"op": "renoise", "start": 0, "stop": 4, "strength": 0.5},
        )
        self.request = Request(
            capability=self.cap,
            inputs=Inputs(prompt="A red ball.", target_region=(0, 0, 0.25, 0.25)),
            seed=42,
            max_inference_steps=4,
        )

    def fresh_runtime(self, seed=7):
        torch.manual_seed(seed)
        anchor.H3AnchorTests.setup_pipe(self)
        self.runtime.adapter.pipe = self.pipe = anchor.pipeline.with_audio(self.pipe)

    def test_fork_checkpoint_preserves_original_clocks_and_rejects_bad_inputs(self):
        self.fresh_runtime()
        digest = pause(self.runtime, self.request, self.path, after_step=1)
        source_bytes = self.path.read_bytes()

        # Identity fork reproduces unmodified resume bit-for-bit.
        identity_path = self.tmp / "identity.safetensors"
        identity_digest = fork_checkpoint(
            self.path, identity_path, expected_digest=digest
        )
        self.assertEqual(identity_path.stat().st_mode & 0o077, 0)
        self.assertEqual(self.path.read_bytes(), source_bytes)

        self.fresh_runtime()
        base_res = resume(
            self.runtime, self.request, self.path, expected_digest=digest, capture=True
        )
        self.fresh_runtime()
        ident_res = resume(
            self.runtime,
            self.request,
            identity_path,
            expected_digest=identity_digest,
            capture=True,
        )
        self.assertTrue(torch.equal(ident_res.sample.grid, base_res.sample.grid))
        self.assertTrue(torch.equal(ident_res.audio, base_res.audio))
        self.assertEqual(ident_res.metrics["resumed_from_step"], 2)
        self.assertEqual(ident_res.metrics["denoising_steps_run"], 2)

        # Edited fork modifies video + audio latents while keeping contract & RNG intact.
        mask = torch.zeros(self.request.latent_shape[2:], dtype=torch.bool)
        mask[1, :4, :4] = True
        forked_path = self.tmp / "edited.safetensors"
        forked_digest = fork_checkpoint(
            self.path,
            forked_path,
            expected_digest=digest,
            edit_latents=lambda z: vary_noise(
                z, mask=mask, count=1, seed=55, strength=0.4
            )[0],
            edit_audio_latents=lambda a: a + 0.1,
        )
        self.assertNotEqual(forked_digest, digest)
        self.assertEqual(forked_path.stat().st_mode & 0o077, 0)
        self.assertEqual(self.path.read_bytes(), source_bytes)

        # Check prompt_embeds, edit_rng, and contract stayed identical.
        orig_tensors = load_safetensors(source_bytes)
        fork_tensors = load_safetensors(forked_path.read_bytes())
        self.assertTrue(torch.equal(orig_tensors["contract"], fork_tensors["contract"]))
        self.assertTrue(
            torch.equal(orig_tensors["prompt_embeds"], fork_tensors["prompt_embeds"])
        )
        self.assertTrue(torch.equal(orig_tensors["edit_rng"], fork_tensors["edit_rng"]))
        expanded = mask.view(1, 1, *mask.shape).expand_as(orig_tensors["latents"])
        self.assertTrue(
            torch.equal(
                orig_tensors["latents"][~expanded], fork_tensors["latents"][~expanded]
            )
        )
        self.assertFalse(
            torch.equal(
                orig_tensors["latents"][expanded], fork_tensors["latents"][expanded]
            )
        )

        self.fresh_runtime()
        fork_res = resume(
            self.runtime,
            self.request,
            forked_path,
            expected_digest=forked_digest,
            capture=True,
        )
        self.assertEqual(fork_res.metrics["resumed_from_step"], 2)
        self.assertEqual(fork_res.metrics["denoising_steps_run"], 2)
        self.assertFalse(torch.equal(fork_res.sample.grid, base_res.sample.grid))
        self.assertFalse(torch.equal(fork_res.audio, base_res.audio))

        # Rejections: wrong digest (before load), overwrite, wrong shape/dtype/NaN/type.
        with (
            patch("lsp.checkpoint.load", side_effect=AssertionError),
            self.assertRaisesRegex(ValueError, "untrusted"),
        ):
            fork_checkpoint(
                self.path, self.tmp / "bad-digest.safetensors", expected_digest="bad"
            )
        with self.assertRaises(FileExistsError):
            fork_checkpoint(self.path, forked_path, expected_digest=digest)
        with self.assertRaises(FileExistsError):
            fork_checkpoint(self.path, self.path, expected_digest=digest)
        for bad_edit in (
            lambda z: z[:, :1],
            lambda z: z.double(),
            lambda z: torch.full_like(z, float("nan")),
        ):
            dest = self.tmp / f"bad-{id(bad_edit)}.safetensors"
            with self.assertRaises(ValueError):
                fork_checkpoint(
                    self.path, dest, expected_digest=digest, edit_latents=bad_edit
                )
            self.assertFalse(dest.exists())
        with self.assertRaises(TypeError):
            fork_checkpoint(
                self.path,
                self.tmp / "bad-type.safetensors",
                expected_digest=digest,
                edit_audio_latents=123,
            )

    def test_branch_candidates_fans_out_scores_guards_and_selects_best(self):
        self.fresh_runtime()
        digest = pause(self.runtime, self.request, self.path, after_step=1)
        source_bytes = self.path.read_bytes()

        mask = torch.zeros(self.request.latent_shape[2:], dtype=torch.bool)
        mask[0, :4, :4] = True
        variations = [
            BranchVariation(
                edit_latents=lambda z: vary_noise(
                    z, mask=mask, count=1, seed=101, strength=0.3
                )[0],
                label="regressed-high",
                seed=101,
            ),
            BranchVariation(
                edit_latents=lambda z: vary_noise(
                    z, mask=mask, count=1, seed=102, strength=0.3
                )[0],
                label="tiny-gain",
                seed=102,
            ),
            BranchVariation(
                edit_latents=lambda z: vary_noise(
                    z, mask=mask, count=1, seed=103, strength=0.3
                )[0],
                edit_audio_latents=lambda a: a + 0.05,
                label="winner",
                seed=103,
            ),
        ]

        # Score by call order: baseline=0.50, branch 1 rejected by guard, branch 2=0.51, branch 3=0.72.
        guard_calls = {"n": 0}
        score_calls = {"n": 0}

        def guard(cand_res, base_res):
            guard_calls["n"] += 1
            return guard_calls["n"] != 1

        def scorer(res):
            idx = score_calls["n"]
            score_calls["n"] += 1
            return [0.50, 0.51, 0.72][idx]

        branch_dir = self.tmp / "branches"
        self.fresh_runtime()
        outcome = branch_candidates(
            self.runtime,
            self.request,
            self.path,
            expected_digest=digest,
            variations=variations,
            scorer=scorer,
            regression_guard=guard,
            min_gain=0.018,
            capture=True,
            work_dir=branch_dir,
        )
        self.assertEqual(self.path.read_bytes(), source_bytes)
        self.assertEqual(outcome.selected_index, 3)
        self.assertAlmostEqual(outcome.score, 0.72)
        self.assertEqual(outcome.checkpoint_sha256, outcome.branch_digests[2])
        self.assertEqual(
            outcome.result.metrics["checkpoint_sha256"], outcome.branch_digests[2]
        )
        self.assertEqual(outcome.decision.mode, "checkpoint_branch")
        self.assertEqual(outcome.decision.step, 1)
        self.assertEqual(outcome.decision.rejected_regressions, (1,))
        self.assertEqual(outcome.decision.candidate_scores, (None, 0.51, 0.72))
        self.assertAlmostEqual(outcome.decision.gain, 0.22)
        self.assertEqual(outcome.decision.budget_used, 4)
        self.assertEqual(
            [t.label for t in outcome.decision.trials],
            ["regressed-high", "tiny-gain", "winner"],
        )
        self.assertEqual(
            SearchDecision.model_validate_json(outcome.decision.model_dump_json()),
            outcome.decision,
        )
        # All 3 forked checkpoints exist with 0o600 permissions and verified digests.
        for i, expected in enumerate(outcome.branch_digests, start=1):
            branch_file = branch_dir / f"branch-{i:03d}.safetensors"
            self.assertEqual(branch_file.stat().st_mode & 0o077, 0)
            self.assertEqual(
                hashlib.sha256(branch_file.read_bytes()).hexdigest(), expected
            )

    def test_branch_candidates_keeps_baseline_and_fails_closed_before_resume(self):
        self.fresh_runtime()
        digest = pause(self.runtime, self.request, self.path, after_step=1)

        # Invalid variation fails BEFORE calling resume.
        with (
            patch("lsp.checkpoint.resume", side_effect=AssertionError),
            self.assertRaises(ValueError),
        ):
            branch_candidates(
                self.runtime,
                self.request,
                self.path,
                expected_digest=digest,
                variations=[torch.zeros(1, 1, 1, 1, 1)],
                scorer=lambda _: 1.0,
            )

        # When no candidate beats baseline + min_gain, baseline wins.
        self.fresh_runtime()
        scores = iter([0.60, 0.61, 0.55])
        outcome = branch_candidates(
            self.runtime,
            self.request,
            self.path,
            expected_digest=digest,
            variations=[lambda z: z + 0.01, lambda z: z - 0.01],
            scorer=lambda _: next(scores),
            min_gain=0.018,
        )
        self.assertEqual(outcome.selected_index, 0)
        self.assertIs(outcome.result, outcome.baseline_result)
        self.assertEqual(outcome.checkpoint_sha256, digest)
        self.assertEqual(outcome.decision.gain, 0.0)
        self.assertEqual(outcome.decision.budget_used, 3)

    def test_branch_candidates_supports_tensor_variations_budget_and_pre_edit_pause(
        self,
    ):
        # Verify H3 data-ward flow_preview_x0 matches MiniMaxH3Scheduler's denoised estimate.
        from diffusers import MiniMaxH3Scheduler

        sched = MiniMaxH3Scheduler(shift=12)
        sched.set_timesteps(5)
        z_test = torch.randn(1, 4, 2, 2, 2, dtype=torch.float32)
        v_test = torch.randn_like(z_test)
        t_last = sched.timesteps[-1]
        sigma_last = float(sched.sigmas[-2])
        sched.set_begin_index(len(sched.timesteps) - 1)
        x_next = sched.step(v_test, t_last, z_test, return_dict=False)[0]
        torch.testing.assert_close(
            flow_preview_x0(z_test, v_test, sigma_last, direction="data"),
            x_next,
            atol=1e-5,
            rtol=1e-5,
        )

        # Pause BEFORE program.start (empty events) and pass raw vary_noise tensors with max_evaluations cap.
        late_cap = self.cap.model_copy(
            update={
                "program": self.cap.program.model_copy(update={"start": 2, "stop": 4})
            }
        )
        late_req = self.request.model_copy(update={"capability": late_cap})
        late_path = self.tmp / "pre_edit.safetensors"
        self.fresh_runtime()
        digest = pause(self.runtime, late_req, late_path, after_step=0)

        raw_tensors = load_safetensors(late_path.read_bytes())
        mask = torch.zeros(late_req.latent_shape[2:], dtype=torch.bool)
        mask[0, :2, :2] = True
        tensor_vars = vary_noise(
            raw_tensors["latents"], mask=mask, count=3, seed=77, strength=0.25
        )
        scores = iter([0.2, 0.9])
        self.fresh_runtime()
        outcome = branch_candidates(
            self.runtime,
            late_req,
            late_path,
            expected_digest=digest,
            variations=tensor_vars,
            scorer=lambda _: next(scores),
            min_gain=0.018,
            max_evaluations=2,  # 1 baseline + 1 branch (caps 3 variations to 1)
        )
        self.assertEqual(outcome.decision.step, 0)
        self.assertGreater(outcome.decision.sigma, 0.0)
        self.assertEqual(outcome.decision.budget_used, 2)
        self.assertEqual(len(outcome.branch_digests), 1)
        self.assertEqual(outcome.selected_index, 1)
        self.assertAlmostEqual(outcome.score, 0.9)


class IterationGuardAndModeTests(unittest.TestCase):
    def setUp(self):
        self.capability = Capability.load(EXAMPLE)
        self.runtime = Mock(spec=Runtime)
        self.inputs = json.loads((EXAMPLE / "inputs.json").read_text())

    def test_post_hoc_mode_min_improvement_and_regression_guard(self):
        results = [
            SimpleNamespace(frames=["base"], ok=True),
            SimpleNamespace(frames=["regressed"], ok=False),
            SimpleNamespace(frames=["jitter"], ok=True),
            SimpleNamespace(frames=["winner"], ok=True),
        ]
        self.runtime.execute.side_effect = results
        scores = iter([0.50, 0.51, 0.70])
        eval_calls = []

        def evaluator(goal, result):
            eval_calls.append(result.frames[0])
            return Evaluation(score=next(scores), feedback="checked")

        outcome = iterate(
            self.runtime,
            goal="Keep background intact while shifting mug",
            inputs=self.inputs,
            seed=42,
            author=lambda goal, trace: Candidate(self.capability),
            evaluator=evaluator,
            max_attempts=4,
            max_total_steps=48,
            min_improvement=0.05,
            regression_guard=lambda cand, base: cand.ok,
        )
        self.assertEqual(outcome.mode, "post_hoc")
        self.assertTrue(all(a.mode == "post_hoc" for a in outcome.trace))
        self.assertEqual(
            json.loads(outcome.trace[0].model_dump_json())["mode"], "post_hoc"
        )
        # Attempt 1 was rejected by regression_guard before evaluator ran.
        self.assertEqual(eval_calls, ["base", "jitter", "winner"])
        self.assertTrue(outcome.trace[0].accepted_best)
        self.assertTrue(outcome.trace[1].rejected_regression)
        self.assertFalse(outcome.trace[1].accepted_best)
        self.assertIsNone(outcome.trace[1].evaluation)
        # Attempt 2 had score 0.51 <= 0.50 + 0.05, so not accepted as best.
        self.assertFalse(outcome.trace[2].rejected_regression)
        self.assertFalse(outcome.trace[2].accepted_best)
        # Attempt 3 beat 0.50 + 0.05 -> new best.
        self.assertTrue(outcome.trace[3].accepted_best)
        self.assertIs(outcome.best.result, results[3])

    def test_invalid_min_improvement_and_guard_fail_closed(self):
        author = Mock(return_value=Candidate(self.capability))
        evaluator = Mock(return_value=Evaluation(score=1.0, feedback="ok"))
        for bad in (-0.1, float("nan"), float("inf"), True):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                iterate(
                    self.runtime,
                    goal="test",
                    inputs=self.inputs,
                    seed=1,
                    author=author,
                    evaluator=evaluator,
                    max_attempts=1,
                    max_total_steps=12,
                    min_improvement=bad,
                )
        with self.assertRaises(TypeError):
            iterate(
                self.runtime,
                goal="test",
                inputs=self.inputs,
                seed=1,
                author=author,
                evaluator=evaluator,
                max_attempts=1,
                max_total_steps=12,
                regression_guard="not-callable",
            )
        author.assert_not_called()

        # Non-bool guard return stops the loop cleanly while preserving prior best.
        first = SimpleNamespace(frames=["first"])
        second = SimpleNamespace(frames=["second"])
        self.runtime.execute.side_effect = [first, second]
        outcome = iterate(
            self.runtime,
            goal="test",
            inputs=self.inputs,
            seed=1,
            author=author,
            evaluator=evaluator,
            max_attempts=3,
            max_total_steps=36,
            regression_guard=lambda c, b: "yes",
        )
        self.assertIs(outcome.best.result, first)
        self.assertEqual(outcome.trace[1].error, "regression_guard: TypeError")
        self.assertEqual(len(outcome.trace), 2)


if __name__ == "__main__":
    unittest.main()
