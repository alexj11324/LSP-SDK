"""Tests for structured verifiable repair trajectories and SFT/RLVR dataset export."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from lsp import MODELS, Capability, Inputs, Runtime
from lsp.dataset import (
    BUNDLE_SCHEMA_ID,
    SCHEMA_ID,
    ObservationBundle,
    RepairPair,
    export_bundle,
    export_jsonl,
    extract_repair_samples,
    load_jsonl,
    to_sft_messages,
)
from lsp.iteration import Attempt, Candidate, Evaluation, Iteration, iterate
from lsp.runtime import Result

HAS_TORCH = find_spec("torch") is not None
HAS_PIL = find_spec("PIL") is not None
HAS_GPU_DEPS = all(
    find_spec(pkg) for pkg in ("torch", "transformers", "diffusers", "PIL")
)

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "qwen-image"


def _make_verified_result(cap, value: int, *, weights="a" * 64, extra_metrics=None):
    from PIL import Image

    frame = Image.new("RGB", (16, 16), (value, 40, 80))
    metrics = {
        "weights_before": weights,
        "weights_after": weights,
        "events": [{"step": 0, "sigma": 0.5, "delta": 0.1}],
    }
    if extra_metrics:
        metrics.update(extra_metrics)
    return Result([frame], metrics, cap.model.revision)


class ObservationBundleTests(unittest.TestCase):
    def test_valid_bundle_and_json_round_trip(self):
        bundle = ObservationBundle(
            frames=124,
            fps=24.0,
            size=(1344, 768),
            motion_summary={"travel_px": 142.5, "passed": False},
            audio_summary={"stereo_correlation": 0.91},
            feedback_patches=(
                {
                    "defect": "ghost_hand",
                    "instruction": "re-denoise wrist region",
                    "frame_span": [10, 24],
                },
            ),
            artifact_files=("artifacts/before-000.png", "artifacts/before-062.png"),
        )
        parsed = ObservationBundle.model_validate_json(bundle.model_dump_json())
        self.assertEqual(parsed, bundle)

    def test_rejects_absolute_traversal_backslash_drive_and_duplicate_paths(self):
        for bad_path in (
            "",
            "/etc/passwd",
            "/Users/alice/frame.png",
            "../secret.png",
            "artifacts/../secret.png",
            "./frame.png",
            "artifacts//frame.png",
            "artifacts/frame.png/",
            "artifacts\\frame.png",
            "C:/frame.png",
            "C:frame.png",
            "file:///tmp/frame.png",
            "bad\x00name.png",
        ):
            with self.subTest(bad_path=bad_path), self.assertRaises(ValueError):
                ObservationBundle(artifact_files=(bad_path,))
        with self.assertRaises(ValueError):
            ObservationBundle(artifact_files=("artifacts/a.png", "artifacts/a.png"))
        with self.assertRaises(ValueError):
            ObservationBundle(size=(0, 256))
        with self.assertRaises(ValueError):
            ObservationBundle(motion_summary={"err": float("nan")})


class RepairPairContractTests(unittest.TestCase):
    def _base_kwargs(self):
        code = "def fix(grid, step, sigma, inputs):\n    return grid\n"
        return {
            "sample_id": "lsp-repair-test-001",
            "goal": "Keep railing intact during sky edit",
            "model_id": MODELS["minimax-h3"].id,
            "model_revision": MODELS["minimax-h3"].revision,
            "baseline_attempt_index": 0,
            "fix_attempt_index": 1,
            "failure_diagnosis": "railing distorted on frame 62",
            "observation_before": ObservationBundle(frames=124, fps=24.0),
            "fix_code": code,
            "fix_code_sha256": hashlib.sha256(code.encode("utf-8")).hexdigest(),
            "score_before": 0.4,
            "score_after": 0.85,
            "delta_score": 0.45,
            "reward": 0.45,
            "verified_frozen_weights": True,
            "verified_latent_only": True,
            "human_feedback": False,
        }

    def test_enforces_fix_artifact_code_digest_and_score_invariants(self):
        pair = RepairPair(**self._base_kwargs())
        self.assertEqual(pair.schema_id, SCHEMA_ID)
        self.assertEqual(RepairPair.model_validate_json(pair.model_dump_json()), pair)

        # Must have at least one of fix_capability or fix_code.
        with self.assertRaises(ValueError):
            RepairPair(
                **(self._base_kwargs() | {"fix_code": None, "fix_code_sha256": None})
            )
        # Wrong fix_code_sha256 rejected.
        with self.assertRaises(ValueError):
            RepairPair(**(self._base_kwargs() | {"fix_code_sha256": "0" * 64}))
        # fix_code_sha256 without fix_code rejected.
        with self.assertRaises(ValueError):
            RepairPair(
                **(
                    self._base_kwargs()
                    | {"fix_code": None, "fix_capability": {"op": "renoise"}}
                )
            )
        # fix_attempt_index must exceed baseline_attempt_index.
        with self.assertRaises(ValueError):
            RepairPair(
                **(
                    self._base_kwargs()
                    | {"baseline_attempt_index": 2, "fix_attempt_index": 2}
                )
            )
        # delta_score mismatch rejected.
        with self.assertRaises(ValueError):
            RepairPair(**(self._base_kwargs() | {"delta_score": 0.99}))
        # Non-hex sdk_source_sha256 rejected.
        with self.assertRaisesRegex(ValueError, "sdk_source_sha256"):
            RepairPair(**(self._base_kwargs() | {"sdk_source_sha256": "not-a-hex"}))
        # Reward mismatch or non-positive reward rejected.
        with self.assertRaisesRegex(ValueError, "reward"):
            RepairPair(**(self._base_kwargs() | {"reward": 0.99}))
        with self.assertRaisesRegex(ValueError, "positive"):
            RepairPair(
                **(
                    self._base_kwargs()
                    | {
                        "score_before": None,
                        "score_after": -0.5,
                        "delta_score": None,
                        "reward": -0.5,
                    }
                )
            )


@unittest.skipUnless(HAS_GPU_DEPS, "requires torch, transformers, diffusers, and PIL")
class EndToEndIterateAndDatasetTests(unittest.TestCase):
    def setUp(self):
        self.capability = Capability.load(EXAMPLE)
        self.inputs = json.loads((EXAMPLE / "inputs.json").read_text())

    def test_iterate_records_code_rationale_verifications_and_search_decisions(self):
        import torch
        from PIL import Image

        from lsp.repair import FeedbackPatch
        from lsp.search import LookaheadSearch

        class VerifiedPILAdapter:
            model = self.capability.model
            scheduler = type(
                "FlowMatchEulerDiscreteScheduler", (), {"sigmas": [1.0] * 13}
            )()

            def __init__(self):
                self.components = {"layer": torch.nn.Linear(1, 1)}

            def load(self):
                return self

            def generate(self, request, callback):
                latents = torch.arange(384, dtype=torch.float32).view(1, 384, 1)
                for i in range(request.capability.steps):
                    self.scheduler.step_index = i + 1
                    updates = callback(self, i, None, {"latents": latents})
                    latents = updates.get("latents", latents)
                val = int(max(0, min(255, round(float(latents.abs().mean())))))
                return [Image.new("RGB", (16, 16), (val, 50, 100))]

        runtime = Runtime(VerifiedPILAdapter())
        mask = torch.zeros(1, 16, 24, dtype=torch.bool)
        mask[0, 0:4, 0:4] = True
        search = LookaheadSearch(
            search_steps=(5,),
            trials=3,
            mask=mask,
            preview=lambda cand, step, sigma: cand,
            scorer=lambda cand: -float(cand[:, :, 0, 0:4, 0:4].pow(2).mean()),
            min_gain=0.001,
            max_evaluations=5,
            seed=42,
            strength=0.4,
        )
        fix_code = (
            "search = LookaheadSearch(search_steps=(5,), trials=3, mask=mask, "
            "preview=preview, scorer=scorer, min_gain=0.001, max_evaluations=5, seed=42)\n"
        )
        fix_rationale = "Narrow latent search to target region at step 1."

        def author(goal, trace):
            if not trace:
                return Candidate(self.capability)
            return Candidate(
                self.capability,
                hook=search,
                code=fix_code,
                rationale=fix_rationale,
            )

        scores = iter([0.35, 0.88])

        def evaluator(goal, result):
            s = next(scores)
            return Evaluation(
                score=s,
                feedback="Needs stronger edit" if s < 0.5 else "Clean localized fix",
            )

        outcome = iterate(
            runtime,
            goal="Refine mug position without changing table",
            inputs=self.inputs,
            seed=42,
            author=author,
            evaluator=evaluator,
            max_attempts=2,
            max_total_steps=24,
        )
        self.assertEqual(len(outcome.trace), 2)
        self.assertTrue(outcome.trace[0].frozen_weights_verified)
        self.assertTrue(outcome.trace[0].latent_only_verified)
        self.assertEqual(outcome.trace[0].search_decisions, ())
        self.assertTrue(outcome.trace[1].frozen_weights_verified)
        self.assertTrue(outcome.trace[1].latent_only_verified)
        self.assertEqual(outcome.trace[1].code, fix_code)
        self.assertEqual(
            outcome.trace[1].code_sha256,
            hashlib.sha256(fix_code.encode("utf-8")).hexdigest(),
        )
        self.assertEqual(outcome.trace[1].rationale, fix_rationale)
        self.assertEqual(len(outcome.trace[1].search_decisions), 1)
        self.assertEqual(outcome.trace[1].search_decisions[0]["mode"], "mid_sampling")
        self.assertEqual(outcome.best.candidate.code, fix_code)
        self.assertEqual(outcome.best.candidate.rationale, fix_rationale)

        patch_spec = FeedbackPatch(
            frame_span=(0, 1),
            region_xyxy=(0.0, 0.0, 0.25, 0.25),
            defect="blurry_handle",
            instruction="localize perturbation to mug handle",
        )
        samples = extract_repair_samples(
            outcome,
            goal="Refine mug position without changing table",
            model_id=self.capability.model.id,
            model_revision=self.capability.model.revision,
            weights_source={"repo": self.capability.model.id, "quant": "bf16"},
            sdk_source_sha256="a" * 64,
            observation_before=ObservationBundle(
                frames=1,
                size=(384, 256),
                artifact_files=("artifacts/before.png",),
            ),
            observation_after=ObservationBundle(
                frames=1,
                size=(384, 256),
                artifact_files=("artifacts/after.png",),
            ),
            feedback_patches=(patch_spec,),
        )
        self.assertEqual(len(samples), 1)
        sample = samples[0]
        self.assertEqual(sample.schema_id, SCHEMA_ID)
        self.assertEqual(sample.baseline_attempt_index, 0)
        self.assertEqual(sample.fix_attempt_index, 1)
        self.assertEqual(sample.failure_diagnosis, "Needs stronger edit")
        self.assertEqual(sample.fix_code, fix_code)
        self.assertEqual(sample.fix_rationale, fix_rationale)
        self.assertEqual(len(sample.search_decisions), 1)
        self.assertAlmostEqual(sample.score_before, 0.35)
        self.assertAlmostEqual(sample.score_after, 0.88)
        self.assertAlmostEqual(sample.delta_score, 0.53)
        self.assertAlmostEqual(sample.reward, 0.53)
        self.assertTrue(sample.verified_frozen_weights)
        self.assertTrue(sample.verified_latent_only)
        self.assertTrue(sample.human_feedback)
        self.assertEqual(len(sample.observation_before.feedback_patches), 1)
        self.assertEqual(
            sample.observation_before.feedback_patches[0]["defect"], "blurry_handle"
        )

        # Deterministic sample_id on repeat extraction.
        samples_again = extract_repair_samples(
            outcome,
            goal="Refine mug position without changing table",
            model_id=self.capability.model.id,
            model_revision=self.capability.model.revision,
            weights_source={"repo": self.capability.model.id, "quant": "bf16"},
            sdk_source_sha256="a" * 64,
            observation_before=ObservationBundle(
                frames=1,
                size=(384, 256),
                artifact_files=("artifacts/before.png",),
            ),
            observation_after=ObservationBundle(
                frames=1,
                size=(384, 256),
                artifact_files=("artifacts/after.png",),
            ),
            feedback_patches=(patch_spec,),
        )
        self.assertEqual(samples_again[0].sample_id, sample.sample_id)

        # SFT / RLVR message formatting.
        sft = to_sft_messages(sample)
        self.assertEqual(
            [m["role"] for m in sft["messages"]], ["system", "user", "assistant"]
        )
        self.assertIn("Refine mug position", sft["messages"][1]["content"])
        self.assertIn("Needs stronger edit", sft["messages"][1]["content"])
        self.assertIn("blurry_handle", sft["messages"][1]["content"])
        self.assertIn(fix_rationale, sft["messages"][2]["content"])
        self.assertIn("```python", sft["messages"][2]["content"])
        self.assertIn("LookaheadSearch", sft["messages"][2]["content"])
        self.assertAlmostEqual(sft["reward"], 0.53)
        self.assertTrue(sft["metadata"]["verified_frozen_weights"])
        self.assertTrue(sft["metadata"]["verified_latent_only"])
        self.assertTrue(sft["metadata"]["human_feedback"])
        self.assertEqual(sft["metadata"]["sample_id"], sample.sample_id)
        json.dumps(sft, allow_nan=False)

    def test_iterate_rejects_empty_code_or_rationale_before_execution(self):
        runtime = Mock(spec=Runtime)
        proposals = iter(
            [
                Candidate(self.capability, code="   "),
                Candidate(self.capability, rationale=""),
                Candidate(self.capability, code="x = 1", rationale="ok"),
            ]
        )
        runtime.execute.return_value = SimpleNamespace(frames=["ok"])
        outcome = iterate(
            runtime,
            goal="test",
            inputs=self.inputs,
            seed=1,
            author=lambda *_: next(proposals),
            evaluator=lambda *_: Evaluation(score=1.0, feedback="good"),
            max_attempts=3,
            max_total_steps=36,
        )
        self.assertIn("code", outcome.trace[0].error)
        self.assertIn("rationale", outcome.trace[1].error)
        self.assertEqual([a.steps for a in outcome.trace], [0, 0, 12])
        runtime.execute.assert_called_once()


@unittest.skipUnless(HAS_PIL, "requires Pillow")
class AntiCheatAndPersistenceTests(unittest.TestCase):
    def setUp(self):
        self.cap = Capability.load(EXAMPLE)
        self.inputs = Inputs.model_validate_json((EXAMPLE / "inputs.json").read_text())

    def test_anti_cheat_filters_pixel_edits_mutated_weights_regressions_and_ties(self):
        runtime = Mock(spec=Runtime)
        base_ok = _make_verified_result(self.cap, 10)
        pixel_cheat = _make_verified_result(
            self.cap, 20, extra_metrics={"rgb_seam_width": 16}
        )
        stage_cheat = _make_verified_result(
            self.cap, 25, extra_metrics={"sample_stage": "pre_rgb"}
        )
        weight_cheat = _make_verified_result(self.cap, 30)
        weight_cheat.metrics["weights_after"] = "mutated-weight-digest"
        regressed = _make_verified_result(self.cap, 35)
        tied = _make_verified_result(self.cap, 40)
        clean_fix = _make_verified_result(self.cap, 50)

        runtime.execute.side_effect = [
            base_ok,
            pixel_cheat,
            stage_cheat,
            weight_cheat,
            regressed,
            tied,
            clean_fix,
        ]
        # Scores for verified attempts that pass regression_guard (attempts 1..3 fail closed
        # before evaluation/guard; attempt 4 is the 1st call to guard and is rejected).
        scores = iter([0.40, 0.40, 0.85])
        guard_calls = {"n": 0}

        def guard(cand, base):
            guard_calls["n"] += 1
            return guard_calls["n"] != 1  # reject attempt 4

        outcome = iterate(
            runtime,
            goal="Move mug cleanly",
            inputs=self.inputs,
            seed=7,
            author=lambda *_: Candidate(self.cap),
            evaluator=lambda *_: Evaluation(score=next(scores), feedback="scored"),
            max_attempts=7,
            max_total_steps=84,
            regression_guard=guard,
        )
        self.assertTrue(outcome.trace[0].frozen_weights_verified)
        self.assertTrue(outcome.trace[0].latent_only_verified)
        # Cheated attempts fail closed in iterate() and are NEVER evaluated or crowned best.
        self.assertFalse(outcome.trace[1].latent_only_verified)
        self.assertIsNone(outcome.trace[1].evaluation)
        self.assertIn("latent-only", outcome.trace[1].error)
        self.assertFalse(outcome.trace[2].latent_only_verified)
        self.assertIsNone(outcome.trace[2].evaluation)
        self.assertFalse(outcome.trace[3].frozen_weights_verified)
        self.assertIsNone(outcome.trace[3].evaluation)
        self.assertIn("frozen weight", outcome.trace[3].error)
        self.assertTrue(outcome.trace[4].rejected_regression)
        self.assertTrue(outcome.trace[5].frozen_weights_verified)
        self.assertTrue(outcome.trace[6].frozen_weights_verified)
        self.assertTrue(outcome.trace[6].latent_only_verified)
        self.assertIs(outcome.best.result, clean_fix)

        # Strict RLVR gate rejects attempts 1..5 and extracts ONLY (0 -> 6).
        verified = extract_repair_samples(
            outcome,
            goal="Move mug cleanly",
            model_id=self.cap.model.id,
            model_revision=self.cap.model.revision,
            require_verified=True,
        )
        self.assertEqual(len(verified), 1)
        self.assertEqual(verified[0].baseline_attempt_index, 0)
        self.assertEqual(verified[0].fix_attempt_index, 6)
        self.assertAlmostEqual(verified[0].delta_score, 0.45)
        self.assertTrue(verified[0].verified_frozen_weights)
        self.assertTrue(verified[0].verified_latent_only)

        # On a trace with an unverified scored attempt, require_verified=False emits it
        # flagged False, and to_sft_messages rejects it by default unless require_verified=False.
        manual = Iteration(
            best=None,
            trace=(
                Attempt(
                    capability=self.cap,
                    inputs=self.inputs,
                    steps=12,
                    evaluation=Evaluation(score=0.40, feedback="base"),
                    frozen_weights_verified=True,
                    latent_only_verified=True,
                ),
                Attempt(
                    capability=self.cap,
                    inputs=self.inputs,
                    steps=12,
                    evaluation=Evaluation(score=0.99, feedback="unverified"),
                    frozen_weights_verified=True,
                    latent_only_verified=False,
                ),
            ),
            mode="post_hoc",
        )
        self.assertEqual(
            extract_repair_samples(
                manual,
                goal="Move mug cleanly",
                model_id=self.cap.model.id,
                model_revision=self.cap.model.revision,
                require_verified=True,
            ),
            (),
        )
        unfiltered = extract_repair_samples(
            manual,
            goal="Move mug cleanly",
            model_id=self.cap.model.id,
            model_revision=self.cap.model.revision,
            require_verified=False,
        )
        self.assertEqual(len(unfiltered), 1)
        self.assertEqual(unfiltered[0].fix_attempt_index, 1)
        self.assertFalse(unfiltered[0].verified_latent_only)
        with self.assertRaisesRegex(ValueError, "unverified"):
            to_sft_messages(unfiltered[0])
        sft_override = to_sft_messages(unfiltered[0], require_verified=False)
        self.assertFalse(sft_override["metadata"]["verified_latent_only"])

    def test_per_attempt_observations_and_negative_reward_rejection_and_bundle_crosscheck(
        self,
    ):
        # 1. Failed -> negative-score transition must NOT emit negative-reward pair,
        #    while subsequent positive-delta step DOES emit with per-attempt observations.
        trace = (
            Attempt(
                capability=self.cap,
                inputs=self.inputs,
                steps=12,
                error="missed contact",
                frozen_weights_verified=True,
                latent_only_verified=True,
            ),
            Attempt(
                capability=self.cap,
                inputs=self.inputs,
                steps=12,
                evaluation=Evaluation(score=-2.0, feedback="still far"),
                frozen_weights_verified=True,
                latent_only_verified=True,
            ),
            Attempt(
                capability=self.cap,
                inputs=self.inputs,
                steps=12,
                evaluation=Evaluation(score=-0.5, feedback="closer"),
                frozen_weights_verified=True,
                latent_only_verified=True,
            ),
            Attempt(
                capability=self.cap,
                inputs=self.inputs,
                steps=12,
                evaluation=Evaluation(score=0.9, feedback="hit"),
                frozen_weights_verified=True,
                latent_only_verified=True,
            ),
        )
        per_obs = {
            1: ObservationBundle(frames=124, artifact_files=("artifacts/step1.png",)),
            2: ObservationBundle(frames=124, artifact_files=("artifacts/step2.png",)),
            3: ObservationBundle(frames=124, artifact_files=("artifacts/step3.png",)),
        }
        samples = extract_repair_samples(
            Iteration(best=None, trace=trace, mode="post_hoc"),
            goal="Reach contact",
            model_id=self.cap.model.id,
            model_revision=self.cap.model.revision,
            observations=per_obs,
        )
        self.assertEqual(len(samples), 2)
        self.assertEqual(
            (samples[0].baseline_attempt_index, samples[0].fix_attempt_index), (1, 2)
        )
        self.assertEqual(
            samples[0].observation_before.artifact_files, ("artifacts/step1.png",)
        )
        self.assertEqual(
            samples[0].observation_after.artifact_files, ("artifacts/step2.png",)
        )
        self.assertAlmostEqual(samples[0].reward, 1.5)
        self.assertEqual(
            (samples[1].baseline_attempt_index, samples[1].fix_attempt_index), (2, 3)
        )
        self.assertEqual(
            samples[1].observation_before.artifact_files, ("artifacts/step2.png",)
        )
        self.assertEqual(
            samples[1].observation_after.artifact_files, ("artifacts/step3.png",)
        )
        self.assertAlmostEqual(samples[1].reward, 1.4)

        # 2. export_bundle cross-checks observation_before/after.artifact_files against artifacts.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p1 = root / "s1.png"
            p2 = root / "s2.png"
            p1.write_bytes(b"png1")
            p2.write_bytes(b"png2")
            missing_dir = root / "missing_art_bundle"
            with self.assertRaisesRegex(ValueError, "missing referenced"):
                export_bundle([samples[0]], missing_dir, artifacts={"step1.png": p1})
            self.assertFalse(missing_dir.exists())

            ok_dir = root / "ok_bundle"
            export_bundle(
                [samples[0]],
                ok_dir,
                artifacts={"step1.png": p1, "step2.png": p2},
            )
            self.assertTrue((ok_dir / "manifest.json").is_file())
            self.assertEqual(ok_dir.stat().st_mode & 0o777, 0o700)

    def test_failed_baseline_followed_by_verified_fix_emits_sample(self):
        trace = (
            Attempt(
                capability=self.cap,
                inputs=self.inputs,
                steps=12,
                observation={"evaluation": {"passed": False, "reasons": ["missed"]}},
                error="missed",
                frozen_weights_verified=True,
                latent_only_verified=True,
            ),
            Attempt(
                capability=self.cap,
                inputs=self.inputs,
                steps=12,
                evaluation=Evaluation(score=0.92, feedback="hit"),
                observation={"evaluation": {"passed": True, "reasons": []}},
                frozen_weights_verified=True,
                latent_only_verified=True,
            ),
        )
        iteration = Iteration(best=None, trace=trace, mode="post_hoc")
        samples = extract_repair_samples(
            iteration,
            goal="Reach target contact",
            model_id=self.cap.model.id,
            model_revision=self.cap.model.revision,
        )
        self.assertEqual(len(samples), 1)
        self.assertEqual(samples[0].failure_diagnosis, "missed")
        self.assertIsNone(samples[0].score_before)
        self.assertIsNone(samples[0].delta_score)
        self.assertAlmostEqual(samples[0].reward, 0.92)
        self.assertEqual(
            samples[0].observation_before.motion_summary["evaluation"]["passed"], False
        )
        self.assertEqual(
            samples[0].observation_after.motion_summary["evaluation"]["passed"], True
        )

    def test_export_load_jsonl_and_bundle_security_and_zero_host_paths(self):
        code = "def hook(grid, step, sigma, inputs):\n    return grid\n"
        sample1 = RepairPair(
            sample_id="lsp-repair-sample-1",
            goal="Fix lighting spill",
            model_id=MODELS["minimax-h3"].id,
            model_revision=MODELS["minimax-h3"].revision,
            baseline_attempt_index=0,
            fix_attempt_index=1,
            failure_diagnosis="lighting spilled onto subject",
            observation_before=ObservationBundle(
                frames=124,
                fps=24.0,
                size=(1344, 768),
                artifact_files=("artifacts/before-000.png",),
            ),
            fix_code=code,
            fix_code_sha256=hashlib.sha256(code.encode("utf-8")).hexdigest(),
            score_before=0.3,
            score_after=0.8,
            delta_score=0.5,
            reward=0.5,
            verified_frozen_weights=True,
            verified_latent_only=True,
            human_feedback=False,
        )
        sample2 = RepairPair(
            sample_id="lsp-repair-sample-2",
            goal="Sharpen foreground contour",
            model_id=MODELS["minimax-h3"].id,
            model_revision=MODELS["minimax-h3"].revision,
            baseline_attempt_index=1,
            fix_attempt_index=2,
            failure_diagnosis="soft contour on frame 62",
            observation_before=ObservationBundle(frames=124, fps=24.0),
            fix_capability=self.cap.model_dump(mode="json"),
            score_before=0.8,
            score_after=0.95,
            delta_score=0.15,
            reward=0.15,
            verified_frozen_weights=True,
            verified_latent_only=True,
            human_feedback=False,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            jsonl_path = root / "train.jsonl"
            digest1 = export_jsonl([sample1], jsonl_path)
            self.assertEqual(jsonl_path.stat().st_mode & 0o077, 0)
            self.assertEqual(
                load_jsonl(jsonl_path, expected_digest=digest1), (sample1,)
            )

            # Overwrite refused when append=False.
            with self.assertRaises(FileExistsError):
                export_jsonl([sample2], jsonl_path, append=False)

            # Append safely updates digest and preserves both records.
            digest2 = export_jsonl([sample2], jsonl_path, append=True)
            self.assertNotEqual(digest2, digest1)
            self.assertEqual(
                load_jsonl(jsonl_path, expected_digest=digest2), (sample1, sample2)
            )

            # Wrong digest fails BEFORE JSON parsing (even on corrupt binary payload).
            corrupt_path = root / "corrupt.jsonl"
            corrupt_path.write_bytes(b"\xff\xfe\xfdnot-utf8")
            with self.assertRaisesRegex(ValueError, "untrusted"):
                load_jsonl(corrupt_path, expected_digest="0" * 64)

            # Symlinks refused on load_jsonl and export_jsonl(append=True).
            link_path = root / "link.jsonl"
            os.symlink(jsonl_path, link_path)
            with self.assertRaises(OSError):
                load_jsonl(link_path)
            with self.assertRaises(OSError):
                export_jsonl([sample1], link_path, append=True)
            # Non-regular directory refused on load_jsonl.
            with self.assertRaises((OSError, ValueError)):
                load_jsonl(root)

            # export_bundle creates exclusive dir, verifies artifacts, leaks zero host paths.
            src_png = root / "secret_host_folder" / "frame.png"
            src_png.parent.mkdir()
            src_png.write_bytes(b"\x89PNG\r\n\x1a\nfake-png-bytes")

            # Symlink artifact source rejected before bundle dir is created.
            link_png = root / "link.png"
            os.symlink(src_png, link_png)
            bad_bundle_dir = root / "bad_bundle"
            with self.assertRaises(OSError):
                export_bundle(
                    [sample1], bad_bundle_dir, artifacts={"before-000.png": link_png}
                )
            self.assertFalse(bad_bundle_dir.exists())

            # Traversal artifact name rejected before bundle dir is created.
            with self.assertRaises(ValueError):
                export_bundle(
                    [sample1], bad_bundle_dir, artifacts={"../escape.png": src_png}
                )
            self.assertFalse(bad_bundle_dir.exists())

            bundle_dir = root / "bundle_out"
            returned = export_bundle(
                [sample1, sample2],
                bundle_dir,
                artifacts={"before-000.png": src_png},
            )
            self.assertEqual(returned, bundle_dir)
            self.assertEqual(bundle_dir.stat().st_mode & 0o077, 0)
            # Exclusive directory refuses reuse.
            with self.assertRaises(FileExistsError):
                export_bundle([sample1], bundle_dir)

            manifest_text = (bundle_dir / "manifest.json").read_text(encoding="utf-8")
            samples_text = (bundle_dir / "samples.jsonl").read_text(encoding="utf-8")
            # Zero host paths leaked anywhere in bundle metadata or samples.
            for forbidden in (str(root), str(src_png), "secret_host_folder"):
                self.assertNotIn(forbidden, manifest_text)
                self.assertNotIn(forbidden, samples_text)

            manifest = json.loads(manifest_text)
            self.assertEqual(manifest["schema_id"], BUNDLE_SCHEMA_ID)
            self.assertEqual(manifest["sample_schema_id"], SCHEMA_ID)
            self.assertEqual(manifest["sample_count"], 2)
            self.assertEqual(manifest["samples_file"], "samples.jsonl")
            loaded = load_jsonl(
                bundle_dir / manifest["samples_file"],
                expected_digest=manifest["samples_sha256"],
            )
            self.assertEqual(loaded, (sample1, sample2))
            art_entry = manifest["artifacts"]["artifacts/before-000.png"]
            art_bytes = (bundle_dir / "artifacts/before-000.png").read_bytes()
            self.assertEqual(art_bytes, src_png.read_bytes())
            self.assertEqual(art_entry["bytes"], len(art_bytes))
            self.assertEqual(art_entry["sha256"], hashlib.sha256(art_bytes).hexdigest())


if __name__ == "__main__":
    unittest.main()
