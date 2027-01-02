import json
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from lsp import MODELS, Capability, Inputs, Runtime
from lsp.iteration import Candidate, Evaluation, PathTarget, check_trajectory, iterate

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "qwen-image"


class IterationTests(unittest.TestCase):
    def setUp(self):
        self.capability = Capability.load(EXAMPLE)
        self.runtime = Mock(spec=Runtime)
        self.options = {
            "goal": "Move the mug to the left",
            "inputs": json.loads((EXAMPLE / "inputs.json").read_text()),
            "seed": 42,
            "author": Mock(return_value=Candidate(self.capability)),
            "evaluator": Mock(return_value=Evaluation(score=1, feedback="On target")),
            "max_attempts": 3,
            "max_total_steps": 36,
        }

    def run_loop(self, **options):
        return iterate(self.runtime, **(self.options | options))

    @unittest.skipUnless(
        all(find_spec(pkg) for pkg in ("torch", "transformers", "diffusers")),
        "CPU runtime test requires the gpu extra",
    )
    def test_revise_from_rendered_feedback_and_keep_best(self):
        import torch

        class Adapter:
            model = self.capability.model
            scheduler = type(
                "FlowMatchEulerDiscreteScheduler", (), {"sigmas": [1] * 13}
            )()

            def __init__(self):
                self.components = {"layer": torch.nn.Linear(1, 1)}
                self.requests = []

            def load(self):
                return self

            def generate(self, request, callback):
                self.requests.append(request)
                latents = torch.arange(384, dtype=torch.float32).view(1, 384, 1)
                for i in range(request.capability.steps):
                    self.scheduler.step_index = i + 1
                    updates = callback(self, i, None, {"latents": latents})
                    latents = updates.get("latents", latents)
                return [float(latents[0, 0, 0])]

        adapter = Adapter()
        self.runtime = Runtime(adapter)

        def author(goal, trace):
            self.assertEqual(goal, self.options["goal"])
            if not trace:
                return Candidate(self.capability)
            self.assertEqual(trace[0].evaluation.feedback, "Too far right")
            delta = 1 if len(trace) == 1 else 2
            return Candidate(self.capability, lambda x, i, sigma, inputs: x + delta)

        def evaluator(goal, result):
            self.assertEqual(goal, self.options["goal"])
            value = result.frames[0]
            return Evaluation(
                score=-abs(4 - value), feedback="Too far right" if value == 0 else "OK"
            )

        outcome = self.run_loop(author=author, evaluator=evaluator)
        self.assertEqual([a.evaluation.score for a in outcome.trace], [-4, 0, -4])
        self.assertEqual([a.custom_hook for a in outcome.trace], [False, True, True])
        self.assertEqual(outcome.best.result.frames, [4])
        self.assertIsNotNone(outcome.best.candidate.hook)
        self.assertEqual(outcome.best.candidate.capability.validation, "pending")
        self.assertEqual([r.seed for r in adapter.requests], [42] * 3)
        self.assertEqual(len({r.inputs for r in adapter.requests}), 1)
        self.assertEqual(sum(a.steps for a in outcome.trace), 36)

    def test_reject_bad_proposals_before_running_and_allow_revision(self):
        forged = self.capability.model_copy(update={"validation": "verified"})
        proposals = iter(
            [
                Candidate(forged),
                Candidate(self.capability, "exec()"),
                Candidate(self.capability),
            ]
        )
        outcome = self.run_loop(author=lambda goal, trace: next(proposals))
        self.assertIn("validation", outcome.trace[0].error)
        self.assertIn("callable", outcome.trace[1].error)
        self.assertEqual([a.steps for a in outcome.trace], [0, 0, 12])
        self.runtime.execute.assert_called_once()
        self.options["evaluator"].assert_called_once()

    def test_limits_reject_excess_steps_and_stop_without_further_author_calls(self):
        outcome = self.run_loop(max_total_steps=24)
        self.assertEqual(len(outcome.trace), 2)
        self.assertEqual(self.options["author"].call_count, 2)
        self.assertEqual(self.runtime.execute.call_count, 2)
        self.runtime.reset_mock()
        outcome = self.run_loop(max_total_steps=11, max_attempts=2)
        self.assertIsNone(outcome.best)
        self.assertEqual(len(outcome.trace), 2)
        self.assertTrue(all("budget" in a.error for a in outcome.trace))
        self.runtime.execute.assert_not_called()

    def test_evaluator_can_stop_without_certifying_the_capability(self):
        outcome = self.run_loop(
            evaluator=lambda *_: Evaluation(score=0.5, feedback="Enough", stop=True)
        )
        self.assertEqual(len(outcome.trace), 1)
        self.assertEqual(outcome.best.candidate.capability.validation, "pending")

    def test_runtime_failure_preserves_previous_result_and_charges_full_run(self):
        first = SimpleNamespace(frames=["image"])
        self.runtime.execute.side_effect = [first, RuntimeError("private details")]
        outcome = self.run_loop()
        self.assertIs(outcome.best.result, first)
        self.assertEqual(outcome.trace[-1].error, "runtime: RuntimeError")
        self.assertEqual(sum(a.steps for a in outcome.trace), 24)
        self.options["evaluator"].assert_called_once()

    def test_author_failure_preserves_the_last_valid_result(self):
        self.options["author"].side_effect = [
            Candidate(self.capability),
            OSError("private details"),
        ]
        outcome = self.run_loop()
        self.assertIs(outcome.best.result, self.runtime.execute.return_value)
        self.assertEqual(outcome.trace[-1].error, "author: OSError")
        self.assertEqual(outcome.trace[-1].steps, 0)

    def test_nonfinite_evaluation_cannot_win(self):
        outcome = self.run_loop(
            evaluator=lambda *_: Evaluation(score=float("nan"), feedback="Unscored")
        )
        self.assertIsNone(outcome.best)
        self.assertEqual(outcome.trace[0].error, "evaluator: ValidationError")

    def test_invalid_limits_and_goal_never_invoke_the_author(self):
        for option in (
            {"max_attempts": True},
            {"max_attempts": 0},
            {"max_total_steps": 1},
            {"max_total_steps": 3.5},
            {"goal": " "},
        ):
            with self.subTest(option=option), self.assertRaises(ValueError):
                self.run_loop(**option)
        self.options["author"].assert_not_called()

    def test_revise_path_from_feedback_and_reuse_best(self):
        folder = EXAMPLE.parent / "move-object"
        cap = Capability.load(folder)
        defaults = json.loads((folder / "inputs.json").read_text())
        defaults.pop("goal")

        def author(goal, trace):
            if not trace:
                return Candidate(cap)
            previous = trace[-1]
            self.assertEqual(previous.evaluation.feedback, "move left")
            data = previous.inputs.model_dump()
            data["path"] = ((0, 0.5, 0.5), (1, previous.inputs.path[-1][1] / 2, 0.5))
            return Candidate(cap, inputs=Inputs.model_validate(data))

        scores = iter((0, 2, 1))
        outcome = self.run_loop(
            author=author,
            inputs=defaults,
            source="clip",
            max_total_steps=0,
            evaluator=lambda *_: Evaluation(score=next(scores), feedback="move left"),
        )
        actual = [call.args[0].inputs for call in self.runtime.execute.call_args_list]
        self.assertEqual([a.inputs for a in outcome.trace], actual)
        self.assertEqual(len(set(actual)), 3)
        self.assertEqual(outcome.best.candidate.inputs, actual[1])
        self.run_loop(
            author=lambda *_: outcome.best.candidate, source="clip", max_attempts=1
        )
        self.assertEqual(self.runtime.execute.call_args.args[0].inputs, actual[1])

    def test_invalid_inputs_and_model_allow_another_proposal(self):
        self.runtime.adapter = SimpleNamespace(model=MODELS["qwen-image"])
        valid = Inputs.model_validate_json(json.dumps(self.options["inputs"]))
        forged = valid.model_copy(update={"target_region": (1.0, 0.0, 0.0, 1.0)})
        proposals = [
            Candidate(self.capability),
            Candidate(self.capability, inputs=forged),
            Candidate(Capability.load(EXAMPLE.parent / "wan"), inputs=valid),
            ValueError("private planning details"),
            Candidate(self.capability, inputs=valid),
        ]
        outcome = self.run_loop(
            author=Mock(side_effect=proposals),
            inputs={},
            max_attempts=5,
            max_total_steps=30,
        )
        self.assertEqual([a.steps for a in outcome.trace], [0, 0, 0, 0, 12])
        self.assertIn("target region", outcome.trace[1].error)
        self.assertIn("adapter mismatch", outcome.trace[2].error)
        self.assertNotIn("private", outcome.trace[3].error)
        self.runtime.execute.assert_called_once()

    def test_a_revision_cannot_remove_the_original_goal_or_override_a_missed_contact(
        self,
    ):
        folder = EXAMPLE.parent / "move-object"
        cap = Capability.load(folder)
        defaults = json.loads((folder / "inputs.json").read_text())
        defaults.pop("goal")
        unbound = Inputs.model_validate_json(json.dumps(defaults))
        defaults["goal"] = {
            "targets": [{"seconds": 3, "xy": [0.12, 0.13], "tolerance_px": 1}]
        }
        miss = {
            "evaluation": {
                "passed": False,
                "reasons": ["missed"],
                "targets": [{"offset_px": [3, -2]}],
            }
        }
        hit = {"evaluation": {"passed": True, "reasons": []}}

        def propose(goal, trace):
            if not trace:
                return Candidate(cap, inputs=unbound)
            if len(trace) == 2:
                self.assertEqual(trace[-1].observation, miss)
            return Candidate(cap)

        track = Mock()
        with patch(
            "lsp.observation.observe_motion", side_effect=[miss, hit]
        ) as measure:
            result = self.run_loop(
                author=propose,
                inputs=defaults,
                source="clip",
                max_total_steps=0,
                motion_tracker=track,
            )
        self.assertIn("cannot drop", result.trace[0].error)
        self.assertEqual(result.trace[1].error, "missed")
        self.assertIsNone(result.trace[1].evaluation)
        self.assertEqual(result.trace[2].observation, hit)
        self.assertIsNotNone(result.best)
        self.assertEqual(measure.call_count, 2)
        self.assertIs(measure.call_args.kwargs["tracker"], track)
        self.options["evaluator"].assert_called_once()

    def test_bad_source_and_shot_hooks_are_free_then_zero_step_is_allowed(self):
        folder = EXAMPLE.parent / "change-setting"
        cap = Capability.load(folder)
        options = json.loads((folder / "inputs.json").read_text())
        outcome = self.run_loop(
            inputs=options, max_attempts=1, author=lambda *_: Candidate(cap)
        )
        self.assertIn("source clip", outcome.trace[0].error)
        self.runtime.execute.assert_not_called()
        camera = EXAMPLE.parent / "reframe"
        proposals = [
            Candidate(
                self.capability,
                inputs=Inputs.model_validate_json(json.dumps(self.options["inputs"])),
            ),
            Candidate(cap, hook=lambda *_: None),
            Candidate(cap),
            Candidate(
                Capability.load(camera),
                inputs=Inputs.model_validate_json((camera / "inputs.json").read_text()),
            ),
        ]
        outcome = self.run_loop(
            inputs=options,
            author=Mock(side_effect=proposals),
            source="clip",
            max_attempts=4,
            max_total_steps=30,
        )
        self.assertEqual([a.steps for a in outcome.trace], [0, 0, 30, 0])
        self.assertIn("source clip", outcome.trace[0].error)
        self.assertIn("custom hooks", outcome.trace[1].error)
        self.assertEqual(self.runtime.execute.call_count, 2)
        self.assertIsNotNone(outcome.trace[-1].evaluation)

    def test_iterate_fails_closed_on_weight_or_latent_verification_failure_and_resolution_downgrade(
        self,
    ):
        from PIL import Image

        from lsp.runtime import Result

        good_hash = "a" * 64
        bad_hash = "b" * 64

        def make_res(metrics):
            return Result(
                [Image.new("RGB", (16, 16), (10, 20, 30))],
                metrics,
                self.capability.model.revision,
            )

        # 1. Top-level weight mismatch, nested encoder mismatch, RGB pixel cheat, and tampered digest
        #    all fail closed immediately (evaluator never runs, none can become best).
        mutated_top = make_res(
            {
                "weights_before": good_hash,
                "weights_after": bad_hash,
                "events": [{"step": 0, "delta": 0.1}],
            }
        )
        mutated_enc = make_res(
            {
                "weights_before": good_hash,
                "weights_after": good_hash,
                "encoder": {"weights_before": good_hash, "weights_after": bad_hash},
                "events": [{"step": 0, "delta": 0.1}],
            }
        )
        rgb_cheat = make_res(
            {
                "weights_before": good_hash,
                "weights_after": good_hash,
                "rgb_seam_width": 8,
                "events": [{"step": 0, "delta": 0.1}],
            }
        )
        tampered_digest = make_res(
            {
                "weights_before": good_hash,
                "weights_after": good_hash,
                "events": [{"step": 0, "delta": 0.1}],
            }
        )
        tampered_digest.metrics["decoded_frames_sha256"] = "0" * 64
        clean_ok = make_res(
            {
                "weights_before": good_hash,
                "weights_after": good_hash,
                "encoder": {"weights_before": good_hash, "weights_after": good_hash},
                "events": [{"step": 0, "delta": 0.1}],
            }
        )

        self.runtime.execute.side_effect = [
            mutated_top,
            mutated_enc,
            rgb_cheat,
            tampered_digest,
            clean_ok,
        ]
        evaluator = Mock(return_value=Evaluation(score=1.0, feedback="clean"))
        outcome = self.run_loop(
            evaluator=evaluator,
            max_attempts=5,
            max_total_steps=60,
        )
        self.assertEqual(evaluator.call_count, 1)
        self.assertIs(outcome.best.result, clean_ok)
        self.assertFalse(outcome.trace[0].frozen_weights_verified)
        self.assertIn("frozen weight", outcome.trace[0].error)
        self.assertIsNone(outcome.trace[0].evaluation)
        self.assertFalse(outcome.trace[1].frozen_weights_verified)
        self.assertIn("frozen weight", outcome.trace[1].error)
        self.assertFalse(outcome.trace[2].latent_only_verified)
        self.assertIn("latent-only", outcome.trace[2].error)
        self.assertFalse(outcome.trace[3].latent_only_verified)
        self.assertIn("latent-only", outcome.trace[3].error)
        self.assertTrue(outcome.trace[4].frozen_weights_verified)
        self.assertTrue(outcome.trace[4].latent_only_verified)

        # 2. Candidate cannot downgrade resolution to game pixel tolerances when goal is active.
        folder = EXAMPLE.parent / "move-object"
        move_cap = Capability.load(folder)
        defaults = json.loads((folder / "inputs.json").read_text())
        self.assertEqual(defaults["resolution"], "1344x768")
        downgraded = Inputs.model_validate_json(
            json.dumps(defaults | {"resolution": "384x256"})
        )
        rt = Mock(spec=Runtime)
        res = iterate(
            rt,
            goal="Keep HD resolution",
            inputs=defaults,
            seed=42,
            author=lambda *_: Candidate(move_cap, inputs=downgraded),
            evaluator=Mock(return_value=Evaluation(score=1.0, feedback="ok")),
            max_attempts=1,
            max_total_steps=0,
            source="clip",
        )
        self.assertIsNone(res.best)
        self.assertIn("resolution", res.trace[0].error)
        rt.execute.assert_not_called()


class TrajectoryTests(unittest.TestCase):
    def setUp(self):
        self.observed = [(0, 0), (0.5, 0.5), (0, 0)]
        self.options = {
            "source": [(0, 0)] * 3,
            "size": (6, 8),
            "frames": 3,
            "fps": 2,
            "targets": [
                PathTarget(seconds=0.5, xy=(0.5, 0.0), tolerance_px=4),
                PathTarget(frame=2, xy=(0.0, 0.0), tolerance_px=0),
            ],
        }

    def test_measure_motion_separately_from_target_errors(self):
        report = check_trajectory(self.observed, **self.options)
        self.assertTrue(report.hit)
        self.assertEqual(report.travel_px, 10)
        self.assertEqual(report.max_separation_px, 5)
        self.assertEqual(report.frames, (1, 2))
        self.assertEqual(report.errors_px, (4, 0))
        miss = check_trajectory(
            self.observed,
            **(
                self.options
                | {
                    "source": self.observed,
                    "targets": iter(
                        [PathTarget(frame=1, xy=(0.0, 0.0), tolerance_px=4)]
                    ),
                }
            ),
        )
        self.assertFalse(miss.hit)
        self.assertEqual(miss.max_separation_px, 0)
        self.assertEqual(miss.travel_px, 10)

    def test_missing_or_invalid_measurements_never_hit(self):
        for bad in (
            self.observed[:-1],
            [(0, 0), None, (0, 0)],
            [(0, 0), (float("nan"), 0), (0, 0)],
            [(0, 0), (True, 0), (0, 0)],
            [(0, 0), ("0.5", 0), (0, 0)],
        ):
            with self.assertRaises(ValueError):
                check_trajectory(bad, **self.options)
        for change in (
            {"source": self.observed[:-1]},
            {"targets": []},
            {"fps": 0},
            {"targets": [PathTarget(frame=3, xy=(0.0, 0.0), tolerance_px=10)]},
            {"targets": [PathTarget(seconds=1.5, xy=(0.0, 0.0), tolerance_px=10)]},
        ):
            with self.assertRaises(ValueError):
                check_trajectory(self.observed, **(self.options | change))
        for bad in (
            {},
            {"frame": 0, "seconds": 0},
            {"frame": False},
            {"seconds": float("nan")},
        ):
            with self.assertRaises(ValueError):
                PathTarget(xy=(0.0, 0.0), tolerance_px=1, **bad)
