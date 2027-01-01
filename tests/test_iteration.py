import json
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from lsp import Capability, Runtime
from lsp.iteration import Candidate, Evaluation, iterate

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
