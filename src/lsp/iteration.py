"""Bounded local development of latent programs with caller-supplied callbacks."""

import json
from collections.abc import Callable
from dataclasses import dataclass

from pydantic import Field, ValidationError

from .contracts import Capability, Contract, Inputs, Request
from .runtime import Result, Runtime


@dataclass(frozen=True)
class Candidate:
    capability: Capability
    hook: Callable | None = None


class Evaluation(Contract):
    score: float
    feedback: str = Field(pattern=r"\S")
    stop: bool = False


class Attempt(Contract):
    capability: Capability | None = None
    custom_hook: bool = False
    steps: int = 0
    evaluation: Evaluation | None = None
    error: str | None = None


@dataclass(frozen=True)
class Best:
    candidate: Candidate
    result: Result
    evaluation: Evaluation


@dataclass(frozen=True)
class Iteration:
    best: Best | None
    trace: tuple[Attempt, ...]


def iterate(
    runtime: Runtime,
    *,
    goal: str,
    inputs: dict,
    seed: int,
    author: Callable[[str, tuple[Attempt, ...]], Candidate],
    evaluator: Callable[[str, Result], Evaluation],
    max_attempts: int,
    max_total_steps: int,
    source=None,
    capture=False,
) -> Iteration:
    """Run comparable proposals until the evaluator stops or a budget is spent."""
    if not isinstance(goal, str) or not goal.strip():
        raise ValueError("a goal is required")
    if type(max_attempts) is not int or max_attempts < 1:
        raise ValueError("max_attempts must be a positive integer")
    camera_only = source is not None and max_total_steps == 0
    if type(max_total_steps) is not int or (max_total_steps < 2 and not camera_only):
        raise ValueError("max_total_steps must allow at least two inference steps")
    if not callable(author) or not callable(evaluator):
        raise TypeError("author and evaluator must be local callables")
    fixed_inputs = Inputs.model_validate_json(json.dumps(inputs))
    remaining = max_total_steps
    trace = []
    best = None
    for _ in range(max_attempts):
        if remaining < 2 and not camera_only:
            break
        stage = "author"
        details = {}
        try:
            candidate = author(goal, tuple(trace))
            if not isinstance(candidate, Candidate) or not isinstance(
                candidate.capability, Capability
            ):
                trace.append(Attempt(error="author must return a Candidate"))
                continue
            if candidate.hook is not None and not callable(candidate.hook):
                trace.append(Attempt(error="hook must be a trusted local callable"))
                continue
            request = Request(
                capability=candidate.capability.model_dump(),
                inputs=fixed_inputs,
                seed=seed,
                max_inference_steps=min(50, remaining),
            )
            # Reserve the full run even if execution or evaluation fails partway.
            cap = request.capability
            remaining -= cap.steps
            details = {
                "capability": cap,
                "custom_hook": candidate.hook is not None,
                "steps": cap.steps,
            }
            stage = "runtime"
            result = runtime.execute(
                request, hook=candidate.hook, source=source, capture=capture
            )
            stage = "evaluator"
            evaluation = evaluator(goal, result)
            if not isinstance(evaluation, Evaluation):
                raise TypeError("evaluator must return an Evaluation")
            evaluation = Evaluation.model_validate(evaluation.model_dump())
        except Exception as exc:  # noqa: BLE001 - retain prior results on provider errors
            if stage == "author" and isinstance(exc, ValidationError):
                issue = exc.errors(include_input=False)[0]
                field = ".".join(map(str, issue["loc"])) or "proposal"
                trace.append(Attempt(error=f"{field}: {issue['msg']}"))
                continue
            trace.append(Attempt(**details, error=f"{stage}: {type(exc).__name__}"))
            break

        trace.append(Attempt(**details, evaluation=evaluation))
        if best is None or evaluation.score > best.evaluation.score:
            best = Best(candidate, result, evaluation)
        if evaluation.stop:
            break
    return Iteration(best, tuple(trace))
