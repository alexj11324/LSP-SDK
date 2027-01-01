"""Bounded local development of latent programs with caller-supplied callbacks."""

import json
import math
from collections.abc import Callable
from dataclasses import dataclass

from pydantic import ConfigDict, Field, TypeAdapter, ValidationError, model_validator

from .contracts import Capability, Contract, Inputs, Model, Request, ShotProgram, Unit
from .runtime import Result, Runtime


@dataclass(frozen=True)
class Candidate:
    capability: Capability
    hook: Callable | None = None
    inputs: Inputs | None = None


class Evaluation(Contract):
    score: float
    feedback: str = Field(pattern=r"\S")
    stop: bool = False


class Attempt(Contract):
    capability: Capability | None = None
    inputs: Inputs | None = None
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


def _incompatible(runtime, request, hook, source):
    cap = request.capability
    adapter = getattr(runtime, "adapter", None)
    model = getattr(adapter, "model", None)
    if isinstance(model, Model) and model != cap.model:
        return "adapter mismatch"
    keyframes = getattr(adapter, "keyframes", {})
    if isinstance(cap.program, ShotProgram):
        if source is None or hook is not None or keyframes:
            return "provide a source clip without custom hooks or keyframes"
    elif source is not None:
        return "only shot programs accept a source clip"
    if cap.attention:
        if keyframes and (cap.attention.history or 1) > 1:
            return "multi-frame history requires video context without stills"
        if (
            cap.attention.require_first_frame or "last_frame" in keyframes
        ) and "first_frame" not in keyframes:
            return "attention requires a first frame for this run"
    return None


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
    minimum = 0 if source is not None else 2
    if type(max_total_steps) is not int or max_total_steps < minimum:
        raise ValueError(f"max_total_steps must be at least {minimum}")
    if not callable(author) or not callable(evaluator):
        raise TypeError("author and evaluator must be local callables")
    defaults = json.dumps(inputs)
    remaining = max_total_steps
    trace = []
    best = None
    for _ in range(max_attempts):
        if remaining < minimum:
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
            if candidate.inputs is not None and not isinstance(
                candidate.inputs, Inputs
            ):
                trace.append(Attempt(error="provide complete Inputs for a revision"))
                continue
            proposed = (
                Inputs.model_validate_json(defaults)
                if candidate.inputs is None
                else Inputs.model_validate(candidate.inputs.model_dump())
            )
            details = {"inputs": proposed, "custom_hook": candidate.hook is not None}
            request = Request(
                capability=candidate.capability.model_dump(),
                inputs=proposed,
                seed=seed,
                max_inference_steps=min(50, remaining),
            )
            details["capability"] = request.capability
            if issue := _incompatible(runtime, request, candidate.hook, source):
                trace.append(Attempt(**details, error=issue))
                continue
            # Reserve the full run even if execution or evaluation fails partway.
            cap = request.capability
            remaining -= cap.steps
            details["steps"] = cap.steps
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
                trace.append(Attempt(**details, error=f"{field}: {issue['msg']}"))
                continue
            trace.append(Attempt(**details, error=f"{stage}: {type(exc).__name__}"))
            if stage == "author" and isinstance(exc, (ValueError, TypeError)):
                continue
            break

        trace.append(Attempt(**details, evaluation=evaluation))
        if best is None or evaluation.score > best.evaluation.score:
            best = Best(
                Candidate(cap, candidate.hook, request.inputs), result, evaluation
            )
        if evaluation.stop:
            break
    return Iteration(best, tuple(trace))


class PathTarget(Contract):
    """A required normalized position at one output frame or time in seconds."""

    xy: tuple[Unit, Unit]
    tolerance_px: float = Field(ge=0)
    frame: int | None = Field(default=None, ge=0)
    seconds: float | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def one_time(self):
        if (self.frame is None) == (self.seconds is None):
            raise ValueError("provide exactly one frame or time")
        return self


@dataclass(frozen=True)
class TrajectoryCheck:
    hit: bool
    travel_px: float
    max_separation_px: float
    frames: tuple[int, ...]
    errors_px: tuple[float, ...]


_track = TypeAdapter(
    tuple[tuple[Unit, Unit], ...], config=ConfigDict(strict=True, allow_inf_nan=False)
)


def check_trajectory(observed, *, source, frames, size, targets, fps=24):
    """Compare complete, independently measured paths with caller-defined targets."""
    if type(frames) is not int or frames < 1:
        raise ValueError("expected a positive frame count")
    width, height = size
    if any(type(n) is not int or n < 1 for n in (width, height)):
        raise ValueError("expected positive pixel dimensions")
    if type(fps) not in (int, float) or not math.isfinite(fps) or fps <= 0:
        raise ValueError("expected positive finite fps")

    def pixels(track):
        if not isinstance(track, (list, tuple)):
            raise TypeError("expected ordered measurements")
        points = _track.validate_python(
            tuple(tuple(p) if isinstance(p, list) else p for p in track)
        )
        if len(points) != frames:
            raise ValueError("expected one measurement per frame")
        return tuple((x * width, y * height) for x, y in points)

    measured = pixels(observed)
    original = pixels(source)
    indices, errors = [], []
    hit = True
    for target in targets:
        if not isinstance(target, PathTarget):
            raise TypeError("expected PathTarget constraints")
        target = PathTarget.model_validate(target.model_dump())
        i = target.frame
        if i is None:
            if target.seconds >= frames / fps:
                raise ValueError("target outside measured frames")
            i = math.floor(target.seconds * fps + 0.5)
        if i >= frames:
            raise ValueError("target outside measured frames")
        x, y = target.xy
        indices.append(i)
        error = math.dist(measured[i], (x * width, y * height))
        errors.append(error)
        hit = hit and error <= target.tolerance_px
    if not indices:
        raise ValueError("provide a target")
    return TrajectoryCheck(
        hit=hit,
        travel_px=sum(map(math.dist, measured, measured[1:])),
        max_separation_px=max(map(math.dist, measured, original)),
        frames=tuple(indices),
        errors_px=tuple(errors),
    )
