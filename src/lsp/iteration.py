"""Bounded local development of latent programs with caller-supplied callbacks."""

import hashlib
import hmac
import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

from pydantic import ConfigDict, Field, TypeAdapter, ValidationError

from .contracts import Capability, Contract, Inputs, Request, Unit
from .goals import MotionGoal, PathTarget
from .runtime import Result, Runtime
from .support import adapter_plan


@dataclass(frozen=True)
class Candidate:
    capability: Capability
    hook: Callable | None = None
    inputs: Inputs | None = None
    code: str | None = None
    rationale: str | None = None


class Evaluation(Contract):
    score: float
    feedback: str = Field(pattern=r"\S")
    stop: bool = False


class Attempt(Contract):
    mode: Literal["post_hoc"] = "post_hoc"
    capability: Capability | None = None
    inputs: Inputs | None = None
    custom_hook: bool = False
    steps: int = 0
    evaluation: Evaluation | None = None
    observation: dict | None = None
    rejected_regression: bool = False
    accepted_best: bool = False
    code: str | None = None
    code_sha256: str | None = None
    rationale: str | None = None
    frozen_weights_verified: bool | None = None
    latent_only_verified: bool | None = None
    search_decisions: tuple[dict, ...] = ()
    error: str | None = None


_INTERNAL_INTERVENTION_KEYS = (
    "events",
    "encoder",
    "edit",
    "guided_cells",
    "feedback",
    "auto_repair",
)


def _is_sha256_hex(value) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(ch in "0123456789abcdef" for ch in value)
    )


def _verify_frozen_weights(result) -> bool | None:
    metrics = getattr(result, "metrics", None)
    if not isinstance(metrics, dict):
        return None
    pairs = []
    if "weights_before" in metrics or "weights_after" in metrics:
        pairs.append((metrics.get("weights_before"), metrics.get("weights_after")))
    if "encoder" in metrics and metrics["encoder"] is not None:
        encoder = metrics["encoder"]
        if not isinstance(encoder, dict):
            return False
        if "weights_before" in encoder or "weights_after" in encoder:
            pairs.append((encoder.get("weights_before"), encoder.get("weights_after")))
    if "encoder_weights_before" in metrics or "encoder_weights_after" in metrics:
        pairs.append(
            (
                metrics.get("encoder_weights_before"),
                metrics.get("encoder_weights_after"),
            )
        )
    if not pairs:
        return None
    for before, after in pairs:
        if not (
            _is_sha256_hex(before)
            and _is_sha256_hex(after)
            and hmac.compare_digest(before, after)
        ):
            return False
    return True


def _verify_latent_only(result) -> bool | None:
    metrics = getattr(result, "metrics", None)
    if not isinstance(metrics, dict):
        return None
    if "rgb_seam_width" in metrics or "sample_stage" in metrics:
        return False
    if not isinstance(result, Result):
        return None
    raw_digest = getattr(result, "_raw_digest", None)
    metric_digest = metrics.get("decoded_frames_sha256")
    if raw_digest is None:
        return False if metric_digest is not None else None
    if not (
        _is_sha256_hex(raw_digest)
        and _is_sha256_hex(metric_digest)
        and hmac.compare_digest(raw_digest, metric_digest)
    ):
        return False
    if any(bool(metrics.get(key)) for key in _INTERNAL_INTERVENTION_KEYS):
        return True
    return None


def _extract_search_decisions(hook, *, start: int = 0) -> tuple[dict, ...]:
    if hook is None:
        return ()
    raw = getattr(hook, "decisions", None)
    if not raw:
        return ()
    serialized = []
    for entry in raw[start:]:
        if hasattr(entry, "model_dump") and callable(entry.model_dump):
            item = entry.model_dump(mode="json")
        elif isinstance(entry, dict):
            item = json.loads(json.dumps(entry, allow_nan=False))
        else:
            raise TypeError("hook.decisions entries must be Contract or dict")
        serialized.append(item)
    return tuple(serialized)


@dataclass(frozen=True)
class Best:
    candidate: Candidate
    result: Result
    evaluation: Evaluation


@dataclass(frozen=True)
class Iteration:
    best: Best | None
    trace: tuple[Attempt, ...]
    mode: Literal["post_hoc"] = "post_hoc"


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
    motion_tracker=None,
    min_improvement: float = 0.0,
    regression_guard: Callable[[Result, Result], bool] | None = None,
) -> Iteration:
    """Run comparable post-hoc proposals until the evaluator stops or a budget is spent.

    Each attempt renders a full candidate before scoring (``mode="post_hoc"``).
    For mid-denoising lookahead search or checkpoint branching, use ``lsp.search``.

    ``min_improvement`` requires ``evaluation.score > best.evaluation.score + min_improvement``
    before replacing the incumbent best. ``regression_guard(candidate_result, best_result)``
    runs once a baseline ``best`` exists; returning ``False`` rejects the candidate before
    evaluation and records ``rejected_regression=True`` in the trace.
    """
    if not isinstance(goal, str) or not goal.strip():
        raise ValueError("a goal is required")
    if type(max_attempts) is not int or max_attempts < 1:
        raise ValueError("max_attempts must be a positive integer")
    minimum = 0 if source is not None else 2
    if type(max_total_steps) is not int or max_total_steps < minimum:
        raise ValueError(f"max_total_steps must be at least {minimum}")
    if not callable(author) or not callable(evaluator):
        raise TypeError("author and evaluator must be local callables")
    if motion_tracker is not None and not callable(motion_tracker):
        raise TypeError("expected a motion tracker")
    if (
        type(min_improvement) not in (int, float)
        or not math.isfinite(min_improvement)
        or min_improvement < 0
    ):
        raise ValueError("min_improvement must be a finite nonnegative number")
    if regression_guard is not None and not callable(regression_guard):
        raise TypeError("expected a regression guard callable")
    min_improvement = float(min_improvement)
    defaults = (
        inputs.model_dump_json() if isinstance(inputs, Inputs) else json.dumps(inputs)
    )
    supplied = json.loads(defaults)
    objective = None
    baseline_resolution = None
    if isinstance(supplied, dict):
        if supplied.get("goal") is not None:
            objective = MotionGoal.model_validate_json(json.dumps(supplied["goal"]))
        if supplied.get("resolution") is not None:
            baseline_resolution = supplied["resolution"]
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
            if candidate.code is not None and (
                not isinstance(candidate.code, str) or not candidate.code.strip()
            ):
                trace.append(Attempt(error="code must be a non-empty string"))
                continue
            if candidate.rationale is not None and (
                not isinstance(candidate.rationale, str)
                or not candidate.rationale.strip()
            ):
                trace.append(Attempt(error="rationale must be a non-empty string"))
                continue
            proposed = (
                Inputs.model_validate_json(defaults)
                if candidate.inputs is None
                else Inputs.model_validate(candidate.inputs.model_dump())
            )
            details = {"inputs": proposed, "custom_hook": candidate.hook is not None}
            if candidate.code is not None:
                details["code"] = candidate.code
                details["code_sha256"] = hashlib.sha256(
                    candidate.code.encode("utf-8")
                ).hexdigest()
            if candidate.rationale is not None:
                details["rationale"] = candidate.rationale
            request = Request(
                capability=candidate.capability.model_dump(),
                inputs=proposed,
                seed=seed,
                max_inference_steps=min(50, remaining),
            )
            details["capability"] = request.capability
            try:
                if objective is not None and proposed.goal != objective:
                    raise ValueError(
                        "candidate cannot drop or replace the requested motion goal"
                    )
                if (
                    objective is not None
                    and baseline_resolution is not None
                    and proposed.resolution != baseline_resolution
                ):
                    raise ValueError(
                        "candidate cannot change the requested resolution under a motion goal"
                    )
                adapter_plan(
                    getattr(runtime, "adapter", None),
                    request,
                    hook=candidate.hook,
                    capture=capture,
                    source=source,
                )
            except (ValueError, TypeError) as exc:
                trace.append(Attempt(**details, error=str(exc)))
                continue
            # Reserve the full run even if execution or evaluation fails partway.
            cap = request.capability
            remaining -= cap.steps
            details["steps"] = cap.steps
            prior_decisions = (
                len(getattr(candidate.hook, "decisions", ()) or ())
                if candidate.hook is not None
                else 0
            )
            stage = "runtime"
            result = runtime.execute(
                request, hook=candidate.hook, source=source, capture=capture
            )
            if isinstance(result, Result):
                result._verify_output()
            details["frozen_weights_verified"] = _verify_frozen_weights(result)
            details["latent_only_verified"] = _verify_latent_only(result)
            details["search_decisions"] = _extract_search_decisions(
                candidate.hook, start=prior_decisions
            )
            if details["frozen_weights_verified"] is False:
                trace.append(
                    Attempt(**details, error="frozen weight verification failed")
                )
                continue
            if details["latent_only_verified"] is False:
                trace.append(
                    Attempt(**details, error="latent-only verification failed")
                )
                continue
            if proposed.goal is not None:
                from .observation import observe_motion

                stage = "observation"
                with TemporaryDirectory() as tmp:
                    output = Path(tmp) / "candidate"
                    result.save(output)
                    measured = observe_motion(source, output, tracker=motion_tracker)
                details["observation"] = measured
                verdict = measured["evaluation"]
                if not verdict["passed"]:
                    trace.append(
                        Attempt(**details, error=" | ".join(verdict["reasons"]))
                    )
                    continue
            if best is not None and regression_guard is not None:
                stage = "regression_guard"
                passed = regression_guard(result, best.result)
                if isinstance(result, Result):
                    result._verify_output()
                if isinstance(best.result, Result):
                    best.result._verify_output()
                if type(passed) is not bool:
                    raise TypeError("regression_guard must return a bool")
                if not passed:
                    trace.append(
                        Attempt(
                            **details,
                            rejected_regression=True,
                            error="regression_guard rejected candidate",
                        )
                    )
                    continue
            stage = "evaluator"
            evaluation = evaluator(goal, result)
            if isinstance(result, Result):
                result._verify_output()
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

        improved = (
            best is None or evaluation.score > best.evaluation.score + min_improvement
        )
        trace.append(Attempt(**details, evaluation=evaluation, accepted_best=improved))
        if improved:
            best = Best(
                Candidate(
                    cap,
                    candidate.hook,
                    request.inputs,
                    code=candidate.code,
                    rationale=candidate.rationale,
                ),
                result,
                evaluation,
            )
        if evaluation.stop:
            break
    return Iteration(best, tuple(trace), mode="post_hoc")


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
