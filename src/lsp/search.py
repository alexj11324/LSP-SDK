"""Mid-denoising lookahead latent search and verified checkpoint branching.

All interventions stay strictly inside the frozen model's latent space:
- ``vary_noise`` creates deterministic, isolated-seed perturbations inside a boolean mask,
  leaving every cell outside ``mask`` bit-for-bit identical.
- ``flow_preview_x0`` computes a fast single-step clean latent estimate from velocity.
- ``LookaheadSearch`` evaluates candidate perturbations mid-sampling via a post-step hook
  or standalone ``search_step``, rejecting regressions and switching only on gains
  strictly above ``min_gain``.
- ``branch_candidates`` fans out deterministic candidate branches from a single verified
  H3 joint checkpoint without modifying the source checkpoint file.
"""

from __future__ import annotations

import hashlib
import math
import os
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal

import torch
from pydantic import Field, model_validator

from .contracts import Contract, Model, Request
from .ops import checked
from .runtime import Result
from .specs import get_codec

_SEED_MASK = (1 << 63) - 1


def _validate_seed(seed: int, name: str = "seed") -> int:
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError(f"{name} must be an integer in [0, 2**63)")
    return seed


def _validate_score(value: Any) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("scorer must return a finite float")
    return float(value)


def _validate_sigma(sigma: Any) -> float:
    if (
        type(sigma) not in (int, float)
        or not math.isfinite(sigma)
        or not 0 <= sigma <= 1
    ):
        raise ValueError("invalid flow sigma")
    return float(sigma)


def _validate_min_gain(min_gain: Any) -> float:
    if (
        type(min_gain) not in (int, float)
        or not math.isfinite(min_gain)
        or min_gain < 0
    ):
        raise ValueError("min_gain must be a finite nonnegative number")
    return float(min_gain)


def _derive_seed(seed: int, *, index: int, step: int | None = None) -> int:
    tag = f"lsp.search.v1:{seed}:{step}:{index}".encode()
    return int.from_bytes(hashlib.sha256(tag).digest()[:8], "big") & _SEED_MASK


def _normalize_mask(z: torch.Tensor, mask: Any) -> torch.Tensor:
    if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool:
        raise ValueError("mask must be a boolean tensor")
    if mask.shape == z.shape:
        normalized = mask
    elif z.ndim == 5 and mask.shape == z.shape[2:]:
        normalized = mask.reshape(1, 1, *z.shape[2:])
    elif z.ndim == 3 and mask.ndim == 2 and mask.shape == (z.shape[0], z.shape[2]):
        normalized = mask.unsqueeze(1)
    elif mask.ndim == z.ndim and all(
        m in (1, d) for m, d in zip(mask.shape, z.shape, strict=True)
    ):
        normalized = mask
    else:
        raise ValueError(
            f"incompatible boolean mask shape {tuple(mask.shape)} for {tuple(z.shape)}"
        )
    normalized = normalized.to(device=z.device)
    if not bool(normalized.any()):
        raise ValueError("mask must select at least one cell")
    return normalized


def _vary_noise_with_seeds(
    z: torch.Tensor,
    *,
    mask: torch.Tensor,
    count: int,
    seed: int,
    strength: float = 0.15,
    sigma: float | None = None,
    step: int | None = None,
) -> tuple[tuple[torch.Tensor, ...], tuple[int, ...]]:
    checked(z, z)
    if z.ndim < 1:
        raise ValueError("latent tensor must have at least one dimension")
    norm_mask = _normalize_mask(z, mask)
    if type(count) is not int or count < 1:
        raise ValueError("count must be a positive integer")
    _validate_seed(seed)
    if (
        type(strength) not in (int, float)
        or not math.isfinite(strength)
        or not 0 < strength <= 1
    ):
        raise ValueError("strength must be a finite number in (0, 1]")
    weight = float(strength)
    if sigma is not None:
        weight *= _validate_sigma(sigma)

    keep = math.sqrt(max(0.0, 1.0 - weight * weight))
    z_f32 = z.float()
    candidates: list[torch.Tensor] = []
    trial_seeds: list[int] = []
    for idx in range(1, count + 1):
        trial_seed = _derive_seed(seed, index=idx, step=step)
        trial_seeds.append(trial_seed)
        if weight == 0.0:
            candidate = z.clone()
        else:
            generator = torch.Generator(device=z.device).manual_seed(trial_seed)
            eps = torch.randn(
                z.shape, device=z.device, dtype=torch.float32, generator=generator
            )
            perturbed = (z_f32 * keep + eps * weight).to(dtype=z.dtype)
            candidate = torch.where(norm_mask, perturbed, z)
        candidates.append(checked(z, candidate))
    return tuple(candidates), tuple(trial_seeds)


def vary_noise(
    z: torch.Tensor,
    *,
    mask: torch.Tensor,
    count: int,
    seed: int,
    strength: float = 0.15,
    sigma: float | None = None,
) -> tuple[torch.Tensor, ...]:
    """Generate ``count`` deterministic perturbations of ``z`` strictly inside ``mask``.

    Each trial draws from an isolated per-trial ``torch.Generator`` seeded from
    ``(seed, trial_index)`` so trials are independent of ``count`` and global RNG state.
    Cells outside ``mask`` are bit-for-bit identical to ``z``.

    When ``sigma`` is provided in ``[0, 1]``, the perturbation weight scales as
    ``strength * sigma`` using a variance-preserving spherical mix.
    """
    candidates, _ = _vary_noise_with_seeds(
        z,
        mask=mask,
        count=count,
        seed=seed,
        strength=strength,
        sigma=sigma,
    )
    return candidates


def _infer_direction_from_scheduler(scheduler: Any) -> Literal["noise", "data"]:
    sched_name = (
        scheduler
        if isinstance(scheduler, str)
        else (
            scheduler.__name__
            if isinstance(scheduler, type)
            else type(scheduler).__name__
        )
    )
    if sched_name == "MiniMaxH3Scheduler":
        return "data"
    if sched_name == "FlowMatchEulerDiscreteScheduler":
        return "noise"
    raise ValueError(
        f"cannot infer flow velocity direction from scheduler {sched_name!r}; "
        "pass explicit direction='data' or 'noise'"
    )


def _infer_direction_from_model(model: Any) -> Literal["noise", "data"]:
    if isinstance(model, (str, Model)):
        try:
            codec = get_codec(model)
        except (TypeError, ValueError):
            codec = None
        if codec is not None:
            if codec.velocity_direction in ("noise", "data"):
                return codec.velocity_direction
            raise ValueError(
                f"cannot infer flow velocity direction from model {model!r}; "
                "pass explicit direction='data' or 'noise'"
            )
    if isinstance(model, Model):
        return _infer_direction_from_scheduler(model.scheduler)
    raise ValueError(
        f"cannot infer flow velocity direction from model {model!r}; "
        "pass explicit direction='data' or 'noise'"
    )


def _resolve_velocity_direction(
    direction: Literal["noise", "data"] | None,
    *,
    model: Any = None,
    scheduler: Any = None,
) -> Literal["noise", "data"]:
    inferred: list[Literal["noise", "data"]] = []
    if model is not None:
        inferred.append(_infer_direction_from_model(model))
    if scheduler is not None:
        inferred.append(_infer_direction_from_scheduler(scheduler))
    if len(inferred) == 2 and inferred[0] != inferred[1]:
        raise ValueError(
            f"conflicting velocity directions inferred from model ({inferred[0]!r}) "
            f"and scheduler ({inferred[1]!r})"
        )
    if direction is not None:
        if direction not in ("noise", "data"):
            raise ValueError("direction must be 'noise' or 'data'")
        if inferred and inferred[0] != direction:
            raise ValueError(
                f"explicit direction={direction!r} conflicts with inferred direction {inferred[0]!r}"
            )
        return direction
    if inferred:
        return inferred[0]
    raise ValueError(
        "direction is required: pass explicit direction='data' (MiniMax-H3) or "
        "direction='noise' (FlowMatchEuler), or supply model/scheduler"
    )


def flow_preview_x0(
    z: torch.Tensor,
    velocity: torch.Tensor,
    sigma: float | torch.Tensor,
    *,
    direction: Literal["noise", "data"] | None = None,
    model: Any = None,
    scheduler: Any = None,
) -> torch.Tensor:
    """Compute a fast single-step clean latent estimate from a flow velocity.

    Fail-closed on sign convention: supply explicit ``direction`` or ``model``/``scheduler``:
    - ``direction="noise"`` (standard rectified flow ``v = eps - x0``, e.g.
      ``FlowMatchEulerDiscreteScheduler``): returns ``z - sigma * velocity``.
    - ``direction="data"`` (MiniMax-H3 native data-ward velocity ``v = x0 - eps``,
      ``MiniMaxH3Scheduler``): returns ``z + sigma * velocity``.
    """
    checked(z, z)
    checked(z, velocity)
    resolved = _resolve_velocity_direction(direction, model=model, scheduler=scheduler)
    compute_dtype = (
        torch.float32 if z.dtype in (torch.float16, torch.bfloat16) else z.dtype
    )
    if isinstance(sigma, torch.Tensor):
        if (
            not sigma.is_floating_point()
            or not torch.isfinite(sigma).all()
            or bool(((sigma < 0) | (sigma > 1)).any())
        ):
            raise ValueError("sigma tensor must be floating, finite and in [0, 1]")
        try:
            torch.broadcast_shapes(z.shape, sigma.shape)
        except RuntimeError as exc:
            raise ValueError("sigma tensor shape is not broadcastable to z") from exc
        sigma_val: float | torch.Tensor = sigma.to(device=z.device, dtype=compute_dtype)
    else:
        sigma_val = _validate_sigma(sigma)

    z_c = z.to(dtype=compute_dtype)
    v_c = velocity.to(dtype=compute_dtype)
    estimate = z_c - sigma_val * v_c if resolved == "noise" else z_c + sigma_val * v_c
    return checked(z, estimate.to(dtype=z.dtype))


def make_x0_preview(
    velocity_fn: Callable[[torch.Tensor, int, float], torch.Tensor],
    *,
    direction: Literal["noise", "data"] | None = None,
    model: Any = None,
    scheduler: Any = None,
    decode_fn: Callable[[torch.Tensor], Any] | None = None,
) -> Callable[[torch.Tensor, int, float], Any]:
    """Compose a 1-step ``x0`` estimator (and optional local decoder) into a preview callback."""
    if not callable(velocity_fn):
        raise TypeError("velocity_fn must be callable")
    resolved = _resolve_velocity_direction(direction, model=model, scheduler=scheduler)
    if decode_fn is not None and not callable(decode_fn):
        raise TypeError("decode_fn must be callable")

    def preview(candidate_z: torch.Tensor, step: int, sigma: float) -> Any:
        velocity = velocity_fn(candidate_z, step, sigma)
        x0 = flow_preview_x0(candidate_z, velocity, sigma, direction=resolved)
        return decode_fn(x0) if decode_fn is not None else x0

    return preview


class SearchTrial(Contract):
    """Per-candidate record inside a mid-sampling or checkpoint-branch search step."""

    index: int = Field(ge=1)
    seed: int | None = Field(default=None, ge=0, lt=2**63)
    score: float | None = None
    passed_guard: bool = True
    delta: float = Field(default=0.0, ge=0.0)
    label: str | None = None


class SearchDecision(Contract):
    """JSON-serializable decision trace for one lookahead search or branch selection."""

    mode: Literal["mid_sampling", "checkpoint_branch"] = "mid_sampling"
    step: int = Field(ge=0)
    sigma: float = Field(ge=0.0, le=1.0)
    current_score: float
    candidate_scores: tuple[float | None, ...]
    rejected_regressions: tuple[int, ...]
    selected_index: int = Field(ge=0)
    gain: float = Field(ge=0.0)
    min_gain: float = Field(ge=0.0)
    budget_used: int = Field(ge=0)
    trials: tuple[SearchTrial, ...] = ()

    @model_validator(mode="after")
    def _check_consistency(self) -> SearchDecision:
        count = len(self.candidate_scores)
        if self.selected_index > count:
            raise ValueError("selected_index exceeds candidate count")
        if len(set(self.rejected_regressions)) != len(self.rejected_regressions):
            raise ValueError("duplicate indices in rejected_regressions")
        if any(not 1 <= i <= count for i in self.rejected_regressions):
            raise ValueError("rejected_regressions index out of range")
        if self.selected_index in self.rejected_regressions:
            raise ValueError("selected_index cannot name a rejected regression")
        if self.selected_index == 0:
            if self.gain != 0.0:
                raise ValueError("gain must be zero when keeping current state")
        else:
            chosen = self.candidate_scores[self.selected_index - 1]
            if chosen is None or chosen <= self.current_score + self.min_gain:
                raise ValueError(
                    "selected candidate must beat current_score + min_gain"
                )
        if self.trials and len(self.trials) != count:
            raise ValueError("trials length must match candidate_scores")
        return self


class LookaheadSearch:
    """Mid-denoising lookahead search over localized latent perturbations.

    Usable both as a post-step hook for ``Runtime.execute(..., hook=search)`` (or inside
    ``lsp.scene.compose``) and directly inside custom loops via ``search_step(...)``.
    """

    mode: Literal["mid_sampling"] = "mid_sampling"

    def __init__(
        self,
        *,
        search_steps: Sequence[int],
        trials: int,
        mask: torch.Tensor | Callable[[torch.Tensor, int, float, Any], torch.Tensor],
        preview: Callable[[torch.Tensor, int, float], Any],
        scorer: Callable[[Any], float],
        max_evaluations: int,
        seed: int,
        strength: float = 0.15,
        regression_guard: Callable[[Any, Any], bool] | None = None,
        min_gain: float = 0.018,
    ) -> None:
        if isinstance(search_steps, (str, bytes)):
            raise TypeError("search_steps must be a sequence of nonnegative integers")
        steps = tuple(search_steps)
        if not steps:
            raise ValueError("search_steps must be non-empty")
        if any(type(s) is not int or s < 0 for s in steps):
            raise ValueError("search_steps must contain nonnegative integers")
        if len(set(steps)) != len(steps):
            raise ValueError("duplicate search_steps")
        if type(trials) is not int or trials < 1:
            raise ValueError("trials must be a positive integer")
        if isinstance(mask, torch.Tensor):
            if mask.dtype != torch.bool:
                raise ValueError("mask must be a boolean tensor")
            if not bool(mask.any()):
                raise ValueError("mask must select at least one cell")
            self._mask: torch.Tensor | Callable = mask.detach().clone()
        elif callable(mask):
            self._mask = mask
        else:
            raise TypeError("mask must be a boolean tensor or callable")
        if not callable(preview):
            raise TypeError("preview must be callable")
        if not callable(scorer):
            raise TypeError("scorer must be callable")
        if regression_guard is not None and not callable(regression_guard):
            raise TypeError("regression_guard must be callable")
        if type(max_evaluations) is not int or max_evaluations < 1:
            raise ValueError("max_evaluations must be a positive integer")
        _validate_seed(seed)
        if (
            type(strength) not in (int, float)
            or not math.isfinite(strength)
            or not 0 < strength <= 1
        ):
            raise ValueError("strength must be a finite number in (0, 1]")

        self._search_steps = tuple(sorted(steps))
        self._search_step_set = frozenset(self._search_steps)
        self._trials = trials
        self._preview = preview
        self._scorer = scorer
        self._regression_guard = regression_guard
        self._min_gain = _validate_min_gain(min_gain)
        self._max_evaluations = max_evaluations
        self._seed = seed
        self._strength = float(strength)
        self._decisions: list[SearchDecision] = []
        self._evaluations_used = 0

    @property
    def search_steps(self) -> tuple[int, ...]:
        return self._search_steps

    @property
    def trials(self) -> int:
        return self._trials

    @property
    def min_gain(self) -> float:
        return self._min_gain

    @property
    def max_evaluations(self) -> int:
        return self._max_evaluations

    @property
    def seed(self) -> int:
        return self._seed

    @property
    def strength(self) -> float:
        return self._strength

    @property
    def decisions(self) -> tuple[SearchDecision, ...]:
        return tuple(self._decisions)

    @property
    def evaluations_used(self) -> int:
        return self._evaluations_used

    @property
    def remaining_budget(self) -> int:
        return self._max_evaluations - self._evaluations_used

    def reset(self) -> None:
        """Clear recorded decisions and reset the evaluation counter."""
        self._decisions.clear()
        self._evaluations_used = 0

    def search_step(
        self,
        z: torch.Tensor,
        step: int,
        sigma: float,
        *,
        inputs: Any = None,
        force: bool = False,
    ) -> tuple[torch.Tensor, SearchDecision | None]:
        """Run one bounded lookahead search step on ``z``.

        Returns ``(selected_z, decision)``. When ``step`` is not in ``search_steps``
        (unless ``force=True``) or fewer than 2 evaluations remain in the budget
        (cannot compare baseline against at least one candidate), returns ``(z, None)``.
        """
        checked(z, z)
        if type(step) is not int or step < 0:
            raise ValueError("step must be a nonnegative integer")
        sigma_val = _validate_sigma(sigma)
        if type(force) is not bool:
            raise TypeError("force must be a boolean")

        if not force and step not in self._search_step_set:
            return z, None
        remaining = self._max_evaluations - self._evaluations_used
        if remaining < 2:
            return z, None

        raw_mask = (
            self._mask(z.clone(), step, sigma_val, inputs)
            if callable(self._mask)
            else self._mask
        )
        norm_mask = _normalize_mask(z, raw_mask)

        base_preview = self._preview(z.clone(), step, sigma_val)
        self._evaluations_used += 1
        step_budget = 1
        top = _validate_score(self._scorer(base_preview))

        count = min(self._trials, self._max_evaluations - self._evaluations_used)
        candidates, trial_seeds = _vary_noise_with_seeds(
            z,
            mask=norm_mask,
            count=count,
            seed=self._seed,
            strength=self._strength,
            sigma=sigma_val,
            step=step,
        )

        candidate_scores: list[float | None] = []
        rejected_regressions: list[int] = []
        trial_records: list[SearchTrial] = []
        best_candidate_score: float | None = None
        best_candidate_index = 0
        best_candidate_z: torch.Tensor | None = None

        for idx, (cand_z, trial_seed) in enumerate(
            zip(candidates, trial_seeds, strict=True), start=1
        ):
            checked(z, cand_z)
            delta = float((cand_z.float() - z.float()).abs().mean())
            cand_preview = self._preview(cand_z.clone(), step, sigma_val)
            self._evaluations_used += 1
            step_budget += 1

            if self._regression_guard is not None:
                passed = self._regression_guard(cand_preview, base_preview)
                if type(passed) is not bool:
                    raise TypeError("regression_guard must return a bool")
                if not passed:
                    rejected_regressions.append(idx)
                    candidate_scores.append(None)
                    trial_records.append(
                        SearchTrial(
                            index=idx,
                            seed=trial_seed,
                            score=None,
                            passed_guard=False,
                            delta=delta,
                        )
                    )
                    continue

            score = _validate_score(self._scorer(cand_preview))
            candidate_scores.append(score)
            trial_records.append(
                SearchTrial(
                    index=idx,
                    seed=trial_seed,
                    score=score,
                    passed_guard=True,
                    delta=delta,
                )
            )
            if best_candidate_score is None or score > best_candidate_score:
                best_candidate_score = score
                best_candidate_index = idx
                best_candidate_z = cand_z

        if (
            best_candidate_score is not None
            and best_candidate_score > top + self._min_gain
        ):
            selected_index = best_candidate_index
            selected_z = torch.where(norm_mask, best_candidate_z, z)
            gain = max(0.0, best_candidate_score - top)
        else:
            selected_index = 0
            selected_z = z
            gain = 0.0

        selected_z = checked(z, selected_z)
        decision = SearchDecision(
            mode="mid_sampling",
            step=step,
            sigma=sigma_val,
            current_score=top,
            candidate_scores=tuple(candidate_scores),
            rejected_regressions=tuple(rejected_regressions),
            selected_index=selected_index,
            gain=gain,
            min_gain=self._min_gain,
            budget_used=step_budget,
            trials=tuple(trial_records),
        )
        self._decisions.append(decision)
        return selected_z, decision

    def __call__(
        self,
        grid: torch.Tensor,
        step: int,
        sigma: float,
        inputs: Any = None,
    ) -> torch.Tensor:
        """Post-step hook interface for ``Runtime.execute(..., hook=search)``."""
        selected, _ = self.search_step(grid, step, sigma, inputs=inputs)
        return selected


@dataclass(frozen=True)
class BranchVariation:
    """Specification for one forked candidate branch from a joint checkpoint."""

    edit_latents: torch.Tensor | Callable[[torch.Tensor], torch.Tensor] | None = None
    edit_audio_latents: torch.Tensor | Callable[[torch.Tensor], torch.Tensor] | None = (
        None
    )
    label: str | None = None
    seed: int | None = None

    def __post_init__(self) -> None:
        if self.edit_latents is not None and not (
            isinstance(self.edit_latents, torch.Tensor) or callable(self.edit_latents)
        ):
            raise TypeError("edit_latents must be a tensor or callable")
        if self.edit_audio_latents is not None and not (
            isinstance(self.edit_audio_latents, torch.Tensor)
            or callable(self.edit_audio_latents)
        ):
            raise TypeError("edit_audio_latents must be a tensor or callable")
        if self.label is not None and (
            not isinstance(self.label, str) or not self.label.strip()
        ):
            raise ValueError("label must be a non-empty string")
        if self.seed is not None:
            _validate_seed(self.seed)


@dataclass(frozen=True)
class BranchSearchResult:
    """Outcome of branching and scoring candidates from a verified checkpoint."""

    selected_index: int
    result: Any
    baseline_result: Any
    score: float
    checkpoint_sha256: str
    decision: SearchDecision
    branch_digests: tuple[str, ...]


def _normalize_variation(raw: Any) -> BranchVariation:
    if isinstance(raw, BranchVariation):
        return raw
    if isinstance(raw, torch.Tensor) or callable(raw):
        return BranchVariation(edit_latents=raw)
    raise TypeError("each variation must be a tensor, callable, or BranchVariation")


def _checkpoint_sigma(state) -> float:
    step = state.next_step - 1
    if state.events and state.events[-1].step == step:
        return float(state.events[-1].sigma)
    from diffusers import MiniMaxH3Scheduler

    scheduler = MiniMaxH3Scheduler(shift=12)
    scheduler.set_timesteps(state.request.capability.steps + 1)
    return float(scheduler.sigmas[state.next_step])


def branch_candidates(
    runtime,
    request: Request,
    checkpoint_path: str | os.PathLike,
    *,
    expected_digest: str,
    variations: Sequence[
        torch.Tensor | Callable[[torch.Tensor], torch.Tensor] | BranchVariation
    ],
    scorer: Callable[[Any], float],
    regression_guard: Callable[[Any, Any], bool] | None = None,
    min_gain: float = 0.018,
    capture: bool = False,
    work_dir: str | os.PathLike | None = None,
    max_evaluations: int | None = None,
) -> BranchSearchResult:
    """Fan out deterministic branches from a verified H3 checkpoint and pick the best.

    Verifies the source checkpoint and materializes all candidate branch checkpoints
    via ``fork_checkpoint`` before running any denoising steps, never modifying
    ``checkpoint_path``. Resumes the unmodified baseline and each branch, skips
    candidates failing ``regression_guard(candidate_result, baseline_result)``, and
    switches away from baseline only when ``best_score > current_score + min_gain``.
    """
    from .checkpoint import _fork_checkpoint, _load_verified, resume

    if not isinstance(request, Request):
        raise TypeError("expected a validated Request")
    if not callable(scorer):
        raise TypeError("scorer must be callable")
    if regression_guard is not None and not callable(regression_guard):
        raise TypeError("regression_guard must be callable")
    min_gain_val = _validate_min_gain(min_gain)
    if type(capture) is not bool:
        raise TypeError("capture must be a boolean")
    if isinstance(variations, (str, bytes)):
        raise TypeError("variations must be a sequence of branch specs")
    normalized = tuple(_normalize_variation(v) for v in variations)
    if not normalized:
        raise ValueError("provide at least one variation")
    if max_evaluations is not None:
        if type(max_evaluations) is not int or max_evaluations < 1:
            raise ValueError("max_evaluations must be a positive integer")
        allowed = min(len(normalized), max_evaluations - 1)
    else:
        allowed = len(normalized)

    state, _ = _load_verified(
        checkpoint_path, expected_digest=expected_digest, request=request
    )
    step = state.next_step - 1
    sigma = _checkpoint_sigma(state)

    dir_ctx = (
        TemporaryDirectory() if work_dir is None else nullcontext(str(Path(work_dir)))
    )
    with dir_ctx as root:
        root_path = Path(root)
        if work_dir is not None:
            root_path.mkdir(parents=True, exist_ok=True)

        # Fork and validate all candidate checkpoints before spending inference steps.
        branches: list[tuple[int, BranchVariation, Path, str, float]] = []
        for idx, variation in enumerate(normalized[:allowed], start=1):
            dest = root_path / f"branch-{idx:03d}.safetensors"
            digest, delta = _fork_checkpoint(
                checkpoint_path,
                dest,
                expected_digest=expected_digest,
                edit_latents=variation.edit_latents,
                edit_audio_latents=variation.edit_audio_latents,
            )
            branches.append((idx, variation, dest, digest, delta))

        baseline_result = resume(
            runtime,
            request,
            checkpoint_path,
            expected_digest=expected_digest,
            capture=capture,
        )
        current_score = _validate_score(scorer(baseline_result))
        if isinstance(baseline_result, Result):
            baseline_result._verify_output()
        budget_used = 1

        candidate_scores: list[float | None] = []
        rejected_regressions: list[int] = []
        trial_records: list[SearchTrial] = []
        best_candidate_score: float | None = None
        best_candidate_index = 0
        best_candidate_result: Any = None

        for idx, variation, dest, digest, delta in branches:
            branch_result = resume(
                runtime,
                request,
                dest,
                expected_digest=digest,
                capture=capture,
            )
            budget_used += 1

            if regression_guard is not None:
                passed = regression_guard(branch_result, baseline_result)
                if isinstance(branch_result, Result):
                    branch_result._verify_output()
                if isinstance(baseline_result, Result):
                    baseline_result._verify_output()
                if type(passed) is not bool:
                    raise TypeError("regression_guard must return a bool")
                if not passed:
                    rejected_regressions.append(idx)
                    candidate_scores.append(None)
                    trial_records.append(
                        SearchTrial(
                            index=idx,
                            seed=variation.seed,
                            score=None,
                            passed_guard=False,
                            delta=delta,
                            label=variation.label,
                        )
                    )
                    continue

            score = _validate_score(scorer(branch_result))
            if isinstance(branch_result, Result):
                branch_result._verify_output()
            candidate_scores.append(score)
            trial_records.append(
                SearchTrial(
                    index=idx,
                    seed=variation.seed,
                    score=score,
                    passed_guard=True,
                    delta=delta,
                    label=variation.label,
                )
            )
            if best_candidate_score is None or score > best_candidate_score:
                best_candidate_score = score
                best_candidate_index = idx
                best_candidate_result = branch_result

        branch_digests = tuple(entry[3] for entry in branches)
        if (
            best_candidate_score is not None
            and best_candidate_score > current_score + min_gain_val
        ):
            selected_index = best_candidate_index
            winning_result = best_candidate_result
            winning_score = best_candidate_score
            winning_digest = branch_digests[best_candidate_index - 1]
            gain = max(0.0, best_candidate_score - current_score)
        else:
            selected_index = 0
            winning_result = baseline_result
            winning_score = current_score
            winning_digest = expected_digest
            gain = 0.0

        decision = SearchDecision(
            mode="checkpoint_branch",
            step=step,
            sigma=sigma,
            current_score=current_score,
            candidate_scores=tuple(candidate_scores),
            rejected_regressions=tuple(rejected_regressions),
            selected_index=selected_index,
            gain=gain,
            min_gain=min_gain_val,
            budget_used=budget_used,
            trials=tuple(trial_records),
        )
        return BranchSearchResult(
            selected_index=selected_index,
            result=winning_result,
            baseline_result=baseline_result,
            score=winning_score,
            checkpoint_sha256=winning_digest,
            decision=decision,
            branch_digests=branch_digests,
        )


__all__ = [
    "BranchSearchResult",
    "BranchVariation",
    "LookaheadSearch",
    "SearchDecision",
    "SearchTrial",
    "branch_candidates",
    "flow_preview_x0",
    "make_x0_preview",
    "vary_noise",
]
