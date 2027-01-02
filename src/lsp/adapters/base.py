"""Model-agnostic denoiser adapter base, pipeline offload helpers, and SchedulePlan orchestration."""

from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Literal

import torch

from ..contracts import Model, Program
from ..ops import checked
from ..regions import resolve_schedule_grids, validate_schedule
from ..scene import Sample, _CleanAnchor
from ..specs import (
    CodecSpec,
    DenoiserHookAdapter,
    ModelRegistration,
    StepClock,
    get_codec,
    get_denoiser_adapter,
    get_registration,
)


def _align_release_to_patch_grid(
    levels: torch.Tensor, patch_size: tuple[int, int] = (2, 2)
) -> torch.Tensor:
    """Conservatively lock any spatial patch touching a locked (0) cell."""
    ph, pw = patch_size
    if ph == 1 and pw == 1:
        return levels
    t, h, w = levels.shape
    if h % ph or w % pw:
        raise ValueError(
            f"expected spatial dimensions divisible by patch size {(ph, pw)}"
        )
    patch_locked = (levels == 0).reshape(t, h // ph, ph, w // pw, pw).any(dim=(2, 4))
    cell_locked = patch_locked.repeat_interleave(ph, dim=1).repeat_interleave(pw, dim=2)
    return torch.where(cell_locked, torch.zeros_like(levels), levels)


def _park_for_dit(pipe: Any, module: Any, args: Any) -> None:
    """Ensure parkable VAEs are parked before step-0 DiT pre-hooks allocate CUDA tensors."""
    park = getattr(pipe, "_lsp_enter_phase", None)
    if callable(park):
        park("dit")
        return
    if getattr(pipe, "_lsp_offload_plan", None) is not None:
        for hook in list(getattr(module, "_forward_pre_hooks", {}).values()):
            if getattr(hook, "__name__", None) == "_park_vae":
                hook(module, args)
                break


def _align_affine_from_probe(
    target: torch.Tensor,
    probe: torch.Tensor,
    ref: torch.Tensor,
    *,
    mask: torch.Tensor,
    mode: Literal["mean_std", "mean"],
    strength: float,
    per_frame: bool,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Estimate per-channel affine drift of probe vs ref over mask and apply to target."""
    if strength == 0:
        return checked(target, target.clone())
    target_f = target.float()
    probe_f = probe.float()
    ref_f = ref.float()
    weights = mask.float()
    reduce_dims = (3, 4) if per_frame else (2, 3, 4)
    count = weights.sum(dim=reduce_dims, keepdim=True)

    if per_frame:
        valid_t = count[0, 0, :, 0, 0] > 0
        if not valid_t.any():
            return checked(target, target.clone())
        safe_count = count.clamp_min(1.0)
        probe_mean = (probe_f * weights).sum(dim=reduce_dims, keepdim=True) / safe_count
        ref_mean = (ref_f * weights).sum(dim=reduce_dims, keepdim=True) / safe_count
        if mode == "mean_std":
            probe_var = ((probe_f - probe_mean).square() * weights).sum(
                dim=reduce_dims, keepdim=True
            ) / safe_count
            ref_var = ((ref_f - ref_mean).square() * weights).sum(
                dim=reduce_dims, keepdim=True
            ) / safe_count
            probe_std = probe_var.sqrt()
            ref_std = ref_var.sqrt()
            valid_std = (probe_std >= eps) & (ref_std >= eps)
            scale = torch.where(
                valid_std,
                ref_std / probe_std.clamp_min(eps),
                torch.ones_like(probe_std),
            )
        else:
            scale = torch.ones_like(probe_mean)
        offset = ref_mean - scale * probe_mean
        if not valid_t.all():
            valid_idx = valid_t.nonzero(as_tuple=True)[0].tolist()
            scale = scale.clone()
            offset = offset.clone()
            pos = 0
            for t in range(target.shape[2]):
                if valid_t[t]:
                    continue
                while pos + 1 < len(valid_idx) and valid_idx[pos + 1] < t:
                    pos += 1
                if t < valid_idx[0]:
                    src_i = valid_idx[0]
                    scale[:, :, t] = scale[:, :, src_i]
                    offset[:, :, t] = offset[:, :, src_i]
                elif t > valid_idx[-1]:
                    src_i = valid_idx[-1]
                    scale[:, :, t] = scale[:, :, src_i]
                    offset[:, :, t] = offset[:, :, src_i]
                else:
                    lo = valid_idx[pos]
                    hi = valid_idx[pos + 1]
                    alpha = (t - lo) / (hi - lo)
                    scale[:, :, t] = torch.lerp(scale[:, :, lo], scale[:, :, hi], alpha)
                    offset[:, :, t] = torch.lerp(
                        offset[:, :, lo], offset[:, :, hi], alpha
                    )
        aligned = target_f * scale + offset
    else:
        if not (count > 0).all():
            return checked(target, target.clone())
        probe_mean = (probe_f * weights).sum(dim=reduce_dims, keepdim=True) / count
        ref_mean = (ref_f * weights).sum(dim=reduce_dims, keepdim=True) / count
        if mode == "mean_std":
            probe_var = ((probe_f - probe_mean).square() * weights).sum(
                dim=reduce_dims, keepdim=True
            ) / count
            ref_var = ((ref_f - ref_mean).square() * weights).sum(
                dim=reduce_dims, keepdim=True
            ) / count
            probe_std = probe_var.sqrt()
            ref_std = ref_var.sqrt()
            valid_std = (probe_std >= eps) & (ref_std >= eps)
            scale = torch.where(
                valid_std,
                ref_std / probe_std.clamp_min(eps),
                torch.ones_like(probe_std),
            )
        else:
            scale = torch.ones_like(probe_mean)
        offset = ref_mean - scale * probe_mean
        aligned = target_f * scale + offset

    updated = torch.lerp(target_f, aligned, float(strength)).to(target.dtype)
    return checked(target, updated)


class BaseDenoiserAdapter:
    """Reusable base implementing common ``DenoiserHookAdapter`` scheduler/clock mechanics."""

    def validate_scheduler(self, pipe: Any, model: Model) -> None:
        scheduler = getattr(pipe, "scheduler", None)
        if type(scheduler).__name__ != model.scheduler:
            raise ValueError("unsupported scheduler")

    def unpack_latents(self, latents: torch.Tensor, request: Any) -> torch.Tensor:
        if (
            isinstance(latents, torch.Tensor)
            and latents.ndim == 5
            and latents.shape[0] == 1
            and latents.shape[2:] == request.latent_shape[2:]
        ):
            return latents
        raise ValueError(f"unsupported latent layout {getattr(latents, 'shape', None)}")

    def pack_latents(self, grid: torch.Tensor, request: Any) -> torch.Tensor:
        if (
            isinstance(grid, torch.Tensor)
            and grid.ndim == 5
            and grid.shape[0] == 1
            and grid.shape[2:] == request.latent_shape[2:]
        ):
            return grid
        raise ValueError(f"unsupported latent layout {getattr(grid, 'shape', None)}")

    def step_clock(
        self,
        pipe: Any,
        step_index: int,
        timestep: Any,
        values: dict[str, Any],
    ) -> StepClock:
        scheduler = getattr(pipe, "scheduler", None)
        if scheduler is None:
            raise RuntimeError("missing scheduler on pipeline")
        if scheduler.step_index != step_index + 1:
            raise RuntimeError("unexpected scheduler step index")
        sigmas = scheduler.sigmas
        sigma = float(sigmas[step_index + 1])
        next_sigma = (
            float(sigmas[step_index + 2]) if step_index + 2 < len(sigmas) else None
        )
        timesteps = getattr(scheduler, "timesteps", None)
        total_steps = (
            len(timesteps) if timesteps is not None else max(0, len(sigmas) - 1)
        )
        if isinstance(timestep, torch.Tensor):
            ts_val = float(timestep.item()) if timestep.numel() == 1 else None
        elif isinstance(timestep, (int, float)) and not isinstance(timestep, bool):
            ts_val = float(timestep)
        else:
            ts_val = None
        return StepClock(
            step=step_index,
            total_steps=total_steps,
            sigma=sigma,
            next_sigma=next_sigma,
            timestep=ts_val,
        )

    def on_latent_replaced(self, pipe: Any, step_index: int, delta: float) -> None:
        return None


class PipelineAdapter:
    """Base lifecycle wrapper binding a ``ModelRegistration`` to generic offload helpers."""

    def __init__(self, model: Model):
        self.model = model
        self.pipe: Any = None

    @property
    def registration(self) -> ModelRegistration:
        return get_registration(self.model)

    @property
    def codec(self) -> CodecSpec:
        return self.registration.codec

    def offload_spec(
        self,
        *,
        transformer_attr: str = "transformer",
        require_quantized: bool = False,
        reserve_gib: float | None = None,
    ):
        from ..offload import OffloadSpec

        reg = self.registration
        return OffloadSpec(
            block_attr=reg.offload_block_attr,
            phases=reg.offload_phases,
            component_attrs=(
                ("text_encoder", "text_encoder"),
                ("dit", transformer_attr),
                ("video_vae", "vae"),
                ("audio_vae", "audio_vae"),
            ),
            require_quantized=require_quantized,
            reserve_gib=reserve_gib,
        )

    def attach_offload(
        self,
        pipe: Any,
        transformer: torch.nn.Module,
        *,
        text_encoder: torch.nn.Module | None = None,
        device: str = "cuda",
        transformer_attr: str = "transformer",
        require_quantized: bool = False,
        reserve_gib: float | None = None,
        reserve_bytes: int | None = None,
    ):
        from ..offload import attach_hybrid_offload

        spec = self.offload_spec(
            transformer_attr=transformer_attr,
            require_quantized=require_quantized,
            reserve_gib=reserve_gib,
        )
        return attach_hybrid_offload(
            pipe,
            transformer,
            text_encoder=text_encoder,
            spec=spec,
            device=device,
            reserve_bytes=reserve_bytes,
        )

    def offload_stranded(self) -> None:
        if self.pipe is not None:
            from ..offload import offload_stranded

            offload_stranded(self.pipe)

    def detach_offload(self) -> None:
        if self.pipe is not None:
            from ..offload import detach_offload

            detach_offload(self.pipe)

    def stamp_pipeline(self, pipe: Any) -> Any:
        if pipe is not None:
            try:
                pipe._lsp_model = self.model
            except (AttributeError, TypeError):
                pass
        return pipe


@dataclass
class SchedulePlan:
    """Continuous spatio-temporal g(t, h, w) denoising plan for registered models."""

    source: torch.Tensor | Sample
    schedule: torch.Tensor
    seed: int
    reduce: Literal["max", "mean"] = "max"
    timestep_bins: int | None = None
    align_drift: bool = False
    align_mask: torch.Tensor | None = None
    align_mode: Literal["mean_std", "mean"] = "mean_std"
    align_strength: float = 1.0
    align_per_frame: bool = False
    patch_size: tuple[int, int] | None = None
    model: Model | None = field(init=False, repr=False, default=None)
    cell_schedule: torch.Tensor = field(init=False, repr=False)
    patch_schedule: torch.Tensor = field(init=False, repr=False)
    _align_mask_3d: torch.Tensor | None = field(init=False, repr=False, default=None)

    def __post_init__(self):
        if isinstance(self.source, Sample):
            codec = get_codec(self.source.model)
            grid = self.source.grid
            self.model = self.source.model
            expected_channels = codec.grid_channels
            inferred_patch = codec.grid_patch_size[1:]
        elif isinstance(self.source, torch.Tensor):
            grid = self.source
            self.model = None
            expected_channels = None
            inferred_patch = (2, 2)
        else:
            raise TypeError("source must be a Sample or 5D BCTHW tensor")

        if (
            grid.ndim != 5
            or grid.shape[0] != 1
            or grid.shape[1] < 1
            or (expected_channels is not None and grid.shape[1] != expected_channels)
        ):
            raise ValueError("expected a 5D latent grid (1, C, T, H, W)")
        self.source = checked(grid, grid).detach().to("cpu", copy=True)

        if self.patch_size is None:
            resolved_patch = inferred_patch
        else:
            if (
                not isinstance(self.patch_size, (tuple, list))
                or len(self.patch_size) != 2
                or any(type(p) is not int or p <= 0 for p in self.patch_size)
            ):
                raise ValueError("patch_size must be a (ph, pw) pair of positive ints")
            resolved_patch = (int(self.patch_size[0]), int(self.patch_size[1]))
        self.patch_size = resolved_patch
        ph, pw = resolved_patch

        if type(self.seed) is not int or not 0 <= self.seed < 2**63:
            raise ValueError("seed must be a non-negative 63-bit integer")
        if self.timestep_bins is not None and (
            type(self.timestep_bins) is not int or self.timestep_bins < 2
        ):
            raise ValueError("timestep_bins must be None or an integer >= 2")
        if type(self.align_drift) is not bool:
            raise TypeError("align_drift must be a boolean")
        if self.align_mode not in ("mean_std", "mean"):
            raise ValueError("align_mode must be 'mean_std' or 'mean'")
        if type(self.align_per_frame) is not bool:
            raise TypeError("align_per_frame must be a boolean")
        if (
            type(self.align_strength) not in (int, float)
            or not math.isfinite(self.align_strength)
            or not 0 <= self.align_strength <= 1
        ):
            raise ValueError("align_strength must be a finite number in [0, 1]")
        if self.align_drift and self.align_strength == 0:
            raise ValueError("align_strength must be > 0 when align_drift=True")
        if self.align_mask is not None and not self.align_drift:
            raise ValueError("align_mask requires align_drift=True")

        cell_shape = tuple(self.source.shape[2:])
        raw_schedule = torch.as_tensor(self.schedule)
        if tuple(raw_schedule.shape) == cell_shape:
            raw_schedule = _align_release_to_patch_grid(
                validate_schedule(raw_schedule, shape=cell_shape),
                patch_size=resolved_patch,
            )
        cell_g, patch_g = resolve_schedule_grids(
            raw_schedule,
            cell_shape,
            reduce=self.reduce,
            patch_size=resolved_patch,
        )
        self.cell_schedule = cell_g.detach().to("cpu", copy=True)
        self.patch_schedule = patch_g.detach().to("cpu", copy=True)
        self.schedule = self.cell_schedule

        if self.align_mask is not None:
            mask = self.align_mask
            if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool:
                raise ValueError("align_mask must be a boolean tensor")
            t, h, w = cell_shape
            if mask.shape == cell_shape:
                resolved = mask
            elif mask.shape == (t, h // ph, w // pw):
                resolved = mask.repeat_interleave(ph, dim=1).repeat_interleave(
                    pw, dim=2
                )
            elif mask.shape == (1, 1, t, h, w):
                resolved = mask[0, 0]
            else:
                raise ValueError(
                    "align_mask must match the cell grid, patch grid, or (1, 1, T, H, W)"
                )
            if not resolved.any():
                raise ValueError("align_mask must select at least one cell")
            if self.align_per_frame and not resolved.any(dim=(1, 2)).all():
                raise ValueError(
                    "align_per_frame requires at least one masked cell per frame"
                )
            self._align_mask_3d = resolved.detach().to("cpu", copy=True)

    def as_hook(self):
        """Return a Runtime-compatible anchor hook driven by this SchedulePlan."""

        def _prepare(*_args, **_kwargs):
            raise RuntimeError("SchedulePlan hook must run inside scheduled_context")

        anchor = _CleanAnchor(self.seed, _prepare)
        anchor._schedule_plan = self
        anchor.plan = self
        anchor.release = self.cell_schedule.clone()
        return anchor


@contextmanager
def _run_generic_scheduled_context(
    pipe: Any,
    request: Any,
    plan: SchedulePlan,
    info: dict[str, Any],
    *,
    denoiser: DenoiserHookAdapter,
    anchor: Any = None,
):
    """Generic continuous g(t, h, w) scheduling orchestrated via ``DenoiserHookAdapter``."""
    transformer = getattr(pipe, "transformer", None)
    if transformer is None:
        raise ValueError("scheduled_context requires pipe.transformer")
    denoiser.validate_scheduler(pipe, request.capability.model)
    scheduler = pipe.scheduler
    if getattr(getattr(scheduler, "config", None), "stochastic_sampling", False):
        raise ValueError(
            "scheduled_context does not support stochastic_sampling schedulers"
        )
    program = request.capability.program
    if not isinstance(program, Program):
        raise TypeError("scheduled_context requires a Program request")
    if plan.seed != request.seed or program.stop != request.capability.steps:
        raise ValueError(
            "scheduled context needs the request seed and a window ending at the final step"
        )
    if plan.model is not None and plan.model != request.capability.model:
        raise ValueError("SchedulePlan model does not match request model")
    shape = request.latent_shape
    if plan.source.shape != shape:
        raise ValueError(
            "SchedulePlan source shape does not match request latent_shape"
        )
    if (
        (anchor is not None and anchor.post is not None)
        or hasattr(pipe, "_lsp_clean_rows")
        or hasattr(pipe, "_lsp_expected_times")
        or hasattr(pipe, "_lsp_schedule_active")
    ):
        raise RuntimeError("clean anchor or scheduled context already active")

    noise = None
    src_f32 = None
    cell_g_5d = None
    patch_g_flat = None
    locked_cells = None
    locked_patches = None
    align_mask_5d = None
    prev_grid_f32 = None
    primed_packed_f32 = None
    initialized_step = None
    active_step = None

    def _apply_step(z_model_next: torch.Tensor, step: int, next_sigma: float):
        nonlocal active_step
        if active_step != step:
            raise RuntimeError("scheduled post-step called out of sequence")
        checked(z_model_next, z_model_next)
        if (
            z_model_next.shape != prev_grid_f32.shape
            or z_model_next.device != prev_grid_f32.device
        ):
            raise ValueError("latent shape or device changed during scheduled step")
        prev_f = prev_grid_f32
        model_f = z_model_next.float()
        src_z = src_f32.to(dtype=z_model_next.dtype)
        z_next = (prev_f + cell_g_5d * (model_f - prev_f)).to(z_model_next.dtype)

        if plan.align_drift:
            if next_sigma == 0.0:
                draft_ref = src_z
            else:
                draft_mix = torch.lerp(src_f32, noise, cell_g_5d * next_sigma).to(
                    z_model_next.dtype
                )
                draft_ref = torch.where(locked_cells, src_z, draft_mix)
            probe = torch.where(locked_cells, z_model_next, z_next)
            mask = align_mask_5d
            if mask is None:
                mask = locked_cells if locked_cells.any() else None
            if mask is not None:
                z_next = _align_affine_from_probe(
                    z_next,
                    probe,
                    draft_ref,
                    mask=mask,
                    mode=plan.align_mode,
                    strength=plan.align_strength,
                    per_frame=plan.align_per_frame,
                )

        z_next = torch.where(locked_cells, src_z, z_next)
        checked(z_model_next, z_next)
        step_delta = float((z_next.detach().float() - model_f.detach()).abs().mean())
        if anchor is None:
            denoiser.on_latent_replaced(pipe, step, step_delta)
        info["steps"].append(
            {
                "step": step,
                "sigma": float(scheduler.sigmas[step]),
                "next_sigma": next_sigma,
                "unique_timesteps": 1,
                "step_delta": step_delta,
            }
        )
        active_step = None
        return z_next

    def post_step(grid, step, sigma, inputs):
        if inputs != request.inputs:
            raise ValueError("scheduled hook inputs differ from the request")
        return _apply_step(grid, step, sigma)

    def prepare(module, args, kwargs):
        nonlocal noise, src_f32, cell_g_5d, patch_g_flat
        nonlocal locked_cells, locked_patches, align_mask_5d
        nonlocal prev_grid_f32, primed_packed_f32, initialized_step, active_step
        _park_for_dit(pipe, module, args)
        i = scheduler.step_index or 0
        if "hidden_states" in kwargs:
            raw_latents = kwargs["hidden_states"]
        elif args:
            raw_latents = args[0]
        else:
            raise ValueError("transformer call missing hidden_states")
        grid = denoiser.unpack_latents(raw_latents, request)
        if i == 0 and noise is None:
            noise = grid.detach().float().clone()
        if i < program.start:
            active_step = None
            return
        if active_step == i:
            # Second pass of a 2-pass CFG step (e.g. uncond): never re-blend or
            # overwrite info, but mirror primed initial latents into detached casts.
            if initialized_step == i and primed_packed_f32 is not None:
                raw_latents.copy_(
                    primed_packed_f32.to(
                        device=raw_latents.device, dtype=raw_latents.dtype
                    )
                )
            return
        if i == program.start and initialized_step is None:
            sigma = float(scheduler.sigmas[i])
            src_f32 = plan.source.to(device=grid.device, dtype=torch.float32)
            cell_g_5d = plan.cell_schedule.to(device=grid.device, dtype=torch.float32)[
                None, None
            ]
            patch_g_flat = plan.patch_schedule.to(
                device=grid.device, dtype=torch.float32
            ).flatten()
            locked_cells = cell_g_5d == 0
            locked_patches = patch_g_flat == 0
            if plan._align_mask_3d is not None:
                align_mask_5d = plan._align_mask_3d.to(device=grid.device)[None, None]
            mixed_f32 = torch.lerp(src_f32, noise, cell_g_5d * sigma)
            initial_f32 = torch.where(locked_cells, src_f32, mixed_f32)
            checked(initial_f32, initial_f32)
            info.update(
                step=i,
                sigma=sigma,
                delta=float((initial_f32 - grid.detach().float()).abs().mean()),
                locked_patches=int(locked_patches.sum()),
                partial_patches=int(((patch_g_flat > 0) & (patch_g_flat < 1)).sum()),
                active_patches=int((patch_g_flat == 1).sum()),
                reduce=plan.reduce,
                align_drift=plan.align_drift,
                steps=[],
            )
            primed_packed_f32 = (
                denoiser.pack_latents(initial_f32, request).detach().clone()
            )
            raw_latents.copy_(
                primed_packed_f32.to(device=raw_latents.device, dtype=raw_latents.dtype)
            )
            if anchor is not None:
                anchor.post = post_step
            initialized_step = i
            prev_grid_f32 = initial_f32.detach().clone()
        else:
            prev_grid_f32 = grid.detach().float().clone()
        active_step = i

    had_instance_step = "step" in getattr(scheduler, "__dict__", {})
    orig_step = scheduler.step
    wrapped_scheduler = False

    def stepped(model_output, timestep, sample, *args, **kwargs):
        nonlocal primed_packed_f32
        step_now = active_step
        effective_sample = sample
        if (
            step_now is not None
            and step_now == initialized_step
            and primed_packed_f32 is not None
        ):
            effective_sample = primed_packed_f32.to(
                device=sample.device, dtype=sample.dtype
            )
            primed_packed_f32 = None
        result = orig_step(model_output, timestep, effective_sample, *args, **kwargs)
        if anchor is not None or step_now is None:
            return result
        if scheduler.step_index != step_now + 1:
            raise RuntimeError("unexpected scheduler step index during scheduled step")
        model_next_raw = result[0] if isinstance(result, tuple) else result.prev_sample
        z_model_next = denoiser.unpack_latents(model_next_raw, request)
        next_sigma = float(scheduler.sigmas[step_now + 1])
        z_next = _apply_step(z_model_next, step_now, next_sigma)
        packed_next = denoiser.pack_latents(z_next, request)
        if isinstance(result, tuple):
            return (packed_next, *result[1:])
        return type(result)(prev_sample=packed_next)

    pipe._lsp_schedule_active = True
    try:
        scheduler.step = stepped
        wrapped_scheduler = True
        with transformer.register_forward_pre_hook(
            prepare, with_kwargs=True, prepend=True
        ):
            yield info
    finally:
        if wrapped_scheduler:
            if had_instance_step:
                scheduler.step = orig_step
            elif "step" in getattr(scheduler, "__dict__", {}):
                del scheduler.step
        if anchor is not None:
            anchor.post = None
        if hasattr(pipe, "_lsp_schedule_active"):
            del pipe._lsp_schedule_active


@contextmanager
def _run_scheduled_context(
    pipe: Any,
    request: Any,
    plan: SchedulePlan,
    info: dict[str, Any],
    *,
    denoiser: DenoiserHookAdapter | None = None,
    anchor: Any = None,
):
    """Dispatch continuous g(t, h, w) scheduling to an adapter-specific or generic runner."""
    if not isinstance(plan, SchedulePlan):
        raise TypeError("plan must be a SchedulePlan")
    if not isinstance(info, dict):
        raise TypeError("info must be a mutable dict")
    if plan.model is not None and plan.model != request.capability.model:
        raise ValueError("SchedulePlan model does not match request model")
    active_denoiser = (
        denoiser
        if denoiser is not None
        else get_denoiser_adapter(request.capability.model)
    )
    if active_denoiser is None:
        raise ValueError(
            f"scheduled_context requires a DenoiserHookAdapter for {request.capability.model.id!r}"
        )
    if not isinstance(active_denoiser, DenoiserHookAdapter):
        raise TypeError("denoiser must implement DenoiserHookAdapter")
    adapter_scheduled = getattr(active_denoiser, "scheduled_context", None)
    if callable(adapter_scheduled):
        with adapter_scheduled(pipe, request, plan, info, anchor=anchor) as out:
            yield out
        return
    with _run_generic_scheduled_context(
        pipe, request, plan, info, denoiser=active_denoiser, anchor=anchor
    ) as out:
        yield out


@contextmanager
def scheduled_context(
    pipe: Any,
    request: Any,
    plan: SchedulePlan,
    info: dict[str, Any] | None = None,
    *,
    denoiser: DenoiserHookAdapter | None = None,
):
    """Run any registered model with a continuous spatio-temporal g(t, h, w) schedule."""
    target_info = {} if info is None else info
    with _run_scheduled_context(
        pipe, request, plan, target_info, denoiser=denoiser, anchor=None
    ) as out:
        yield out


__all__ = [
    "BaseDenoiserAdapter",
    "PipelineAdapter",
    "SchedulePlan",
    "_align_affine_from_probe",
    "_align_release_to_patch_grid",
    "_park_for_dit",
    "_run_scheduled_context",
    "scheduled_context",
]
