"""Wan 2.2 TI2V-5B and Wan 2.1 T2V-1.3B adapters for LSP-SDK.

Implements the ``specs.DenoiserHookAdapter``, ``specs.AttentionAdapter``, and
``runtime.ModelAdapter`` contracts for Diffusers 0.44 Wan pipelines:
- Flow ODE math with ``velocity_direction="noise"`` (``t = sigma * 1000``,
  ``x0_hat = x_t - sigma * v``, ``x_t = (1 - sigma) * x0 + sigma * eps``)
- Per-patch 2D ``expand_timesteps`` (``t_p = g_p * sigma * 1000``) for Wan 2.2 TI2V-5B
  with clean anchor locking, continuous ``WanSchedulePlan``, bidirectional hole
  completion, affine drift alignment, and ``UniPCMultistepScheduler`` multistep reset
- Custom ``WanSteerAttnProcessor`` matching Diffusers 0.44 ``WanAttnProcessor``
  bit-for-bit when neutral, supporting ``attn1`` self-attention (temporal + trajectory
  with 3D RoPE intact) and ``attn2`` cross-attention (text + K/V boost strictly gated
  to the conditional CFG pass so the unconditional negative-prompt pass is untouched)
- ``AutoencoderKLWan`` encode/decode with ``[-1, 1]`` RGB normalization, channel
  ``latents_mean``/``latents_std``, and frozen-weight autograd support
- 3-phase hybrid offload via ``lsp.offload.attach_hybrid_offload``
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager, ExitStack, contextmanager
from dataclasses import dataclass, field
from importlib.metadata import version
from pathlib import Path
from typing import Any, Literal

import torch
from diffusers import (
    AutoencoderKLWan,
    UniPCMultistepScheduler,
    WanPipeline,
    WanTransformer3DModel,
)
from diffusers.hooks.hooks import HookRegistry, ModelHook, StateManager
from diffusers.models.attention_dispatch import (
    _AttentionBackendRegistry,
    dispatch_attention_fn,
)
from diffusers.models.transformers.transformer_wan import (
    WanAttention,
    WanAttnProcessor,
    _get_added_kv_projections,
)
from diffusers.pipelines.wan.pipeline_wan import prompt_clean
from safetensors.torch import load as load_safetensors
from safetensors.torch import save as save_safetensors

from ..attention import AttentionEvent
from ..audio import read_regular_bytes, write_private_exclusive
from ..contracts import MODELS, Contract, Model, TextCue
from ..h3_attention import (
    _extract_raw_path,
    _is_real_number,
    _max_group_bias,
    _parse_key_group,
    _resolve_strength,
    _scale_xy_points,
    _validate_min_sigma,
    _validate_strength_eager,
)
from ..offload import OffloadSpec, attach_hybrid_offload, ensure_vae_onloaded
from ..ops import _align_release_to_patches, checked
from ..regions import (
    hole_release,
    normalize_holes,
    resolve_schedule_grids,
    validate_schedule,
)
from ..scene import Sample
from ..specs import (
    _WAN22_TI2V_PINNED_MODEL,
    WAN22_TI2V_CODEC,
    AttentionCapabilities,
    ModelRegistration,
    PreparedStep,
    StepClock,
    _wan22_capabilities,
    get_codec,
    is_registered_model,
    model_with_frames,
    register_model,
)

WAN22_TI2V_MODEL = _WAN22_TI2V_PINNED_MODEL
WAN22_KEY = WAN22_TI2V_CODEC.name
WAN22_REPO = WAN22_TI2V_MODEL.id
WAN22_REVISION = WAN22_TI2V_MODEL.revision
WAN22_LICENSE = WAN22_TI2V_MODEL.license

_WAN_MAX_PATCH_TOKENS = 31 * 22 * 40
_WAN_DENSE_BIAS_LIMIT = 4096
_WAN_QUERY_CHUNK_SIZE = 64
_WAN_MAX_HISTORY = 30

WAN22_OFFLOAD_SPEC = OffloadSpec(
    phases=("text_encoder", "dit", "video_vae"),
    component_attrs=(
        ("text_encoder", "text_encoder"),
        ("dit", "transformer"),
        ("video_vae", "vae"),
    ),
    block_attr="blocks",
    require_quantized=False,
)

WAN21_OFFLOAD_SPEC = OffloadSpec(
    phases=("text_encoder", "dit", "video_vae"),
    component_attrs=(
        ("text_encoder", "text_encoder"),
        ("dit", "transformer"),
        ("video_vae", "vae"),
    ),
    block_attr="blocks",
    require_quantized=False,
)


def is_wan22(model: object) -> bool:
    """Return True iff ``model`` matches the pinned Wan 2.2 TI2V-5B contract."""
    if not isinstance(model, Model):
        return False
    base = WAN22_TI2V_MODEL
    return (
        model.id == base.id
        and model.revision == base.revision
        and model.adapter == base.adapter
        and model.layout == base.layout
        and model.scheduler == base.scheduler
        and model.license == base.license
        and model.hook == base.hook
        and WAN22_TI2V_CODEC.is_valid_frames(model.frames)
    )


def wan22_model(
    *,
    frames: int | None = None,
    seconds: float | None = None,
    exact: bool = False,
) -> Model:
    """Return a pinned Wan 2.2 TI2V-5B ``Model`` resolved to the requested duration."""
    if is_registered_model(WAN22_TI2V_MODEL):
        return model_with_frames(WAN22_KEY, frames=frames, seconds=seconds, exact=exact)
    resolved = WAN22_TI2V_CODEC.snap_frames(frames=frames, seconds=seconds, exact=exact)
    return WAN22_TI2V_MODEL.model_copy(update={"frames": resolved})


def reset_unipc_state(scheduler: Any) -> None:
    """Clear ``UniPCMultistepScheduler`` multistep history after a mid-trajectory edit."""
    if scheduler is None:
        return
    if hasattr(scheduler, "last_sample"):
        scheduler.last_sample = None
    if hasattr(scheduler, "lower_order_nums"):
        scheduler.lower_order_nums = 0
    model_outputs = getattr(scheduler, "model_outputs", None)
    if isinstance(model_outputs, list):
        scheduler.model_outputs = [None] * len(model_outputs)
    timestep_list = getattr(scheduler, "timestep_list", None)
    if isinstance(timestep_list, list):
        scheduler.timestep_list = [None] * len(timestep_list)


def wan_flow_x0(
    x_t: torch.Tensor, velocity: torch.Tensor, sigma: float | torch.Tensor
) -> torch.Tensor:
    """Compute flow-matching clean estimate ``x0_hat = x_t - sigma * v`` (``v = eps - x0``)."""
    checked(x_t, velocity)
    if isinstance(sigma, torch.Tensor):
        s = sigma.to(device=x_t.device, dtype=torch.float32)
        if not torch.isfinite(s).all():
            raise ValueError("sigma tensor must be finite")
    else:
        if not _is_real_number(sigma):
            raise ValueError("sigma must be a finite real number")
        s = float(sigma)
    return checked(x_t, (x_t.float() - s * velocity.float()).to(x_t.dtype))


def wan_flow_mix(
    x0: torch.Tensor, noise: torch.Tensor, sigma: float | torch.Tensor
) -> torch.Tensor:
    """Compute forward flow mixture ``x_t = (1 - sigma) * x0 + sigma * eps``."""
    checked(x0, noise)
    if isinstance(sigma, torch.Tensor):
        s = sigma.to(device=x0.device, dtype=torch.float32)
        if not torch.isfinite(s).all():
            raise ValueError("sigma tensor must be finite")
    else:
        if not _is_real_number(sigma):
            raise ValueError("sigma must be a finite real number")
        s = float(sigma)
    return checked(x0, torch.lerp(x0.float(), noise.float(), s).to(x0.dtype))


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
    """Estimate per-channel affine drift of ``probe`` vs ``ref`` over ``mask`` and apply to ``target``."""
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


def _apply_blend_curve(
    levels: torch.Tensor, blend_mode: Literal["linear", "cosine"]
) -> torch.Tensor:
    if blend_mode == "linear":
        return levels
    if blend_mode == "cosine":
        curved = 0.5 - 0.5 * torch.cos(math.pi * levels.to(torch.float64))
        curved = torch.where(levels == 0.0, torch.zeros_like(curved), curved)
        curved = torch.where(levels == 1.0, torch.ones_like(curved), curved)
        return curved.to(dtype=levels.dtype)
    raise ValueError("blend_mode must be 'linear' or 'cosine'")


@dataclass
class WanSchedulePlan:
    """Continuous spatio-temporal ``g(t, h, w)`` denoising plan for Wan 2.2 / Wan 2.1."""

    source: torch.Tensor | Sample
    schedule: torch.Tensor
    seed: int
    reduce: Literal["max", "mean"] = "max"
    blend_mode: Literal["linear", "cosine"] = "linear"
    align_drift: bool = False
    align_mask: torch.Tensor | None = None
    align_mode: Literal["mean_std", "mean"] = "mean_std"
    align_strength: float = 1.0
    align_per_frame: bool = False
    cell_schedule: torch.Tensor = field(init=False, repr=False)
    patch_schedule: torch.Tensor = field(init=False, repr=False)
    _align_mask_3d: torch.Tensor | None = field(init=False, repr=False, default=None)
    holes: tuple[tuple[int, int], ...] | None = field(
        init=False, repr=False, default=None
    )

    def __post_init__(self) -> None:
        if isinstance(self.source, Sample):
            grid = self.source.grid
        elif isinstance(self.source, torch.Tensor):
            grid = self.source
        else:
            raise TypeError("source must be a Sample or 5D BCTHW tensor")
        if (
            grid.ndim != 5
            or grid.shape[0] != 1
            or grid.shape[1] <= 0
            or grid.shape[3] % 2 != 0
            or grid.shape[4] % 2 != 0
        ):
            raise ValueError(
                "expected a 5D Wan latent grid (1, C, T, H, W) with even H and W"
            )
        self.source = checked(grid, grid).detach().to("cpu", copy=True)

        if type(self.seed) is not int or not 0 <= self.seed < 2**63:
            raise ValueError("seed must be a non-negative 63-bit integer")
        if self.blend_mode not in ("linear", "cosine"):
            raise ValueError("blend_mode must be 'linear' or 'cosine'")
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
            raw_schedule = _align_release_to_patches(
                validate_schedule(raw_schedule, shape=cell_shape)
            )
        cell_g, patch_g = resolve_schedule_grids(
            raw_schedule, cell_shape, reduce=self.reduce
        )
        cell_g = _apply_blend_curve(cell_g, self.blend_mode)
        patch_g = _apply_blend_curve(patch_g, self.blend_mode)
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
            elif mask.shape == (t, h // 2, w // 2):
                resolved = mask.repeat_interleave(2, dim=1).repeat_interleave(2, dim=2)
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


def _extract_timestep_scalar(timestep: Any) -> float:
    if isinstance(timestep, torch.Tensor):
        if timestep.numel() == 0 or timestep.ndim > 2:
            raise ValueError(
                f"expected 0D, 1D (B,), or 2D (B, seq_len) Wan timestep, got shape {tuple(timestep.shape)}"
            )
        t_f = timestep.detach().float()
        if not torch.isfinite(t_f).all():
            raise ValueError("Wan timestep contains non-finite values")
        return float(t_f.amax().item())
    if _is_real_number(timestep):
        return float(timestep)
    raise TypeError(f"unsupported Wan timestep type {type(timestep).__name__}")


def _is_pinned_wan_model(model: object) -> bool:
    return is_wan22(model) or model == MODELS["wan"]


def _validate_wan_pipe_core(pipe: Any) -> tuple[WanTransformer3DModel, Any]:
    model = getattr(pipe, "transformer", None)
    scheduler = getattr(pipe, "scheduler", None)
    if (
        type(model) is not WanTransformer3DModel
        or getattr(pipe, "transformer_2", None) is not None
        or tuple(model.config.patch_size) != (1, 2, 2)
        or type(scheduler) is not UniPCMultistepScheduler
        or not getattr(scheduler.config, "use_flow_sigmas", False)
    ):
        raise ValueError("expected a single Wan transformer with flow UniPC scheduler")
    if getattr(scheduler.config, "prediction_type", None) != "flow_prediction":
        raise ValueError("Wan requires UniPCMultistepScheduler with flow_prediction")
    tagged = getattr(pipe, "_lsp_model", None)
    if tagged is not None:
        if not _is_pinned_wan_model(tagged):
            raise ValueError("pipeline _lsp_model is not a pinned Wan model")
        codec = WAN22_TI2V_CODEC if is_wan22(tagged) else get_codec(tagged)
        in_ch = getattr(model.config, "in_channels", None)
        if in_ch != codec.latent_channels:
            raise ValueError(
                f"Wan transformer in_channels={in_ch} does not match tagged model "
                f"codec latent_channels={codec.latent_channels}"
            )
    return model, scheduler


class WanDenoiserAdapter:
    """Wan 2.2 / Wan 2.1 implementation of the ``specs.DenoiserHookAdapter`` protocol."""

    def validate_scheduler(self, pipe: Any, model: Model) -> None:
        transformer = getattr(pipe, "transformer", None)
        if type(transformer) is WanTransformer3DModel:
            transformer, scheduler = _validate_wan_pipe_core(pipe)
            if type(scheduler).__name__ != model.scheduler:
                raise ValueError(
                    f"expected scheduler {model.scheduler!r}, got {type(scheduler).__name__!r}"
                )
            if is_registered_model(model):
                codec = get_codec(model)
                in_ch = getattr(transformer.config, "in_channels", None)
                if in_ch is not None and in_ch != codec.latent_channels:
                    raise ValueError(
                        f"Wan transformer in_channels={in_ch} does not match codec "
                        f"latent_channels={codec.latent_channels}"
                    )
            return
        scheduler = getattr(pipe, "scheduler", None)
        cfg = getattr(scheduler, "config", None)
        pred = getattr(cfg, "prediction_type", None)
        if (
            type(scheduler).__name__ != model.scheduler
            or not getattr(cfg, "use_flow_sigmas", False)
            or pred not in (None, "flow_prediction")
        ):
            raise ValueError("unsupported scheduler")

    def unpack_latents(
        self, latents: torch.Tensor, request: Any = None
    ) -> torch.Tensor:
        if not isinstance(latents, torch.Tensor) or latents.ndim != 5:
            raise ValueError(
                f"expected 5D BCTHW Wan latents, got {getattr(latents, 'shape', type(latents))}"
            )
        checked(latents, latents)
        if (
            latents.shape[0] != 1
            or latents.shape[1] <= 0
            or latents.shape[3] % 2 != 0
            or latents.shape[4] % 2 != 0
        ):
            raise ValueError(
                f"unsupported Wan latent shape {tuple(latents.shape)}; expected B=1, C>0, and even H, W"
            )
        if request is not None:
            expected = getattr(request, "latent_shape", None)
            if expected is not None and tuple(latents.shape[2:]) != tuple(expected[2:]):
                raise ValueError(
                    f"Wan latents shape {tuple(latents.shape)} does not match "
                    f"request latent_shape {tuple(expected)}"
                )
        return latents

    def pack_latents(self, grid: torch.Tensor, request: Any = None) -> torch.Tensor:
        return self.unpack_latents(grid, request)

    def step_clock(
        self,
        pipe: Any,
        step_index: int,
        timestep: Any = None,
        values: dict[str, Any] | None = None,
        *,
        total_steps: int | None = None,
    ) -> StepClock:
        """Compute normalized ``StepClock`` for Wan flow-matching ``UniPCMultistepScheduler``.

        Supports both the ``DenoiserHookAdapter`` protocol signature
        ``step_clock(pipe, step_index, timestep, values)`` and the explicit form
        ``step_clock(pipe, step_index, total_steps, timestep)``. Handles 0D, 1D ``(B,)``,
        and 2D ``(B, seq_len)`` per-patch timesteps (``expand_timesteps=True``).
        """
        if type(step_index) is not int or step_index < 0:
            raise ValueError("step_index must be a non-negative integer")

        # Disambiguate convenience signature (pipe, step_index, total_steps, timestep)
        # from protocol signature (pipe, step_index, timestep, values).
        if (
            total_steps is None
            and type(timestep) is int
            and values is not None
            and not isinstance(values, Mapping)
        ):
            total_steps = timestep
            timestep = values
            values = None

        if total_steps is not None and (
            type(total_steps) is not int or total_steps < 0
        ):
            raise ValueError("total_steps must be a non-negative integer")

        scheduler = getattr(pipe, "scheduler", None)
        cfg = getattr(scheduler, "config", None)
        num_train = float(getattr(cfg, "num_train_timesteps", 1000))
        if not math.isfinite(num_train) or num_train <= 0:
            raise ValueError("invalid scheduler num_train_timesteps")

        sigmas = getattr(scheduler, "sigmas", None)
        timesteps = getattr(scheduler, "timesteps", None)
        has_active_schedule = (
            (
                getattr(scheduler, "num_inference_steps", None) is not None
                or getattr(scheduler, "step_index", None) is not None
            )
            and sigmas is not None
            and step_index < len(sigmas)
        )

        t_scalar = _extract_timestep_scalar(timestep) if timestep is not None else None

        is_post_step = isinstance(values, Mapping) and "latents" in values
        if is_post_step:
            if (
                not has_active_schedule
                or getattr(scheduler, "step_index", None) != step_index + 1
                or step_index + 1 >= len(sigmas)
            ):
                raise RuntimeError("unexpected scheduler step index")
            sigma_idx = step_index + 1
            sigma = float(sigmas[sigma_idx])
            next_sigma = (
                float(sigmas[sigma_idx + 1]) if sigma_idx + 1 < len(sigmas) else None
            )
            if t_scalar is None:
                if timesteps is not None and step_index < len(timesteps):
                    t_scalar = float(timesteps[step_index])
                else:
                    t_scalar = sigma * num_train
            if total_steps is None:
                if timesteps is not None:
                    total_steps = len(timesteps)
                elif getattr(scheduler, "num_inference_steps", None) is not None:
                    total_steps = int(scheduler.num_inference_steps)
                else:
                    total_steps = max(0, len(sigmas) - 1)
        elif has_active_schedule:
            sigma = float(sigmas[step_index])
            next_sigma = (
                float(sigmas[step_index + 1]) if step_index + 1 < len(sigmas) else None
            )
            if t_scalar is None:
                if timesteps is not None and step_index < len(timesteps):
                    t_scalar = float(timesteps[step_index])
                else:
                    t_scalar = sigma * num_train
            if total_steps is None:
                if timesteps is not None:
                    total_steps = len(timesteps)
                elif getattr(scheduler, "num_inference_steps", None) is not None:
                    total_steps = int(scheduler.num_inference_steps)
                else:
                    total_steps = max(0, len(sigmas) - 1)
        else:
            if t_scalar is None:
                raise ValueError(
                    "step_clock requires populated scheduler.sigmas or an explicit timestep"
                )
            sigma = t_scalar / num_train
            if not 0.0 <= sigma <= 1.0 + 1e-6:
                raise ValueError(
                    f"derived Wan sigma {sigma} outside [0, 1] for timestep {t_scalar}"
                )
            sigma = min(max(sigma, 0.0), 1.0)
            next_sigma = None
            if total_steps is None:
                total_steps = (
                    len(timesteps)
                    if timesteps is not None
                    else int(getattr(scheduler, "num_inference_steps", 0) or 0)
                )

        return StepClock(
            step=step_index,
            total_steps=total_steps,
            sigma=sigma,
            next_sigma=next_sigma,
            timestep=t_scalar,
            audio_sigma=None,
        )

    def on_latent_replaced(self, pipe: Any, step_index: int, delta: float) -> None:
        if delta > 0:
            reset_unipc_state(getattr(pipe, "scheduler", None))

    def complete_holes(
        self,
        source: torch.Tensor | Sample,
        holes: tuple[int, int] | Sequence[tuple[int, int]],
        *,
        seed: int,
        feather: int = 0,
        strength: float = 1.0,
        spatial_mask: torch.Tensor | None = None,
        blend_mode: Literal["linear", "cosine"] = "linear",
        align_drift: bool = False,
        align_mask: torch.Tensor | None = None,
        align_mode: Literal["mean_std", "mean"] = "mean_std",
        align_strength: float = 1.0,
        align_per_frame: bool = False,
        reduce: Literal["max", "mean"] = "max",
    ) -> WanSchedulePlan:
        """Build a bidirectional latent-time hole completion ``WanSchedulePlan``."""
        grid = source.grid if isinstance(source, Sample) else source
        if not isinstance(grid, torch.Tensor) or grid.ndim != 5:
            raise TypeError("source must be a Sample or 5D BCTHW tensor")
        frames, h, w = grid.shape[2:]
        spans = normalize_holes(frames, holes)
        release = hole_release(
            frames, spans, shape=(h, w), feather=feather, strength=strength
        )
        if spatial_mask is not None:
            if (
                not isinstance(spatial_mask, torch.Tensor)
                or spatial_mask.dtype != torch.bool
            ):
                raise ValueError("spatial_mask must be a boolean tensor")
            if spatial_mask.shape == (h, w):
                mask_3d = spatial_mask[None].expand(frames, h, w)
            elif spatial_mask.shape == (frames, h, w):
                mask_3d = spatial_mask
            else:
                raise ValueError(
                    f"spatial_mask must have shape {(h, w)} or {(frames, h, w)}"
                )
            release = release.masked_fill(~mask_3d.to(release.device), 0.0)
            if not (release > 0).any():
                raise ValueError(
                    "spatial_mask leaves no editable latent cells inside holes"
                )
        plan = WanSchedulePlan(
            source=source,
            schedule=release,
            seed=seed,
            reduce=reduce,
            blend_mode=blend_mode,
            align_drift=align_drift,
            align_mask=align_mask,
            align_mode=align_mode,
            align_strength=align_strength,
            align_per_frame=align_per_frame,
        )
        plan.holes = spans
        return plan

    @contextmanager
    def scheduled_context(
        self,
        pipe: Any,
        plan: WanSchedulePlan,
        *,
        start: int = 0,
        stop: int | None = None,
        info: dict[str, Any] | None = None,
    ):
        """Run Wan denoising with continuous per-patch ``t_p = g_p * sigma * 1000`` scheduling.

        When ``pipe.config.expand_timesteps`` is True (Wan 2.2 TI2V), injects exact 2D
        per-patch timesteps ``(B, seq_len)`` with ``0.0`` on locked anchor patches and
        ``g_p * sigma * 1000`` on scheduled/hole patches, keeping locked anchor cells
        bit-exact (``locked_cell_diff == 0.0``) at every step. When ``expand_timesteps``
        is False (Wan 2.1), falls back cleanly to scalar timesteps with latent-space
        blending and exact clean anchor restoration. Resets ``UniPCMultistepScheduler``
        multistep buffers whenever latents are modified.
        """
        with wan_scheduled_context(
            pipe, plan, start=start, stop=stop, info=info
        ) as out:
            yield out


@contextmanager
def wan_scheduled_context(
    pipe: Any,
    plan: WanSchedulePlan,
    *,
    start: int = 0,
    stop: int | None = None,
    info: dict[str, Any] | None = None,
):
    """Context manager applying a ``WanSchedulePlan`` to a live Wan pipeline."""
    if not isinstance(plan, WanSchedulePlan):
        raise TypeError("plan must be a WanSchedulePlan")
    if info is not None and not isinstance(info, dict):
        raise TypeError("info must be a mutable dict or None")
    if type(start) is not int or start < 0:
        raise ValueError("start must be a non-negative integer")
    if stop is not None and (type(stop) is not int or stop <= start):
        raise ValueError("stop must be None or an integer greater than start")
    if hasattr(pipe, "_lsp_wan_schedule_active") or hasattr(
        pipe, "_lsp_schedule_active"
    ):
        raise RuntimeError("Wan scheduled context already active")

    transformer, scheduler = _validate_wan_pipe_core(pipe)
    target_info = {} if info is None else info
    shape = tuple(plan.source.shape)
    _, _, frames, h, w = shape
    seq_len = frames * (h // 2) * (w // 2)
    num_train = float(getattr(scheduler.config, "num_train_timesteps", 1000))
    pipe_expand = bool(
        getattr(getattr(pipe, "config", None), "expand_timesteps", False)
    )

    noise: torch.Tensor | None = None
    src: torch.Tensor | None = None
    cell_g_5d: torch.Tensor | None = None
    patch_g_flat: torch.Tensor | None = None
    locked_cells: torch.Tensor | None = None
    locked_patches: torch.Tensor | None = None
    align_mask_5d: torch.Tensor | None = None
    primed_initial: torch.Tensor | None = None
    active_step: int | None = None
    step_use_expand = False
    last_timestep_shape: tuple[int, ...] | None = None
    initialized = False

    def prepare(module, args, kwargs):
        nonlocal noise, src, cell_g_5d, patch_g_flat
        nonlocal locked_cells, locked_patches, align_mask_5d
        nonlocal primed_initial, active_step
        nonlocal step_use_expand, last_timestep_shape, initialized

        has_kw_x = "hidden_states" in kwargs
        has_kw_t = "timestep" in kwargs
        x = kwargs["hidden_states"] if has_kw_x else args[0]
        t = kwargs["timestep"] if has_kw_t else args[1]

        if x.ndim != 5 or tuple(x.shape[1:]) != shape[1:]:
            raise ValueError(
                f"Wan transformer hidden_states shape {tuple(x.shape)} disagrees with "
                f"WanSchedulePlan source shape {shape}"
            )

        i = scheduler.step_index or 0
        if (
            scheduler.timesteps is None
            or scheduler.sigmas is None
            or i >= len(scheduler.sigmas) - 1
        ):
            raise ValueError("scheduler sigmas not initialized for Wan scheduled step")
        total_steps = len(scheduler.timesteps)
        if stop is not None and stop != total_steps:
            raise ValueError(
                "Wan scheduled context window must end at the final denoising step"
            )
        if start >= total_steps:
            raise ValueError("Wan scheduled context start exceeds scheduler timesteps")

        if i == 0 and noise is None:
            noise = x[0:1].detach().to(dtype=torch.float32).clone()

        if i < start:
            active_step = None
            if hasattr(pipe, "_lsp_expected_times"):
                delattr(pipe, "_lsp_expected_times")
            return None

        sigma = float(scheduler.sigmas[i].item())
        use_expand = pipe_expand or (isinstance(t, torch.Tensor) and t.ndim == 2)

        if not initialized:
            if noise is None:
                noise = torch.randn(
                    shape,
                    device=x.device,
                    dtype=torch.float32,
                    generator=torch.Generator(device=x.device).manual_seed(plan.seed),
                )
            src = checked(
                x[0:1].float(),
                plan.source.to(device=x.device, dtype=torch.float32),
            )
            cell_g_5d = plan.cell_schedule.to(device=x.device, dtype=torch.float32)[
                None, None
            ]
            patch_g_flat = plan.patch_schedule.to(
                device=x.device, dtype=torch.float32
            ).flatten()
            locked_cells = cell_g_5d == 0
            locked_patches = patch_g_flat == 0
            if plan._align_mask_3d is not None:
                align_mask_5d = plan._align_mask_3d.to(device=x.device)[None, None]
            pipe._lsp_clean_rows = locked_patches
            mixed = torch.lerp(src, noise, cell_g_5d * sigma)
            anchor_init = (
                src if use_expand or sigma == 0.0 else torch.lerp(src, noise, sigma)
            )
            primed_initial = checked(src, torch.where(locked_cells, anchor_init, mixed))
            target_info.update(
                step=i,
                sigma=sigma,
                delta=float((primed_initial - x[0:1].float()).abs().mean()),
                locked_patches=int(locked_patches.sum()),
                partial_patches=int(((patch_g_flat > 0) & (patch_g_flat < 1)).sum()),
                active_patches=int((patch_g_flat == 1).sum()),
                expand_timesteps=use_expand,
                blend_mode=plan.blend_mode,
                reduce=plan.reduce,
                align_drift=plan.align_drift,
                steps=[],
            )
            initialized = True

        # Ensure BOTH cond and uncond CFG passes at step == start receive the primed input.
        x_out = x
        if i == start:
            x_out = primed_initial.to(device=x.device, dtype=x.dtype).expand_as(x)

        if active_step != i:
            active_step = i
            step_use_expand = use_expand

        t_out = t
        if use_expand:
            patch_times = (patch_g_flat * (sigma * num_train)).to(
                device=x.device, dtype=torch.float32
            )
            patch_times = torch.where(
                locked_patches, torch.zeros_like(patch_times), patch_times
            )
            t_out = patch_times.unsqueeze(0).expand(x.shape[0], seq_len)
            pipe._lsp_expected_times = patch_times
            last_timestep_shape = tuple(t_out.shape)
        else:
            if hasattr(pipe, "_lsp_expected_times"):
                delattr(pipe, "_lsp_expected_times")
            last_timestep_shape = tuple(t.shape) if isinstance(t, torch.Tensor) else ()

        if x_out is x and t_out is t:
            return None
        new_args = list(args)
        new_kwargs = dict(kwargs)
        if has_kw_x:
            new_kwargs["hidden_states"] = x_out
        else:
            new_args[0] = x_out
        if has_kw_t:
            new_kwargs["timestep"] = t_out
        else:
            new_args[1] = t_out
        return tuple(new_args), new_kwargs

    had_instance_step = "step" in getattr(scheduler, "__dict__", {})
    orig_step = scheduler.step

    def stepped(model_output, timestep, sample, *args, **kwargs):
        nonlocal active_step
        if active_step is None:
            return orig_step(model_output, timestep, sample, *args, **kwargs)
        step_now = active_step
        sample_in = sample
        if step_now == start and primed_initial is not None:
            if start > 0:
                reset_unipc_state(scheduler)
            sample_in = primed_initial.to(device=sample.device, dtype=sample.dtype)
            prev_f = sample_in.float()
        else:
            prev_f = sample.float()

        result = orig_step(model_output, timestep, sample_in, *args, **kwargs)
        if scheduler.step_index != step_now + 1:
            raise RuntimeError(
                "unexpected UniPC scheduler step index during Wan scheduled step"
            )
        z_model_next = result[0] if isinstance(result, tuple) else result.prev_sample
        checked(sample, z_model_next)

        next_sigma = float(scheduler.sigmas[step_now + 1].item())
        cur_sigma = float(scheduler.sigmas[step_now].item())
        src_f = src.to(device=z_model_next.device, dtype=torch.float32)
        noise_f = noise.to(device=z_model_next.device, dtype=torch.float32)
        g_dev = cell_g_5d.to(device=z_model_next.device, dtype=torch.float32)
        locked_dev = locked_cells.to(device=z_model_next.device)

        model_f = z_model_next.float()
        z_next_f = torch.where(
            g_dev == 1.0, model_f, prev_f + g_dev * (model_f - prev_f)
        )
        anchor_val_f = (
            src_f
            if step_use_expand or next_sigma == 0.0
            else torch.lerp(src_f, noise_f, next_sigma)
        )

        if plan.align_drift:
            if next_sigma == 0.0:
                draft_ref_f = src_f
            else:
                draft_mix_f = torch.lerp(src_f, noise_f, g_dev * next_sigma)
                draft_ref_f = torch.where(locked_dev, anchor_val_f, draft_mix_f)
            probe_f = torch.where(locked_dev, model_f, z_next_f)
            mask = (
                align_mask_5d.to(device=z_model_next.device)
                if align_mask_5d is not None
                else (locked_dev if locked_dev.any() else None)
            )
            if step_use_expand and mask is not None:
                # Under expand_timesteps=True, locked cells sit at clean t=0 (x=x0),
                # where a flow-matching model predicts v(x0, 0) = -x0 and UniPC steps
                # them to (1 + delta_sigma) * x0 even at zero drift. Never measure
                # affine drift on locked cells; only align when explicit unlocked cells
                # are present in align_mask_5d (matching noise level g * next_sigma).
                mask = mask & ~locked_dev
                if not mask.any():
                    mask = None
            if mask is not None:
                z_next_f = _align_affine_from_probe(
                    z_next_f,
                    probe_f,
                    draft_ref_f,
                    mask=mask,
                    mode=plan.align_mode,
                    strength=plan.align_strength,
                    per_frame=plan.align_per_frame,
                )

        z_next_f = torch.where(locked_dev, anchor_val_f, z_next_f)
        z_next = z_next_f.to(dtype=z_model_next.dtype)
        checked(z_model_next, z_next)

        step_delta = float((z_next.float() - model_f).abs().mean())
        unlocked_dev = ~locked_dev
        unlocked_delta = (
            float(
                (z_next.float() - model_f)
                .abs()
                .masked_select(unlocked_dev)
                .mean()
                .item()
            )
            if unlocked_dev.any()
            else 0.0
        )
        if unlocked_delta > 0.0:
            reset_unipc_state(scheduler)

        locked_diff = (
            float(
                (z_next.float() - anchor_val_f)
                .abs()
                .masked_select(locked_dev)
                .max()
                .item()
            )
            if locked_dev.any()
            else 0.0
        )
        target_info["steps"].append(
            {
                "step": step_now,
                "sigma": cur_sigma,
                "next_sigma": next_sigma,
                "expand_timesteps": step_use_expand,
                "timestep_shape": last_timestep_shape,
                "step_delta": step_delta,
                "unlocked_delta": unlocked_delta,
                "locked_cell_diff": locked_diff,
            }
        )
        active_step = None
        if isinstance(result, tuple):
            return (z_next, *result[1:])
        return type(result)(prev_sample=z_next)

    pipe._lsp_wan_schedule_active = True
    try:
        scheduler.step = stepped
        with transformer.register_forward_pre_hook(
            prepare, with_kwargs=True, prepend=True
        ):
            yield target_info
    finally:
        if had_instance_step:
            scheduler.step = orig_step
        elif "step" in getattr(scheduler, "__dict__", {}):
            del scheduler.step
        for attr in (
            "_lsp_clean_rows",
            "_lsp_expected_times",
            "_lsp_wan_schedule_active",
        ):
            if hasattr(pipe, attr):
                delattr(pipe, attr)


def wan_complete_holes(
    source: torch.Tensor | Sample,
    holes: tuple[int, int] | Sequence[tuple[int, int]],
    *,
    seed: int,
    feather: int = 0,
    strength: float = 1.0,
    spatial_mask: torch.Tensor | None = None,
    blend_mode: Literal["linear", "cosine"] = "linear",
    align_drift: bool = False,
    align_mask: torch.Tensor | None = None,
    align_mode: Literal["mean_std", "mean"] = "mean_std",
    align_strength: float = 1.0,
    align_per_frame: bool = False,
    reduce: Literal["max", "mean"] = "max",
) -> WanSchedulePlan:
    """Build a bidirectional latent-time hole completion plan for Wan."""
    return get_wan_denoiser_adapter().complete_holes(
        source,
        holes,
        seed=seed,
        feather=feather,
        strength=strength,
        spatial_mask=spatial_mask,
        blend_mode=blend_mode,
        align_drift=align_drift,
        align_mask=align_mask,
        align_mode=align_mode,
        align_strength=align_strength,
        align_per_frame=align_per_frame,
        reduce=reduce,
    )


# ---------------------------------------------------------------------------
# AutoencoderKLWan encode / decode with frozen-weight autograd support
# ---------------------------------------------------------------------------


def _wan_vae_stats(
    vae: AutoencoderKLWan, device: torch.device, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor, int]:
    config = getattr(vae, "config", None)
    z_dim = getattr(config, "z_dim", None)
    if type(z_dim) is not int or z_dim <= 0:
        raise ValueError("AutoencoderKLWan config missing positive z_dim")
    raw_mean = getattr(config, "latents_mean", None)
    raw_std = getattr(config, "latents_std", None)
    if raw_mean is None or raw_std is None:
        raise ValueError("AutoencoderKLWan config missing latents_mean/latents_std")
    mean = torch.tensor(raw_mean, device=device, dtype=dtype)
    std = torch.tensor(raw_std, device=device, dtype=dtype)
    if (
        mean.shape != (z_dim,)
        or std.shape != (z_dim,)
        or not torch.isfinite(mean).all()
        or not torch.isfinite(std).all()
        or not (std > 0).all()
    ):
        raise ValueError("invalid AutoencoderKLWan latents_mean/latents_std")
    return mean.view(1, z_dim, 1, 1, 1), std.view(1, z_dim, 1, 1, 1), z_dim


def _vae_device_and_dtype(vae: torch.nn.Module) -> tuple[torch.device, torch.dtype]:
    dev = getattr(vae, "device", None)
    dt = getattr(vae, "dtype", None)
    if not isinstance(dev, torch.device) or not isinstance(dt, torch.dtype):
        for p in vae.parameters():
            return p.device, p.dtype
        return torch.device("cpu"), torch.float32
    return dev, dt


def encode_wan(
    vae: AutoencoderKLWan,
    frames: Sequence[Any] | torch.Tensor,
    *,
    require_grad: bool = False,
) -> torch.Tensor:
    """Encode RGB PIL frames or ``[0, 1]`` 5D BCTHW tensor through frozen ``AutoencoderKLWan``.

    Applies exact ``[-1, 1]`` pixel normalization and ``(z - latents_mean) / latents_std``
    for both 48-channel (Wan 2.2) and 16-channel (Wan 2.1) VAEs.
    """
    if not isinstance(vae, torch.nn.Module) or not callable(
        getattr(vae, "encode", None)
    ):
        raise TypeError("expected an AutoencoderKLWan module")
    want_grad = bool(
        require_grad or (isinstance(frames, torch.Tensor) and frames.requires_grad)
    )
    ensure_vae_onloaded(vae, backward=want_grad)
    vae.eval().requires_grad_(False)
    vae_device, vae_dtype = _vae_device_and_dtype(vae)

    stacked: torch.Tensor | None = None
    if isinstance(frames, torch.Tensor):
        if frames.ndim != 5 or frames.shape[1] != 3:
            raise ValueError(
                f"expected 5D (B, 3, T, H, W) tensor, got shape {tuple(frames.shape)}"
            )
        if frames.dtype == torch.uint8:
            pass
        elif frames.is_floating_point():
            if not torch.isfinite(frames).all():
                raise ValueError("non-finite RGB input tensor")
        else:
            raise ValueError("frames tensor must be uint8 or floating-point RGB")
    else:
        from torchvision.transforms.functional import pil_to_tensor

        frame_list = list(frames)
        if not frame_list:
            raise ValueError("frames must be non-empty")
        size0 = frame_list[0].size
        if any(f.size != size0 for f in frame_list):
            raise ValueError("all PIL frames must have equal size")
        stacked = torch.stack(
            [pil_to_tensor(f.convert("RGB")) for f in frame_list], dim=1
        ).unsqueeze(0)

    outer_ctx = torch.inference_mode(False) if want_grad else torch.no_grad()
    grad_ctx = torch.enable_grad() if want_grad else torch.no_grad()
    with outer_ctx, grad_ctx:
        if isinstance(frames, torch.Tensor):
            if frames.dtype == torch.uint8:
                pixels = frames.to(device=vae_device, dtype=vae_dtype) / 127.5 - 1.0
            else:
                pixels = frames.to(device=vae_device, dtype=vae_dtype) * 2.0 - 1.0
        else:
            pixels = stacked.to(device=vae_device, dtype=vae_dtype) / 127.5 - 1.0
        posterior = vae.encode(pixels).latent_dist
        z = posterior.mode()
        mean, std, _ = _wan_vae_stats(vae, z.device, z.dtype)
        z_norm = (z - mean) / std
    return checked(z_norm, z_norm)


def decode_wan(
    vae: AutoencoderKLWan,
    latents: torch.Tensor | Sample,
    *,
    output_type: Literal["tensor", "pil"] = "tensor",
    enable_grad: bool = False,
):
    """Decode normalized Wan latents through frozen ``AutoencoderKLWan`` to ``[0, 1]`` RGB.

    When ``enable_grad=True`` or ``latents.requires_grad`` is True, preserves the
    differentiable autograd graph back to ``latents`` while keeping all VAE weights
    strictly frozen (``requires_grad=False``, ``eval()``).
    """
    if not isinstance(vae, torch.nn.Module) or not callable(
        getattr(vae, "decode", None)
    ):
        raise TypeError("expected an AutoencoderKLWan module")
    if output_type not in ("tensor", "pil"):
        raise ValueError("output_type must be 'tensor' or 'pil'")

    grid = latents.grid if isinstance(latents, Sample) else latents
    if not isinstance(grid, torch.Tensor) or grid.ndim != 5:
        raise ValueError("expected 5D BCTHW Wan latents or Sample")
    checked(grid, grid)

    want_grad = bool(enable_grad or grid.requires_grad)
    if want_grad and output_type == "pil":
        raise ValueError("enable_grad=True requires output_type='tensor'")

    ensure_vae_onloaded(vae, backward=want_grad)
    vae.eval().requires_grad_(False)
    vae_device, vae_dtype = _vae_device_and_dtype(vae)
    z_dim = getattr(getattr(vae, "config", None), "z_dim", None)
    if type(z_dim) is not int or z_dim <= 0:
        raise ValueError("AutoencoderKLWan config missing positive z_dim")
    if grid.shape[1] != z_dim:
        raise ValueError(
            f"Wan latent channels {grid.shape[1]} do not match VAE z_dim={z_dim}"
        )

    if want_grad:
        with torch.inference_mode(False), torch.enable_grad():
            mean, std, _ = _wan_vae_stats(vae, vae_device, vae_dtype)
            z = grid.to(device=vae_device, dtype=vae_dtype) * std + mean
            decoded = vae.decode(z, return_dict=False)[0]
            if not torch.isfinite(decoded).all():
                raise ValueError("non-finite decoded Wan frames")
            rgb = (decoded.float() + 1.0) * 0.5
        return rgb

    with torch.no_grad():
        mean, std, _ = _wan_vae_stats(vae, vae_device, vae_dtype)
        z = grid.to(device=vae_device, dtype=vae_dtype) * std + mean
        decoded = vae.decode(z, return_dict=False)[0]
        if not torch.isfinite(decoded).all():
            raise ValueError("non-finite decoded Wan frames")
        rgb = ((decoded.float() + 1.0) * 0.5).clamp(0.0, 1.0)
    if output_type == "tensor":
        return rgb
    if rgb.shape[0] != 1:
        raise ValueError("output_type='pil' requires batch size 1")
    from torchvision.transforms.functional import to_pil_image

    return [to_pil_image(frame) for frame in rgb[0].cpu().unbind(1)]


# ---------------------------------------------------------------------------
# Video-only Wan checkpoint pause / fork / resume
# ---------------------------------------------------------------------------


class _WanCheckpointState(Contract):
    schema_id: Literal["lsp.wan-t2v/v1"]
    model: Model
    prompt: str
    negative_prompt: str
    height: int
    width: int
    num_frames: int
    num_inference_steps: int
    guidance_scale: float
    seed: int
    next_step: int
    weights: str
    torch: str
    diffusers: str
    device: str
    expand_timesteps: bool


def _pipe_weights_digest(pipe: Any) -> str:
    from ..offload import hash_parameter

    digest = hashlib.sha256()
    components = getattr(pipe, "components", None)
    if isinstance(components, Mapping):
        items = sorted(components.items())
    else:
        items = [
            (name, getattr(pipe, name, None))
            for name in ("text_encoder", "transformer", "vae")
        ]
    count = 0
    for key, mod in items:
        if isinstance(mod, torch.nn.Module):
            mod.eval().requires_grad_(False)
            for name, param in mod.named_parameters():
                digest.update(f"{key}.{name}:{param.shape}:{param.dtype}".encode())
                hash_parameter(digest, param)
                count += 1
    if not count:
        raise RuntimeError("no Wan model parameters to verify")
    return digest.hexdigest()


def _wan_step_loop(
    pipe: Any,
    *,
    latents: torch.Tensor,
    prompt_embeds: torch.Tensor,
    negative_prompt_embeds: torch.Tensor | None,
    start_step: int,
    stop_step: int,
    num_inference_steps: int,
    guidance_scale: float,
    expand_timesteps: bool,
    callback_on_step_end=None,
) -> torch.Tensor:
    transformer, scheduler = _validate_wan_pipe_core(pipe)
    device = latents.device
    transformer_dtype = transformer.dtype
    do_cfg = guidance_scale > 1.0 and negative_prompt_embeds is not None
    pipe._guidance_scale = guidance_scale

    scheduler.set_timesteps(num_inference_steps, device=device)
    timesteps = scheduler.timesteps
    scheduler.set_begin_index(start_step)
    if start_step > 0:
        reset_unipc_state(scheduler)

    seq_len = latents.shape[2] * (latents.shape[3] // 2) * (latents.shape[4] // 2)
    mask = torch.ones((1, seq_len), dtype=torch.float32, device=device)

    try:
        for i in range(start_step, stop_step):
            t = timesteps[i]
            pipe._current_timestep = t
            latent_model_input = latents.to(transformer_dtype)
            if expand_timesteps:
                timestep = (mask * t).expand(latents.shape[0], -1)
            else:
                timestep = t.expand(latents.shape[0])
            ctx_kwargs = {
                "step_index": i,
                "timestep": t,
                "sigma": float(scheduler.sigmas[i].item()),
                "num_inference_steps": num_inference_steps,
            }
            with transformer.cache_context("cond", **ctx_kwargs):
                noise_pred = transformer(
                    hidden_states=latent_model_input,
                    timestep=timestep,
                    encoder_hidden_states=prompt_embeds.to(
                        device=device, dtype=transformer_dtype
                    ),
                    return_dict=False,
                )[0]
            if do_cfg:
                with transformer.cache_context("uncond", **ctx_kwargs):
                    noise_uncond = transformer(
                        hidden_states=latent_model_input,
                        timestep=timestep,
                        encoder_hidden_states=negative_prompt_embeds.to(
                            device=device, dtype=transformer_dtype
                        ),
                        return_dict=False,
                    )[0]
                noise_pred = noise_uncond + guidance_scale * (noise_pred - noise_uncond)

            latents = scheduler.step(noise_pred, t, latents, return_dict=False)[0]
            if callback_on_step_end is not None:
                outputs = callback_on_step_end(pipe, i, t, {"latents": latents})
                if isinstance(outputs, Mapping) and "latents" in outputs:
                    new_latents = outputs["latents"]
                    delta = float((new_latents.float() - latents.float()).abs().mean())
                    latents = new_latents
                    if delta > 0.0:
                        reset_unipc_state(scheduler)
    finally:
        pipe._current_timestep = None
    return latents


def pause_wan(
    pipe: Any,
    path: str | Path,
    *,
    prompt: str,
    negative_prompt: str = "",
    height: int,
    width: int,
    num_frames: int,
    num_inference_steps: int,
    after_step: int,
    guidance_scale: float = 5.0,
    seed: int = 0,
    max_sequence_length: int = 512,
    model: Model | None = None,
    prompt_embeds: torch.Tensor | None = None,
    negative_prompt_embeds: torch.Tensor | None = None,
) -> str:
    """Run Wan denoising through ``after_step``, save a verified video-only checkpoint, return SHA-256."""
    transformer, _ = _validate_wan_pipe_core(pipe)
    if (
        type(after_step) is not int
        or type(num_inference_steps) is not int
        or not 0 <= after_step < num_inference_steps - 1
    ):
        raise ValueError("checkpoint must leave at least one remaining denoising step")
    dest = Path(path)
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)

    resolved_model = (
        model
        or getattr(pipe, "_lsp_model", None)
        or wan22_model(frames=num_frames, exact=True)
    )
    device = (
        getattr(pipe, "_execution_device", None)
        or next(transformer.parameters()).device
    )
    do_cfg = guidance_scale > 1.0
    expand_timesteps = bool(
        getattr(getattr(pipe, "config", None), "expand_timesteps", False)
    )

    with torch.no_grad():
        if prompt_embeds is None:
            prompt_embeds, negative_prompt_embeds = pipe.encode_prompt(
                prompt=prompt,
                negative_prompt=negative_prompt,
                do_classifier_free_guidance=do_cfg,
                max_sequence_length=max_sequence_length,
                device=device,
            )
        elif do_cfg and negative_prompt_embeds is None:
            raise ValueError(
                "negative_prompt_embeds required when guidance_scale > 1 and prompt_embeds is provided"
            )

        gen = torch.Generator(device=device).manual_seed(seed)
        latents = pipe.prepare_latents(
            batch_size=1,
            num_channels_latents=transformer.config.in_channels,
            height=height,
            width=width,
            num_frames=num_frames,
            dtype=torch.float32,
            device=device,
            generator=gen,
        )
        latents = _wan_step_loop(
            pipe,
            latents=latents,
            prompt_embeds=prompt_embeds,
            negative_prompt_embeds=negative_prompt_embeds,
            start_step=0,
            stop_step=after_step + 1,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            expand_timesteps=expand_timesteps,
        )

    state = _WanCheckpointState(
        schema_id="lsp.wan-t2v/v1",
        model=resolved_model,
        prompt=prompt,
        negative_prompt=negative_prompt,
        height=height,
        width=width,
        num_frames=num_frames,
        num_inference_steps=num_inference_steps,
        guidance_scale=float(guidance_scale),
        seed=seed,
        next_step=after_step + 1,
        weights=_pipe_weights_digest(pipe),
        torch=version("torch"),
        diffusers=version("diffusers"),
        device=torch.device(device).type,
        expand_timesteps=expand_timesteps,
    )
    payload: dict[str, torch.Tensor] = {
        "latents": latents.detach().to("cpu", dtype=torch.float32).contiguous(),
        "prompt_embeds": prompt_embeds.detach().cpu().contiguous(),
        "contract": torch.frombuffer(
            bytearray(state.model_dump_json(), "utf8"), dtype=torch.uint8
        ),
    }
    if negative_prompt_embeds is not None:
        payload["negative_prompt_embeds"] = (
            negative_prompt_embeds.detach().cpu().contiguous()
        )
    return write_private_exclusive(dest, save_safetensors(payload))


def _load_wan_checkpoint(
    path: str | Path, *, expected_digest: str
) -> tuple[_WanCheckpointState, dict[str, torch.Tensor]]:
    raw = read_regular_bytes(path)
    if (
        not isinstance(expected_digest, str)
        or hashlib.sha256(raw).hexdigest() != expected_digest
    ):
        raise ValueError("untrusted Wan checkpoint digest")
    tensors = load_safetensors(raw)
    contract = tensors.pop("contract", None)
    if contract is None or contract.dtype != torch.uint8 or contract.ndim != 1:
        raise ValueError("invalid Wan checkpoint contract")
    state = _WanCheckpointState.model_validate_json(bytes(contract.tolist()))
    if state.torch != version("torch") or state.diffusers != version("diffusers"):
        raise ValueError(
            "Wan checkpoint requires matching torch and diffusers versions"
        )
    if "latents" not in tensors or "prompt_embeds" not in tensors:
        raise ValueError("incomplete Wan checkpoint payload")
    checked(tensors["latents"], tensors["latents"])
    checked(tensors["prompt_embeds"], tensors["prompt_embeds"])
    return state, tensors


def fork_wan_checkpoint(
    path: str | Path,
    dest: str | Path,
    *,
    expected_digest: str,
    edit_latents=None,
) -> str:
    """Branch a verified Wan video checkpoint into ``dest`` with optional latent edit."""
    state, tensors = _load_wan_checkpoint(path, expected_digest=expected_digest)
    dest_path = Path(dest)
    if dest_path.exists() or dest_path.is_symlink():
        raise FileExistsError(dest_path)
    latents = tensors["latents"]
    if edit_latents is not None:
        if callable(edit_latents):
            updated = edit_latents(latents.clone())
        elif isinstance(edit_latents, torch.Tensor):
            updated = edit_latents
        else:
            raise TypeError("edit_latents must be a tensor or callable")
        checked(latents, updated)
        latents = updated.detach().to("cpu", dtype=latents.dtype).contiguous()
    payload = {
        "latents": latents.contiguous(),
        "prompt_embeds": tensors["prompt_embeds"].detach().cpu().contiguous(),
        "contract": torch.frombuffer(
            bytearray(state.model_dump_json(), "utf8"), dtype=torch.uint8
        ),
    }
    if "negative_prompt_embeds" in tensors:
        payload["negative_prompt_embeds"] = (
            tensors["negative_prompt_embeds"].detach().cpu().contiguous()
        )
    return write_private_exclusive(dest_path, save_safetensors(payload))


def resume_wan(
    pipe: Any,
    path: str | Path,
    *,
    expected_digest: str,
    output_type: Literal["latent", "tensor", "pil"] = "latent",
    callback_on_step_end=None,
):
    """Resume a verified Wan checkpoint through remaining steps and optional VAE decode."""
    transformer, _ = _validate_wan_pipe_core(pipe)
    state, tensors = _load_wan_checkpoint(path, expected_digest=expected_digest)
    if _pipe_weights_digest(pipe) != state.weights:
        raise ValueError("Wan checkpoint weights differ from live pipeline")
    device = (
        getattr(pipe, "_execution_device", None)
        or next(transformer.parameters()).device
    )
    if torch.device(device).type != state.device:
        raise ValueError("Wan checkpoint device differs from live pipeline")

    with torch.no_grad():
        latents = _wan_step_loop(
            pipe,
            latents=tensors["latents"].to(device=device, dtype=torch.float32),
            prompt_embeds=tensors["prompt_embeds"].to(device=device),
            negative_prompt_embeds=(
                tensors["negative_prompt_embeds"].to(device=device)
                if "negative_prompt_embeds" in tensors
                else None
            ),
            start_step=state.next_step,
            stop_step=state.num_inference_steps,
            num_inference_steps=state.num_inference_steps,
            guidance_scale=state.guidance_scale,
            expand_timesteps=state.expand_timesteps,
            callback_on_step_end=callback_on_step_end,
        )
    if output_type == "latent":
        return latents
    return decode_wan(pipe.vae, latents, output_type=output_type)


# ---------------------------------------------------------------------------
# WanSteerAttnProcessor & WanAttentionAdapter (attn1 self + attn2 cross)
# ---------------------------------------------------------------------------


def _wan_apply_rotary_emb(
    hidden_states: torch.Tensor,
    freqs_cos: torch.Tensor,
    freqs_sin: torch.Tensor,
) -> torch.Tensor:
    """Bit-exact Diffusers 0.44 ``WanAttnProcessor`` 3D RoPE rotation."""
    x1, x2 = hidden_states.unflatten(-1, (-1, 2)).unbind(-1)
    cos = freqs_cos[..., 0::2]
    sin = freqs_sin[..., 1::2]
    out = torch.empty_like(hidden_states)
    out[..., 0::2] = x1 * cos - x2 * sin
    out[..., 1::2] = x1 * sin + x2 * cos
    return out.type_as(hidden_states)


def _project_wan_q(attn: WanAttention, hidden_states: torch.Tensor) -> torch.Tensor:
    if attn.fused_projections and not attn.is_cross_attention:
        q, _, _ = attn.to_qkv(hidden_states).chunk(3, dim=-1)
        return q
    return attn.to_q(hidden_states)


def _project_wan_kv(
    attn: WanAttention,
    hidden_states: torch.Tensor,
    encoder_hidden_states: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if encoder_hidden_states is None:
        encoder_hidden_states = hidden_states
    if attn.fused_projections:
        if not attn.is_cross_attention:
            _, key, value = attn.to_qkv(hidden_states).chunk(3, dim=-1)
            return key, value
        key, value = attn.to_kv(encoder_hidden_states).chunk(2, dim=-1)
        return key, value
    return attn.to_k(encoder_hidden_states), attn.to_v(encoder_hidden_states)


def _unwrap_native_wan_processor(processor: Any) -> WanAttnProcessor:
    root = processor
    while isinstance(root, WanSteerAttnProcessor):
        root = root._base
    if type(root) is not WanAttnProcessor:
        raise ValueError("expected a native Diffusers WanAttnProcessor")
    return root


class WanSteerAttnProcessor:
    """Diffusers 0.44 ``WanAttnProcessor`` wrapper supporting scoped self/cross steering.

    Delegates directly to the wrapped ``WanAttnProcessor`` (or outer
    ``WanSteerAttnProcessor`` chain) on neutral passes (outside ``[start, stop)``,
    below ``min_sigma``, or on the unconditional CFG pass for ``attn2``) for bit-exact
    parity with Diffusers 0.44.
    """

    def __init__(
        self,
        base_processor: WanAttnProcessor | WanSteerAttnProcessor,
        steer_fn=None,
    ) -> None:
        root = _unwrap_native_wan_processor(base_processor)
        self._base = base_processor
        self._root = root
        self._steer_fn = steer_fn
        self._attention_backend = root._attention_backend
        self._parallel_config = root._parallel_config

    def __call__(
        self,
        attn: WanAttention,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if self._steer_fn is None:
            return self._base(
                attn,
                hidden_states,
                encoder_hidden_states,
                attention_mask,
                rotary_emb,
            )

        directive = self._steer_fn(
            attn,
            hidden_states,
            encoder_hidden_states,
            attention_mask,
            rotary_emb,
        )
        if directive is None:
            return self._base(
                attn,
                hidden_states,
                encoder_hidden_states,
                attention_mask,
                rotary_emb,
            )

        kind = directive["kind"]
        if kind == "mask":
            return self._base(
                attn,
                hidden_states,
                encoder_hidden_states,
                directive["attn_mask"],
                rotary_emb,
            )

        # Compute baseline output first so unselected query rows (and any unconditional
        # batch items under batched CFG) remain bit-for-bit identical to WanAttnProcessor.
        base_out = self._base(
            attn,
            hidden_states,
            encoder_hidden_states,
            attention_mask,
            rotary_emb,
        )
        active_rows: torch.Tensor = directive["active_rows"]
        if active_rows.numel() == 0:
            return base_out

        batch_idx: int | None = directive.get("batch_idx")
        if batch_idx is not None:
            hs_work = hidden_states[batch_idx : batch_idx + 1]
            enc_work = (
                encoder_hidden_states[batch_idx : batch_idx + 1]
                if encoder_hidden_states is not None
                else None
            )
            rot_work = (
                (
                    rotary_emb[0][batch_idx : batch_idx + 1]
                    if rotary_emb[0].shape[0] > 1
                    else rotary_emb[0],
                    rotary_emb[1][batch_idx : batch_idx + 1]
                    if rotary_emb[1].shape[0] > 1
                    else rotary_emb[1],
                )
                if rotary_emb is not None
                else None
            )
        else:
            hs_work = hidden_states
            enc_work = encoder_hidden_states
            rot_work = rotary_emb

        encoder_hidden_states_img = None
        if (
            attn.add_k_proj is not None
            or getattr(attn, "to_added_kv", None) is not None
        ) and enc_work is not None:
            image_context_length = enc_work.shape[1] - 512
            encoder_hidden_states_img = enc_work[:, :image_context_length]
            enc_work = enc_work[:, image_context_length:]

        key, value = _project_wan_kv(attn, hs_work, enc_work)
        key = attn.norm_k(key)
        key = key.unflatten(2, (attn.heads, -1))
        value = value.unflatten(2, (attn.heads, -1))
        if rot_work is not None:
            key = _wan_apply_rotary_emb(key, *rot_work)

        key_img = value_img = None
        if encoder_hidden_states_img is not None:
            key_img, value_img = _get_added_kv_projections(
                attn, encoder_hidden_states_img
            )
            key_img = attn.norm_added_k(key_img).unflatten(2, (attn.heads, -1))
            value_img = value_img.unflatten(2, (attn.heads, -1))

        if kind == "duplicate_kv":
            phrase_idx = directive["key_indices"].to(device=key.device)
            extra = int(directive["extra_copies"])
            key_use = torch.cat(
                (key, key.index_select(1, phrase_idx).repeat(1, extra, 1, 1)), dim=1
            )
            value_use = torch.cat(
                (value, value.index_select(1, phrase_idx).repeat(1, extra, 1, 1)),
                dim=1,
            )
        else:
            key_use, value_use = key, value

        k_len = key_use.shape[1]
        num_rows = int(active_rows.numel())
        out_work = (
            base_out[batch_idx : batch_idx + 1].clone()
            if batch_idx is not None
            else base_out.clone()
        )
        bias_builder = directive.get("bias_builder")

        for offset in range(0, num_rows, _WAN_QUERY_CHUNK_SIZE):
            end = min(offset + _WAN_QUERY_CHUNK_SIZE, num_rows)
            chunk = active_rows[offset:end]
            hs_chunk = hs_work.index_select(1, chunk)
            query = _project_wan_q(attn, hs_chunk)
            query = attn.norm_q(query).unflatten(2, (attn.heads, -1))
            if rot_work is not None:
                cos_c = rot_work[0].index_select(1, chunk)
                sin_c = rot_work[1].index_select(1, chunk)
                query = _wan_apply_rotary_emb(query, cos_c, sin_c)

            chunk_mask = (
                bias_builder(offset, end, k_len, query.device, query.dtype)
                if bias_builder is not None
                else None
            )
            guided = dispatch_attention_fn(
                query,
                key_use,
                value_use,
                attn_mask=chunk_mask,
                dropout_p=0.0,
                is_causal=False,
                backend=self._attention_backend,
                parallel_config=None,
            )
            guided = guided.flatten(2, 3).type_as(query)

            if key_img is not None and value_img is not None:
                guided_img = dispatch_attention_fn(
                    query,
                    key_img,
                    value_img,
                    attn_mask=None,
                    dropout_p=0.0,
                    is_causal=False,
                    backend=self._attention_backend,
                    parallel_config=None,
                )
                guided = guided + guided_img.flatten(2, 3).type_as(query)

            guided = attn.to_out[0](guided)
            guided = attn.to_out[1](guided)
            out_work.index_copy_(1, chunk, guided)

        if batch_idx is not None:
            result = base_out.clone()
            result[batch_idx : batch_idx + 1] = out_work
            return result
        return out_work


class _WanCacheContextHook(ModelHook):
    """Stateful Diffusers hook capturing ``cache_context('cond'|'uncond')`` cleanly."""

    _is_stateful = True

    def __init__(self) -> None:
        super().__init__()
        self._state = StateManager(lambda: None)

    def reset_state(self, module: torch.nn.Module) -> torch.nn.Module:
        self._state.reset()
        return module

    @property
    def context_name(self) -> str | None:
        ctx = self._state._context
        return getattr(ctx, "name", None) if ctx is not None else None


@contextmanager
def _install_cache_context_observer(transformer: WanTransformer3DModel):
    had_registry = hasattr(transformer, "_diffusers_hook")
    registry = HookRegistry.check_if_exists_or_initialize(transformer)
    hook = _WanCacheContextHook()
    name = f"_lsp_wan_cfg_ctx_{id(hook)}"
    registry.register_hook(hook, name)
    try:
        yield hook
    finally:
        registry.remove_hook(name, recurse=False)
        if (
            not had_registry
            and not getattr(registry, "hooks", None)
            and not getattr(registry, "_hook_order", None)
            and hasattr(transformer, "_diffusers_hook")
        ):
            delattr(transformer, "_diffusers_hook")


@contextmanager
def _install_wan_processors(attn_modules: Mapping[WanAttention, int], steer_fn):
    originals: list[tuple[WanAttention, Any]] = []
    try:
        for attn in attn_modules:
            orig = attn.processor
            root = _unwrap_native_wan_processor(orig)
            if root._parallel_config is not None:
                raise ValueError("unsupported parallel WanAttnProcessor")
            active_backend = (
                root._attention_backend
                or _AttentionBackendRegistry.get_active_backend()[0]
            )
            if active_backend != "native":
                raise ValueError(
                    f"unsupported Wan attention backend {active_backend!r}; expected 'native'"
                )
            wrapped = WanSteerAttnProcessor(orig, steer_fn=steer_fn)
            attn.processor = wrapped
            originals.append((attn, orig))
        yield
    finally:
        for attn, orig in reversed(originals):
            attn.processor = orig


def _claim_wan_attention_slots(
    hooks: ExitStack,
    pipe: Any,
    expected: set[tuple[str, int, int]],
    *,
    cond_only: bool = False,
):
    if not hasattr(pipe, "_lsp_attention_events"):
        pipe._lsp_attention_events = []
        pipe._lsp_attention_slots = set()
        pipe._lsp_attention_cond_only_slots = set()
        hooks.callback(delattr, pipe, "_lsp_attention_events")
        hooks.callback(delattr, pipe, "_lsp_attention_slots")
        hooks.callback(delattr, pipe, "_lsp_attention_cond_only_slots")
    elif not hasattr(pipe, "_lsp_attention_cond_only_slots"):
        pipe._lsp_attention_cond_only_slots = set()
        hooks.callback(delattr, pipe, "_lsp_attention_cond_only_slots")
    active = getattr(pipe, "_lsp_attention_slots", None)
    if active is None or active & expected:
        raise RuntimeError("attention context already active for this step and layer")
    active.update(expected)
    hooks.callback(active.difference_update, expected)
    cond_slots = getattr(pipe, "_lsp_attention_cond_only_slots", None)
    if cond_only and cond_slots is not None:
        cond_slots.update(expected)
        hooks.callback(cond_slots.difference_update, expected)
    return pipe._lsp_attention_events, active


def _validate_wan_layers_and_steps(
    pipe: Any, layers: Sequence[int], start: int, stop: int
) -> tuple[WanTransformer3DModel, Any, tuple[int, ...], torch.dtype, Any]:
    model, scheduler = _validate_wan_pipe_core(pipe)
    layers_t = tuple(layers)
    if (
        not layers_t
        or any(type(i) is not int or not 0 <= i < len(model.blocks) for i in layers_t)
        or len(set(layers_t)) != len(layers_t)
    ):
        raise ValueError("select distinct Wan block indices")
    if type(start) is not int or type(stop) is not int or not 0 <= start < stop <= 50:
        raise ValueError("invalid step interval")
    attn1 = model.blocks[layers_t[0]].attn1
    proj = (
        attn1.to_qkv
        if getattr(attn1, "fused_projections", False)
        and not getattr(attn1, "is_cross_attention", False)
        and hasattr(attn1, "to_qkv")
        else attn1.to_q
    )
    attn_dtype = proj.weight.dtype
    return model, scheduler, layers_t, attn_dtype, torch.finfo(attn_dtype)


def _validate_wan_timestep(
    pipe: Any,
    scheduler: Any,
    step: int,
    stop: int,
    t: torch.Tensor,
    batch_size: int,
    seq_len: int,
) -> float:
    if (
        scheduler.timesteps is None
        or scheduler.sigmas is None
        or stop > len(scheduler.timesteps)
        or step >= len(scheduler.timesteps)
        or step >= len(scheduler.sigmas)
    ):
        raise ValueError("unexpected Wan timestep or interval")
    expected_times = getattr(pipe, "_lsp_expected_times", None)
    if expected_times is not None:
        if t.ndim != 2 or t.shape != (batch_size, seq_len):
            raise ValueError("unexpected Wan per-patch timestep shape")
        exp = expected_times.to(device=t.device, dtype=t.dtype)
        if not torch.equal(t[0], exp):
            raise ValueError("unexpected Wan scheduled per-patch timesteps")
    elif t.ndim == 1:
        expected_t = scheduler.timesteps[step].to(device=t.device, dtype=t.dtype)
        if t.shape != (batch_size,) or not torch.equal(
            t, expected_t.expand(batch_size)
        ):
            raise ValueError("unexpected Wan timestep or interval")
    elif t.ndim == 2:
        if t.shape != (batch_size, seq_len):
            raise ValueError("unexpected Wan 2D timestep shape")
        t_step = float(scheduler.timesteps[step].item())
        t_f = t.detach().float()
        if (t_f < -1e-3).any() or (t_f > t_step + 1.0).any():
            raise ValueError("unexpected Wan 2D timestep values")
    else:
        raise ValueError("unexpected Wan timestep rank")
    return float(scheduler.sigmas[step].item())


def _wan_phrase_tokens(
    tokenizer: Any, prompt: str, phrase: str
) -> tuple[list[int], torch.Tensor]:
    if not isinstance(prompt, str) or not isinstance(phrase, str) or not phrase.strip():
        raise ValueError("expected a prompt and a nonempty phrase")
    cleaned_prompt = prompt_clean(prompt)
    cleaned_phrase = prompt_clean(phrase)
    if not cleaned_prompt or not cleaned_phrase:
        raise ValueError("expected a prompt and a nonempty phrase")
    left = cleaned_prompt.find(cleaned_phrase)
    if left < 0 or cleaned_prompt.find(cleaned_phrase, left + 1) != -1:
        raise ValueError("phrase must occur exactly once in the prompt")
    right = left + len(cleaned_phrase)

    try:
        encoded = tokenizer(
            cleaned_prompt,
            add_special_tokens=True,
            return_offsets_mapping=True,
        )
        offsets = encoded.get("offset_mapping")
    except (NotImplementedError, TypeError):
        encoded = tokenizer(cleaned_prompt, add_special_tokens=True)
        offsets = None

    input_ids = list(encoded["input_ids"])
    if offsets is not None:
        indices = [
            i for i, (a, b) in enumerate(offsets) if b > a and a < right and b > left
        ]
        if (
            not indices
            or cleaned_prompt[offsets[indices[0]][0] : offsets[indices[-1]][1]].strip()
            != cleaned_phrase.strip()
        ):
            raise ValueError("phrase must span complete prompt tokens")
        return input_ids, torch.tensor(indices, dtype=torch.long)

    # Slow SentencePiece fallback: align via prefix/phrase tokenization.
    no_special = list(tokenizer(cleaned_prompt, add_special_tokens=False)["input_ids"])
    prefix_ids = (
        list(tokenizer(cleaned_prompt[:left], add_special_tokens=False)["input_ids"])
        if left > 0
        else []
    )
    upto_ids = list(
        tokenizer(cleaned_prompt[:right], add_special_tokens=False)["input_ids"]
    )
    if (
        no_special[: len(prefix_ids)] != prefix_ids
        or no_special[: len(upto_ids)] != upto_ids
        or len(upto_ids) <= len(prefix_ids)
    ):
        raise ValueError("phrase must span complete prompt tokens")
    indices = list(range(len(prefix_ids), len(upto_ids)))
    return input_ids, torch.tensor(indices, dtype=torch.long)


def _wan_interp_uniform(pts, frames: int) -> torch.Tensor:
    n = len(pts)
    if n == 1:
        return torch.tensor([pts[0]] * frames, dtype=torch.float64)
    if n == frames:
        return torch.tensor(pts, dtype=torch.float64)
    out = []
    for frame in range(frames):
        pos = (frame / max(frames - 1, 1)) * (n - 1)
        lo = math.floor(pos)
        hi = min(lo + 1, n - 1)
        frac = pos - lo
        x = (1.0 - frac) * pts[lo][0] + frac * pts[hi][0]
        y = (1.0 - frac) * pts[lo][1] + frac * pts[hi][1]
        out.append((x, y))
    return torch.tensor(out, dtype=torch.float64)


def _wan_interp_timed(ts, pts, *, any_float_t: bool, frames: int) -> torch.Tensor:
    if len(ts) != len(pts) or not ts:
        raise ValueError("timed trajectory must be nonempty")
    for idx, ti in enumerate(ts):
        if not _is_real_number(ti) or ti < 0.0:
            raise ValueError("trajectory timestamps must be finite and non-negative")
        if idx > 0 and ti <= ts[idx - 1]:
            raise ValueError("trajectory timestamps must be strictly increasing")
    if all(ti <= 1.0 for ti in ts) and any_float_t:
        t_targets = [float(ti) for ti in ts]
        query_times = [frame / max(frames - 1, 1) for frame in range(frames)]
    else:
        if any(ti > frames - 1 for ti in ts):
            raise ValueError("trajectory frame timestamps exceed latent frame count")
        t_targets = [float(ti) for ti in ts]
        query_times = [float(frame) for frame in range(frames)]
    out = []
    seg = 0
    for q_t in query_times:
        if len(t_targets) == 1 or q_t <= t_targets[0]:
            out.append(pts[0])
        elif q_t >= t_targets[-1]:
            out.append(pts[-1])
        else:
            while seg + 1 < len(t_targets) and t_targets[seg + 1] < q_t:
                seg += 1
            t0, t1 = t_targets[seg], t_targets[seg + 1]
            frac = (q_t - t0) / (t1 - t0)
            x = (1.0 - frac) * pts[seg][0] + frac * pts[seg + 1][0]
            y = (1.0 - frac) * pts[seg][1] + frac * pts[seg + 1][1]
            out.append((x, y))
    return torch.tensor(out, dtype=torch.float64)


def _wan_resolve_path(parsed_path, grid_shape, *, coord_space: str = "normalized"):
    from ..h3_attention import _as_xy_pair

    frames, height, width = grid_shape
    kind = parsed_path[0]
    if kind == "callable":
        fn = parsed_path[1]
        xs, ys, any_float = [], [], False
        for frame in range(frames):
            x, y, is_float = _as_xy_pair(fn(frame))
            xs.append(x)
            ys.append(y)
            any_float = any_float or is_float
        pts = _scale_xy_points(
            xs,
            ys,
            any_float=any_float,
            height=height,
            width=width,
            coord_space=coord_space,
        )
        return torch.tensor(pts, dtype=torch.float64)
    if kind == "uniform":
        _, xs, ys, any_float = parsed_path
        pts = _scale_xy_points(
            xs,
            ys,
            any_float=any_float,
            height=height,
            width=width,
            coord_space=coord_space,
        )
        return _wan_interp_uniform(pts, frames)
    _, ts, xs, ys, any_float_t, any_float_xy = parsed_path
    pts = _scale_xy_points(
        xs,
        ys,
        any_float=any_float_xy,
        height=height,
        width=width,
        coord_space=coord_space,
    )
    return _wan_interp_timed(ts, pts, any_float_t=any_float_t, frames=frames)


def _compile_wan_trajectory_plan(
    group_specs,
    grid_shape: tuple[int, int, int],
    *,
    history: int,
    sigma_patch: float,
    attn_dtype: torch.dtype,
    limits,
    coord_space: str = "normalized",
) -> dict[str, Any]:
    frames, height, width = grid_shape
    if history >= frames:
        raise ValueError(
            f"history must select 1 to {_WAN_MAX_HISTORY} latent frames and leave a target"
        )
    frame_size = height * width
    target_frames = frames - history
    ys = torch.arange(height, dtype=torch.float64).view(1, height, 1)
    xs = torch.arange(width, dtype=torch.float64).view(1, 1, width)
    key_coord_groups = []
    key_indices = []
    raw_biases = []
    for coords, spatial_shape, parsed_path, raw_strength in group_specs:
        if spatial_shape is not None and spatial_shape != (height, width):
            raise ValueError("keys mask spatial shape does not match Wan patch grid")
        if any(y >= height or x >= width for _, y, x in coords):
            raise ValueError("key coordinates exceed the Wan patch grid")
        traj = _wan_resolve_path(parsed_path, grid_shape, coord_space=coord_space)
        strengths = _resolve_strength(
            raw_strength, frames=frames, history=history, limits=limits
        )
        tx = traj[history:, 0].view(target_frames, 1, 1)
        ty = traj[history:, 1].view(target_frames, 1, 1)
        scaled_d2 = ((xs - tx) / sigma_patch) ** 2 + ((ys - ty) / sigma_patch) ** 2
        gauss = strengths.view(target_frames, 1, 1) * torch.exp(-0.5 * scaled_d2)
        raw_biases.append(gauss.reshape(-1).to(dtype=attn_dtype))
        key_coord_groups.append(coords)
        key_indices.append(
            torch.tensor(
                [t * frame_size + y * width + x for t, y, x in coords],
                dtype=torch.long,
            )
        )
    any_nonzero = torch.stack([b > 0 for b in raw_biases]).any(0)
    if not any_nonzero.any():
        raise ValueError("trajectory attention produces no nonzero query bias")
    active_local = any_nonzero.nonzero(as_tuple=True)[0]
    active_rows = active_local + history * frame_size
    active_biases = [b[active_local] for b in raw_biases]
    return {
        "grid_shape": grid_shape,
        "key_coord_groups": key_coord_groups,
        "key_indices": key_indices,
        "active_rows": active_rows,
        "active_biases": active_biases,
        "full_max_bias": _max_group_bias(key_coord_groups, active_biases),
    }


def _classify_cfg_pass(
    *,
    ctx_name: str | None,
    enc: torch.Tensor | None,
    cond_prefix: torch.Tensor | None,
    uncond_prefix: torch.Tensor | None,
    do_cfg: bool,
    pass_idx: int,
) -> tuple[bool, int | None]:
    """Return ``(should_steer, batch_idx)`` strictly gating cross-attention to conditional passes."""
    if ctx_name == "uncond":
        return False, None
    if ctx_name == "cond":
        return True, None

    if enc is not None and enc.ndim == 3 and enc.shape[0] == 2:
        # Batched CFG (B=2): locate the conditional batch element only.
        if cond_prefix is not None:
            p_len = cond_prefix.shape[0]
            if enc.shape[1] >= p_len:
                ref_c = cond_prefix.to(dtype=enc.dtype)
                m0 = torch.equal(enc[0, :p_len].detach().cpu(), ref_c)
                m1 = torch.equal(enc[1, :p_len].detach().cpu(), ref_c)
                if m0 and not m1:
                    return True, 0
                if m1 and not m0:
                    return True, 1
        if ctx_name == "uncond_first":
            return True, 1
        raise ValueError(
            "ambiguous batched Wan CFG pass: cannot distinguish conditional from unconditional embeddings"
        )

    if enc is not None and cond_prefix is not None and enc.shape[0] == 1:
        p_len = cond_prefix.shape[0]
        if enc.shape[1] >= p_len:
            enc_cpu = enc[0, :p_len].detach().cpu()
            matches_cond = torch.equal(enc_cpu, cond_prefix.to(dtype=enc.dtype))
            matches_uncond = (
                uncond_prefix is not None
                and enc.shape[1] >= uncond_prefix.shape[0]
                and torch.equal(
                    enc[0, : uncond_prefix.shape[0]].detach().cpu(),
                    uncond_prefix.to(dtype=enc.dtype),
                )
            )
            if matches_uncond and not matches_cond:
                return False, None
            if matches_cond and not matches_uncond:
                return True, None

    if do_cfg:
        return pass_idx == 0, None
    return True, None


_WAN_ATTENTION_CAPABILITIES = AttentionCapabilities(
    temporal_self_attention=True,
    text_cross_attention=True,
    trajectory_attention=True,
    spatial_mask_isolation=False,
    max_layers=40,
    max_history=_WAN_MAX_HISTORY,
    supports_cfg_passes=True,
)


class WanAttentionAdapter:
    """Wan 2.2 / Wan 2.1 implementation of the ``specs.AttentionAdapter`` plugin protocol."""

    @property
    def capabilities(self) -> AttentionCapabilities:
        return _WAN_ATTENTION_CAPABILITIES

    def matches_pipe(self, pipe: Any) -> bool:
        model = getattr(pipe, "transformer", None)
        if type(model) is not WanTransformer3DModel:
            return False
        if getattr(pipe, "transformer_2", None) is not None:
            return False
        scheduler = getattr(pipe, "scheduler", None)
        if scheduler is not None and type(scheduler) is not UniPCMultistepScheduler:
            return False
        tagged = getattr(pipe, "_lsp_model", None)
        if tagged is not None:
            if not _is_pinned_wan_model(tagged):
                return False
            codec = WAN22_TI2V_CODEC if is_wan22(tagged) else get_codec(tagged)
            if getattr(model.config, "in_channels", None) != codec.latent_channels:
                return False
        return True

    def transformer_blocks(self, pipe: Any) -> Sequence[torch.nn.Module]:
        model = getattr(pipe, "transformer", None)
        if type(model) is not WanTransformer3DModel:
            raise ValueError("expected a WanTransformer3DModel")
        return model.blocks

    def prepare_step(
        self,
        pipe: Any,
        step: int,
        timestep: Any,
        hidden_states: torch.Tensor,
    ) -> PreparedStep:
        if type(step) is not int or step < 0:
            raise ValueError("step must be a non-negative integer")
        clock = get_wan_denoiser_adapter().step_clock(pipe, step, timestep)
        passes = 2 if getattr(pipe, "do_classifier_free_guidance", False) else 1
        return PreparedStep(
            step=step,
            sigma=clock.sigma,
            active=True,
            passes_per_step=passes,
            payload={
                "shape": tuple(hidden_states.shape)
                if isinstance(hidden_states, torch.Tensor)
                else None,
                "timestep": clock.timestep,
            },
        )

    @contextmanager
    def temporal_attention(
        self,
        pipe: Any,
        *,
        layers: Sequence[int],
        start: int,
        stop: int,
        mask: torch.Tensor,
        bias: float,
        history: int = 1,
    ):
        """Boost masked later queries toward masked reference keys in ``blocks[i].attn1``."""
        model, scheduler, layers_t, _attn_dtype, limits = (
            _validate_wan_layers_and_steps(pipe, layers, start, stop)
        )
        if type(bias) not in (float, int) or not limits.tiny <= bias <= limits.max:
            raise ValueError(
                "expected a positive finite bias representable in the model dtype"
            )
        if (
            not isinstance(mask, torch.Tensor)
            or mask.dtype != torch.bool
            or mask.ndim != 3
            or mask.shape[0] < 2
            or mask.numel() > _WAN_MAX_PATCH_TOKENS
        ):
            raise ValueError(
                f"expected a boolean THW mask with reference and target tokens, "
                f"up to {_WAN_MAX_PATCH_TOKENS} tokens"
            )
        if (
            type(history) is not int
            or not 1 <= history <= _WAN_MAX_HISTORY
            or history >= mask.shape[0]
        ):
            raise ValueError(
                f"history must be an integer between 1 and {_WAN_MAX_HISTORY} and leave a target"
            )
        if not mask[:history].any() or not mask[history:].any():
            raise ValueError(
                "expected a boolean THW mask with reference and target tokens"
            )

        frames, rows, columns = mask.shape
        seq_len = mask.numel()
        keys_mask = mask.clone()
        keys_mask[history:] = False
        queries_mask = mask & ~keys_mask
        use_dense = seq_len <= _WAN_DENSE_BIAS_LIMIT
        key_indices_cpu = keys_mask.flatten().nonzero(as_tuple=True)[0]
        query_indices_cpu = queries_mask.flatten().nonzero(as_tuple=True)[0]

        selected = {model.blocks[i].attn1: i for i in layers_t}
        for attn in selected:
            if type(attn) is not WanAttention or attn.is_cross_attention:
                raise ValueError("expected Wan self-attention")

        expected_pairs = {(i, layer) for i in range(start, stop) for layer in layers_t}
        expected_slots = {("attn1", i, layer) for i, layer in expected_pairs}
        local_events: list[tuple[int, int]] = []
        scores = None
        scores_locked = None
        step = None
        active_rows_dev = None
        rows_locked = None
        key_indices_dev = None

        def prepare(module, args, kwargs):
            nonlocal step, scores, scores_locked, active_rows_dev, rows_locked
            nonlocal key_indices_dev
            x = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
            t = kwargs["timestep"] if "timestep" in kwargs else args[1]
            if (
                x.ndim != 5
                or x.shape[0] != 1
                or x.shape[2:] != (frames, rows * 2, columns * 2)
            ):
                raise ValueError("mask does not match Wan patch grid")
            step = scheduler.step_index or 0
            _validate_wan_timestep(pipe, scheduler, step, stop, t, x.shape[0], seq_len)
            if start <= step < stop:
                locked = getattr(pipe, "_lsp_clean_rows", None)
                if use_dense:
                    if (
                        scores is None
                        or scores.device != x.device
                        or scores.dtype != x.dtype
                        or scores_locked is not locked
                    ):
                        eff_q = queries_mask.to(x.device).reshape(-1)
                        if locked is not None:
                            eff_q = eff_q & ~locked.to(x.device)
                            if not eff_q.any():
                                raise ValueError(
                                    "attention selects only locked Wan patches"
                                )
                        q = eff_q.to(dtype=x.dtype).reshape(-1, 1)
                        scores = (q * bias) * keys_mask.to(x.device).reshape(1, -1)
                        scores_locked = locked
                else:
                    if (
                        active_rows_dev is None
                        or active_rows_dev.device != x.device
                        or rows_locked is not locked
                    ):
                        sel_idx = query_indices_cpu.to(x.device)
                        if locked is not None:
                            keep = ~locked.to(x.device)[sel_idx]
                            if not keep.any():
                                raise ValueError(
                                    "attention selects only locked Wan patches"
                                )
                            sel_idx = sel_idx[keep]
                        active_rows_dev = sel_idx
                        key_indices_dev = key_indices_cpu.to(x.device)
                        rows_locked = locked

        def inject_dense_mask(attn, args):
            if step is None or not start <= step < stop:
                return None
            x, context, previous, rotary = args
            if (
                context is not None
                or previous is not None
                or x.shape[:2] != (1, seq_len)
            ):
                raise ValueError("unsupported Wan self-attention call")
            slot = (step, selected[attn])
            events.append(slot)
            local_events.append(slot)
            mask_out = scores if scores.dtype == x.dtype else scores.to(dtype=x.dtype)
            return x, None, mask_out, rotary

        def steer_chunked(
            attn, hidden_states, encoder_hidden_states, attention_mask, rotary_emb
        ):
            if step is None or not start <= step < stop:
                return None
            if (
                encoder_hidden_states is not None
                or attention_mask is not None
                or hidden_states.shape[:2] != (1, seq_len)
            ):
                raise ValueError("unsupported Wan self-attention call")
            slot = (step, selected[attn])
            events.append(slot)
            local_events.append(slot)
            bias_val = float(bias)

            def _build(offset, end, k_len, device, dtype):
                m = torch.zeros((1, 1, end - offset, k_len), device=device, dtype=dtype)
                m[0, 0, :, key_indices_dev] = bias_val
                return m

            return {
                "kind": "chunked_bias",
                "active_rows": active_rows_dev,
                "bias_builder": _build,
            }

        with ExitStack() as hooks:
            events, _ = _claim_wan_attention_slots(hooks, pipe, expected_slots)
            hooks.enter_context(
                _install_wan_processors(
                    selected, steer_fn=None if use_dense else steer_chunked
                )
            )
            hooks.enter_context(
                model.register_forward_pre_hook(prepare, with_kwargs=True)
            )
            if use_dense:
                for attn in selected:
                    hooks.enter_context(
                        attn.register_forward_pre_hook(inject_dense_mask)
                    )
            yield events
        passes = (
            2
            if local_events and getattr(pipe, "do_classifier_free_guidance", False)
            else 1
        )
        if Counter(local_events) != {slot: passes for slot in expected_pairs}:
            raise RuntimeError("missing or repeated Wan attention calls")

    @contextmanager
    def trajectory_attention(
        self,
        pipe: Any,
        *,
        layers: Sequence[int],
        start: int,
        stop: int,
        keys,
        path,
        sigma_patch: float,
        strength,
        min_sigma: float = 0.0,
        history: int = 1,
        shape: tuple[int, int, int] | None = None,
        coord_space: Literal["normalized", "patch", "auto"] = "normalized",
        cond_only: bool = False,
    ):
        """Apply continuous Gaussian trajectory bias on Wan ``blocks[i].attn1`` with 3D RoPE."""
        model, scheduler, layers_t, attn_dtype, limits = _validate_wan_layers_and_steps(
            pipe, layers, start, stop
        )
        if coord_space not in ("normalized", "patch", "auto"):
            raise ValueError("coord_space must be 'normalized', 'patch', or 'auto'")
        if type(cond_only) is not bool:
            raise TypeError("cond_only must be a boolean")
        min_sigma = _validate_min_sigma(min_sigma)
        if not _is_real_number(sigma_patch) or sigma_patch <= 0.0:
            raise ValueError("sigma_patch must be a positive finite number")
        sigma_patch = float(sigma_patch)
        if type(history) is not int or not 1 <= history <= _WAN_MAX_HISTORY:
            raise ValueError(
                f"history must be an integer between 1 and {_WAN_MAX_HISTORY}"
            )
        explicit_shape = None
        if shape is not None:
            if (
                not isinstance(shape, (tuple, list))
                or len(shape) != 3
                or any(type(d) is not int or d <= 0 for d in shape)
            ):
                raise ValueError(
                    "shape must be a 3-tuple of positive integers (T, H, W)"
                )
            t_s, h_s, w_s = shape
            if t_s * h_s * w_s > _WAN_MAX_PATCH_TOKENS or history >= t_s:
                raise ValueError(
                    "shape must fit within Wan patch limits and exceed history"
                )
            explicit_shape = (t_s, h_s, w_s)

        if isinstance(keys, Mapping):
            if (
                not keys
                or not isinstance(path, Mapping)
                or set(path.keys()) != set(keys.keys())
            ):
                raise ValueError(
                    "mapping keys requires a nonempty mapping path with identical group names"
                )
            if isinstance(strength, Mapping):
                if set(strength.keys()) != set(keys.keys()):
                    raise ValueError("mapping strength must match keys group names")
                strength_map = strength
            else:
                strength_map = {name: strength for name in keys}
            raw_groups = [(keys[name], path[name], strength_map[name]) for name in keys]
        else:
            if isinstance(strength, Mapping):
                raise TypeError("mapping strength requires mapping keys and path")
            raw_groups = [(keys, path, strength)]

        group_specs = []
        inferred_shape = explicit_shape
        for raw_k, raw_p, raw_s in raw_groups:
            coords, full_k_shape, spatial_shape = _parse_key_group(
                raw_k, history=history
            )
            if full_k_shape is not None:
                if (
                    full_k_shape[0] * full_k_shape[1] * full_k_shape[2]
                    > _WAN_MAX_PATCH_TOKENS
                ):
                    raise ValueError("keys mask exceeds Wan patch token limits")
                if inferred_shape is not None and inferred_shape != full_k_shape:
                    raise ValueError("keys masks disagree on Wan patch grid shape")
                inferred_shape = full_k_shape
            parsed_path = _extract_raw_path(raw_p)
            _validate_strength_eager(raw_s, limits=limits)
            group_specs.append((coords, spatial_shape, parsed_path, raw_s))

        plan = (
            _compile_wan_trajectory_plan(
                group_specs,
                inferred_shape,
                history=history,
                sigma_patch=sigma_patch,
                attn_dtype=attn_dtype,
                limits=limits,
                coord_space=coord_space,
            )
            if inferred_shape is not None
            else None
        )

        selected = {model.blocks[i].attn1: i for i in layers_t}
        for attn in selected:
            if type(attn) is not WanAttention or attn.is_cross_attention:
                raise ValueError("expected Wan self-attention")
        expected = {(i, layer) for i in range(start, stop) for layer in layers_t}
        expected_slots = {("attn1", i, layer) for i, layer in expected}

        detailed_events: list[AttentionEvent] = []
        step: int | None = None
        seq_len = 0
        current_sigma = 0.0
        step_active = False
        pass_is_cond = True
        pass_batch_idx: int | None = None
        step_pass_counts: dict[int, int] = {}
        active_rows_dev = None
        active_groups = None
        step_max_bias = 0.0

        with ExitStack() as hooks:
            pipe_events, active_slots = _claim_wan_attention_slots(
                hooks, pipe, expected_slots, cond_only=cond_only
            )
            ctx_hook = hooks.enter_context(_install_cache_context_observer(model))

            def prepare(module, args, kwargs):
                nonlocal plan, step, seq_len, current_sigma, step_active
                nonlocal pass_is_cond, pass_batch_idx
                nonlocal active_rows_dev, active_groups, step_max_bias

                x = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
                t = kwargs["timestep"] if "timestep" in kwargs else args[1]
                enc = (
                    kwargs["encoder_hidden_states"]
                    if "encoder_hidden_states" in kwargs
                    else (args[2] if len(args) > 2 else None)
                )
                if x.ndim != 5 or x.shape[3] % 2 != 0 or x.shape[4] % 2 != 0:
                    raise ValueError("unexpected Wan hidden_states layout")
                grid_shape = (x.shape[2], x.shape[3] // 2, x.shape[4] // 2)
                if plan is not None and plan["grid_shape"] != grid_shape:
                    raise ValueError("keys mask does not match Wan patch grid")
                seq_len = grid_shape[0] * grid_shape[1] * grid_shape[2]
                step = scheduler.step_index or 0
                current_sigma = _validate_wan_timestep(
                    pipe, scheduler, step, stop, t, x.shape[0], seq_len
                )
                p_idx = step_pass_counts.get(step, 0)
                step_pass_counts[step] = p_idx + 1
                if cond_only:
                    do_cfg = bool(getattr(pipe, "do_classifier_free_guidance", False))
                    pass_is_cond, pass_batch_idx = _classify_cfg_pass(
                        ctx_name=ctx_hook.context_name,
                        enc=enc,
                        cond_prefix=None,
                        uncond_prefix=None,
                        do_cfg=do_cfg,
                        pass_idx=p_idx,
                    )
                else:
                    pass_is_cond, pass_batch_idx = True, None

                if plan is None:
                    plan = _compile_wan_trajectory_plan(
                        group_specs,
                        grid_shape,
                        history=history,
                        sigma_patch=sigma_patch,
                        attn_dtype=attn_dtype,
                        limits=limits,
                        coord_space=coord_space,
                    )

                step_active = False
                active_rows_dev = None
                active_groups = None
                step_max_bias = 0.0
                if not start <= step < stop or current_sigma < min_sigma:
                    return
                if cond_only and not pass_is_cond:
                    return

                device = x.device
                sel_idx = plan["active_rows"].to(device)
                sel_biases_cpu = plan["active_biases"]
                locked = getattr(pipe, "_lsp_clean_rows", None)
                if locked is not None:
                    keep = ~locked.to(device)[sel_idx]
                    if not keep.any():
                        raise ValueError("attention selects only locked Wan patches")
                    sel_idx = sel_idx[keep]
                    keep_cpu = keep.to(device="cpu")
                    sel_biases_cpu = [b[keep_cpu] for b in sel_biases_cpu]
                    step_max_bias = _max_group_bias(
                        plan["key_coord_groups"], sel_biases_cpu
                    )
                else:
                    step_max_bias = plan["full_max_bias"]
                active_rows_dev = sel_idx
                active_groups = [
                    (k_idx.to(device), b_cpu.to(device))
                    for k_idx, b_cpu in zip(
                        plan["key_indices"], sel_biases_cpu, strict=True
                    )
                ]
                step_active = True

            def steer(
                attn, hidden_states, encoder_hidden_states, attention_mask, rotary_emb
            ):
                if step is None or not start <= step < stop:
                    return None
                if (
                    encoder_hidden_states is not None
                    or attention_mask is not None
                    or hidden_states.shape[1] != seq_len
                ):
                    raise ValueError("unsupported Wan self-attention call")
                layer_idx = selected[attn]
                slot = (step, layer_idx)
                if cond_only and not pass_is_cond:
                    return None
                if not step_active:
                    active_slots.discard(("attn1", step, layer_idx))
                    detailed_events.append(
                        AttentionEvent(step, layer_idx, 0, 0.0, current_sigma)
                    )
                    return None
                num_rows = int(active_rows_dev.numel())
                single_group = len(active_groups) == 1
                groups_local = active_groups

                def _build(offset, end, k_len, device, dtype):
                    cm = torch.zeros(
                        (1, 1, end - offset, k_len), device=device, dtype=dtype
                    )
                    for key_rows, group_bias in groups_local:
                        b = group_bias[offset:end].to(dtype=dtype)
                        if single_group:
                            cm[0, 0, :, key_rows] = b[:, None]
                        else:
                            cm[0, 0].index_add_(
                                1, key_rows, b[:, None].expand(-1, len(key_rows))
                            )
                    return cm

                pipe_events.append(slot)
                detailed_events.append(
                    AttentionEvent(
                        step, layer_idx, num_rows, step_max_bias, current_sigma
                    )
                )
                return {
                    "kind": "chunked_bias",
                    "active_rows": active_rows_dev,
                    "bias_builder": _build,
                    "batch_idx": pass_batch_idx if cond_only else None,
                }

            hooks.enter_context(_install_wan_processors(selected, steer_fn=steer))
            hooks.enter_context(
                model.register_forward_pre_hook(prepare, with_kwargs=True)
            )
            yield detailed_events

        passes = (
            1
            if cond_only
            else (
                2
                if detailed_events
                and getattr(pipe, "do_classifier_free_guidance", False)
                else 1
            )
        )
        if Counter((e.step, e.layer) for e in detailed_events) != {
            slot: passes for slot in expected
        }:
            raise RuntimeError("missing or repeated Wan trajectory attention calls")

    @contextmanager
    def text_attention(
        self,
        pipe: Any,
        *,
        prompt: str,
        phrase: str,
        layers: Sequence[int],
        start: int,
        stop: int,
        mask: torch.Tensor,
        bias: float,
        min_sigma: float = 0.0,
    ):
        """Boost masked video queries toward a unique prompt phrase in ``blocks[i].attn2``.

        Strictly gated to the **conditional CFG pass only**; the unconditional
        negative-prompt pass runs bit-for-bit identically to baseline.
        """
        model, scheduler, layers_t, _attn_dtype, limits = (
            _validate_wan_layers_and_steps(pipe, layers, start, stop)
        )
        min_sigma = _validate_min_sigma(min_sigma)
        if type(bias) not in (float, int) or not limits.tiny <= bias <= limits.max:
            raise ValueError(
                "expected a positive finite bias representable in the attention dtype"
            )
        if (
            not isinstance(mask, torch.Tensor)
            or mask.dtype != torch.bool
            or mask.ndim != 3
            or mask.numel() > _WAN_MAX_PATCH_TOKENS
            or not mask.any()
        ):
            raise ValueError(
                f"expected a nonempty boolean THW mask up to {_WAN_MAX_PATCH_TOKENS} tokens"
            )
        if getattr(pipe, "tokenizer", None) is None or not hasattr(
            getattr(pipe, "text_encoder", None), "register_forward_hook"
        ):
            raise ValueError("expected a Wan text encoder and tokenizer")

        prompt_ids, phrase_keys_cpu = _wan_phrase_tokens(pipe.tokenizer, prompt, phrase)
        grid_shape = tuple(int(d) for d in mask.shape)
        seq_len = mask.numel()
        active_rows_cpu = mask.detach().to("cpu").flatten().nonzero(as_tuple=True)[0]

        selected = {model.blocks[i].attn2: i for i in layers_t}
        for attn in selected:
            if type(attn) is not WanAttention or not attn.is_cross_attention:
                raise ValueError("expected Wan cross-attention (attn2)")
        expected = {(i, layer) for i in range(start, stop) for layer in layers_t}
        expected_slots = {("attn2", i, layer) for i, layer in expected}

        seen_slots: set[tuple[int, int]] = set()
        step: int | None = None
        current_sigma = 0.0
        step_active = False
        pass_is_cond = False
        pass_batch_idx: int | None = None
        step_pass_counts: dict[int, int] = {}
        matched_prompt = False
        cond_prefix: torch.Tensor | None = None
        uncond_prefix: torch.Tensor | None = None
        active_rows_dev = None
        phrase_keys_dev = None

        def observe_text_encoder(module, args, kwargs, output):
            nonlocal matched_prompt, cond_prefix, uncond_prefix
            ids = kwargs.get("input_ids", args[0] if args else None)
            if not isinstance(ids, torch.Tensor) or ids.ndim != 2 or ids.shape[0] != 1:
                return
            hidden = (
                output.last_hidden_state
                if hasattr(output, "last_hidden_state")
                else (output[0] if isinstance(output, tuple) else output)
            )
            if not isinstance(hidden, torch.Tensor) or hidden.ndim != 3:
                return
            attn_mask = kwargs.get("attention_mask", args[1] if len(args) > 1 else None)
            seq_len_tok = (
                int(attn_mask[0].gt(0).sum().item())
                if isinstance(attn_mask, torch.Tensor) and attn_mask.shape == ids.shape
                else int(hidden.shape[1])
            )
            n_ids = len(prompt_ids)
            if (
                ids.shape[1] >= n_ids
                and seq_len_tok == n_ids
                and torch.equal(
                    ids[0, :n_ids].detach().cpu(),
                    torch.tensor(prompt_ids, dtype=ids.dtype),
                )
            ):
                prefix = hidden[0, :n_ids].detach().cpu().clone()
                if not matched_prompt:
                    matched_prompt = True
                    cond_prefix = prefix
                else:
                    uncond_prefix = prefix
                return
            uncond_len = min(int(hidden.shape[1]), max(1, seq_len_tok))
            uncond_prefix = hidden[0, :uncond_len].detach().cpu().clone()

        with ExitStack() as hooks:
            events, active_slots = _claim_wan_attention_slots(
                hooks, pipe, expected_slots
            )
            ctx_hook = hooks.enter_context(_install_cache_context_observer(model))

            def prepare(module, args, kwargs):
                nonlocal step, current_sigma, step_active
                nonlocal pass_is_cond, pass_batch_idx
                nonlocal active_rows_dev, phrase_keys_dev

                x = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
                t = kwargs["timestep"] if "timestep" in kwargs else args[1]
                enc = (
                    kwargs["encoder_hidden_states"]
                    if "encoder_hidden_states" in kwargs
                    else (args[2] if len(args) > 2 else None)
                )
                if x.ndim != 5 or x.shape[2:] != (
                    grid_shape[0],
                    grid_shape[1] * 2,
                    grid_shape[2] * 2,
                ):
                    raise ValueError("mask does not match Wan patch grid")
                step = scheduler.step_index or 0
                current_sigma = _validate_wan_timestep(
                    pipe, scheduler, step, stop, t, x.shape[0], seq_len
                )
                p_idx = step_pass_counts.get(step, 0)
                step_pass_counts[step] = p_idx + 1

                step_active = False
                pass_is_cond = False
                pass_batch_idx = None
                if not start <= step < stop:
                    return
                if not matched_prompt:
                    raise ValueError(
                        "Wan text encoder input does not match the specified prompt"
                    )
                if enc is None or enc.ndim != 3:
                    raise ValueError("expected encoder_hidden_states for Wan attn2")
                if int(phrase_keys_cpu.max().item()) >= enc.shape[1]:
                    raise ValueError(
                        "phrase token index exceeds Wan encoder_hidden_states length"
                    )

                do_cfg = bool(getattr(pipe, "do_classifier_free_guidance", False))
                pass_is_cond, pass_batch_idx = _classify_cfg_pass(
                    ctx_name=ctx_hook.context_name,
                    enc=enc,
                    cond_prefix=cond_prefix,
                    uncond_prefix=uncond_prefix,
                    do_cfg=do_cfg,
                    pass_idx=p_idx,
                )
                if not pass_is_cond or current_sigma < min_sigma:
                    return

                sel_idx = active_rows_cpu.to(x.device)
                locked = getattr(pipe, "_lsp_clean_rows", None)
                if locked is not None:
                    keep = ~locked.to(x.device)[sel_idx]
                    if not keep.any():
                        raise ValueError("attention selects only locked Wan patches")
                    sel_idx = sel_idx[keep]
                active_rows_dev = sel_idx
                phrase_keys_dev = phrase_keys_cpu.to(x.device)
                step_active = True

            def steer(
                attn, hidden_states, encoder_hidden_states, attention_mask, rotary_emb
            ):
                if step is None or not start <= step < stop:
                    return None
                if not pass_is_cond:
                    # Strictly never alter the unconditional negative-prompt CFG pass.
                    return None
                if (
                    encoder_hidden_states is None
                    or attention_mask is not None
                    or hidden_states.shape[1] != seq_len
                ):
                    raise ValueError("unsupported Wan cross-attention call")
                layer_idx = selected[attn]
                slot = (step, layer_idx)
                if slot in seen_slots:
                    raise RuntimeError("missing or repeated Wan text attention calls")
                seen_slots.add(slot)
                if not step_active:
                    active_slots.discard(("attn2", step, layer_idx))
                    return None
                bias_val = float(bias)
                p_keys = phrase_keys_dev

                def _build(offset_r, end_r, k_len, device, dtype):
                    cm = torch.zeros(
                        (1, 1, end_r - offset_r, k_len), device=device, dtype=dtype
                    )
                    cm[0, 0, :, p_keys] = bias_val
                    return cm

                events.append(slot)
                return {
                    "kind": "chunked_bias",
                    "active_rows": active_rows_dev,
                    "bias_builder": _build,
                    "batch_idx": pass_batch_idx,
                }

            hooks.enter_context(
                pipe.text_encoder.register_forward_hook(
                    observe_text_encoder, with_kwargs=True
                )
            )
            hooks.enter_context(_install_wan_processors(selected, steer_fn=steer))
            hooks.enter_context(
                model.register_forward_pre_hook(prepare, with_kwargs=True)
            )
            yield events

        if seen_slots != expected:
            raise RuntimeError("missing or repeated Wan text attention calls")

    @contextmanager
    def boost_text_kv(
        self,
        pipe: Any,
        *,
        prompt: str,
        phrase: str,
        layers: Sequence[int],
        start: int,
        stop: int,
        mask: torch.Tensor,
        copies: float = 2.0,
        weight_map: torch.Tensor | None = None,
        min_sigma: float = 0.0,
        duplicate_kv: bool = False,
    ):
        """Amplify phrase text K/V tokens on Wan ``blocks[i].attn2`` (conditional CFG pass only).

        Supports soft ``weight_map[q] * log(copies)`` logit bias and exact ``duplicate_kv=True``
        explicit K/V concatenation for integer ``copies >= 2``. The unconditional CFG pass is
        strictly untouched and remains bit-for-bit identical to baseline.
        """
        model, scheduler, layers_t, attn_dtype, limits = _validate_wan_layers_and_steps(
            pipe, layers, start, stop
        )
        min_sigma = _validate_min_sigma(min_sigma)
        if type(duplicate_kv) is not bool:
            raise ValueError("duplicate_kv must be a boolean")
        if not _is_real_number(copies) or copies <= 1.0:
            raise ValueError("copies must be a finite number greater than 1.0")
        log_copies = math.log(float(copies))
        if not limits.tiny <= log_copies <= limits.max:
            raise ValueError(
                "log(copies) must be a positive finite value representable in the attention dtype"
            )
        if duplicate_kv and (not float(copies).is_integer() or int(copies) < 2):
            raise ValueError("duplicate_kv requires an integer copies >= 2")
        if (
            not isinstance(mask, torch.Tensor)
            or mask.dtype != torch.bool
            or mask.ndim != 3
            or mask.numel() > _WAN_MAX_PATCH_TOKENS
            or not mask.any()
        ):
            raise ValueError(
                f"expected a nonempty boolean THW mask up to {_WAN_MAX_PATCH_TOKENS} tokens"
            )
        if getattr(pipe, "tokenizer", None) is None or not hasattr(
            getattr(pipe, "text_encoder", None), "register_forward_hook"
        ):
            raise ValueError("expected a Wan text encoder and tokenizer")

        prompt_ids, phrase_keys_cpu = _wan_phrase_tokens(pipe.tokenizer, prompt, phrase)
        mask_cpu = mask.detach().to("cpu")
        grid_shape = tuple(int(d) for d in mask_cpu.shape)
        seq_len = mask_cpu.numel()

        uniform_bias: float | None = None
        active_biases_cpu: torch.Tensor | None = None
        if weight_map is None:
            active_rows_cpu = mask_cpu.flatten().nonzero(as_tuple=True)[0]
            uniform_bias = float(
                torch.tensor(log_copies, dtype=attn_dtype).item()
                if not duplicate_kv
                else log_copies
            )
            full_max_bias = uniform_bias
        else:
            if (
                not isinstance(weight_map, torch.Tensor)
                or weight_map.dtype == torch.bool
                or weight_map.is_complex()
            ):
                raise ValueError("weight_map must be a real-valued tensor in [0, 1]")
            w_cpu = weight_map.detach().to(device="cpu", dtype=torch.float64)
            if w_cpu.shape == grid_shape:
                w3d = w_cpu
            elif w_cpu.shape == grid_shape[1:]:
                w3d = w_cpu.unsqueeze(0).expand(grid_shape)
            else:
                raise ValueError(
                    "weight_map must match mask shape (T, H, W) or spatial shape (H, W)"
                )
            if not torch.isfinite(w3d).all() or (w3d < 0.0).any() or (w3d > 1.0).any():
                raise ValueError("weight_map values must be finite and in [0, 1]")
            if duplicate_kv:
                masked_vals = w3d[mask_cpu]
                if not ((masked_vals == 0.0) | (masked_vals == 1.0)).all():
                    raise ValueError(
                        "duplicate_kv requires binary weights or weight_map=None"
                    )
                selected_mask = mask_cpu & (w3d == 1.0)
                if not selected_mask.any():
                    raise ValueError("mask and weight_map select no active patches")
                active_rows_cpu = selected_mask.flatten().nonzero(as_tuple=True)[0]
                full_max_bias = log_copies
            else:
                effective = torch.where(mask_cpu, w3d, 0.0)
                raw_bias = (effective * log_copies).reshape(-1).to(dtype=attn_dtype)
                active_rows_cpu = (raw_bias > 0).nonzero(as_tuple=True)[0]
                if not active_rows_cpu.numel():
                    raise ValueError("mask and weight_map select no active patches")
                active_biases_cpu = raw_bias[active_rows_cpu]
                full_max_bias = float(active_biases_cpu.max().item())

        selected = {model.blocks[i].attn2: i for i in layers_t}
        for attn in selected:
            if type(attn) is not WanAttention or not attn.is_cross_attention:
                raise ValueError("expected Wan cross-attention (attn2)")
        expected = {(i, layer) for i in range(start, stop) for layer in layers_t}
        expected_slots = {("attn2", i, layer) for i, layer in expected}

        detailed_events: list[AttentionEvent] = []
        seen_slots: set[tuple[int, int]] = set()
        step: int | None = None
        current_sigma = 0.0
        step_active = False
        pass_is_cond = False
        pass_batch_idx: int | None = None
        step_pass_counts: dict[int, int] = {}
        matched_prompt = False
        cond_prefix: torch.Tensor | None = None
        uncond_prefix: torch.Tensor | None = None
        active_rows_dev = None
        active_biases_dev = None
        phrase_keys_dev = None
        step_max_bias = 0.0

        def observe_text_encoder(module, args, kwargs, output):
            nonlocal matched_prompt, cond_prefix, uncond_prefix
            ids = kwargs.get("input_ids", args[0] if args else None)
            if not isinstance(ids, torch.Tensor) or ids.ndim != 2 or ids.shape[0] != 1:
                return
            hidden = (
                output.last_hidden_state
                if hasattr(output, "last_hidden_state")
                else (output[0] if isinstance(output, tuple) else output)
            )
            if not isinstance(hidden, torch.Tensor) or hidden.ndim != 3:
                return
            attn_mask = kwargs.get("attention_mask", args[1] if len(args) > 1 else None)
            seq_len_tok = (
                int(attn_mask[0].gt(0).sum().item())
                if isinstance(attn_mask, torch.Tensor) and attn_mask.shape == ids.shape
                else int(hidden.shape[1])
            )
            n_ids = len(prompt_ids)
            if (
                ids.shape[1] >= n_ids
                and seq_len_tok == n_ids
                and torch.equal(
                    ids[0, :n_ids].detach().cpu(),
                    torch.tensor(prompt_ids, dtype=ids.dtype),
                )
            ):
                prefix = hidden[0, :n_ids].detach().cpu().clone()
                if not matched_prompt:
                    matched_prompt = True
                    cond_prefix = prefix
                else:
                    uncond_prefix = prefix
                return
            uncond_len = min(int(hidden.shape[1]), max(1, seq_len_tok))
            uncond_prefix = hidden[0, :uncond_len].detach().cpu().clone()

        with ExitStack() as hooks:
            pipe_events, active_slots = _claim_wan_attention_slots(
                hooks, pipe, expected_slots, cond_only=True
            )
            ctx_hook = hooks.enter_context(_install_cache_context_observer(model))

            def prepare(module, args, kwargs):
                nonlocal step, current_sigma, step_active
                nonlocal pass_is_cond, pass_batch_idx
                nonlocal \
                    active_rows_dev, \
                    active_biases_dev, \
                    phrase_keys_dev, \
                    step_max_bias

                x = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
                t = kwargs["timestep"] if "timestep" in kwargs else args[1]
                enc = (
                    kwargs["encoder_hidden_states"]
                    if "encoder_hidden_states" in kwargs
                    else (args[2] if len(args) > 2 else None)
                )
                if x.ndim != 5 or x.shape[2:] != (
                    grid_shape[0],
                    grid_shape[1] * 2,
                    grid_shape[2] * 2,
                ):
                    raise ValueError("mask does not match Wan patch grid")
                step = scheduler.step_index or 0
                current_sigma = _validate_wan_timestep(
                    pipe, scheduler, step, stop, t, x.shape[0], seq_len
                )
                p_idx = step_pass_counts.get(step, 0)
                step_pass_counts[step] = p_idx + 1

                step_active = False
                pass_is_cond = False
                pass_batch_idx = None
                active_rows_dev = None
                active_biases_dev = None
                step_max_bias = 0.0
                if not start <= step < stop:
                    return
                if not matched_prompt:
                    raise ValueError(
                        "Wan text encoder input does not match the specified prompt"
                    )
                if enc is None or enc.ndim != 3:
                    raise ValueError("expected encoder_hidden_states for Wan attn2")
                if int(phrase_keys_cpu.max().item()) >= enc.shape[1]:
                    raise ValueError(
                        "phrase token index exceeds Wan encoder_hidden_states length"
                    )

                do_cfg = bool(getattr(pipe, "do_classifier_free_guidance", False))
                pass_is_cond, pass_batch_idx = _classify_cfg_pass(
                    ctx_name=ctx_hook.context_name,
                    enc=enc,
                    cond_prefix=cond_prefix,
                    uncond_prefix=uncond_prefix,
                    do_cfg=do_cfg,
                    pass_idx=p_idx,
                )
                if not pass_is_cond or current_sigma < min_sigma:
                    return

                sel_idx = active_rows_cpu.to(x.device)
                sel_biases_cpu = active_biases_cpu
                locked = getattr(pipe, "_lsp_clean_rows", None)
                if locked is not None:
                    keep = ~locked.to(x.device)[sel_idx]
                    if not keep.any():
                        raise ValueError("attention selects only locked Wan patches")
                    sel_idx = sel_idx[keep]
                    if sel_biases_cpu is not None:
                        sel_biases_cpu = sel_biases_cpu[keep.to(device="cpu")]
                        step_max_bias = float(sel_biases_cpu.max().item())
                    else:
                        step_max_bias = full_max_bias
                else:
                    step_max_bias = full_max_bias

                active_rows_dev = sel_idx
                active_biases_dev = (
                    sel_biases_cpu.to(x.device) if sel_biases_cpu is not None else None
                )
                phrase_keys_dev = phrase_keys_cpu.to(x.device)
                step_active = True

            def steer(
                attn, hidden_states, encoder_hidden_states, attention_mask, rotary_emb
            ):
                if step is None or not start <= step < stop:
                    return None
                if not pass_is_cond:
                    # Strictly never alter the unconditional negative-prompt CFG pass.
                    return None
                if (
                    encoder_hidden_states is None
                    or attention_mask is not None
                    or hidden_states.shape[1] != seq_len
                ):
                    raise ValueError("unsupported Wan cross-attention call")
                layer_idx = selected[attn]
                slot = (step, layer_idx)
                if not step_active:
                    if slot in seen_slots:
                        raise RuntimeError("missing or repeated Wan attention calls")
                    seen_slots.add(slot)
                    active_slots.discard(("attn2", step, layer_idx))
                    detailed_events.append(
                        AttentionEvent(step, layer_idx, 0, 0.0, current_sigma)
                    )
                    return None

                num_rows = int(active_rows_dev.numel())
                seen_slots.add(slot)
                pipe_events.append(slot)
                detailed_events.append(
                    AttentionEvent(
                        step, layer_idx, num_rows, step_max_bias, current_sigma
                    )
                )
                if duplicate_kv:
                    return {
                        "kind": "duplicate_kv",
                        "active_rows": active_rows_dev,
                        "key_indices": phrase_keys_dev,
                        "extra_copies": int(copies) - 1,
                        "batch_idx": pass_batch_idx,
                    }

                p_keys = phrase_keys_dev
                biases_local = active_biases_dev
                u_bias = uniform_bias

                def _build(offset_r, end_r, k_len, device, dtype):
                    cm = torch.zeros(
                        (1, 1, end_r - offset_r, k_len), device=device, dtype=dtype
                    )
                    if biases_local is None:
                        cm[0, 0, :, p_keys] = float(u_bias)
                    else:
                        b = biases_local[offset_r:end_r].to(dtype=dtype)
                        cm[0, 0, :, p_keys] = b[:, None]
                    return cm

                return {
                    "kind": "chunked_bias",
                    "active_rows": active_rows_dev,
                    "bias_builder": _build,
                    "batch_idx": pass_batch_idx,
                }

            hooks.enter_context(
                pipe.text_encoder.register_forward_hook(
                    observe_text_encoder, with_kwargs=True
                )
            )
            hooks.enter_context(_install_wan_processors(selected, steer_fn=steer))
            hooks.enter_context(
                model.register_forward_pre_hook(prepare, with_kwargs=True)
            )
            yield detailed_events

        if Counter((e.step, e.layer) for e in detailed_events) != Counter(expected):
            raise RuntimeError("missing or repeated Wan boost_text_kv attention calls")

    @contextmanager
    def steer_request(self, pipe: Any, request: Any):
        """Resolve portable attention selections against Wan's 4k+1 temporal windows."""
        frames, height, width = request.latent_shape[2:]
        codec = get_codec(request.capability.model)
        windows = codec.latent_windows(request.capability.model.frames)
        with ExitStack() as active:
            events: list[Any] = []
            for selection in request.capability.selections:
                mask = torch.zeros(frames, height // 2, width // 2, dtype=torch.bool)
                x, y, right, bottom = selection.mask_xyxy
                mask[:, y:bottom, x:right] = True
                options = {
                    "layers": selection.layers,
                    "start": selection.start,
                    "stop": selection.stop,
                    "mask": mask,
                    "bias": selection.bias,
                }
                if isinstance(selection, TextCue):
                    first, last = selection.frames
                    for i, span in enumerate(windows):
                        if span.stop <= first or span.start >= last:
                            mask[i] = False
                    ctx = self.text_attention(
                        pipe,
                        prompt=request.inputs.prompt,
                        phrase=selection.phrase,
                        **options,
                    )
                else:
                    ctx = self.temporal_attention(
                        pipe,
                        history=getattr(selection, "history", None) or 1,
                        **options,
                    )
                events = active.enter_context(ctx)
            yield events

    def install(
        self,
        pipe: Any,
        *,
        layers: Sequence[int],
        start: int,
        stop: int,
        **options: Any,
    ) -> AbstractContextManager[list[Any]]:
        opts = dict(options)
        mode = opts.pop("mode", "temporal")
        if mode == "temporal":
            return self.temporal_attention(
                pipe, layers=layers, start=start, stop=stop, **opts
            )
        if mode == "text":
            return self.text_attention(
                pipe, layers=layers, start=start, stop=stop, **opts
            )
        if mode == "trajectory":
            return self.trajectory_attention(
                pipe, layers=layers, start=start, stop=stop, **opts
            )
        if mode == "boost_text_kv":
            return self.boost_text_kv(
                pipe, layers=layers, start=start, stop=stop, **opts
            )
        raise ValueError(f"unsupported Wan attention mode {mode!r}")


# ---------------------------------------------------------------------------
# Pipeline loader, WanPipelineAdapter, factories, and registration
# ---------------------------------------------------------------------------


def load_wan_pipeline(
    model: Model | None = None,
    *,
    offload: bool = True,
    device: str | torch.device = "cuda",
    reserve_bytes: int | None = None,
) -> WanPipeline:
    """Load a frozen Wan pipeline with BF16 DiT/UMT5, FP32 VAE, and 3-phase offload."""
    target_model = model if model is not None else WAN22_TI2V_MODEL
    if not isinstance(target_model, Model):
        raise TypeError("expected a Model contract")
    if not _is_pinned_wan_model(target_model):
        raise ValueError(
            f"expected pinned Wan 2.2 TI2V-5B or Wan 2.1 T2V-1.3B model, got {target_model.id!r}"
        )
    if type(offload) is not bool:
        raise TypeError("offload must be a boolean")
    if is_wan22(target_model) and not is_registered_model(target_model):
        register_wan_models(include_wan22=True)

    vae = AutoencoderKLWan.from_pretrained(
        target_model.id,
        subfolder="vae",
        revision=target_model.revision,
        torch_dtype=torch.float32,
        use_safetensors=True,
    )
    pipe = WanPipeline.from_pretrained(
        target_model.id,
        revision=target_model.revision,
        vae=vae,
        torch_dtype=torch.bfloat16,
        use_safetensors=True,
    )
    if (
        getattr(pipe, "vae", None) is not None
        and getattr(pipe.vae, "dtype", None) != torch.float32
    ):
        pipe.vae.to(dtype=torch.float32)

    components = getattr(pipe, "components", None)
    if isinstance(components, Mapping):
        for comp in components.values():
            if isinstance(comp, torch.nn.Module):
                comp.eval().requires_grad_(False)
    else:
        for attr in ("text_encoder", "transformer", "vae"):
            comp = getattr(pipe, attr, None)
            if isinstance(comp, torch.nn.Module):
                comp.eval().requires_grad_(False)

    pipe._lsp_model = target_model
    spec = WAN22_OFFLOAD_SPEC if is_wan22(target_model) else WAN21_OFFLOAD_SPEC
    if offload:
        attach_hybrid_offload(
            pipe,
            pipe.transformer,
            text_encoder=getattr(pipe, "text_encoder", None),
            spec=spec,
            device=device,
            reserve_bytes=reserve_bytes,
        )
    else:
        pipe.to(device)
    return pipe


def _image_digest(image: Any) -> str:
    return hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()


class WanPipelineAdapter:
    """``runtime.ModelAdapter`` implementation for Wan 2.2 TI2V-5B and Wan 2.1 T2V-1.3B."""

    def __init__(
        self,
        model: Model,
        *,
        first_frame: Any = None,
        last_frame: Any = None,
        pictures: Any = None,
        references: Any = None,
        int8_offload: bool = False,
        audio: bool | None = None,
        offload: bool = True,
        device: str | torch.device = "cuda",
        guidance_scale: float = 5.0,
        negative_prompt: str = " ",
        reserve_bytes: int | None = None,
    ) -> None:
        if not isinstance(model, Model):
            raise TypeError("expected a Model contract")
        if not _is_pinned_wan_model(model):
            raise ValueError(
                f"expected pinned Wan 2.2 TI2V-5B or Wan 2.1 T2V-1.3B model, got {model.id!r}"
            )
        if is_wan22(model) and not is_registered_model(model):
            register_wan_models(include_wan22=True)
        if type(int8_offload) is not bool or int8_offload:
            raise ValueError("INT8 offload is not supported for Wan")
        if audio is not None:
            if type(audio) is not bool:
                raise TypeError("audio must be a boolean")
            raise ValueError(
                "audio control is only supported on audio-capable models (e.g. MiniMax H3)"
            )
        if last_frame is not None:
            raise ValueError("Wan does not support last_frame keyframe conditioning")
        if pictures is not None:
            raise ValueError("Wan does not support semantic pictures")
        if references is not None:
            raise ValueError("Wan does not support Ref2VA reference images")
        if type(offload) is not bool:
            raise TypeError("offload must be a boolean")
        if not _is_real_number(guidance_scale) or guidance_scale < 0.0:
            raise ValueError("guidance_scale must be a finite non-negative number")

        self.model = model
        self.pipe: Any = None
        self.offload = offload
        self.device = device
        self.guidance_scale = float(guidance_scale)
        self.negative_prompt = negative_prompt
        self.reserve_bytes = reserve_bytes
        self.int8_offload = False
        self.audio = False
        self.pictures: tuple[Any, ...] = ()
        self.references: tuple[Any, ...] = ()
        self.keyframes: dict[str, Any] = {}

        if first_frame is not None:
            if not is_wan22(model):
                raise ValueError(
                    "first_frame TI2V conditioning requires Wan 2.2 TI2V-5B"
                )
            from PIL import Image

            if not isinstance(first_frame, Image.Image):
                raise ValueError("first_frame must be a PIL Image")
            self.keyframes["first_frame"] = first_frame.convert("RGB")

    @property
    def keyframe_digests(self) -> dict[str, str]:
        return {name: _image_digest(img) for name, img in self.keyframes.items()}

    @property
    def picture_digests(self) -> list[str]:
        return []

    @property
    def reference_digests(self) -> list[str]:
        return []

    def load(self) -> Any:
        if self.pipe is None:
            self.pipe = load_wan_pipeline(
                self.model,
                offload=self.offload,
                device=self.device,
                reserve_bytes=self.reserve_bytes,
            )
        return self.pipe

    def generate(self, request: Any, callback: Any, *, audio_latents: bool = False):
        if audio_latents:
            raise ValueError("Wan does not produce audio latents")
        req_model = request.capability.model
        if not _is_pinned_wan_model(req_model) or (
            is_wan22(req_model) != is_wan22(self.model)
        ):
            raise ValueError(
                f"request model {req_model.id!r} does not match WanPipelineAdapter model {self.model.id!r}"
            )
        codec = get_codec(req_model)
        req_frames = req_model.frames
        if not codec.is_valid_frames(req_frames):
            raise ValueError(f"unsupported frame count {req_frames} for {codec.name}")
        pipe = self.load()
        width, height = request.inputs.size
        if (width, height) not in codec.supported_resolutions:
            raise ValueError(
                f"unsupported resolution {(width, height)} for {codec.name}"
            )
        dev = getattr(pipe, "_execution_device", None)
        if dev is None:
            transformer = getattr(pipe, "transformer", None)
            if isinstance(transformer, torch.nn.Module):
                first_param = next(transformer.parameters(), None)
                if first_param is not None:
                    dev = first_param.device
        if dev is None:
            dev = torch.device(self.device)
        gen = torch.Generator(device=dev).manual_seed(request.seed)
        first_frame = self.keyframes.get("first_frame")

        def _wrapped_callback(p, i, t, values):
            if callback is None:
                return {}
            out = callback(p, i, t, values) or {}
            if "latents" in out and "latents" in values:
                delta = float(
                    (out["latents"].float() - values["latents"].float()).abs().mean()
                )
                if delta > 0.0:
                    reset_unipc_state(p.scheduler)
            return out

        call_kwargs: dict[str, Any] = {
            "prompt": request.inputs.prompt,
            "negative_prompt": self.negative_prompt,
            "output_type": "pil",
            "height": height,
            "width": width,
            "num_frames": req_frames,
            "num_inference_steps": request.capability.steps,
            "guidance_scale": self.guidance_scale,
            "generator": gen,
            "callback_on_step_end": _wrapped_callback,
            "callback_on_step_end_tensor_inputs": ["latents"],
        }

        if first_frame is not None:
            if getattr(pipe, "image_encoder", None) is not None:
                raise ValueError(
                    "first_frame TI2V conditioning is not supported on pipelines with image_encoder"
                )
            if not bool(
                getattr(getattr(pipe, "config", None), "expand_timesteps", False)
            ):
                raise ValueError(
                    "first_frame TI2V conditioning requires a Wan pipeline with expand_timesteps=True"
                )
            if getattr(pipe, "vae", None) is None:
                raise ValueError(
                    "first_frame TI2V conditioning requires a loaded Wan VAE"
                )
            # Native Wan 2.2 TI2V first-frame conditioning via expand_timesteps t_0 = 0.
            resized = first_frame.resize((width, height))
            first_lat = encode_wan(pipe.vae, [resized])
            t_lat = codec.video_latents(req_frames)
            source_grid = first_lat.new_zeros(
                (1, first_lat.shape[1], t_lat, first_lat.shape[3], first_lat.shape[4])
            )
            source_grid[:, :, 0:1] = first_lat
            schedule = torch.ones(
                (t_lat, first_lat.shape[3], first_lat.shape[4]), dtype=torch.float32
            )
            schedule[0] = 0.0
            plan = WanSchedulePlan(
                source=source_grid, schedule=schedule, seed=request.seed
            )
            with wan_scheduled_context(pipe, plan, start=0):
                result = pipe(**call_kwargs)
            return result.frames[0]

        result = pipe(**call_kwargs)
        return result.frames[0]


_WAN_DENOISER_SINGLETON = WanDenoiserAdapter()
_WAN_ATTENTION_SINGLETON = WanAttentionAdapter()


def get_wan_denoiser_adapter() -> WanDenoiserAdapter:
    """Return the singleton Wan ``DenoiserHookAdapter``."""
    return _WAN_DENOISER_SINGLETON


def get_wan_attention_adapter() -> WanAttentionAdapter:
    """Return the singleton Wan ``AttentionAdapter``."""
    return _WAN_ATTENTION_SINGLETON


def wan_adapter_factory(model: Model, **options: Any) -> WanPipelineAdapter:
    """Construct a ``WanPipelineAdapter`` for a pinned Wan ``Model``."""
    return WanPipelineAdapter(model, **options)


def register_wan_models(*, include_wan22: bool = True) -> tuple[str, ...]:
    """Register Wan model plugins dynamically in ``lsp.specs`` (idempotent)."""
    if type(include_wan22) is not bool:
        raise TypeError("include_wan22 must be a boolean")
    registered: list[str] = []
    if include_wan22:
        register_model(
            ModelRegistration(
                key=WAN22_KEY,
                model=WAN22_TI2V_MODEL,
                codec=WAN22_TI2V_CODEC,
                adapter_factory=wan_adapter_factory,
                denoiser_factory=get_wan_denoiser_adapter,
                attention_factory=get_wan_attention_adapter,
                capabilities_fn=_wan22_capabilities,
                offload_block_attr="blocks",
                offload_phases=("text_encoder", "dit", "video_vae"),
                generator_name="Wan2.2-TI2V-5B",
                distilled=False,
                min_acceptance_steps=20,
            ),
            replace=True,
            force=True,
        )
        registered.append(WAN22_KEY)
    return tuple(registered)


__all__ = [
    "WAN21_OFFLOAD_SPEC",
    "WAN22_KEY",
    "WAN22_LICENSE",
    "WAN22_OFFLOAD_SPEC",
    "WAN22_REPO",
    "WAN22_REVISION",
    "WAN22_TI2V_CODEC",
    "WAN22_TI2V_MODEL",
    "AttentionEvent",
    "WanAttentionAdapter",
    "WanDenoiserAdapter",
    "WanPipelineAdapter",
    "WanSchedulePlan",
    "WanSteerAttnProcessor",
    "decode_wan",
    "encode_wan",
    "fork_wan_checkpoint",
    "get_wan_attention_adapter",
    "get_wan_denoiser_adapter",
    "is_wan22",
    "load_wan_pipeline",
    "pause_wan",
    "register_wan_models",
    "reset_unipc_state",
    "resume_wan",
    "wan22_model",
    "wan_adapter_factory",
    "wan_complete_holes",
    "wan_flow_mix",
    "wan_flow_x0",
    "wan_scheduled_context",
]
