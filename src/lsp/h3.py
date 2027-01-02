"""MiniMax-H3 joint video and audio workflow, using Modular Diffusers' public step callback."""

import math
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Literal

import torch
from diffusers import ComponentsManager
from diffusers.modular_pipelines import insert_step_callback
from diffusers.modular_pipelines.minimax_h3 import MiniMaxH3ImageReference
from diffusers.modular_pipelines.minimax_h3.before_denoise import patchify_video_latents
from diffusers.modular_pipelines.minimax_h3.encoders import (
    MiniMaxH3FL2VATextEncoderStep,
)
from diffusers.modular_pipelines.minimax_h3.modular_blocks_minimax_h3 import (
    MiniMaxH3Blocks,
)
from diffusers.modular_pipelines.minimax_h3.modular_pipeline import (
    audio_latent_num_frames,
)
from diffusers.modular_pipelines.modular_pipeline_utils import InputParam
from huggingface_hub import snapshot_download

from .community import community_only
from .contracts import MODELS, Program
from .ops import align_drift, checked
from .regions import resolve_schedule_grids
from .scene import Sample, _CleanAnchor


class _PictureEncoder(MiniMaxH3FL2VATextEncoderStep):
    """Use H3's vision presentation without making additional timed video rows."""

    @property
    def inputs(self):
        return [
            InputParam.template("prompt"),
            InputParam("pictures", type_hint=list, required=True),
        ]

    def get_block_state(self, state):
        block = super().get_block_state(state)
        # Only this block sees the combined list. The VAE keeps the original keyframes.
        block.keyframes = [*block.pictures, *(state.get("keyframes") or [])]
        return block


def _workflow(*, keyframes, pictures, references=False, audio=True):
    if type(audio) is not bool:
        raise TypeError("audio must be a boolean")
    if references and (keyframes or pictures):
        raise ValueError("Ref2VA takes only native references")
    workflow = "ref2va" if references else "fl2va" if keyframes else "t2va"
    blocks = MiniMaxH3Blocks().get_workflow(workflow)
    if pictures:
        blocks.sub_blocks["text_encoder"] = _PictureEncoder()
    if not audio:
        # Both streams still participate in every denoising step.
        blocks.sub_blocks.pop("decode.audio")
    return blocks


def load_pipeline(
    model,
    *,
    keyframes=False,
    pictures=False,
    references=False,
    audio=True,
    int8_offload=False,
    text_encoder=None,
):
    if community_only():
        from .community import load_community_pipeline

        if text_encoder is not None:
            raise ValueError("community loading requires its pinned encoder")
        return load_community_pipeline(
            model,
            keyframes=keyframes,
            pictures=pictures,
            references=references,
            audio=audio,
        )
    blocks = _workflow(
        keyframes=keyframes, pictures=pictures, references=references, audio=audio
    )
    manager = ComponentsManager()
    parts = [
        "text_encoder",
        "processor",
        "tokenizer",
        "transformer_ref" if references else "transformer",
        "scheduler",
        "audio_scheduler",
        "vae",
    ]
    if audio or references:
        # Diffusers' reference encoder reads audio VAE normalization even for stills.
        parts.append("audio_vae")
    root = snapshot_download(
        model.id,
        revision=model.revision,
        allow_patterns=[
            "modular_model_index.json",
            "model_index.json",
            "LICENSE",
            *[f"{p}/*" for p in parts],
        ],
    )
    pipe = blocks.init_pipeline(root, components_manager=manager)
    insert_step_callback(pipe)
    if int8_offload:
        from .offload import load_h3_int8

        return load_h3_int8(pipe, root, parts, text_encoder=text_encoder)
    if text_encoder is not None:
        raise ValueError("a preloaded INT8 text encoder needs int8_offload")
    pipe.load_components(
        names=parts,
        pretrained_model_name_or_path=root,
        local_files_only=True,
        dtype={
            "default": torch.bfloat16,
            "vae": torch.float32,
            "audio_vae": torch.float32,
        },
    )
    manager.enable_auto_cpu_offload(device="cuda", memory_reserve_margin="16GB")
    return pipe


def _grid(rows, shape):
    _, channels, frames, h, w = shape
    if rows.shape != (frames * h * w // 4, channels * 4):
        raise ValueError("unsupported H3 video row layout")
    return (
        rows.reshape(frames, h // 2, w // 2, channels, 2, 2)
        .permute(3, 0, 1, 4, 2, 5)
        .reshape(shape)
    )


def _is_h3_model(model):
    base = MODELS["minimax-h3"]
    return (
        model.id == base.id
        and model.revision == base.revision
        and model.adapter == base.adapter
        and model.layout == base.layout
        and model.scheduler == base.scheduler
        and model.license == base.license
        and model.hook == base.hook
        and type(model.frames) is int
        and 124 <= model.frames <= 345
        and (model.frames - 5) % 17 == 0
    )


@dataclass
class SchedulePlan:
    """Continuous spatio-temporal g(t, h, w) denoising plan for MiniMax-H3."""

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
    cell_schedule: torch.Tensor = field(init=False, repr=False)
    patch_schedule: torch.Tensor = field(init=False, repr=False)
    _align_mask_3d: torch.Tensor | None = field(init=False, repr=False, default=None)

    def __post_init__(self):
        if isinstance(self.source, Sample):
            if not _is_h3_model(self.source.model):
                raise ValueError("SchedulePlan requires a MiniMax-H3 source sample")
            grid = self.source.grid
        elif isinstance(self.source, torch.Tensor):
            grid = self.source
        else:
            raise TypeError("source must be a MiniMax-H3 Sample or 5D BCTHW tensor")
        if grid.ndim != 5 or grid.shape[0] != 1 or grid.shape[1] != 24:
            raise ValueError("expected a 5D H3 latent grid (1, 24, T, H, W)")
        self.source = checked(grid, grid).detach().to("cpu", copy=True)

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
        cell_g, patch_g = resolve_schedule_grids(
            torch.as_tensor(self.schedule), cell_shape, reduce=self.reduce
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

    def as_hook(self):
        """Return a Runtime-compatible H3 anchor hook driven by this SchedulePlan."""

        def _prepare(*_args, **_kwargs):
            raise RuntimeError("SchedulePlan hook must run inside scheduled_context")

        anchor = _CleanAnchor(self.seed, _prepare)
        anchor._schedule_plan = self
        anchor.plan = self
        anchor.release = self.cell_schedule.clone()
        return anchor


@contextmanager
def _run_scheduled_context(pipe, request, plan, info, *, anchor=None):
    """Execute continuous spatio-temporal g(t, h, w) scheduling on MiniMax-H3."""
    if not isinstance(plan, SchedulePlan):
        raise TypeError("plan must be a SchedulePlan")
    if not isinstance(info, dict):
        raise TypeError("info must be a mutable dict")
    if not _is_h3_model(request.capability.model):
        raise ValueError("scheduled_context requires MiniMax-H3")
    program = request.capability.program
    if not isinstance(program, Program):
        raise TypeError("scheduled_context requires a Program request")
    if plan.seed != request.seed or program.stop != request.capability.steps:
        raise ValueError(
            "scheduled context needs the request seed and a window ending at the final step"
        )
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

    _, channels, frames, h, w = shape
    frame_size = h * w // 4
    expected_rows = frames * frame_size
    scheduler = pipe.scheduler

    noise = None
    src = None
    fixed = None
    cell_g_5d = None
    patch_g_flat = None
    locked_cells = None
    locked_patches = None
    align_mask_5d = None
    prev_grid = None
    active_step = None
    last_unique_timesteps = 0

    def _quantize_patch_times(patch_times, t, clean_t):
        if plan.timestep_bins is None:
            return patch_times
        interior = (patch_g_flat > 0) & (patch_g_flat < 1)
        if not interior.any():
            return patch_times
        bins = plan.timestep_bins - 1
        span = clean_t - t
        if float(span) <= 0.0:
            return patch_times
        q = torch.round(((patch_times - t) / span).clamp(0.0, 1.0) * bins) / bins
        quantized = (t + q * span).clamp(min=t, max=clean_t)
        return torch.where(interior, quantized, patch_times)

    def _apply_step(z_model_next, step, next_sigma):
        nonlocal active_step
        if active_step != step:
            raise RuntimeError("scheduled post-step called out of sequence")
        checked(prev_grid, z_model_next)
        prev_f = prev_grid.float()
        model_f = z_model_next.float()
        z_next = (prev_f + cell_g_5d * (model_f - prev_f)).to(z_model_next.dtype)

        if plan.align_drift:
            if next_sigma == 0.0:
                draft_ref = src
            else:
                draft_mix = torch.lerp(
                    src.float(), noise.float(), cell_g_5d * next_sigma
                ).to(src.dtype)
                draft_ref = torch.where(locked_cells, fixed, draft_mix)
            if plan.align_per_frame and align_mask_5d is None:
                editable = ~locked_cells
                active_t = editable[0, 0].any(dim=(1, 2))
                if active_t.any():
                    z_active = align_drift(
                        z_next[:, :, active_t],
                        draft_ref[:, :, active_t],
                        mask=editable[:, :, active_t],
                        mode=plan.align_mode,
                        strength=plan.align_strength,
                        per_frame=True,
                    )
                    z_next = z_next.clone()
                    z_next[:, :, active_t] = z_active
            else:
                mask = align_mask_5d
                if mask is None:
                    editable = ~locked_cells
                    mask = editable if editable.any() else None
                if mask is not None or not locked_cells.all():
                    z_next = align_drift(
                        z_next,
                        draft_ref,
                        mask=mask,
                        mode=plan.align_mode,
                        strength=plan.align_strength,
                        per_frame=plan.align_per_frame,
                    )

        anchor_val = src if next_sigma == 0.0 else fixed
        z_next = torch.where(locked_cells, anchor_val, z_next)
        checked(z_model_next, z_next)
        info["steps"].append(
            {
                "step": step,
                "sigma": float(scheduler.sigmas[step]),
                "next_sigma": next_sigma,
                "unique_timesteps": last_unique_timesteps,
                "step_delta": float((z_next.float() - model_f).abs().mean()),
            }
        )
        active_step = None
        return z_next

    def post_step(grid, step, sigma, inputs):
        if inputs != request.inputs:
            raise ValueError("scheduled hook inputs differ from the request")
        return _apply_step(grid, step, sigma)

    def prepare(module, args, kwargs):
        nonlocal noise, src, fixed, cell_g_5d, patch_g_flat
        nonlocal locked_cells, locked_patches, align_mask_5d
        nonlocal prev_grid, active_step, last_unique_timesteps
        i = scheduler.step_index or 0
        packed = kwargs["hidden_states"]
        count = packed.shape[1] - expected_rows
        if (
            tuple(pipe.patch_size) != (1, 2, 2)
            or packed.shape[0] != 1
            or count not in (0, frame_size, 2 * frame_size)
            or kwargs["video_indices"].shape != (packed.shape[1],)
        ):
            raise ValueError("unsupported H3 video row layout")
        rows = packed[0, count:]
        if i == 0:
            noise = _grid(rows, shape).clone()
        if i < program.start:
            active_step = None
            if hasattr(pipe, "_lsp_expected_times"):
                del pipe._lsp_expected_times
            return
        video = kwargs["video_indices"][count:]
        times = kwargs["timestep"][kwargs["timestep_indices"]]
        t = scheduler.timesteps[i]
        if not torch.equal(times[video], t.expand_as(video)):
            raise ValueError("unexpected generated video timesteps before scheduling")
        if i == program.start:
            grid = _grid(rows, shape)
            sigma = float(scheduler.sigmas[i])
            src = checked(grid, plan.source.to(device=grid.device, dtype=grid.dtype))
            cell_g_5d = plan.cell_schedule.to(device=grid.device, dtype=torch.float32)[
                None, None
            ]
            patch_g_flat = plan.patch_schedule.to(
                device=times.device, dtype=times.dtype
            ).flatten()
            locked_cells = cell_g_5d == 0
            locked_patches = patch_g_flat == 0
            if plan._align_mask_3d is not None:
                align_mask_5d = plan._align_mask_3d.to(device=grid.device)[None, None]
            anchor_time = float(pipe.keyframe_noise_aug)
            fixed = (
                src.float() * anchor_time + noise.float() * (1.0 - anchor_time)
            ).to(grid.dtype)
            mixed = torch.lerp(src.float(), noise.float(), cell_g_5d * sigma).to(
                grid.dtype
            )
            initial = torch.where(locked_cells, src if sigma == 0.0 else fixed, mixed)
            checked(grid, initial)
            pipe._lsp_clean_rows = locked_patches
            info.update(
                step=i,
                sigma=sigma,
                delta=float((initial.float() - grid.float()).abs().mean()),
                locked_patches=int(locked_patches.sum()),
                partial_patches=int(((patch_g_flat > 0) & (patch_g_flat < 1)).sum()),
                active_patches=int((patch_g_flat == 1).sum()),
                reduce=plan.reduce,
                align_drift=plan.align_drift,
                steps=[],
            )
            rows.copy_(patchify_video_latents(initial, pipe.patch_size))
            if anchor is not None:
                anchor.post = post_step

        prev_grid = _grid(rows, shape).clone()
        active_step = i
        s_t = scheduler.sigmas[i].to(device=times.device, dtype=times.dtype)
        clean_t = t.clamp_min(pipe.keyframe_noise_aug)
        raw_times = (1.0 - patch_g_flat * s_t).clamp(max=clean_t)
        patch_times = torch.where(
            locked_patches,
            clean_t,
            torch.where(patch_g_flat == 1, t, raw_times),
        )
        patch_times = _quantize_patch_times(patch_times, t, clean_t)
        pipe._lsp_expected_times = patch_times
        times[video] = patch_times
        unique_times, inverse = torch.unique(times, sorted=True, return_inverse=True)
        kwargs["timestep"], kwargs["timestep_indices"] = unique_times, inverse
        last_unique_timesteps = int(unique_times.numel())

    had_instance_step = "step" in getattr(scheduler, "__dict__", {})
    orig_step = scheduler.step
    wrapped_scheduler = False

    def stepped(model_output, timestep, sample, *args, **kwargs):
        result = orig_step(model_output, timestep, sample, *args, **kwargs)
        if active_step is None:
            return result
        step_now = active_step
        if scheduler.step_index != step_now + 1:
            raise RuntimeError("unexpected scheduler step index during scheduled step")
        if sample.shape != (expected_rows, channels * 4):
            raise ValueError("unsupported H3 video row layout during scheduled step")
        model_next_rows = result[0] if isinstance(result, tuple) else result.prev_sample
        z_model_next = _grid(model_next_rows, shape)
        next_sigma = float(scheduler.sigmas[step_now + 1])
        z_next = _apply_step(z_model_next, step_now, next_sigma)
        next_rows = patchify_video_latents(z_next, pipe.patch_size)
        if isinstance(result, tuple):
            return (next_rows, *result[1:])
        return type(result)(prev_sample=next_rows)

    pipe._lsp_schedule_active = True
    try:
        if anchor is None:
            scheduler.step = stepped
            wrapped_scheduler = True
        with pipe.transformer.register_forward_pre_hook(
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
        if hasattr(pipe, "_lsp_clean_rows"):
            del pipe._lsp_clean_rows
        if hasattr(pipe, "_lsp_expected_times"):
            del pipe._lsp_expected_times
        if hasattr(pipe, "_lsp_schedule_active"):
            del pipe._lsp_schedule_active


@contextmanager
def scheduled_context(pipe, request, plan, info=None):
    """Run MiniMax-H3 with a continuous spatio-temporal g(t, h, w) schedule.

    At `program.start`, initializes `z = (1 - g * s) * old + (g * s) * noise`
    (which is `(1 - g) * old + g * noise` at `s = 1`), assigns per-patch timesteps
    `time_p = 1 - g_p * s` (clamping `g == 0` rows to `keyframe_noise_aug`), scales
    each step update by `g`, optionally aligns global channel drift, and re-anchors
    `g == 0` cells cleanly after every step while isolating condition prefix rows.
    """
    target_info = {} if info is None else info
    with _run_scheduled_context(pipe, request, plan, target_info, anchor=None) as out:
        yield out


@contextmanager
def clean_context(pipe, request, anchor, info):
    """Prime the generated rows before prediction using H3's actual initial draw."""
    plan = getattr(anchor, "_schedule_plan", None)
    if plan is not None:
        with _run_scheduled_context(pipe, request, plan, info, anchor=anchor):
            yield
        return
    program = request.capability.program
    if anchor.seed != request.seed or program.stop != request.capability.steps:
        raise ValueError(
            "clean anchors need the request seed and a window ending at the final step"
        )
    if (
        anchor.post is not None
        or hasattr(pipe, "_lsp_clean_rows")
        or hasattr(pipe, "_lsp_expected_times")
        or hasattr(pipe, "_lsp_schedule_active")
    ):
        raise RuntimeError("clean anchor already active")
    shape = request.latent_shape
    _, _, frames, h, w = shape
    frame_size = h * w // 4
    scheduler = pipe.scheduler
    noise = None

    def prepare(module, args, kwargs):
        nonlocal noise
        i = scheduler.step_index or 0
        packed = kwargs["hidden_states"]
        count = packed.shape[1] - frames * frame_size
        if (
            tuple(pipe.patch_size) != (1, 2, 2)
            or packed.shape[0] != 1
            or count not in (0, frame_size, 2 * frame_size)
            or kwargs["video_indices"].shape != (packed.shape[1],)
        ):
            raise ValueError("unsupported H3 video row layout")
        rows = packed[0, count:]
        if i == 0:
            noise = _grid(rows, shape).clone()
        if i < program.start:
            return
        video = kwargs["video_indices"][count:]
        times = kwargs["timestep"][kwargs["timestep_indices"]]
        t = scheduler.timesteps[i]
        if not torch.equal(times[video], t.expand_as(video)):
            raise ValueError("unexpected generated video timesteps before anchoring")
        if i == program.start:
            grid = _grid(rows, shape)
            sigma = float(scheduler.sigmas[i])
            initial, locked, anchor.post = anchor.prepare(
                grid,
                noise,
                i,
                sigma,
                request.inputs,
                grid.new_tensor(pipe.keyframe_noise_aug),
            )
            checked(grid, initial)
            # A packed H3 row shares one timestep across all four latent cells.
            fixed = locked.reshape(frames, h // 2, 2, w // 2, 2).all((2, 4)).flatten()
            pipe._lsp_clean_rows = fixed
            info.update(
                step=i,
                sigma=sigma,
                delta=float((initial - grid).abs().mean()),
                locked_patches=int(fixed.sum()),
            )
            # The loop passes latents[None] and steps the same backing storage.
            rows.copy_(patchify_video_latents(initial, pipe.patch_size))
        times[video[pipe._lsp_clean_rows]] = t.clamp_min(pipe.keyframe_noise_aug)
        kwargs["timestep"], kwargs["timestep_indices"] = torch.unique(
            times, return_inverse=True
        )

    try:
        with pipe.transformer.register_forward_pre_hook(
            prepare, with_kwargs=True, prepend=True
        ):
            yield
    finally:
        anchor.post = None
        if hasattr(pipe, "_lsp_clean_rows"):
            del pipe._lsp_clean_rows


def generate(
    pipe,
    request,
    callback,
    *,
    first_frame=None,
    last_frame=None,
    pictures=(),
    references=(),
    checkpoint=None,
    audio_latents=False,
):
    """Expose generated stereo latents as [channel, feature, time] only on opt-in."""
    if type(audio_latents) is not bool:
        raise TypeError("audio_latents must be a boolean")
    audio = "decode.audio" in pipe.blocks.sub_blocks
    if audio_latents and not audio:
        raise ValueError("audio latent control requires audio decoding")
    decoder = getattr(pipe, "audio_vae", None)
    if audio and (
        not callable(getattr(decoder, "decode", None))
        or pipe.audio_sampling_rate != 32000
        or pipe.audio_latent_channels != 32
        or pipe.audio_channels != 2
    ):
        raise ValueError("expected the native H3 stereo audio decoder")
    model = request.capability.model
    steps = request.capability.steps
    width, height = request.inputs.size
    h, w = request.latent_shape[-2:]
    images = {}
    if first_frame is not None:
        images["image"] = first_frame
    if last_frame is not None:
        images["last_image"] = last_frame

    keyframe_rows = len(images) * h * w // 4
    if references:
        if (
            images
            or pictures
            or getattr(pipe, "transformer_ref", None) is None
            or "references" not in pipe.default_call_parameters
        ):
            raise ValueError("expected a dedicated H3 Ref2VA pipeline")
        images["references"] = [
            MiniMaxH3ImageReference(image=image) for image in references
        ]
    elif pictures:
        if "pictures" not in pipe.default_call_parameters:
            raise ValueError("H3 pipeline does not support semantic pictures")
        images["pictures"] = list(pictures)

    def edit(pipe, i, t, values):
        packed = values["latents"]
        count = values["num_condition_video_rows"]
        rows = packed[count:]
        # Ref2VA uses each encoded image's own geometry, not the output canvas.
        if references:
            if count < len(references) or values["num_condition_audio_rows"] != 0:
                raise ValueError("unexpected H3 image reference layout")
        elif count != keyframe_rows:
            raise ValueError("unsupported H3 video row layout")
        if tuple(pipe.patch_size) != (1, 2, 2):
            raise ValueError("unsupported H3 patch size")
        inputs = {"latents": _grid(rows, request.latent_shape)}
        if audio_latents:
            if (
                pipe.scheduler.step_index != i + 1
                or pipe.audio_scheduler.step_index != i + 1
            ):
                raise RuntimeError("H3 audio and video clocks disagree")
            audio_rows = values["audio_latents"]
            prefix = values["num_condition_audio_rows"]
            length = audio_latent_num_frames(model.frames)
            if (
                type(prefix) is not int
                or prefix < 0
                or not isinstance(audio_rows, torch.Tensor)
                or audio_rows.shape != (prefix + 2 * length, 32)
                or audio_rows.dtype != torch.float32
                or audio_rows.device != packed.device
            ):
                raise ValueError("unsupported H3 audio row layout")
            # Two channel-major blocks. The hook gets a copy without reference rows.
            stereo = audio_rows[prefix:].reshape(2, length, 32).transpose(1, 2)
            inputs["audio_latents"] = checked(stereo, stereo).clone(
                memory_format=torch.contiguous_format
            )
        result = callback(pipe, i, t, inputs) or {}
        if result.keys() - {"latents", "audio_latents"}:
            raise ValueError("unsupported H3 callback output")
        updates = {}
        if "latents" in result:
            video = patchify_video_latents(result["latents"], pipe.patch_size)
            updates["latents"] = torch.cat((packed[:count], video)) if count else video
        if "audio_latents" in result:
            if not audio_latents:
                raise ValueError("audio latent control was not enabled")
            updated = checked(stereo, result["audio_latents"])
            rows = updated.transpose(1, 2).reshape(-1, 32).contiguous()
            updates["audio_latents"] = (
                torch.cat((audio_rows[:prefix], rows)) if prefix else rows
            )
        return updates

    options = dict(
        prompt=request.inputs.prompt,
        height=height,
        width=width,
        **images,
        num_frames=model.frames,
        generator=torch.Generator().manual_seed(request.seed),
        # The H3 grid includes the terminal sigma, so N+1 points cost N evaluations.
        num_inference_steps=steps + 1,
        callback_on_step_end=edit,
        output_type="pil",
    )
    if checkpoint is not None:
        state = checkpoint.run(pipe, options)
        if checkpoint.paused:
            return None
    else:
        state = pipe(**options)
    frames = state.videos[0]
    if not audio:
        return frames
    waveform = state.audio
    if (
        state.sampling_rate != 32000
        or waveform.shape != (1, 2, audio_latent_num_frames(model.frames) * 800)
        or waveform.dtype != torch.float32
        or not torch.isfinite(waveform).all()
    ):
        raise ValueError("invalid H3 decoded audio")
    return frames, waveform[0].detach().cpu().contiguous(), state.sampling_rate
