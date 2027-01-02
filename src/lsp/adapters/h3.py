"""MiniMax-H3 adapter plugin: pipeline loading, denoiser hooks, and clean/scheduled contexts."""

from __future__ import annotations

import inspect
import math
from contextlib import contextmanager
from typing import Any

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

from ..community import community_only, community_source
from ..contracts import Program, h3_video_latents, is_h3, is_valid_h3_frames
from ..ops import _align_release_to_patches, checked
from ..runtime import DiffusersAdapter
from ..scene import Sample
from ..specs import StepClock
from .base import (
    BaseDenoiserAdapter,
    SchedulePlan,
    _align_affine_from_probe,
    _park_for_dit,
)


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
    _snapshot_download=None,
    _components_manager_cls=None,
    _community_only=None,
):
    community_only_fn = _community_only or community_only
    if community_only_fn():
        from ..community import load_community_pipeline

        if text_encoder is not None:
            raise ValueError("community loading requires its pinned encoder")
        pipe = load_community_pipeline(
            model,
            keyframes=keyframes,
            pictures=pictures,
            references=references,
            audio=audio,
        )
        pipe._lsp_model = model
        return pipe
    blocks = _workflow(
        keyframes=keyframes, pictures=pictures, references=references, audio=audio
    )
    manager_cls = _components_manager_cls or ComponentsManager
    download_fn = _snapshot_download or snapshot_download
    manager = manager_cls()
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
    root = download_fn(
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
        from ..offload import load_h3_int8

        pipe = load_h3_int8(pipe, root, parts, text_encoder=text_encoder)
        pipe._lsp_model = model
        return pipe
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
    pipe._lsp_model = model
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


def shift_threshold(strength: float, *, shift: float = 12.0) -> float:
    """Map linear release strength g in [0, 1] onto H3's shifted sigma curve."""
    if (
        type(strength) not in (int, float)
        or not math.isfinite(strength)
        or not 0.0 <= strength <= 1.0
    ):
        raise ValueError("strength must be a finite number in [0, 1]")
    if type(shift) not in (int, float) or not math.isfinite(shift) or shift <= 0.0:
        raise ValueError("shift must be a positive finite number")
    g = float(strength)
    if g == 0.0:
        return 0.0
    if g == 1.0:
        return 1.0
    s = float(shift)
    return (s * g) / (1.0 + (s - 1.0) * g)


def _shift_threshold_tensor(levels: torch.Tensor, shift: float = 12.0) -> torch.Tensor:
    """Tensor version of shift_threshold preserving exact 0 -> 0 and 1 -> 1."""
    if type(shift) not in (int, float) or not math.isfinite(shift) or shift <= 0.0:
        raise ValueError("shift must be a positive finite number")
    s = float(shift)
    out_dtype = levels.dtype if levels.is_floating_point() else torch.float32
    g = levels.to(dtype=torch.float64)
    shifted = (s * g) / (1.0 + (s - 1.0) * g)
    shifted = torch.where(g == 0.0, torch.zeros_like(shifted), shifted)
    shifted = torch.where(g == 1.0, torch.ones_like(shifted), shifted)
    return shifted.to(dtype=out_dtype)


def _scheduler_flow_shift(pipe) -> float:
    scheduler = getattr(pipe, "scheduler", None)
    cfg = getattr(scheduler, "config", None)
    for candidate in (
        getattr(cfg, "flow_shift", None),
        getattr(scheduler, "shift", None),
        getattr(cfg, "shift", None),
    ):
        if (
            type(candidate) in (int, float)
            and math.isfinite(candidate)
            and candidate > 0.0
        ):
            return float(candidate)
    return 12.0


def _extract_clean_guide_state(anchor):
    prepare_fn = getattr(anchor, "prepare", None)
    if not callable(prepare_fn):
        return None
    try:
        nonlocals = inspect.getclosurevars(prepare_fn).nonlocals
    except TypeError:
        return None
    sample_obj = nonlocals.get("self")
    levels = nonlocals.get("levels")
    if (
        isinstance(sample_obj, Sample)
        and isinstance(levels, torch.Tensor)
        and tuple(levels.shape) == tuple(sample_obj.grid.shape[2:])
    ):
        return sample_obj, levels
    return None


@contextmanager
def _run_scheduled_context(pipe, request, plan, info, *, anchor=None):
    """Execute continuous spatio-temporal g(t, h, w) scheduling on MiniMax-H3."""
    if not isinstance(plan, SchedulePlan):
        raise TypeError("plan must be a SchedulePlan")
    if not isinstance(info, dict):
        raise TypeError("info must be a mutable dict")
    if not is_h3(request.capability.model):
        raise ValueError("scheduled_context requires MiniMax-H3")
    if plan.model is not None and plan.model != request.capability.model:
        raise ValueError("SchedulePlan model does not match request model")
    if plan.patch_size != (2, 2):
        raise ValueError("MiniMax-H3 scheduled_context requires patch_size=(2, 2)")
    transformer = getattr(pipe, "transformer", None)
    if transformer is None:
        raise ValueError(
            "scheduled_context requires pipe.transformer (Ref2VA transformer_ref is unsupported)"
        )
    if getattr(getattr(pipe.scheduler, "config", None), "stochastic_sampling", False):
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
        anchor_val = src if next_sigma == 0.0 else fixed

        if plan.align_drift:
            if next_sigma == 0.0:
                draft_ref = src
            else:
                draft_mix = torch.lerp(
                    src.float(), noise.float(), cell_g_5d * next_sigma
                ).to(src.dtype)
                draft_ref = torch.where(locked_cells, fixed, draft_mix)
            # Measure locked cells from pre-clamp z_model_next (never clamped fixed),
            # and explicitly masked unlocked cells from g-scaled z_next vs draft_mix.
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
        _park_for_dit(pipe, module, args)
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
        if hasattr(pipe, "_lsp_clean_rows"):
            del pipe._lsp_clean_rows
        if hasattr(pipe, "_lsp_expected_times"):
            del pipe._lsp_expected_times
        if hasattr(pipe, "_lsp_schedule_active"):
            del pipe._lsp_schedule_active


@contextmanager
def scheduled_context(pipe, request, plan, info=None):
    """Run MiniMax-H3 with a continuous spatio-temporal g(t, h, w) schedule."""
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
    if not is_h3(request.capability.model):
        raise ValueError("clean_context requires MiniMax-H3")
    transformer = getattr(pipe, "transformer", None)
    if transformer is None:
        raise ValueError(
            "clean_context requires pipe.transformer (Ref2VA transformer_ref is unsupported)"
        )
    if getattr(getattr(pipe.scheduler, "config", None), "stochastic_sampling", False):
        raise ValueError(
            "clean_context does not support stochastic_sampling schedulers"
        )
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
    flow_shift = _scheduler_flow_shift(pipe)
    guide_state = _extract_clean_guide_state(anchor)
    noise = None

    def prepare(module, args, kwargs):
        nonlocal noise
        _park_for_dit(pipe, module, args)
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
            anchor_time = grid.new_tensor(pipe.keyframe_noise_aug)
            if guide_state is not None:
                sample_obj, raw_levels = guide_state
                source = checked(grid, sample_obj.grid.to(grid))
                aligned_levels = _align_release_to_patches(
                    raw_levels.to(device=grid.device, dtype=torch.float32)
                )
                threshold = _shift_threshold_tensor(aligned_levels, flow_shift)
                locked = aligned_levels == 0
                fixed_anchor = (
                    source.float() * anchor_time.float()
                    + noise.float() * (1.0 - anchor_time.float())
                ).to(grid.dtype)

                def hold_clean(x, step, cur_sigma, inputs):
                    if not 0 <= cur_sigma <= 1:
                        raise ValueError("invalid flow sigma")
                    draft = torch.where(
                        cur_sigma > threshold,
                        torch.lerp(source.float(), noise.float(), float(cur_sigma)).to(
                            x.dtype
                        ),
                        x,
                    )
                    return torch.where(
                        locked, source if cur_sigma == 0 else fixed_anchor, draft
                    )

                initial = hold_clean(grid, i, sigma, request.inputs)
                anchor.post = hold_clean
            else:
                initial, locked, anchor.post = anchor.prepare(
                    grid,
                    noise,
                    i,
                    sigma,
                    request.inputs,
                    anchor_time,
                )
            checked(grid, initial)
            # A packed H3 row shares one timestep across all four latent cells;
            # any 2x2 patch touching a locked cell is conservatively locked.
            fixed = locked.reshape(frames, h // 2, 2, w // 2, 2).any((2, 4)).flatten()
            pipe._lsp_clean_rows = fixed
            info.update(
                step=i,
                sigma=sigma,
                flow_shift=flow_shift,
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
        with transformer.register_forward_pre_hook(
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
    if not is_valid_h3_frames(model.frames) or request.latent_shape[
        2
    ] != h3_video_latents(model.frames):
        raise ValueError("unsupported MiniMax-H3 frame count or latent grid")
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


class H3DenoiserAdapter(BaseDenoiserAdapter):
    """``DenoiserHookAdapter`` plugin for MiniMax-H3's dual-clock joint denoiser."""

    def unpack_latents(self, latents: torch.Tensor, request: Any) -> torch.Tensor:
        if not isinstance(latents, torch.Tensor):
            raise TypeError("expected a torch.Tensor for H3 latents")
        if latents.ndim == 2:
            return _grid(latents, request.latent_shape)
        if latents.ndim == 3 and latents.shape[0] == 1:
            return _grid(latents[0], request.latent_shape)
        if (
            latents.ndim == 5
            and latents.shape[0] == 1
            and latents.shape[2:] == request.latent_shape[2:]
        ):
            return latents
        raise ValueError(f"unsupported latent layout {latents.shape}")

    def pack_latents(self, grid: torch.Tensor, request: Any) -> torch.Tensor:
        if (
            isinstance(grid, torch.Tensor)
            and grid.ndim == 5
            and grid.shape[0] == 1
            and grid.shape[2:] == request.latent_shape[2:]
        ):
            return grid
        raise ValueError(f"unsupported latent layout {getattr(grid, 'shape', None)}")

    def unpack_rows(
        self, rows: torch.Tensor, shape: tuple[int, int, int, int, int]
    ) -> torch.Tensor:
        return _grid(rows, shape)

    def pack_rows(
        self, grid: torch.Tensor, patch_size: tuple[int, int, int] = (1, 2, 2)
    ) -> torch.Tensor:
        return patchify_video_latents(grid, patch_size)

    def step_clock(
        self,
        pipe: Any,
        step_index: int,
        timestep: Any,
        values: dict[str, Any],
    ) -> StepClock:
        base = super().step_clock(pipe, step_index, timestep, values)
        audio_sigma = None
        audio_scheduler = getattr(pipe, "audio_scheduler", None)
        if audio_scheduler is not None:
            if "audio_latents" in values:
                if audio_scheduler.step_index != step_index + 1:
                    raise RuntimeError("H3 audio and video clocks disagree")
                audio_sigma = float(audio_scheduler.sigmas[step_index + 1])
            elif (
                getattr(audio_scheduler, "step_index", None) == step_index + 1
                and getattr(audio_scheduler, "sigmas", None) is not None
                and step_index + 1 < len(audio_scheduler.sigmas)
            ):
                audio_sigma = float(audio_scheduler.sigmas[step_index + 1])
        return StepClock(
            step=base.step,
            total_steps=base.total_steps,
            sigma=base.sigma,
            next_sigma=base.next_sigma,
            timestep=base.timestep,
            audio_sigma=audio_sigma,
        )

    def flow_shift(self, pipe: Any) -> float:
        return _scheduler_flow_shift(pipe)

    def clean_context(self, pipe: Any, request: Any, anchor: Any, info: dict[str, Any]):
        return clean_context(pipe, request, anchor, info)

    def scheduled_context(
        self,
        pipe: Any,
        request: Any,
        plan: SchedulePlan,
        info: dict[str, Any],
        *,
        anchor: Any = None,
    ):
        return _run_scheduled_context(pipe, request, plan, info, anchor=anchor)


class H3Adapter(DiffusersAdapter):
    """Local MiniMax-H3 pipeline adapter registered via ``lsp.specs``."""

    def load(self):
        if self.pipe is None:
            if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
                raise RuntimeError("a CUDA GPU with BF16 support is required")
            pipe = load_pipeline(
                self.model,
                keyframes=bool(self.keyframes),
                pictures=bool(self.pictures),
                references=bool(self.references),
                int8_offload=self.int8_offload,
                audio=self.audio,
            )
            if not hasattr(pipe, "_lsp_weights_source"):
                pipe._lsp_weights_source = (
                    community_source()
                    if community_only()
                    else {
                        "repo": self.model.id,
                        "revision": self.model.revision,
                    }
                )
            if not hasattr(pipe, "_lsp_int8_offload"):
                pipe._lsp_int8_offload = bool(self.int8_offload or community_only())
            self.pipe = pipe
        if getattr(self.pipe, "_lsp_model", None) is None:
            try:
                self.pipe._lsp_model = self.model
            except (AttributeError, TypeError):
                pass
        return self.pipe

    def generate(self, request, callback, *, audio_latents=False):
        return generate(
            self.pipe,
            request,
            callback,
            pictures=self.pictures,
            references=self.references,
            audio_latents=audio_latents,
            **self.keyframes,
        )


__all__ = [
    "ComponentsManager",
    "H3Adapter",
    "H3DenoiserAdapter",
    "InputParam",
    "MiniMaxH3Blocks",
    "MiniMaxH3FL2VATextEncoderStep",
    "MiniMaxH3ImageReference",
    "SchedulePlan",
    "_PictureEncoder",
    "_align_affine_from_probe",
    "_extract_clean_guide_state",
    "_grid",
    "_park_for_dit",
    "_run_scheduled_context",
    "_scheduler_flow_shift",
    "_shift_threshold_tensor",
    "_workflow",
    "audio_latent_num_frames",
    "clean_context",
    "generate",
    "insert_step_callback",
    "load_pipeline",
    "patchify_video_latents",
    "scheduled_context",
    "shift_threshold",
    "snapshot_download",
]
