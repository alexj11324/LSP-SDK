"""Scoped video and text attention biases for Diffusers 0.44 MiniMax-H3."""

import math
import numbers
from collections import Counter
from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager, ExitStack, contextmanager
from typing import Any, Literal, NamedTuple

import torch
from diffusers import MiniMaxH3Scheduler, MiniMaxH3Transformer3DModel
from diffusers.models.transformers.transformer_minimax_h3 import (
    MiniMaxH3Attention,
    MiniMaxH3AttnProcessor,
    _apply_rotary_emb,
)

from .contracts import TextCue
from .ops import frame_end, time_at
from .specs import AttentionCapabilities, PreparedStep

_MAX_PATCH_TOKENS = 102 * 24 * 42
_MAX_HISTORY = 101
_QUERY_CHUNK_SIZE = 64


class AttentionEvent(NamedTuple):
    """Per-pass record for trajectory and text K/V attention interventions."""

    step: int
    layer: int
    active_queries: int
    max_bias: float
    sigma: float


@contextmanager
def steer_request(pipe, request):
    """Resolve portable selections against the current canvas and H3 causal windows."""
    frames, height, width = request.latent_shape[2:]
    with ExitStack() as active:
        events = []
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
                # A patch is selected when any of its pixel frames falls in the cue.
                first, last = selection.frames
                for i in range(frames):
                    if frame_end(i) < first or (i and frame_end(i - 1) + 1 >= last):
                        mask[i] = False
                ctx = text_attention(
                    pipe,
                    prompt=request.inputs.prompt,
                    phrase=selection.phrase,
                    **options,
                )
            else:
                ctx = temporal_attention(
                    pipe, history=getattr(selection, "history", None) or 1, **options
                )
            events = active.enter_context(ctx)
        yield events


def temporal_attention(pipe, *, layers, start, stop, mask, bias, history=1):
    """Guide later queries toward masked keys in the first history latent frames.

    With FL2VA keyframes, only history=1 is supported and uses the first anchor.
    """
    return _attention(pipe, layers, start, stop, [(mask, bias, None)], history)


def text_attention(pipe, *, prompt, phrase, layers, start, stop, mask, bias):
    """Guide masked generated video patches toward a unique phrase in [start, stop).

    Wrap the full H3 call, including Qwen3-VL encoding. Nested contexts share the
    event list and must select disjoint (step, layer) pairs.
    """
    return _attention(pipe, layers, start, stop, [(mask, bias, (prompt, phrase))])


def _phrase_tokens(tokenizer, prompt, phrase):
    if not isinstance(prompt, str) or not isinstance(phrase, str) or not phrase.strip():
        raise ValueError("expected a prompt and a nonempty phrase")
    left = prompt.find(phrase)
    if left < 0 or prompt.find(phrase, left + 1) != -1:
        raise ValueError("phrase must occur exactly once in the prompt")
    # H3 tokenizes the prompt verbatim, separately from any FL2VA vision prefix.
    encoded = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
    offsets = encoded["offset_mapping"]
    right = left + len(phrase)
    indices = [i for i, (a, b) in enumerate(offsets) if a < right and b > left]
    if (
        not indices
        or prompt[offsets[indices[0]][0] : offsets[indices[-1]][1]].strip()
        != phrase.strip()
    ):
        raise ValueError("phrase must span complete prompt tokens")
    return encoded["input_ids"], torch.tensor(indices)


@contextmanager
def _attention(pipe, layers, start, stop, targets, history=1, *, isolate=False):
    if getattr(pipe, "transformer_ref", None) is not None:
        raise ValueError("Ref2VA does not support custom attention")
    model, scheduler = pipe.transformer, pipe.scheduler
    if (
        type(model) is not MiniMaxH3Transformer3DModel
        or tuple(model.config.patch_size) != (1, 2, 2)
        or type(scheduler) is not MiniMaxH3Scheduler
    ):
        raise ValueError("expected a MiniMax-H3 transformer and scheduler")
    layers = tuple(layers)
    if (
        not layers
        or any(
            type(i) is not int or not 0 <= i < len(model.transformer_blocks)
            for i in layers
        )
        or len(set(layers)) != len(layers)
    ):
        raise ValueError("select distinct MiniMax-H3 block indices")
    if type(start) is not int or type(stop) is not int or not 0 <= start < stop <= 50:
        raise ValueError("invalid step interval")
    limits = torch.finfo(model.context_embedder.weight.dtype)
    mask, _, text = targets[0]
    groups = []
    for field, bias, fragment in targets:
        if type(bias) not in (float, int) or not limits.tiny <= bias <= limits.max:
            raise ValueError(
                "expected a positive finite bias representable in the attention dtype"
            )
        if (
            not isinstance(field, torch.Tensor)
            or field.shape != mask.shape
            or field.dtype != torch.bool
            or mask.ndim != 3
            or mask.numel() > _MAX_PATCH_TOKENS
            or not field.any()
        ):
            raise ValueError(
                f"expected a nonempty boolean THW mask up to {_MAX_PATCH_TOKENS} tokens"
            )

        if text is None:
            if (
                type(history) is not int
                or not 1 <= history <= _MAX_HISTORY
                or history >= len(mask)
            ):
                raise ValueError(
                    f"history must select 1 to {_MAX_HISTORY} latent frames and leave a target"
                )
            reference_mask, target_mask = mask[:history], mask[history:]
            if not reference_mask.any() or not target_mask.any():
                raise ValueError("temporal attention needs reference and target tokens")
            keys = reference_mask.flatten().nonzero(as_tuple=True)[0]
            queries = (
                target_mask.flatten().nonzero(as_tuple=True)[0] + reference_mask.numel()
            )
        else:
            prompt_ids, keys = _phrase_tokens(pipe.tokenizer, *fragment)
            queries = field.flatten().nonzero(as_tuple=True)[0]
        groups.append((queries, keys, bias))
    if isolate:
        observed = {"prompt_tokens": [len(keys) for _, keys, _ in groups]}
        # Each generated patch has one owner, or no regional phrase at all.
        others = ~torch.stack([field for field, _, _ in targets]).any(0)
        uncovered = others.flatten().nonzero(as_tuple=True)[0]
    selected = {model.transformer_blocks[i].attn: i for i in layers}
    expected = {(i, layer) for i in range(start, stop) for layer in layers}
    step = batches = text_length = None

    has_vision = False

    def check_prompt(module, args, kwargs):
        nonlocal text_length, has_vision
        has_vision = kwargs.get("image_grid_thw") is not None
        ids = kwargs["input_ids"]
        if (
            ids.ndim != 2
            or ids.shape[0] != 1
            or not torch.equal(ids[0, -len(prompt_ids) :], ids.new_tensor(prompt_ids))
        ):
            raise ValueError("Qwen3-VL input does not match the specified prompt")
        text_length = ids.size(1)

    def prepare(module, args, kwargs):
        nonlocal step, batches
        step = scheduler.step_index or 0
        video = kwargs["video_indices"]
        positions = kwargs["position_ids"]
        length = len(positions)
        # FL2VA packs text, keyframes, audio, then the generated video.
        frame_size = mask[0].numel()
        count = len(video) - mask.numel()
        if count > 0 and history != 1:
            raise ValueError(
                "multi-frame history requires video without keyframe conditions"
            )
        conditions, video = video[:count], video[count:]
        packed = torch.cat(
            (kwargs["text_indices"], conditions, kwargs["audio_indices"], video)
        )
        if (
            count not in (0, frame_size, 2 * frame_size)
            or kwargs["hidden_states"].shape[:2] != (1, count + mask.numel())
            or (
                text is None
                and count
                and not torch.equal(
                    positions[conditions[:frame_size]], positions[video[:frame_size]]
                )
            )
            or not torch.equal(packed, torch.arange(length, device=video.device))
            or tuple(axis.unique().numel() for axis in positions[video].unbind(1))
            != mask.shape
        ):
            raise ValueError("mask does not match MiniMax-H3 patch grid")
        # Distinct timestep values cover both modalities. Only video follows this scheduler.
        times = kwargs["timestep"][kwargs["timestep_indices"][video]]
        if (
            scheduler.timesteps is None
            or stop > len(scheduler.timesteps)
            or step >= len(scheduler.timesteps)
        ):
            raise ValueError("unexpected MiniMax-H3 video timestep or interval")
        locked = getattr(pipe, "_lsp_clean_rows", None)
        scheduled = getattr(pipe, "_lsp_expected_times", None)
        if scheduled is not None:
            if scheduled.shape != times.shape:
                raise ValueError("unexpected MiniMax-H3 video timestep or interval")
            expected_time = scheduled.to(device=times.device, dtype=times.dtype)
        else:
            expected_time = scheduler.timesteps[step].expand_as(times)
            if locked is not None:
                expected_time = torch.where(
                    locked,
                    expected_time.clamp_min(pipe.keyframe_noise_aug),
                    expected_time,
                )
        if not torch.equal(times, expected_time):
            raise ValueError("unexpected MiniMax-H3 video timestep or interval")
        if start <= step < stop:
            scores = model.context_embedder.weight.new_zeros(
                (1, length), device=video.device
            )
            if text is None:
                reference = conditions if count else video
            else:
                indices = kwargs["text_indices"]
                prefix = len(indices) - len(prompt_ids)
                reference = indices[prefix:]
                tags = kwargs["token_tags"]
                if (
                    text_length != len(indices)
                    or prefix < 0
                    or bool(prefix) != has_vision
                    or (count and not has_vision)
                    or (prefix and tags[indices[prefix - 1]] != pipe.video_tag)
                    or not (tags[reference] == pipe.text_tag).all()
                ):
                    raise ValueError(
                        "expected live H3 prompt encoding and matching text rows"
                    )
            if isolate:
                observed["clean"] = locked is not None
                for _, keys, _ in groups:
                    scores[0, reference[keys.to(video.device)]] = -torch.inf
            batches = []
            for queries, keys, bias in groups:
                selected_rows = queries.to(video.device)
                if locked is not None:
                    selected_rows = selected_rows[~locked[selected_rows]]
                    if not selected_rows.numel():
                        raise ValueError("attention selects only locked H3 patches")
                    if isolate and len(selected_rows) != len(queries):
                        raise ValueError(
                            "regional targets disagree with clean H3 patches"
                        )
                local = scores.clone() if isolate else scores
                local[0, reference[keys.to(video.device)]] = bias
                batches.append((video[selected_rows], local))
            if isolate and uncovered.numel():
                batches.append((video[uncovered.to(video.device)], scores))

    def steer(attn, args, output):
        if step is None or not start <= step < stop:
            return
        x, rotary, previous = args
        if (
            type(attn.processor) is not MiniMaxH3AttnProcessor
            or attn.processor._parallel_config is not None
            or attn.fused_projections
            or previous is not None
            or x.shape[:2] != (1, batches[0][1].shape[1])
        ):
            raise ValueError("unsupported MiniMax-H3 attention call")
        # Keep the original unmasked result for every other row, including text and audio.
        shape = (-1, attn.head_dim)
        key = attn.norm_k(attn.to_k(x).unflatten(-1, shape))
        key = _apply_rotary_emb(key, *rotary).transpose(1, 2)
        value = attn.to_v(x).unflatten(-1, shape).transpose(1, 2)
        # Bound the masked SDPA fallback even when every video query is selected.
        for rows, scores in batches:
            for chunk in rows.split(64):
                query = attn.norm_q(
                    attn.to_q(x.index_select(1, chunk)).unflatten(-1, shape)
                )
                query = _apply_rotary_emb(
                    query, *(axis.index_select(0, chunk) for axis in rotary)
                )
                guided = (
                    torch.nn.functional.scaled_dot_product_attention(
                        query.transpose(1, 2), key, value, attn_mask=scores
                    )
                    .transpose(1, 2)
                    .flatten(2)
                )
                output.index_copy_(1, chunk, attn.to_out[1](attn.to_out[0](guided)))
        events.append((step, selected[attn]))

    with ExitStack() as hooks:
        if not hasattr(pipe, "_lsp_attention_events"):
            pipe._lsp_attention_events = []
            pipe._lsp_attention_slots = set()
            hooks.callback(delattr, pipe, "_lsp_attention_events")
            hooks.callback(delattr, pipe, "_lsp_attention_slots")
        active = getattr(pipe, "_lsp_attention_slots", None)
        if active is None or active & expected:
            raise RuntimeError(
                "attention context already active for this step and layer"
            )
        active.update(expected)
        hooks.callback(active.difference_update, expected)
        events = pipe._lsp_attention_events
        offset = len(events)
        if text is not None:
            hooks.enter_context(
                pipe.text_encoder.register_forward_pre_hook(
                    check_prompt, with_kwargs=True
                )
            )
        hooks.enter_context(model.register_forward_pre_hook(prepare, with_kwargs=True))
        for attn in selected:
            if type(attn) is not MiniMaxH3Attention:
                raise ValueError("expected MiniMax-H3 self-attention")
            hooks.enter_context(attn.register_forward_hook(steer, prepend=True))
        yield (events, observed) if isolate else events
    if Counter(e for e in events[offset:] if e in expected) != Counter(expected):
        raise RuntimeError("missing or repeated MiniMax-H3 attention calls")


def _is_real_number(value):
    return (
        isinstance(value, numbers.Real)
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _is_float_scalar(value):
    return isinstance(value, numbers.Real) and not isinstance(
        value, (bool, numbers.Integral)
    )


def _validate_h3_pipe(pipe, layers, start, stop):
    if getattr(pipe, "transformer_ref", None) is not None:
        raise ValueError("Ref2VA does not support custom attention")
    model = getattr(pipe, "transformer", None)
    scheduler = getattr(pipe, "scheduler", None)
    if (
        type(model) is not MiniMaxH3Transformer3DModel
        or tuple(model.config.patch_size) != (1, 2, 2)
        or type(scheduler) is not MiniMaxH3Scheduler
    ):
        raise ValueError("expected a MiniMax-H3 transformer and scheduler")
    layers = tuple(layers)
    if (
        not layers
        or any(
            type(i) is not int or not 0 <= i < len(model.transformer_blocks)
            for i in layers
        )
        or len(set(layers)) != len(layers)
    ):
        raise ValueError("select distinct MiniMax-H3 block indices")
    if type(start) is not int or type(stop) is not int or not 0 <= start < stop <= 50:
        raise ValueError("invalid step interval")
    attn_dtype = model.context_embedder.weight.dtype
    return model, scheduler, layers, attn_dtype, torch.finfo(attn_dtype)


def _validate_min_sigma(min_sigma):
    if not _is_real_number(min_sigma) or min_sigma < 0.0:
        raise ValueError("min_sigma must be a finite non-negative number")
    return float(min_sigma)


def _validate_grid_shape(shape, *, history=1):
    if (
        not isinstance(shape, (tuple, list))
        or len(shape) != 3
        or any(type(d) is not int or d <= 0 for d in shape)
    ):
        raise ValueError("shape must be a 3-tuple of positive integers (T, H, W)")
    frames, height, width = shape
    if frames * height * width > _MAX_PATCH_TOKENS or history >= frames:
        raise ValueError(
            "shape must fit within MiniMax-H3 patch limits and exceed history"
        )
    return (frames, height, width)


def _claim_attention_slots(hooks, pipe, expected):
    if not hasattr(pipe, "_lsp_attention_events"):
        pipe._lsp_attention_events = []
        pipe._lsp_attention_slots = set()
        hooks.callback(delattr, pipe, "_lsp_attention_events")
        hooks.callback(delattr, pipe, "_lsp_attention_slots")
    active = getattr(pipe, "_lsp_attention_slots", None)
    if active is None or active & expected:
        raise RuntimeError("attention context already active for this step and layer")
    active.update(expected)
    hooks.callback(active.difference_update, expected)
    return pipe._lsp_attention_events, active


def _validate_step_and_layout(
    kwargs, pipe, scheduler, stop, *, expected_shape=None, require_first_anchor=True
):
    step = scheduler.step_index or 0
    video = kwargs["video_indices"]
    audio = kwargs["audio_indices"]
    text_indices = kwargs["text_indices"]
    positions = kwargs["position_ids"]
    length = len(positions)
    if expected_shape is not None:
        frames, height, width = expected_shape
        frame_size = height * width
        count = len(video) - frames * frame_size
    else:
        if len(audio) > 0:
            count = int((video < audio[0]).sum().item())
        else:
            h_est = int(positions[video, 1].unique().numel())
            w_est = int(positions[video, 2].unique().numel())
            t_est = int(positions[video, 0].unique().numel())
            count = len(video) - t_est * h_est * w_est
        if count < 0 or count >= len(video):
            raise ValueError("mask does not match MiniMax-H3 patch grid")
        gen = video[count:]
        frames, height, width = (
            int(axis.unique().numel()) for axis in positions[gen].unbind(1)
        )
        frame_size = height * width
        if (
            frames <= 0
            or frame_size <= 0
            or frames * frame_size != len(gen)
            or frames * frame_size > _MAX_PATCH_TOKENS
        ):
            raise ValueError("mask does not match MiniMax-H3 patch grid")
    conditions, gen_video = video[:count], video[count:]
    packed = torch.cat((text_indices, conditions, audio, gen_video))
    if (
        count not in (0, frame_size, 2 * frame_size)
        or kwargs["hidden_states"].shape[:2] != (1, count + frames * frame_size)
        or (
            require_first_anchor
            and count
            and not torch.equal(
                positions[conditions[:frame_size]], positions[gen_video[:frame_size]]
            )
        )
        or not torch.equal(packed, torch.arange(length, device=video.device))
        or tuple(int(axis.unique().numel()) for axis in positions[gen_video].unbind(1))
        != (frames, height, width)
    ):
        raise ValueError("mask does not match MiniMax-H3 patch grid")
    times = kwargs["timestep"][kwargs["timestep_indices"][gen_video]]
    if (
        scheduler.timesteps is None
        or scheduler.sigmas is None
        or stop > len(scheduler.timesteps)
        or step >= len(scheduler.timesteps)
        or step >= len(scheduler.sigmas)
    ):
        raise ValueError("unexpected MiniMax-H3 video timestep or interval")
    locked = getattr(pipe, "_lsp_clean_rows", None)
    scheduled = getattr(pipe, "_lsp_expected_times", None)
    if scheduled is not None:
        if scheduled.shape != times.shape:
            raise ValueError("unexpected MiniMax-H3 video timestep or interval")
        expected_time = scheduled.to(device=times.device, dtype=times.dtype)
    else:
        expected_time = scheduler.timesteps[step].expand_as(times)
        if locked is not None:
            expected_time = torch.where(
                locked, expected_time.clamp_min(pipe.keyframe_noise_aug), expected_time
            )
    if not torch.equal(times, expected_time):
        raise ValueError("unexpected MiniMax-H3 video timestep or interval")
    sigma = float(scheduler.sigmas[step].item())
    return (
        step,
        sigma,
        conditions,
        gen_video,
        (frames, height, width),
        count,
        length,
        locked,
    )


def _validate_attn_call(attn, args, seq_len):
    x, rotary, previous = args
    if (
        type(attn.processor) is not MiniMaxH3AttnProcessor
        or attn.processor._parallel_config is not None
        or attn.fused_projections
        or previous is not None
        or x.shape[:2] != (1, seq_len)
    ):
        raise ValueError("unsupported MiniMax-H3 attention call")
    return x, rotary


def _project_kv(attn, x, rotary):
    shape = (-1, attn.head_dim)
    key = attn.norm_k(attn.to_k(x).unflatten(-1, shape))
    if rotary is not None:
        key = _apply_rotary_emb(key, *rotary)
    key = key.transpose(1, 2)
    value = attn.to_v(x).unflatten(-1, shape).transpose(1, 2)
    return key, value


def _recompute_chunk(attn, x, rotary, key, value, chunk, attn_mask, output):
    shape = (-1, attn.head_dim)
    query = attn.norm_q(attn.to_q(x.index_select(1, chunk)).unflatten(-1, shape))
    if rotary is not None:
        query = _apply_rotary_emb(
            query, *(axis.index_select(0, chunk) for axis in rotary)
        )
    guided = (
        torch.nn.functional.scaled_dot_product_attention(
            query.transpose(1, 2), key, value, attn_mask=attn_mask
        )
        .transpose(1, 2)
        .flatten(2)
    )
    output.index_copy_(1, chunk, attn.to_out[1](attn.to_out[0](guided)))


def _parse_key_group(raw_keys, *, history):
    if isinstance(raw_keys, torch.Tensor):
        raw_cpu = raw_keys.detach().to(device="cpu")
        if raw_cpu.dtype == torch.bool:
            if raw_cpu.ndim == 3:
                tk, hk, wk = map(int, raw_cpu.shape)
                if (
                    tk < history
                    or hk <= 0
                    or wk <= 0
                    or raw_cpu.numel() > _MAX_PATCH_TOKENS
                ):
                    raise ValueError(
                        "keys boolean mask must have shape (history|T, H, W) within H3 limits"
                    )
                if tk > history and raw_cpu[history:].any():
                    raise ValueError(
                        "keys must lie within the first history latent frames"
                    )
                ref = raw_cpu[:history]
                if not ref.any():
                    raise ValueError("keys must select at least one reference patch")
                coords = [
                    (int(t), int(y), int(x))
                    for t, y, x in ref.nonzero(as_tuple=False).tolist()
                ]
                inferred = (tk, hk, wk) if tk > history else None
                return coords, inferred, (hk, wk)
            if raw_cpu.ndim == 2:
                hk, wk = map(int, raw_cpu.shape)
                if (
                    hk <= 0
                    or wk <= 0
                    or hk * wk > _MAX_PATCH_TOKENS
                    or not raw_cpu.any()
                ):
                    raise ValueError(
                        "2D keys boolean mask must be nonempty within H3 grid limits"
                    )
                coords = [
                    (0, int(y), int(x))
                    for y, x in raw_cpu.nonzero(as_tuple=False).tolist()
                ]
                return coords, None, (hk, wk)
            raise ValueError("boolean keys mask must be 2D (H, W) or 3D (T, H, W)")
        if (
            raw_cpu.is_floating_point()
            or raw_cpu.is_complex()
            or raw_cpu.ndim != 2
            or raw_cpu.shape[1] != 3
            or raw_cpu.shape[0] == 0
        ):
            raise ValueError(
                "coordinate keys tensor must be a nonempty integer tensor of shape (N, 3)"
            )
        items = raw_cpu.tolist()
    elif isinstance(raw_keys, Sequence) and not isinstance(raw_keys, (str, bytes)):
        if not raw_keys:
            raise ValueError("keys must select at least one reference patch")
        items = raw_keys
    else:
        raise TypeError(
            "keys must be a boolean mask, (t, y, x) coordinate sequence, or group mapping"
        )
    coords = []
    for item in items:
        if (
            not isinstance(item, Sequence)
            or isinstance(item, (str, bytes))
            or len(item) != 3
            or any(type(v) is not int for v in item)
        ):
            raise ValueError("each key coordinate must be an integer (t, y, x) triple")
        t, y, x = item
        if not 0 <= t < history or y < 0 or x < 0:
            raise ValueError(
                "key coordinates must satisfy 0 <= t < history and y, x >= 0"
            )
        coords.append((t, y, x))
    return list(dict.fromkeys(coords)), None, None


def _as_xy_pair(point):
    if isinstance(point, torch.Tensor):
        if (
            point.dtype == torch.bool
            or point.is_complex()
            or point.ndim != 1
            or point.numel() != 2
        ):
            raise ValueError("trajectory point must be a finite (x, y) pair")
        vals = point.detach().cpu().tolist()
        is_float = point.is_floating_point()
    elif (
        isinstance(point, Sequence)
        and not isinstance(point, (str, bytes))
        and len(point) == 2
    ):
        vals = list(point)
        is_float = any(_is_float_scalar(v) for v in vals)
    else:
        raise ValueError("trajectory point must be a finite (x, y) pair")
    x, y = vals
    if not _is_real_number(x) or not _is_real_number(y) or x < 0.0 or y < 0.0:
        raise ValueError("trajectory coordinates must be finite and non-negative")
    return x, y, is_float


def _is_h3_latent_frames(frames: int) -> bool:
    return 37 <= frames <= 102 and (frames - 2) % 5 == 0


def _scale_xy_points(xs, ys, *, any_float, height, width, coord_space="normalized"):
    if coord_space == "normalized":
        if any(x > 1.0 or y > 1.0 for x, y in zip(xs, ys, strict=True)):
            raise ValueError(
                "normalized trajectory coordinates must lie in [0, 1]; "
                "pass coord_space='patch' for patch indices"
            )
        return [
            (float(x) * width - 0.5, float(y) * height - 0.5)
            for x, y in zip(xs, ys, strict=True)
        ]
    if coord_space == "patch":
        if any(x > width - 1 or y > height - 1 for x, y in zip(xs, ys, strict=True)):
            raise ValueError("patch trajectory coordinates exceed the MiniMax-H3 grid")
        return [(float(x), float(y)) for x, y in zip(xs, ys, strict=True)]
    if coord_space == "auto":
        if any(x > 1.0 or y > 1.0 for x, y in zip(xs, ys, strict=True)):
            if any(
                x > width - 1 or y > height - 1 for x, y in zip(xs, ys, strict=True)
            ):
                raise ValueError(
                    "patch trajectory coordinates exceed the MiniMax-H3 grid"
                )
            return [(float(x), float(y)) for x, y in zip(xs, ys, strict=True)]
        if any_float:
            return [
                (float(x) * width - 0.5, float(y) * height - 0.5)
                for x, y in zip(xs, ys, strict=True)
            ]
        raise ValueError(
            "ambiguous integer coordinates in [0, 1]; "
            "specify coord_space='patch' or coord_space='normalized'"
        )
    raise ValueError("coord_space must be 'normalized', 'patch', or 'auto'")


def _interp_uniform(pts, frames):
    n = len(pts)
    if n == 1:
        return torch.tensor([pts[0]] * frames, dtype=torch.float64)
    if n == frames:
        return torch.tensor(pts, dtype=torch.float64)
    clock = "h3_latent" if _is_h3_latent_frames(frames) else "uniform"
    out = []
    for frame in range(frames):
        pos = time_at(frame, frames, clock=clock) * (n - 1)
        lo = math.floor(pos)
        hi = min(lo + 1, n - 1)
        frac = pos - lo
        x = (1.0 - frac) * pts[lo][0] + frac * pts[hi][0]
        y = (1.0 - frac) * pts[lo][1] + frac * pts[hi][1]
        out.append((x, y))
    return torch.tensor(out, dtype=torch.float64)


def _interp_timed(ts, pts, *, any_float_t, frames):
    if len(ts) != len(pts) or not ts:
        raise ValueError("timed trajectory must be nonempty")
    for idx, ti in enumerate(ts):
        if not _is_real_number(ti) or ti < 0.0:
            raise ValueError("trajectory timestamps must be finite and non-negative")
        if idx > 0 and ti <= ts[idx - 1]:
            raise ValueError("trajectory timestamps must be strictly increasing")
    if all(ti <= 1.0 for ti in ts) and any_float_t:
        clock = "h3_latent" if _is_h3_latent_frames(frames) else "uniform"
        t_targets = [float(ti) for ti in ts]
        query_times = [time_at(frame, frames, clock=clock) for frame in range(frames)]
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


def _extract_raw_path(raw_path):
    if callable(raw_path):
        return ("callable", raw_path)
    if isinstance(raw_path, Mapping):
        if not raw_path:
            raise ValueError("trajectory path must be nonempty")
        items = []
        for k, v in raw_path.items():
            if not _is_real_number(k) or k < 0.0:
                raise ValueError(
                    "trajectory map keys must be finite non-negative numbers"
                )
            x, y, is_float_xy = _as_xy_pair(v)
            items.append((k, x, y, _is_float_scalar(k), is_float_xy))
        items.sort(key=lambda item: float(item[0]))
        ts = [item[0] for item in items]
        for idx in range(1, len(ts)):
            if ts[idx] <= ts[idx - 1]:
                raise ValueError("trajectory timestamps must be strictly increasing")
        xs = [item[1] for item in items]
        ys = [item[2] for item in items]
        return (
            "timed",
            ts,
            xs,
            ys,
            any(item[3] for item in items),
            any(item[4] for item in items),
        )
    if isinstance(raw_path, torch.Tensor):
        t = raw_path.detach().cpu()
        if (
            t.dtype == torch.bool
            or t.is_complex()
            or t.ndim != 2
            or t.shape[0] == 0
            or t.shape[1] not in (2, 3)
        ):
            raise ValueError(
                "trajectory tensor must have shape (N, 2) or (N, 3) with real values"
            )
        is_float = t.is_floating_point()
        rows = t.tolist()
        if t.shape[1] == 2:
            xs, ys = [], []
            for x, y in rows:
                if (
                    not _is_real_number(x)
                    or not _is_real_number(y)
                    or x < 0.0
                    or y < 0.0
                ):
                    raise ValueError(
                        "trajectory coordinates must be finite and non-negative"
                    )
                xs.append(x)
                ys.append(y)
            return ("uniform", xs, ys, is_float)
        ts, xs, ys = [], [], []
        for idx, (ti, x, y) in enumerate(rows):
            if (
                not _is_real_number(ti)
                or ti < 0.0
                or not _is_real_number(x)
                or not _is_real_number(y)
                or x < 0.0
                or y < 0.0
            ):
                raise ValueError(
                    "trajectory timestamps and coordinates must be finite and non-negative"
                )
            if idx > 0 and ti <= ts[-1]:
                raise ValueError("trajectory timestamps must be strictly increasing")
            ts.append(ti)
            xs.append(x)
            ys.append(y)
        return ("timed", ts, xs, ys, is_float, is_float)
    if isinstance(raw_path, Sequence) and not isinstance(raw_path, (str, bytes)):
        if not raw_path:
            raise ValueError("trajectory path must be nonempty")
        first = raw_path[0]
        if isinstance(first, torch.Tensor):
            width_pt = first.numel() if first.ndim == 1 else -1
        elif isinstance(first, Sequence) and not isinstance(first, (str, bytes)):
            width_pt = len(first)
        else:
            width_pt = -1
        if width_pt == 2:
            xs, ys, any_float = [], [], False
            for point in raw_path:
                x, y, is_float = _as_xy_pair(point)
                xs.append(x)
                ys.append(y)
                any_float = any_float or is_float
            return ("uniform", xs, ys, any_float)
        if width_pt == 3:
            ts, xs, ys, any_float_t, any_float_xy = [], [], [], False, False
            for idx, point in enumerate(raw_path):
                if isinstance(point, torch.Tensor):
                    if (
                        point.dtype == torch.bool
                        or point.is_complex()
                        or point.ndim != 1
                        or point.numel() != 3
                    ):
                        raise ValueError("timed trajectory waypoint must be (t, x, y)")
                    ti, x, y = point.detach().cpu().tolist()
                    ft = fxy = point.is_floating_point()
                elif (
                    isinstance(point, Sequence)
                    and not isinstance(point, (str, bytes))
                    and len(point) == 3
                ):
                    ti, x, y = point
                    ft = _is_float_scalar(ti)
                    fxy = _is_float_scalar(x) or _is_float_scalar(y)
                else:
                    raise ValueError("timed trajectory waypoint must be (t, x, y)")
                if (
                    not _is_real_number(ti)
                    or ti < 0.0
                    or not _is_real_number(x)
                    or not _is_real_number(y)
                    or x < 0.0
                    or y < 0.0
                ):
                    raise ValueError(
                        "trajectory timestamps and coordinates must be finite and non-negative"
                    )
                if idx > 0 and ti <= ts[-1]:
                    raise ValueError(
                        "trajectory timestamps must be strictly increasing"
                    )
                ts.append(ti)
                xs.append(x)
                ys.append(y)
                any_float_t = any_float_t or ft
                any_float_xy = any_float_xy or fxy
            return ("timed", ts, xs, ys, any_float_t, any_float_xy)
    raise ValueError("unsupported trajectory path format")


def _resolve_path(parsed_path, grid_shape, *, coord_space="normalized"):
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
        return _interp_uniform(pts, frames)
    _, ts, xs, ys, any_float_t, any_float_xy = parsed_path
    pts = _scale_xy_points(
        xs,
        ys,
        any_float=any_float_xy,
        height=height,
        width=width,
        coord_space=coord_space,
    )
    return _interp_timed(ts, pts, any_float_t=any_float_t, frames=frames)


def _validate_strength_eager(raw_strength, *, limits):
    if _is_real_number(raw_strength):
        if not limits.tiny <= raw_strength <= limits.max:
            raise ValueError(
                "expected a positive finite strength representable in the attention dtype"
            )
        return
    if callable(raw_strength):
        return
    if isinstance(raw_strength, torch.Tensor):
        t = raw_strength.detach().cpu()
        if t.dtype == torch.bool or t.is_complex() or t.ndim != 1 or t.numel() == 0:
            raise ValueError("strength schedule must be a nonempty 1D real sequence")
        vals = t.tolist()
    elif isinstance(raw_strength, Sequence) and not isinstance(
        raw_strength, (str, bytes)
    ):
        if not raw_strength:
            raise ValueError("strength schedule must be nonempty")
        vals = raw_strength
    else:
        raise TypeError(
            "strength must be a positive number, per-frame schedule, or callable"
        )
    if any(not _is_real_number(v) or not 0.0 <= v <= limits.max for v in vals):
        raise ValueError(
            "strength schedule values must be finite, non-negative, and representable"
        )


def _resolve_strength(raw_strength, *, frames, history, limits):
    target_frames = frames - history
    if _is_real_number(raw_strength):
        return torch.full((target_frames,), float(raw_strength), dtype=torch.float64)
    if callable(raw_strength):
        vals = [raw_strength(t) for t in range(history, frames)]
        if any(not _is_real_number(v) or not 0.0 <= v <= limits.max for v in vals):
            raise ValueError(
                "strength(t) must return finite non-negative values representable in the attention dtype"
            )
    else:
        seq = (
            raw_strength.detach().cpu().tolist()
            if isinstance(raw_strength, torch.Tensor)
            else list(raw_strength)
        )
        if len(seq) == frames:
            vals = seq[history:]
        elif len(seq) == target_frames:
            vals = seq
        else:
            raise ValueError(
                "strength schedule length must match total or target latent frames"
            )
    if not any(v >= limits.tiny for v in vals):
        raise ValueError("strength must be positive for at least one target frame")
    return torch.tensor([float(v) for v in vals], dtype=torch.float64)


def _max_group_bias(key_coord_groups, active_biases_cpu):
    if len(key_coord_groups) == 1:
        return float(active_biases_cpu[0].max().item())
    owners = {}
    for g_idx, coords in enumerate(key_coord_groups):
        for coord in coords:
            owners.setdefault(coord, []).append(g_idx)
    if all(len(group_ids) == 1 for group_ids in owners.values()):
        return max(float(b.max().item()) for b in active_biases_cpu)
    combos = {tuple(group_ids) for group_ids in owners.values()}
    best = 0.0
    for combo in combos:
        total = active_biases_cpu[combo[0]].float()
        for g_idx in combo[1:]:
            total = total + active_biases_cpu[g_idx].float()
        best = max(best, float(total.max().item()))
    return best


def _compile_trajectory_plan(
    group_specs,
    grid_shape,
    *,
    history,
    sigma_patch,
    attn_dtype,
    limits,
    coord_space="normalized",
):
    frames, height, width = grid_shape
    if history >= frames:
        raise ValueError(
            f"history must select 1 to {_MAX_HISTORY} latent frames and leave a target"
        )
    frame_size = height * width
    target_frames = frames - history
    ys = torch.arange(height, dtype=torch.float64).view(1, height, 1)
    xs = torch.arange(width, dtype=torch.float64).view(1, 1, width)
    key_coord_groups = []
    key_offsets = []
    raw_biases = []
    for coords, spatial_shape, parsed_path, raw_strength in group_specs:
        if spatial_shape is not None and spatial_shape != (height, width):
            raise ValueError("keys mask spatial shape does not match MiniMax-H3 grid")
        if any(y >= height or x >= width for _, y, x in coords):
            raise ValueError("key coordinates exceed the MiniMax-H3 patch grid")
        traj = _resolve_path(parsed_path, grid_shape, coord_space=coord_space)
        strengths = _resolve_strength(
            raw_strength, frames=frames, history=history, limits=limits
        )
        tx = traj[history:, 0].view(target_frames, 1, 1)
        ty = traj[history:, 1].view(target_frames, 1, 1)
        scaled_d2 = ((xs - tx) / sigma_patch) ** 2 + ((ys - ty) / sigma_patch) ** 2
        gauss = strengths.view(target_frames, 1, 1) * torch.exp(-0.5 * scaled_d2)
        raw_biases.append(gauss.reshape(-1).to(dtype=attn_dtype))
        key_coord_groups.append(coords)
        t0 = torch.tensor(
            [y * width + x for t, y, x in coords if t == 0], dtype=torch.long
        )
        tn = torch.tensor(
            [t * frame_size + y * width + x for t, y, x in coords if t > 0],
            dtype=torch.long,
        )
        key_offsets.append((t0, tn))
    any_nonzero = torch.stack([b > 0 for b in raw_biases]).any(0)
    if not any_nonzero.any():
        raise ValueError("trajectory attention produces no nonzero query bias")
    active_local = any_nonzero.nonzero(as_tuple=True)[0]
    active_gen_idx = active_local + history * frame_size
    active_biases = [b[active_local] for b in raw_biases]
    return {
        "grid_shape": grid_shape,
        "key_coord_groups": key_coord_groups,
        "key_offsets": key_offsets,
        "active_gen_idx": active_gen_idx,
        "active_biases": active_biases,
        "full_max_bias": _max_group_bias(key_coord_groups, active_biases),
    }


@contextmanager
def trajectory_attention(
    pipe,
    *,
    layers,
    start,
    stop,
    keys,
    path,
    sigma_patch,
    strength,
    min_sigma=0.0,
    history=1,
    shape=None,
    coord_space: Literal["normalized", "patch", "auto"] = "normalized",
):
    """Apply a continuous trajectory-following Gaussian attention bias in MiniMax-H3.

    For active steps ``start <= step < stop`` with scheduler ``sigma >= min_sigma``,
    each target patch at ``(t, y, x)`` (for ``t >= history``) receives bias
    ``strength(t) * exp(-d^2 / (2 * sigma_patch^2))`` toward reference ``keys``,
    where ``d`` is Euclidean patch distance to ``path[t]``. Supports multi-frame
    ``history > 1`` both with and without FL2VA keyframes (resolving frame 0 from
    condition rows when present and frames ``1..history-1`` from generated rows).
    ``coord_space`` defaults to ``"normalized"`` (mapping ``[0, 1]`` to cell centers
    ``x * width - 0.5``); pass ``"patch"`` for patch indices or ``"auto"`` for
    unambiguous backward compatibility. Yields ``AttentionEvent`` records.
    """
    model, scheduler, layers, attn_dtype, limits = _validate_h3_pipe(
        pipe, layers, start, stop
    )
    if coord_space not in ("normalized", "patch", "auto"):
        raise ValueError("coord_space must be 'normalized', 'patch', or 'auto'")
    min_sigma = _validate_min_sigma(min_sigma)
    if not _is_real_number(sigma_patch) or sigma_patch <= 0.0:
        raise ValueError("sigma_patch must be a positive finite number")
    sigma_patch = float(sigma_patch)
    if type(history) is not int or not 1 <= history <= _MAX_HISTORY:
        raise ValueError(f"history must be an integer between 1 and {_MAX_HISTORY}")
    explicit_shape = (
        _validate_grid_shape(shape, history=history) if shape is not None else None
    )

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
        coords, full_k_shape, spatial_shape = _parse_key_group(raw_k, history=history)
        if full_k_shape is not None:
            if inferred_shape is not None and inferred_shape != full_k_shape:
                raise ValueError("keys masks disagree on MiniMax-H3 grid shape")
            inferred_shape = full_k_shape
        parsed_path = _extract_raw_path(raw_p)
        _validate_strength_eager(raw_s, limits=limits)
        group_specs.append((coords, spatial_shape, parsed_path, raw_s))

    plan = (
        _compile_trajectory_plan(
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

    selected = {model.transformer_blocks[i].attn: i for i in layers}
    expected = {(i, layer) for i in range(start, stop) for layer in layers}
    detailed_events = []
    seen_slots = set()
    step = None
    seq_len = 0
    current_sigma = 0.0
    step_active = False
    active_rows = None
    active_groups = None
    step_max_bias = 0.0

    def prepare(module, args, kwargs):
        nonlocal plan, step, seq_len, current_sigma, step_active
        nonlocal active_rows, active_groups, step_max_bias
        (
            step,
            current_sigma,
            conditions,
            gen_video,
            grid_shape,
            count,
            seq_len,
            locked,
        ) = _validate_step_and_layout(
            kwargs,
            pipe,
            scheduler,
            stop,
            expected_shape=plan["grid_shape"] if plan is not None else inferred_shape,
            require_first_anchor=True,
        )
        if plan is None:
            plan = _compile_trajectory_plan(
                group_specs,
                grid_shape,
                history=history,
                sigma_patch=sigma_patch,
                attn_dtype=attn_dtype,
                limits=limits,
                coord_space=coord_space,
            )
        step_active = False
        active_rows = None
        active_groups = None
        step_max_bias = 0.0
        if not start <= step < stop or current_sigma < min_sigma:
            return
        device = gen_video.device
        sel_idx = plan["active_gen_idx"].to(device)
        sel_biases_cpu = plan["active_biases"]
        if locked is not None:
            keep = ~locked[sel_idx]
            if not keep.any():
                raise ValueError("attention selects only locked H3 patches")
            sel_idx = sel_idx[keep]
            keep_cpu = keep.to(device="cpu")
            sel_biases_cpu = [b[keep_cpu] for b in sel_biases_cpu]
            step_max_bias = _max_group_bias(plan["key_coord_groups"], sel_biases_cpu)
        else:
            step_max_bias = plan["full_max_bias"]
        active_rows = gen_video[sel_idx]
        src0 = conditions if count > 0 else gen_video
        active_groups = []
        for (t0_off, tn_off), bias_cpu in zip(
            plan["key_offsets"], sel_biases_cpu, strict=True
        ):
            parts = []
            if len(t0_off):
                parts.append(src0[t0_off.to(device)])
            if len(tn_off):
                parts.append(gen_video[tn_off.to(device)])
            active_groups.append((torch.cat(parts), bias_cpu.to(device)))
        step_active = True

    def steer(attn, args, output):
        if step is None or not start <= step < stop:
            return
        x, rotary = _validate_attn_call(attn, args, seq_len)
        layer_idx = selected[attn]
        slot = (step, layer_idx)
        if not step_active:
            if slot in seen_slots:
                raise RuntimeError("missing or repeated MiniMax-H3 attention calls")
            seen_slots.add(slot)
            active_slots.discard(slot)
            detailed_events.append(
                AttentionEvent(step, layer_idx, 0, 0.0, current_sigma)
            )
            return
        key, value = _project_kv(attn, x, rotary)
        num_rows = len(active_rows)
        single_group = len(active_groups) == 1
        for offset_row in range(0, num_rows, _QUERY_CHUNK_SIZE):
            end_row = min(offset_row + _QUERY_CHUNK_SIZE, num_rows)
            chunk = active_rows[offset_row:end_row]
            chunk_mask = x.new_zeros((1, 1, end_row - offset_row, seq_len))
            for key_rows, group_bias in active_groups:
                b = group_bias[offset_row:end_row].to(dtype=x.dtype)
                if single_group:
                    chunk_mask[0, 0, :, key_rows] = b[:, None]
                else:
                    chunk_mask[0, 0].index_add_(
                        1, key_rows, b[:, None].expand(-1, len(key_rows))
                    )
            _recompute_chunk(attn, x, rotary, key, value, chunk, chunk_mask, output)
        seen_slots.add(slot)
        pipe_events.append(slot)
        detailed_events.append(
            AttentionEvent(step, layer_idx, num_rows, step_max_bias, current_sigma)
        )

    with ExitStack() as hooks:
        pipe_events, active_slots = _claim_attention_slots(hooks, pipe, expected)
        hooks.enter_context(model.register_forward_pre_hook(prepare, with_kwargs=True))
        for attn in selected:
            if type(attn) is not MiniMaxH3Attention:
                raise ValueError("expected MiniMax-H3 self-attention")
            hooks.enter_context(attn.register_forward_hook(steer, prepend=True))
        yield detailed_events
    if Counter((e.step, e.layer) for e in detailed_events) != Counter(expected):
        raise RuntimeError("missing or repeated MiniMax-H3 attention calls")


@contextmanager
def boost_text_kv(
    pipe,
    *,
    prompt,
    phrase,
    layers,
    start,
    stop,
    mask,
    copies=2.0,
    weight_map=None,
    min_sigma=0.0,
    duplicate_kv=False,
):
    """Amplify prompt phrase K/V tokens on masked patches via soft log(copies) bias or explicit K/V duplication.

    With ``weight_map`` in ``[0, 1]`` (shape ``(T, H, W)`` or ``(H, W)``), each masked
    query ``q`` receives logit bias ``weight_map[q] * log(copies)`` on the phrase's
    prompt tokens during steps ``start <= step < stop`` with ``sigma >= min_sigma``.
    Setting ``duplicate_kv=True`` for integer ``copies >= 2`` concatenates ``copies - 1``
    extra post-RoPE copies of the phrase's K/V tokens directly to verify equivalence.
    Yields a list of ``AttentionEvent(step, layer, active_queries, max_bias, sigma)``.
    """
    model, scheduler, layers, attn_dtype, limits = _validate_h3_pipe(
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
        or mask.numel() > _MAX_PATCH_TOKENS
        or not mask.any()
    ):
        raise ValueError(
            f"expected a nonempty boolean THW mask up to {_MAX_PATCH_TOKENS} tokens"
        )
    if getattr(pipe, "tokenizer", None) is None or not hasattr(
        getattr(pipe, "text_encoder", None), "register_forward_pre_hook"
    ):
        raise ValueError("expected a MiniMax-H3 text encoder and tokenizer")
    prompt_ids, phrase_keys = _phrase_tokens(pipe.tokenizer, prompt, phrase)

    mask_cpu = mask.detach().to(device="cpu")
    grid_shape = tuple(int(d) for d in mask_cpu.shape)
    uniform_bias = None
    active_biases_cpu = None
    if weight_map is None:
        active_gen_idx = mask_cpu.flatten().nonzero(as_tuple=True)[0]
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
            active_gen_idx = selected_mask.flatten().nonzero(as_tuple=True)[0]
            full_max_bias = log_copies
        else:
            effective = torch.where(mask_cpu, w3d, 0.0)
            raw_bias = (effective * log_copies).reshape(-1).to(dtype=attn_dtype)
            active_gen_idx = (raw_bias > 0).nonzero(as_tuple=True)[0]
            if not active_gen_idx.numel():
                raise ValueError("mask and weight_map select no active patches")
            active_biases_cpu = raw_bias[active_gen_idx]
            full_max_bias = float(active_biases_cpu.max().item())

    selected = {model.transformer_blocks[i].attn: i for i in layers}
    expected = {(i, layer) for i in range(start, stop) for layer in layers}
    detailed_events = []
    seen_slots = set()
    step = None
    seq_len = 0
    current_sigma = 0.0
    step_active = False
    active_rows = None
    active_biases = None
    phrase_rows = None
    step_max_bias = 0.0
    text_length = None
    has_vision = False

    def check_prompt(module, args, kwargs):
        nonlocal text_length, has_vision
        has_vision = kwargs.get("image_grid_thw") is not None
        ids = kwargs["input_ids"]
        if (
            ids.ndim != 2
            or ids.shape[0] != 1
            or not torch.equal(ids[0, -len(prompt_ids) :], ids.new_tensor(prompt_ids))
        ):
            raise ValueError("Qwen3-VL input does not match the specified prompt")
        text_length = ids.size(1)

    def prepare(module, args, kwargs):
        nonlocal step, seq_len, current_sigma, step_active
        nonlocal active_rows, active_biases, phrase_rows, step_max_bias
        (
            step,
            current_sigma,
            _conditions,
            gen_video,
            _grid,
            count,
            seq_len,
            locked,
        ) = _validate_step_and_layout(
            kwargs,
            pipe,
            scheduler,
            stop,
            expected_shape=grid_shape,
            require_first_anchor=False,
        )
        step_active = False
        active_rows = None
        active_biases = None
        phrase_rows = None
        step_max_bias = 0.0
        if not start <= step < stop:
            return
        indices = kwargs["text_indices"]
        prefix = len(indices) - len(prompt_ids)
        reference = indices[prefix:]
        tags = kwargs["token_tags"]
        if (
            text_length != len(indices)
            or prefix < 0
            or bool(prefix) != has_vision
            or (count and not has_vision)
            or (prefix and tags[indices[prefix - 1]] != pipe.video_tag)
            or not (tags[reference] == pipe.text_tag).all()
        ):
            raise ValueError("expected live H3 prompt encoding and matching text rows")
        if current_sigma < min_sigma:
            return
        device = gen_video.device
        sel_idx = active_gen_idx.to(device)
        sel_biases_cpu = active_biases_cpu
        if locked is not None:
            keep = ~locked[sel_idx]
            if not keep.any():
                raise ValueError("attention selects only locked H3 patches")
            sel_idx = sel_idx[keep]
            if sel_biases_cpu is not None:
                sel_biases_cpu = sel_biases_cpu[keep.to(device="cpu")]
                step_max_bias = float(sel_biases_cpu.max().item())
            else:
                step_max_bias = full_max_bias
        else:
            step_max_bias = full_max_bias
        active_rows = gen_video[sel_idx]
        active_biases = (
            sel_biases_cpu.to(device) if sel_biases_cpu is not None else None
        )
        phrase_rows = reference[phrase_keys.to(device)]
        step_active = True

    def steer(attn, args, output):
        if step is None or not start <= step < stop:
            return
        x, rotary = _validate_attn_call(attn, args, seq_len)
        layer_idx = selected[attn]
        slot = (step, layer_idx)
        if not step_active:
            if slot in seen_slots:
                raise RuntimeError("missing or repeated MiniMax-H3 attention calls")
            seen_slots.add(slot)
            active_slots.discard(slot)
            detailed_events.append(
                AttentionEvent(step, layer_idx, 0, 0.0, current_sigma)
            )
            return
        key, value = _project_kv(attn, x, rotary)
        num_rows = len(active_rows)
        if duplicate_kv:
            extra = int(copies) - 1
            dup_key = torch.cat(
                (key, key.index_select(2, phrase_rows).repeat(1, 1, extra, 1)), dim=2
            )
            dup_value = torch.cat(
                (value, value.index_select(2, phrase_rows).repeat(1, 1, extra, 1)),
                dim=2,
            )
            for chunk in active_rows.split(_QUERY_CHUNK_SIZE):
                _recompute_chunk(
                    attn, x, rotary, dup_key, dup_value, chunk, None, output
                )
        elif active_biases is None:
            scores = x.new_zeros((1, seq_len))
            scores[0, phrase_rows] = uniform_bias
            for chunk in active_rows.split(_QUERY_CHUNK_SIZE):
                _recompute_chunk(attn, x, rotary, key, value, chunk, scores, output)
        else:
            for offset_row in range(0, num_rows, _QUERY_CHUNK_SIZE):
                end_row = min(offset_row + _QUERY_CHUNK_SIZE, num_rows)
                chunk = active_rows[offset_row:end_row]
                chunk_mask = x.new_zeros((1, 1, end_row - offset_row, seq_len))
                b = active_biases[offset_row:end_row].to(dtype=x.dtype)
                chunk_mask[0, 0, :, phrase_rows] = b[:, None]
                _recompute_chunk(attn, x, rotary, key, value, chunk, chunk_mask, output)
        seen_slots.add(slot)
        pipe_events.append(slot)
        detailed_events.append(
            AttentionEvent(step, layer_idx, num_rows, step_max_bias, current_sigma)
        )

    with ExitStack() as hooks:
        pipe_events, active_slots = _claim_attention_slots(hooks, pipe, expected)
        hooks.enter_context(
            pipe.text_encoder.register_forward_pre_hook(check_prompt, with_kwargs=True)
        )
        hooks.enter_context(model.register_forward_pre_hook(prepare, with_kwargs=True))
        for attn in selected:
            if type(attn) is not MiniMaxH3Attention:
                raise ValueError("expected MiniMax-H3 self-attention")
            hooks.enter_context(attn.register_forward_hook(steer, prepend=True))
        yield detailed_events
    if Counter((e.step, e.layer) for e in detailed_events) != Counter(expected):
        raise RuntimeError("missing or repeated MiniMax-H3 attention calls")


_H3_ATTENTION_CAPABILITIES = AttentionCapabilities(
    temporal_self_attention=True,
    text_cross_attention=True,
    trajectory_attention=True,
    spatial_mask_isolation=True,
    max_layers=50,
    max_history=_MAX_HISTORY,
    supports_cfg_passes=False,
)


class H3AttentionAdapter:
    """MiniMax-H3 implementation of the ``specs.AttentionAdapter`` plugin protocol."""

    @property
    def capabilities(self) -> AttentionCapabilities:
        return _H3_ATTENTION_CAPABILITIES

    def matches_pipe(self, pipe: Any) -> bool:
        scheduler = getattr(pipe, "scheduler", None)
        if type(scheduler) is not MiniMaxH3Scheduler:
            return False
        model = getattr(pipe, "transformer", None)
        return (
            type(model) is MiniMaxH3Transformer3DModel
            or getattr(pipe, "transformer_ref", None) is not None
        )

    def transformer_blocks(self, pipe: Any) -> Sequence[torch.nn.Module]:
        if getattr(pipe, "transformer_ref", None) is not None:
            raise ValueError("Ref2VA does not support custom attention")
        model = getattr(pipe, "transformer", None)
        if type(model) is not MiniMaxH3Transformer3DModel:
            raise ValueError("expected a MiniMax-H3 transformer")
        return model.transformer_blocks

    def prepare_step(
        self,
        pipe: Any,
        step: int,
        timestep: Any,
        hidden_states: torch.Tensor,
    ) -> PreparedStep:
        if type(step) is not int or step < 0:
            raise ValueError("step must be a non-negative integer")
        scheduler = getattr(pipe, "scheduler", None)
        sigma: float | None = None
        sigmas = getattr(scheduler, "sigmas", None)
        if sigmas is not None and step < len(sigmas):
            sigma = float(sigmas[step].item())
        elif isinstance(timestep, torch.Tensor) and timestep.numel() > 0:
            sigma = 1.0 - float(timestep.detach().float().reshape(-1)[0].item())
        elif isinstance(timestep, numbers.Real) and not isinstance(timestep, bool):
            sigma = 1.0 - float(timestep)
        payload = {
            "shape": tuple(hidden_states.shape)
            if isinstance(hidden_states, torch.Tensor)
            else None,
        }
        return PreparedStep(
            step=step,
            sigma=sigma,
            active=True,
            passes_per_step=1,
            payload=payload,
        )

    def temporal_attention(
        self, pipe: Any, *, layers, start, stop, mask, bias, history=1
    ):
        return temporal_attention(
            pipe,
            layers=layers,
            start=start,
            stop=stop,
            mask=mask,
            bias=bias,
            history=history,
        )

    def text_attention(
        self, pipe: Any, *, prompt, phrase, layers, start, stop, mask, bias
    ):
        return text_attention(
            pipe,
            prompt=prompt,
            phrase=phrase,
            layers=layers,
            start=start,
            stop=stop,
            mask=mask,
            bias=bias,
        )

    def trajectory_attention(
        self,
        pipe: Any,
        *,
        layers,
        start,
        stop,
        keys,
        path,
        sigma_patch,
        strength,
        min_sigma=0.0,
        history=1,
        shape=None,
        coord_space: Literal["normalized", "patch", "auto"] = "normalized",
    ):
        return trajectory_attention(
            pipe,
            layers=layers,
            start=start,
            stop=stop,
            keys=keys,
            path=path,
            sigma_patch=sigma_patch,
            strength=strength,
            min_sigma=min_sigma,
            history=history,
            shape=shape,
            coord_space=coord_space,
        )

    def boost_text_kv(
        self,
        pipe: Any,
        *,
        prompt,
        phrase,
        layers,
        start,
        stop,
        mask,
        copies=2.0,
        weight_map=None,
        min_sigma=0.0,
        duplicate_kv=False,
    ):
        return boost_text_kv(
            pipe,
            prompt=prompt,
            phrase=phrase,
            layers=layers,
            start=start,
            stop=stop,
            mask=mask,
            copies=copies,
            weight_map=weight_map,
            min_sigma=min_sigma,
            duplicate_kv=duplicate_kv,
        )

    def steer_request(self, pipe: Any, request: Any):
        return steer_request(pipe, request)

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
            return temporal_attention(
                pipe, layers=layers, start=start, stop=stop, **opts
            )
        if mode == "text":
            return text_attention(pipe, layers=layers, start=start, stop=stop, **opts)
        if mode == "trajectory":
            return trajectory_attention(
                pipe, layers=layers, start=start, stop=stop, **opts
            )
        if mode == "boost_text_kv":
            return boost_text_kv(pipe, layers=layers, start=start, stop=stop, **opts)
        raise ValueError(f"unsupported MiniMax-H3 attention mode {mode!r}")


_H3_ADAPTER_SINGLETON = H3AttentionAdapter()


def get_h3_attention_adapter() -> H3AttentionAdapter:
    """Return the singleton MiniMax-H3 ``AttentionAdapter``."""
    return _H3_ADAPTER_SINGLETON
