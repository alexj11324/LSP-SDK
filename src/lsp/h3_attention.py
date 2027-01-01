"""Scoped video and text attention biases for Diffusers 0.44 MiniMax-H3."""

from collections import Counter
from contextlib import ExitStack, contextmanager

import torch
from diffusers import MiniMaxH3Scheduler, MiniMaxH3Transformer3DModel
from diffusers.models.transformers.transformer_minimax_h3 import (
    MiniMaxH3Attention,
    MiniMaxH3AttnProcessor,
    _apply_rotary_emb,
)

from .contracts import TextCue
from .ops import frame_end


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
            or mask.numel() > 37 * 24 * 42
            or not field.any()
        ):
            raise ValueError("expected a nonempty boolean THW mask up to 37296 tokens")

        if text is None:
            if (
                type(history) is not int
                or not 1 <= history <= 36
                or history >= len(mask)
            ):
                raise ValueError(
                    "history must select 1 to 36 latent frames and leave a target"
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
        expected_time = scheduler.timesteps[step].expand_as(times)
        locked = getattr(pipe, "_lsp_clean_rows", None)
        if locked is not None:
            expected_time = torch.where(
                locked, expected_time.clamp_min(pipe.keyframe_noise_aug), expected_time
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
