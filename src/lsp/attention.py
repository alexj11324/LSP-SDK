"""Scoped temporal logit bias for Diffusers 0.36 Wan self-attention."""

from collections import Counter
from contextlib import ExitStack, contextmanager

import torch
from diffusers import UniPCMultistepScheduler, WanPipeline, WanTransformer3DModel
from diffusers.models.attention_dispatch import _AttentionBackendRegistry
from diffusers.models.transformers.transformer_wan import WanAttention, WanAttnProcessor


@contextmanager
def temporal_attention(pipe, *, layers, start, stop, mask, bias):
    """Boost selected later queries toward selected first-frame keys during [start, stop)."""
    if (
        not isinstance(pipe, WanPipeline)
        or type(pipe.transformer) is not WanTransformer3DModel
        or pipe.transformer_2 is not None
        or tuple(pipe.transformer.config.patch_size) != (1, 2, 2)
        or type(pipe.scheduler) is not UniPCMultistepScheduler
        or not pipe.scheduler.config.use_flow_sigmas
    ):
        raise ValueError("expected a single Wan T2V transformer with flow UniPC")
    model, scheduler = pipe.transformer, pipe.scheduler
    layers = tuple(layers)
    if (
        not layers
        or any(type(i) is not int or not 0 <= i < len(model.blocks) for i in layers)
        or len(set(layers)) != len(layers)
    ):
        raise ValueError("select distinct Wan block indices")
    if type(start) is not int or type(stop) is not int or not 0 <= start < stop <= 50:
        raise ValueError("invalid step interval")
    limits = torch.finfo(model.dtype)
    if type(bias) not in (float, int) or not limits.tiny <= bias <= limits.max:
        raise ValueError(
            "expected a positive finite bias representable in the model dtype"
        )
    if (
        not isinstance(mask, torch.Tensor)
        or mask.dtype != torch.bool
        or mask.ndim != 3
        or mask.shape[0] < 2
        or mask.numel() > 4096
        or not mask[0].any()
        or not mask[1:].any()
    ):
        raise ValueError(
            "expected a boolean THW mask with reference and target tokens, up to 4096 tokens"
        )

    frames, rows, columns = mask.shape
    keys = mask.clone()
    keys[1:] = False
    queries = mask & ~keys
    scores = None
    step = None
    events = []
    selected = {model.blocks[i].attn1: i for i in layers}

    def prepare(module, args, kwargs):
        nonlocal step, scores
        x, t = kwargs["hidden_states"], kwargs["timestep"]
        if (
            x.ndim != 5
            or x.shape[0] != 1
            or x.shape[2:] != (frames, rows * 2, columns * 2)
        ):
            raise ValueError("mask does not match Wan patch grid")
        # UniPC advances after both classifier-free guidance passes.
        step = scheduler.step_index or 0
        if stop > len(scheduler.timesteps) or not torch.equal(
            t, scheduler.timesteps[step : step + 1]
        ):
            raise ValueError("unexpected Wan timestep or interval")
        if scores is None and start <= step < stop:
            q = queries.to(device=x.device, dtype=model.dtype).reshape(-1, 1)
            scores = (q * bias) * keys.to(x.device).reshape(1, -1)

    def steer(attn, args):
        if step is None or not start <= step < stop:
            return
        x, context, previous, rotary = args
        processor = attn.processor
        if (
            type(processor) is not WanAttnProcessor
            or processor._parallel_config is not None
            or (
                processor._attention_backend
                or _AttentionBackendRegistry.get_active_backend()[0]
            )
            != "native"
            or context is not None
            or previous is not None
            or x.shape[:2] != (1, keys.numel())
        ):
            raise ValueError("unsupported Wan self-attention call")
        events.append((step, selected[attn]))
        return x, None, scores, rotary

    if hasattr(pipe, "_lsp_attention_events"):
        raise RuntimeError("attention context already active")
    slots = {(i, layer) for i in range(start, stop) for layer in layers}
    with ExitStack() as hooks:
        pipe._lsp_attention_slots = slots
        hooks.callback(delattr, pipe, "_lsp_attention_slots")
        pipe._lsp_attention_events = events
        hooks.callback(delattr, pipe, "_lsp_attention_events")
        hooks.enter_context(model.register_forward_pre_hook(prepare, with_kwargs=True))
        for attn in selected:
            if type(attn) is not WanAttention or attn.is_cross_attention:
                raise ValueError("expected Wan self-attention")
            hooks.enter_context(attn.register_forward_pre_hook(steer))
        yield events
    passes = 2 if events and pipe.do_classifier_free_guidance else 1
    if Counter(events) != {slot: passes for slot in slots}:
        raise RuntimeError("missing or repeated Wan attention calls")
