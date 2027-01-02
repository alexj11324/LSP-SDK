"""Unified, model-agnostic public attention steering entrypoint.

Dispatches ``temporal_attention``, ``text_attention``, ``trajectory_attention``,
``boost_text_kv``, and ``steer_request`` through ``lsp.specs.get_attention_adapter``
with fail-closed capability validation and seamless fallback to the built-in
MiniMax-H3 and Wan attention adapters.
"""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import ExitStack, contextmanager
from typing import Any, Literal

from .contracts import TextCue
from .h3_attention import AttentionEvent
from .specs import (
    AttentionAdapter,
    AttentionCapabilities,
    get_attention_adapter,
    get_codec,
    get_registration,
)

_BUILTIN_FALLBACK_KEYS = frozenset({"minimax-h3", "wan"})


def _builtin_fallback_adapter(pipe: Any) -> AttentionAdapter | None:
    try:
        from .h3_attention import get_h3_attention_adapter

        h3_adapter = get_h3_attention_adapter()
        if h3_adapter.matches_pipe(pipe):
            return h3_adapter
    except ImportError:
        pass

    try:
        from .adapters.wan import get_wan_attention_adapter

        wan_adapter = get_wan_attention_adapter()
        if wan_adapter.matches_pipe(pipe):
            return wan_adapter
    except ImportError:
        pass

    return None


def resolve_attention_adapter(pipe: Any) -> AttentionAdapter:
    """Resolve the ``AttentionAdapter`` for ``pipe``, failing closed if unsupported."""
    if pipe is None:
        raise TypeError("expected a pipeline instance, got None")
    adapter = get_attention_adapter(pipe)
    if adapter is not None:
        return adapter

    tagged = getattr(pipe, "_lsp_model", None)
    if tagged is not None:
        reg = get_registration(tagged)
        if reg.key not in _BUILTIN_FALLBACK_KEYS:
            raise ValueError(
                f"model {reg.key!r} does not advertise an AttentionAdapter"
            )

    fallback = _builtin_fallback_adapter(pipe)
    if fallback is not None:
        return fallback
    raise ValueError(
        f"unsupported pipeline {type(pipe).__name__!r}: no AttentionAdapter available"
    )


def _validate_capabilities(
    adapter: AttentionAdapter,
    *,
    mode: str,
    layers: Sequence[int] | None = None,
    history: int | None = None,
) -> AttentionCapabilities:
    caps = adapter.capabilities
    if not isinstance(caps, AttentionCapabilities):
        raise TypeError("AttentionAdapter.capabilities must be AttentionCapabilities")
    if mode == "temporal" and not caps.temporal_self_attention:
        raise ValueError("model does not support temporal self-attention")
    if mode in ("text", "boost_text_kv") and not caps.text_cross_attention:
        raise ValueError("model does not support text cross-attention")
    if mode == "trajectory" and not caps.trajectory_attention:
        raise ValueError("model does not support trajectory attention")
    if history is not None and (
        type(history) is not int or history < 1 or history > caps.max_history
    ):
        raise ValueError(f"history must be an integer between 1 and {caps.max_history}")
    if layers is not None and caps.max_layers > 0:
        layer_list = tuple(layers)
        if any(
            type(idx) is not int or idx < 0 or idx >= caps.max_layers
            for idx in layer_list
        ):
            raise ValueError(
                f"layer indices must be integers in [0, {caps.max_layers})"
            )
    return caps


def temporal_attention(
    pipe: Any,
    *,
    layers: Sequence[int],
    start: int,
    stop: int,
    mask,
    bias: float,
    history: int = 1,
):
    """Boost selected later queries toward selected reference-frame keys during ``[start, stop)``."""
    adapter = resolve_attention_adapter(pipe)
    _validate_capabilities(adapter, mode="temporal", layers=layers, history=history)
    return adapter.install(
        pipe,
        layers=layers,
        start=start,
        stop=stop,
        mode="temporal",
        mask=mask,
        bias=bias,
        history=history,
    )


def text_attention(
    pipe: Any,
    *,
    prompt: str,
    phrase: str,
    layers: Sequence[int],
    start: int,
    stop: int,
    mask,
    bias: float,
    **options: Any,
):
    """Guide masked video patches toward a unique prompt phrase during ``[start, stop)``."""
    adapter = resolve_attention_adapter(pipe)
    _validate_capabilities(adapter, mode="text", layers=layers)
    return adapter.install(
        pipe,
        layers=layers,
        start=start,
        stop=stop,
        mode="text",
        prompt=prompt,
        phrase=phrase,
        mask=mask,
        bias=bias,
        **options,
    )


def trajectory_attention(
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
    **options: Any,
):
    """Apply a continuous trajectory-following Gaussian attention bias during ``[start, stop)``."""
    adapter = resolve_attention_adapter(pipe)
    _validate_capabilities(adapter, mode="trajectory", layers=layers, history=history)
    return adapter.install(
        pipe,
        layers=layers,
        start=start,
        stop=stop,
        mode="trajectory",
        keys=keys,
        path=path,
        sigma_patch=sigma_patch,
        strength=strength,
        min_sigma=min_sigma,
        history=history,
        shape=shape,
        coord_space=coord_space,
        **options,
    )


def boost_text_kv(
    pipe: Any,
    *,
    prompt: str,
    phrase: str,
    layers: Sequence[int],
    start: int,
    stop: int,
    mask,
    copies: float = 2.0,
    weight_map=None,
    min_sigma: float = 0.0,
    duplicate_kv: bool = False,
):
    """Amplify prompt phrase K/V tokens on masked patches via ``log(copies)`` bias or K/V duplication."""
    adapter = resolve_attention_adapter(pipe)
    _validate_capabilities(adapter, mode="boost_text_kv", layers=layers)
    return adapter.install(
        pipe,
        layers=layers,
        start=start,
        stop=stop,
        mode="boost_text_kv",
        prompt=prompt,
        phrase=phrase,
        mask=mask,
        copies=copies,
        weight_map=weight_map,
        min_sigma=min_sigma,
        duplicate_kv=duplicate_kv,
    )


@contextmanager
def steer_request(pipe: Any, request: Any):
    """Resolve portable ``request.capability.selections`` through the matched ``AttentionAdapter``."""
    adapter = resolve_attention_adapter(pipe)
    custom_steer = getattr(adapter, "steer_request", None)
    if callable(custom_steer):
        with custom_steer(pipe, request) as events:
            yield events
        return

    import torch

    frames, height, width = request.latent_shape[2:]
    codec = get_codec(request.capability.model)
    patch_h, patch_w = codec.grid_patch_size[1], codec.grid_patch_size[2]
    windows = codec.latent_windows(request.capability.model.frames)
    with ExitStack() as active:
        events: list[Any] = []
        for selection in request.capability.selections:
            mask = torch.zeros(
                frames, height // patch_h, width // patch_w, dtype=torch.bool
            )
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
                ctx = text_attention(
                    pipe,
                    prompt=request.inputs.prompt,
                    phrase=selection.phrase,
                    **options,
                )
            else:
                ctx = temporal_attention(
                    pipe,
                    history=getattr(selection, "history", None) or 1,
                    **options,
                )
            events = active.enter_context(ctx)
        yield events


__all__ = [
    "AttentionEvent",
    "boost_text_kv",
    "resolve_attention_adapter",
    "steer_request",
    "temporal_attention",
    "text_attention",
    "trajectory_attention",
]
