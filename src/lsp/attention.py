"""Unified, model-agnostic public attention steering entrypoint.

Dispatches ``temporal_attention``, ``text_attention``, ``trajectory_attention``,
``boost_text_kv``, and ``steer_request`` through ``lsp.specs.get_attention_adapter``
with fail-closed capability validation and seamless fallback to the built-in
MiniMax-H3 and Wan attention adapters.
"""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import ExitStack, contextmanager
from typing import Any, Literal, NamedTuple

from .contracts import TextCue
from .specs import (
    AttentionAdapter,
    AttentionCapabilities,
    get_attention_adapter,
    get_codec,
    get_registration,
)

_BUILTIN_FALLBACK_KEYS = frozenset({"minimax-h3", "wan"})


class AttentionEvent(NamedTuple):
    """Per-pass record for trajectory and text K/V attention interventions."""

    step: int
    layer: int
    active_queries: int
    max_bias: float
    sigma: float


def _materialize_layers(layers: Any) -> tuple[Any, ...]:
    if isinstance(layers, (str, bytes)):
        raise TypeError("layers must be a sequence of integer layer indices")
    return tuple(layers)


class _CombinedEvents(list):
    """Live combined view over multiple per-selection event lists."""

    def __init__(self, sources: Sequence[list[Any]]) -> None:
        super().__init__()
        self._sources: list[list[Any]] = list(sources)
        self._offsets: list[int] = [0] * len(self._sources)
        self._sync()

    def _sync(self) -> None:
        for idx, src in enumerate(self._sources):
            seen = self._offsets[idx]
            cur = len(src)
            if cur > seen:
                super().extend(src[seen:cur])
                self._offsets[idx] = cur

    def __len__(self) -> int:
        self._sync()
        return super().__len__()

    def __bool__(self) -> bool:
        self._sync()
        return super().__len__() > 0

    def __iter__(self):
        self._sync()
        return super().__iter__()

    def __getitem__(self, index):
        self._sync()
        return super().__getitem__(index)

    def __contains__(self, item: object) -> bool:
        self._sync()
        return super().__contains__(item)

    def __eq__(self, other: object) -> bool:
        self._sync()
        return super().__eq__(other)

    def __repr__(self) -> str:
        self._sync()
        return super().__repr__()


def _builtin_fallback_adapter(
    pipe: Any, *, key: str | None = None
) -> AttentionAdapter | None:
    if key is None or key == "minimax-h3":
        try:
            from .h3_attention import get_h3_attention_adapter

            h3_adapter = get_h3_attention_adapter()
            if h3_adapter.matches_pipe(pipe):
                return h3_adapter
        except ImportError:
            pass

    if key is None or key == "wan":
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
        if not adapter.matches_pipe(pipe):
            raise ValueError(
                f"registered AttentionAdapter {type(adapter).__name__!r} does not match "
                f"pipeline {type(pipe).__name__!r}"
            )
        return adapter

    tagged = getattr(pipe, "_lsp_model", None)
    if tagged is not None:
        reg = get_registration(tagged)
        if reg.key not in _BUILTIN_FALLBACK_KEYS:
            raise ValueError(
                f"model {reg.key!r} does not advertise an AttentionAdapter"
            )
        fallback = _builtin_fallback_adapter(pipe, key=reg.key)
        if fallback is not None:
            return fallback
        raise ValueError(
            f"pipeline {type(pipe).__name__!r} does not match tagged model {reg.key!r}"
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
        layer_list = _materialize_layers(layers)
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
    layer_tuple = _materialize_layers(layers)
    _validate_capabilities(
        adapter, mode="temporal", layers=layer_tuple, history=history
    )
    return adapter.install(
        pipe,
        layers=layer_tuple,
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
    layer_tuple = _materialize_layers(layers)
    _validate_capabilities(adapter, mode="text", layers=layer_tuple)
    return adapter.install(
        pipe,
        layers=layer_tuple,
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
    layer_tuple = _materialize_layers(layers)
    _validate_capabilities(
        adapter, mode="trajectory", layers=layer_tuple, history=history
    )
    return adapter.install(
        pipe,
        layers=layer_tuple,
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
    layer_tuple = _materialize_layers(layers)
    _validate_capabilities(adapter, mode="boost_text_kv", layers=layer_tuple)
    return adapter.install(
        pipe,
        layers=layer_tuple,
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
    for selection in request.capability.selections:
        layer_tuple = _materialize_layers(selection.layers)
        if isinstance(selection, TextCue):
            _validate_capabilities(adapter, mode="text", layers=layer_tuple)
        else:
            history = getattr(selection, "history", None) or 1
            _validate_capabilities(
                adapter, mode="temporal", layers=layer_tuple, history=history
            )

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
        entered_lists: list[list[Any]] = []
        seen_ids: set[int] = set()
        for selection in request.capability.selections:
            mask = torch.zeros(
                frames, height // patch_h, width // patch_w, dtype=torch.bool
            )
            x, y, right, bottom = selection.mask_xyxy
            mask[:, y:bottom, x:right] = True
            options = {
                "layers": _materialize_layers(selection.layers),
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
            sub_events = active.enter_context(ctx)
            if sub_events is not None and id(sub_events) not in seen_ids:
                seen_ids.add(id(sub_events))
                entered_lists.append(sub_events)

        if not entered_lists:
            yield []
        elif len(entered_lists) == 1:
            yield entered_lists[0]
        else:
            combined = _CombinedEvents(entered_lists)
            try:
                yield combined
            finally:
                combined._sync()


__all__ = [
    "AttentionEvent",
    "boost_text_kv",
    "resolve_attention_adapter",
    "steer_request",
    "temporal_attention",
    "text_attention",
    "trajectory_attention",
]
