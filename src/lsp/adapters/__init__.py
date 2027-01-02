"""Model adapter plugins for LSP-SDK (base orchestration, MiniMax-H3, Qwen-Image)."""

from __future__ import annotations

from importlib import import_module

from . import base, qwen_image

_LAZY_SUBMODULES = frozenset({"h3", "wan"})
_LAZY_EXPORTS = {
    "BaseDenoiserAdapter": ("base", "BaseDenoiserAdapter"),
    "PipelineAdapter": ("base", "PipelineAdapter"),
    "SchedulePlan": ("base", "SchedulePlan"),
    "scheduled_context": ("base", "scheduled_context"),
    "QwenImageAdapter": ("qwen_image", "QwenImageAdapter"),
    "QwenImageDenoiserAdapter": ("qwen_image", "QwenImageDenoiserAdapter"),
    "H3Adapter": ("h3", "H3Adapter"),
    "H3DenoiserAdapter": ("h3", "H3DenoiserAdapter"),
}


def __getattr__(name: str):
    if name in _LAZY_SUBMODULES:
        return import_module(f"{__name__}.{name}")
    target = _LAZY_EXPORTS.get(name)
    if target is not None:
        mod_name, attr_name = target
        mod = import_module(f"{__name__}.{mod_name}")
        return getattr(mod, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "BaseDenoiserAdapter",
    "H3Adapter",
    "H3DenoiserAdapter",
    "PipelineAdapter",
    "QwenImageAdapter",
    "QwenImageDenoiserAdapter",
    "SchedulePlan",
    "base",
    "h3",
    "qwen_image",
    "scheduled_context",
]
