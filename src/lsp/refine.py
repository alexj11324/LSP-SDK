"""Trusted local decoder feedback for the pinned image and video adapters."""

import inspect
import math
import sys
from collections.abc import Callable, Mapping, Sequence
from copy import copy
from dataclasses import dataclass, field
from functools import partial
from types import MethodType, SimpleNamespace
from typing import Any

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .contracts import (
    Model,
    h3_model,
    h3_video_latents,
    is_h3,
    is_valid_h3_frames,
)
from .offload import ensure_vae_onloaded
from .ops import checked, region_mask
from .scene import (
    Sample,
    _parse_scaling_shift,
    _pixel_norm_stats,
    _pixel_shuffle_5d,
    _pixel_stats,
)
from .specs import CodecSpec, get_codec, is_registered_model

_is_h3_frames = is_valid_h3_frames
_h3_video_latents = h3_video_latents
_is_h3_model = is_h3
_ensure_vae_onloaded = ensure_vae_onloaded


def _is_supported_model(model: Model) -> bool:
    return is_registered_model(model)


def _build_vae_denorm(
    vae, codec: CodecSpec, z_dim: int, device, vae_dtype, *, h3: bool
):
    config = getattr(vae, "config", None)
    source = codec.vae_stats_source
    if source == "none":
        return lambda z: z.to(vae_dtype)
    if source == "config_mean_std":
        if config is None or not all(
            hasattr(config, key) for key in ("latents_mean", "latents_std")
        ):
            raise ValueError("unsupported VAE configuration")
        raw_mean = config.latents_mean
        raw_std = config.latents_std
        if raw_mean is None or raw_std is None:
            raise ValueError("invalid VAE normalization")
        try:
            mean_1d = torch.tensor(raw_mean, device=device, dtype=vae_dtype)
            std_1d = torch.tensor(raw_std, device=device, dtype=vae_dtype)
        except (TypeError, ValueError, RuntimeError) as exc:
            raise ValueError("invalid VAE normalization") from exc
        if (
            mean_1d.ndim != 1
            or std_1d.ndim != 1
            or mean_1d.numel() != z_dim
            or std_1d.numel() != z_dim
            or not torch.isfinite(mean_1d).all()
            or not torch.isfinite(std_1d).all()
            or not (std_1d > 0).all()
        ):
            raise ValueError("invalid VAE normalization")
        mean = mean_1d.view(1, z_dim, 1, 1, 1)
        std = std_1d.view(1, z_dim, 1, 1, 1)
        if h3:
            return lambda z: z.to(vae_dtype) * std + mean
        return lambda z: z.to(vae_dtype) / std.reciprocal() + mean
    if source == "config_scaling_shift":
        scaling, shift = _parse_scaling_shift(config)
        return lambda z: z.to(vae_dtype) / scaling + shift
    raise ValueError(f"unsupported vae_stats_source: {source!r}")


def _decoded_to_pixels(
    decoded: torch.Tensor, codec: CodecSpec, *, clamp_unit: bool
) -> torch.Tensor:
    if codec.pixel_norm.kind == "minus_one_to_one":
        pixels = (decoded.float() + 1) / 2
        return pixels.clamp(0, 1) if clamp_unit else pixels
    p_mean, p_std = _pixel_norm_stats(decoded.float(), codec.pixel_norm)
    return (decoded.float() * p_std + p_mean).clamp(0, 1)


def _infer_expected_frames(model: Model, codec: CodecSpec, t_lat: int) -> int | None:
    if t_lat <= 0:
        return None
    if _is_h3_model(model):
        inferred = (
            ((t_lat - 2) // 5) * 17 + 5 if t_lat >= 2 and (t_lat - 2) % 5 == 0 else -1
        )
        return inferred if is_valid_h3_frames(inferred) else None
    if codec.video_latents(model.frames) == t_lat:
        return model.frames
    if not codec.variable_duration:
        return None
    if codec.frame_end_fn is not None:
        end = codec.frame_end_fn(t_lat - 1)
        if type(end) is not int or end < 0:
            return None
        candidate = end + 1
    elif codec.temporal_compression == 1:
        candidate = t_lat
    else:
        candidate = 1 + (t_lat - 1) * codec.temporal_compression
    if codec.is_valid_frames(candidate) and codec.video_latents(candidate) == t_lat:
        return candidate
    return None


def red_loss(pixels, mask):
    """Mean squared error to red within the selected RGB region, in [0, 1]."""
    target = pixels.new_tensor([1, 0, 0]).view(1, 3, 1, 1, 1)
    return ((pixels - target).square() * mask).sum() / (3 * mask.sum())


def _checkpoint_h3(vae):
    if (
        getattr(vae.config, "latent_channels", None) != 24
        or any(p.dtype != torch.float32 for p in vae.parameters())
        or not callable(getattr(vae, "_decode_clip", None))
        or not hasattr(vae, "decoder")
    ):
        raise ValueError("unsupported H3 VAE configuration")
    _ensure_vae_onloaded(vae, backward=True)
    # Share frozen weights but keep checkpointing local to this decode. Diffusers
    # still owns spatial tiling, temporal overlap and the final cross-fades.
    local = copy(vae)
    decoder = copy(vae.decoder)
    local._modules = dict(vae._modules, decoder=decoder)
    decoder.gradient_checkpointing = True
    decoder._gradient_checkpointing_func = partial(checkpoint, use_reentrant=False)
    local._decode_clip = partial(checkpoint, local._decode_clip, use_reentrant=False)
    return local


_CLAMP_NAMES = frozenset(("clamp", "clamp_", "clip", "clip_"))


def _is_positive_int(value: Any) -> bool:
    return type(value) is int and value > 0


def _unpatchify_5d(x: torch.Tensor, patch_size: int) -> torch.Tensor:
    if patch_size == 1:
        return x
    if x.ndim != 5:
        raise ValueError(f"Invalid input shape: {x.shape}")
    batch_size, c_patches, frames, height, width = x.shape
    patch_area = patch_size * patch_size
    if c_patches % patch_area != 0:
        raise ValueError(
            f"Invalid channel count {c_patches} for patch_size={patch_size}"
        )
    channels = c_patches // patch_area
    x = x.view(batch_size, channels, patch_size, patch_size, frames, height, width)
    x = x.permute(0, 1, 4, 5, 3, 6, 2).contiguous()
    return x.view(batch_size, channels, frames, height * patch_size, width * patch_size)


def _resolve_vae_module_attr(vae: Any, *names: str) -> Any:
    for cls in type(vae).__mro__:
        if cls is object:
            continue
        mod = sys.modules.get(cls.__module__)
        if mod is None:
            continue
        for name in names:
            value = getattr(mod, name, None)
            if value is not None:
                return value
    return None


def _resolve_vae_unpatchify(vae: Any) -> Callable[[torch.Tensor, int], torch.Tensor]:
    fn = _resolve_vae_module_attr(vae, "unpatchify", "_unpatchify")
    return fn if callable(fn) else _unpatchify_5d


def _method_clamps_output(fn: Any) -> bool:
    """Detect structurally whether a VAE decode method clamps its output."""
    if fn is None:
        return True
    target = getattr(fn, "__func__", fn)
    try:
        unwrapped = inspect.unwrap(target)
    except ValueError:
        unwrapped = target
    code = getattr(unwrapped, "__code__", None)
    if code is None:
        return True
    return bool(_CLAMP_NAMES.intersection(code.co_names))


def _validate_causal_tile_geometry(
    vae: Any,
) -> tuple[int, int, int, int, int, int | None]:
    sr = getattr(vae, "spatial_compression_ratio", None)
    min_h = getattr(vae, "tile_sample_min_height", None)
    min_w = getattr(vae, "tile_sample_min_width", None)
    stride_h = getattr(vae, "tile_sample_stride_height", None)
    stride_w = getattr(vae, "tile_sample_stride_width", None)
    if not all(_is_positive_int(v) for v in (sr, min_h, min_w, stride_h, stride_w)):
        raise ValueError("invalid VAE tiling configuration")
    if stride_h > min_h or stride_w > min_w:
        raise ValueError("VAE tile stride must not exceed tile minimum size")
    if min_h % sr != 0 or min_w % sr != 0 or stride_h % sr != 0 or stride_w % sr != 0:
        raise ValueError(
            "VAE tile dimensions and strides must be divisible by spatial_compression_ratio"
        )
    patch_size = getattr(getattr(vae, "config", None), "patch_size", None)
    if patch_size is not None:
        if not _is_positive_int(patch_size):
            raise ValueError(f"invalid VAE patch_size: {patch_size!r}")
        if sr % patch_size != 0:
            raise ValueError(
                "VAE spatial_compression_ratio must be divisible by patch_size"
            )
    return sr, min_h, min_w, stride_h, stride_w, patch_size


def _causal_cache_spec(vae: Any) -> tuple[int, bool, bool] | None:
    """Detect causal-cache VAEs (tiled or untiled) structurally (no class/model names)."""
    for attr in ("_decode", "clear_cache", "post_quant_conv", "decoder"):
        if not callable(getattr(vae, attr, None)):
            return None

    cached_counts = getattr(vae, "_cached_conv_counts", None)
    dec_conv_count = (
        cached_counts.get("decoder")
        if isinstance(cached_counts, Mapping)
        else cached_counts
    )
    if not _is_positive_int(dec_conv_count):
        return None

    patch_size = getattr(getattr(vae, "config", None), "patch_size", None)
    if patch_size is not None and not _is_positive_int(patch_size):
        return None

    decoder_fn = getattr(vae.decoder, "forward", vae.decoder)
    try:
        params = inspect.signature(decoder_fn).parameters
    except (TypeError, ValueError):
        return None
    has_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    if not has_var_kw and not ({"feat_cache", "feat_idx"} <= params.keys()):
        return None
    accepts_first_chunk = has_var_kw or ("first_chunk" in params)

    use_tiling = bool(getattr(vae, "use_tiling", False))
    if use_tiling:
        for attr in ("tiled_decode", "blend_v", "blend_h"):
            if not callable(getattr(vae, attr, None)):
                return None
        try:
            _validate_causal_tile_geometry(vae)
        except ValueError:
            return None

    return dec_conv_count, accepts_first_chunk, use_tiling


_CAUSAL_CACHE_SCALAR_TYPES = (str, int, float, bool, bytes)


def _decode_causal_sequence(
    local: Any,
    tile_z: torch.Tensor,
    *,
    dec_conv_count: int,
    accepts_first_chunk: bool,
    checkpoint_steps: bool,
    post_quant_per_step: bool = True,
    step_layouts: list[tuple[tuple[Any, ...], tuple[int, ...], tuple[Any, ...]] | None]
    | None = None,
) -> torch.Tensor:
    """Decode one spatial tile across T frames with fresh local caches and optional per-step checkpointing."""
    num_frames = tile_z.shape[2]

    def _call_decoder(
        t_in: torch.Tensor, feat_cache: list[Any], *, first_chunk: bool
    ) -> torch.Tensor:
        if accepts_first_chunk:
            return local.decoder(
                t_in,
                feat_cache=feat_cache,
                feat_idx=[0],
                first_chunk=first_chunk,
            )
        return local.decoder(
            t_in,
            feat_cache=feat_cache,
            feat_idx=[0],
        )

    x_all = None if post_quant_per_step else local.post_quant_conv(tile_z)
    step_src = tile_z if post_quant_per_step else x_all
    do_step_ckpt = (
        checkpoint_steps
        and num_frames > 1
        and torch.is_grad_enabled()
        and step_src.requires_grad
    )

    if not do_step_ckpt:
        feat_cache: list[Any] = [None] * dec_conv_count
        time_chunks = []
        for k in range(num_frames):
            t_in = (
                local.post_quant_conv(tile_z[:, :, k : k + 1, :, :])
                if post_quant_per_step
                else x_all[:, :, k : k + 1, :, :]
            )
            time_chunks.append(_call_decoder(t_in, feat_cache, first_chunk=(k == 0)))
        return torch.cat(time_chunks, dim=2)

    # Pure-functional per-step checkpoint marshalling supporting None, scalar
    # sentinels (e.g. "Rep"), and Tensor entries in feat_cache without mutating
    # any shared VAE state across forward / recompute passes.
    layouts: list[tuple[tuple[Any, ...], tuple[int, ...], tuple[Any, ...]] | None] = (
        step_layouts if step_layouts is not None else [None] * num_frames
    )
    if len(layouts) != num_frames:
        raise ValueError(
            f"expected step_layouts length {num_frames}, got {len(layouts)}"
        )

    cache_template: list[Any] = [None] * dec_conv_count
    cache_tensor_slots: tuple[int, ...] = ()
    cache_tensors: tuple[torch.Tensor, ...] = ()
    time_chunks = []

    for k in range(num_frames):
        step_in = (
            tile_z[:, :, k : k + 1, :, :]
            if post_quant_per_step
            else x_all[:, :, k : k + 1, :, :]
        )
        prev_template = tuple(cache_template)
        prev_slots = cache_tensor_slots
        first_chunk = k == 0
        is_last = k == num_frames - 1

        def _run_step(
            step_x: torch.Tensor,
            *prev_tensors: torch.Tensor,
            _step_idx: int = k,
            _prev_template: tuple[Any, ...] = prev_template,
            _prev_slots: tuple[int, ...] = prev_slots,
            _first_chunk: bool = first_chunk,
            _is_last: bool = is_last,
        ) -> tuple[torch.Tensor, ...]:
            local_cache = list(_prev_template)
            for slot, tensor in zip(_prev_slots, prev_tensors, strict=True):
                local_cache[slot] = tensor
            input_versions = (step_x._version, *(t._version for t in prev_tensors))
            t_in = local.post_quant_conv(step_x) if post_quant_per_step else step_x
            t_in_version = t_in._version
            dec_k = _call_decoder(t_in, local_cache, first_chunk=_first_chunk)
            if (
                step_x._version,
                t_in._version,
                *(t._version for t in prev_tensors),
            ) != (input_versions[0], t_in_version, *input_versions[1:]):
                raise RuntimeError(
                    "in-place mutation of causal cache or input tensor during checkpointed decode"
                )
            if len(local_cache) != dec_conv_count:
                raise RuntimeError(
                    f"causal cache length mutated during checkpointed decode: "
                    f"expected {dec_conv_count}, got {len(local_cache)}"
                )
            next_slots_list: list[int] = []
            next_template_list: list[Any] = []
            next_key_list: list[Any] = []
            for idx, val in enumerate(local_cache):
                if isinstance(val, torch.Tensor):
                    next_slots_list.append(idx)
                    next_template_list.append(None)
                    next_key_list.append((torch.Tensor, None))
                elif val is None:
                    next_template_list.append(None)
                    next_key_list.append((type(None), None))
                elif type(val) in _CAUSAL_CACHE_SCALAR_TYPES:
                    next_template_list.append(val)
                    next_key_list.append((type(val), val))
                else:
                    raise RuntimeError(
                        f"unsupported causal cache entry type at slot {idx}: {type(val).__name__}"
                    )
            next_slots = tuple(next_slots_list)
            next_template = tuple(next_template_list)
            layout_key = (tuple(next_key_list), next_slots)
            if layouts[_step_idx] is None:
                layouts[_step_idx] = (next_template, next_slots, layout_key)
            elif layouts[_step_idx][2] != layout_key:
                raise RuntimeError(
                    "non-deterministic causal cache layout during checkpoint recomputation"
                )
            if _is_last:
                return (dec_k,)
            return (dec_k, *(local_cache[idx] for idx in next_slots))

        step_out = checkpoint(_run_step, step_in, *cache_tensors, use_reentrant=False)
        time_chunks.append(step_out[0])
        if not is_last:
            recorded = layouts[k]
            if recorded is None:
                raise RuntimeError("missing causal cache layout after checkpoint step")
            next_template_out, cache_tensor_slots, _ = recorded
            cache_template = list(next_template_out)
            cache_tensors = step_out[1:]
        else:
            cache_tensors = ()
    return torch.cat(time_chunks, dim=2)


def _checkpoint_causal_vae(
    vae: Any, dec_conv_count: int, accepts_first_chunk: bool, *, use_tiling: bool
):
    """Shallow-copy a causal-cache VAE with two-level tile + temporal-step checkpointing."""
    local = copy(vae)
    unpatchify_fn = _resolve_vae_unpatchify(vae)
    decoder_output_cls = _resolve_vae_module_attr(vae, "DecoderOutput")
    clamp_tiled = _method_clamps_output(getattr(vae, "tiled_decode", None))
    clamp_untiled = _method_clamps_output(getattr(vae, "_decode", None))

    def _wrap_output(dec: torch.Tensor, return_dict: bool):
        if not return_dict:
            return (dec,)
        if callable(decoder_output_cls):
            return decoder_output_cls(sample=dec)
        return SimpleNamespace(sample=dec)

    def _decode_tile(
        self_vae: Any,
        tile_z: torch.Tensor,
        *,
        step_layouts: list[
            tuple[tuple[Any, ...], tuple[int, ...], tuple[Any, ...]] | None
        ]
        | None = None,
    ) -> torch.Tensor:
        return _decode_causal_sequence(
            self_vae,
            tile_z,
            dec_conv_count=dec_conv_count,
            accepts_first_chunk=accepts_first_chunk,
            checkpoint_steps=True,
            post_quant_per_step=True,
            step_layouts=step_layouts,
        )

    def _tiled_decode(self_vae: Any, z: torch.Tensor, return_dict: bool = True):
        if z.ndim != 5 or min(z.shape) <= 0:
            raise ValueError(
                f"expected non-empty 5D latent tensor, got shape {tuple(z.shape)}"
            )
        _, _, num_frames, height, width = z.shape
        sr, min_h, min_w, stride_h, stride_w, patch_size = (
            _validate_causal_tile_geometry(self_vae)
        )

        sample_height = height * sr
        sample_width = width * sr
        tile_latent_min_height = min_h // sr
        tile_latent_min_width = min_w // sr
        tile_latent_stride_height = stride_h // sr
        tile_latent_stride_width = stride_w // sr
        tile_sample_stride_height = stride_h
        tile_sample_stride_width = stride_w

        if patch_size is not None:
            sample_height = sample_height // patch_size
            sample_width = sample_width // patch_size
            tile_sample_stride_height = tile_sample_stride_height // patch_size
            tile_sample_stride_width = tile_sample_stride_width // patch_size
            blend_height = min_h // patch_size - tile_sample_stride_height
            blend_width = min_w // patch_size - tile_sample_stride_width
        else:
            blend_height = min_h - tile_sample_stride_height
            blend_width = min_w - tile_sample_stride_width

        grad_active = torch.is_grad_enabled() and z.requires_grad
        rows = []
        for i in range(0, height, tile_latent_stride_height):
            row = []
            for j in range(0, width, tile_latent_stride_width):
                z_tile = z[
                    :,
                    :,
                    :,
                    i : i + tile_latent_min_height,
                    j : j + tile_latent_min_width,
                ]
                if grad_active and z_tile.requires_grad:
                    tile_layouts: list[
                        tuple[tuple[Any, ...], tuple[int, ...], tuple[Any, ...]] | None
                    ] = [None] * num_frames

                    def _run_tile(
                        tile_z: torch.Tensor,
                        _layouts: list[
                            tuple[tuple[Any, ...], tuple[int, ...], tuple[Any, ...]]
                            | None
                        ] = tile_layouts,
                    ) -> torch.Tensor:
                        return _decode_tile(self_vae, tile_z, step_layouts=_layouts)

                    decoded_tile = checkpoint(_run_tile, z_tile, use_reentrant=False)
                else:
                    decoded_tile = _decode_tile(self_vae, z_tile)
                row.append(decoded_tile)
            rows.append(row)

        result_rows = []
        for i, row in enumerate(rows):
            result_row = []
            for j, tile in enumerate(row):
                if i > 0:
                    tile = self_vae.blend_v(rows[i - 1][j], tile, blend_height)
                if j > 0:
                    tile = self_vae.blend_h(row[j - 1], tile, blend_width)
                result_row.append(
                    tile[:, :, :, :tile_sample_stride_height, :tile_sample_stride_width]
                )
            result_rows.append(torch.cat(result_row, dim=-1))
        dec = torch.cat(result_rows, dim=3)[:, :, :, :sample_height, :sample_width]
        del rows, result_rows

        if patch_size is not None:
            dec = unpatchify_fn(dec, patch_size=patch_size)

        if clamp_tiled:
            dec = torch.clamp(dec, min=-1.0, max=1.0)
        return _wrap_output(dec, return_dict)

    def _checkpointed_decode(self_vae: Any, z: torch.Tensor, return_dict: bool = True):
        if z.ndim != 5 or min(z.shape) <= 0:
            raise ValueError(
                f"expected non-empty 5D latent tensor, got shape {tuple(z.shape)}"
            )
        _, _, num_frames, height, width = z.shape
        if use_tiling and bool(getattr(self_vae, "use_tiling", False)):
            sr, min_h, min_w, _, _, _ = _validate_causal_tile_geometry(self_vae)
            if width > min_w // sr or height > min_h // sr:
                return self_vae.tiled_decode(z, return_dict=return_dict)

        grad_active = torch.is_grad_enabled() and z.requires_grad
        if grad_active and num_frames > 1:
            dec = _decode_causal_sequence(
                self_vae,
                z,
                dec_conv_count=dec_conv_count,
                accepts_first_chunk=accepts_first_chunk,
                checkpoint_steps=True,
                post_quant_per_step=False,
            )
        elif grad_active:

            def _run_single_frame(tile_z: torch.Tensor) -> torch.Tensor:
                return _decode_causal_sequence(
                    self_vae,
                    tile_z,
                    dec_conv_count=dec_conv_count,
                    accepts_first_chunk=accepts_first_chunk,
                    checkpoint_steps=False,
                    post_quant_per_step=False,
                )

            dec = checkpoint(_run_single_frame, z, use_reentrant=False)
        else:
            dec = _decode_causal_sequence(
                self_vae,
                z,
                dec_conv_count=dec_conv_count,
                accepts_first_chunk=accepts_first_chunk,
                checkpoint_steps=False,
                post_quant_per_step=False,
            )
        patch_size = getattr(getattr(self_vae, "config", None), "patch_size", None)
        if patch_size is not None:
            if not _is_positive_int(patch_size):
                raise ValueError(f"invalid VAE patch_size: {patch_size!r}")
            dec = unpatchify_fn(dec, patch_size=patch_size)
        if clamp_untiled:
            dec = torch.clamp(dec, min=-1.0, max=1.0)
        return _wrap_output(dec, return_dict)

    if use_tiling:
        local.tiled_decode = MethodType(_tiled_decode, local)
    local._decode = MethodType(_checkpointed_decode, local)
    return local


def _clone_with_gradient_checkpointing(
    module: Any,
    ckpt_fn: Callable[..., Any],
    *,
    memo: dict[int, tuple[Any, bool]] | None = None,
    visiting: set[int] | None = None,
) -> tuple[Any, bool]:
    """Recursively shallow-copy ancestor chains to every submodule with ``gradient_checkpointing``."""
    if memo is None:
        memo = {}
    if visiting is None:
        visiting = set()
    mid = id(module)
    if mid in memo:
        return memo[mid]
    if mid in visiting:
        return module, False
    visiting.add(mid)
    try:
        has_self_gc = hasattr(module, "gradient_checkpointing")
        sub_mods = getattr(module, "_modules", None)
        new_children: dict[str, Any] | None = None
        if isinstance(sub_mods, dict):
            for key, child in sub_mods.items():
                if child is None:
                    continue
                cloned_child, child_changed = _clone_with_gradient_checkpointing(
                    child, ckpt_fn, memo=memo, visiting=visiting
                )
                if child_changed:
                    if new_children is None:
                        new_children = dict(sub_mods)
                    new_children[key] = cloned_child
        if not has_self_gc and new_children is None:
            result = (module, False)
            memo[mid] = result
            return result
        cloned = copy(module)
        if new_children is not None:
            object.__setattr__(cloned, "_modules", new_children)
        if has_self_gc:
            object.__setattr__(cloned, "gradient_checkpointing", True)
            object.__setattr__(cloned, "_gradient_checkpointing_func", ckpt_fn)
        result = (cloned, True)
        memo[mid] = result
        return result
    finally:
        visiting.discard(mid)


def _checkpoint_vae(vae: Any, *, h3: bool) -> tuple[Any, bool]:
    """Return ``(decode_vae, use_external_checkpoint)`` without mutating *vae*."""
    _ensure_vae_onloaded(vae, backward=True)

    # Path 1: MiniMax H3 clip-level and decoder-block checkpointing.
    if h3 and callable(getattr(vae, "_decode_clip", None)) and hasattr(vae, "decoder"):
        return _checkpoint_h3(vae), False

    # Path 2: Causal-cache VAEs (tiled or untiled) — fresh local caches and per-tile checkpointing.
    causal_spec = _causal_cache_spec(vae)
    if causal_spec is not None:
        dec_conv_count, accepts_first_chunk, use_tiling = causal_spec
        return (
            _checkpoint_causal_vae(
                vae, dec_conv_count, accepts_first_chunk, use_tiling=use_tiling
            ),
            False,
        )

    # Path 3: Standard VAEs supporting native decoder gradient checkpointing
    # (including nested mid_block / up_blocks submodules under vae.decoder).
    if bool(getattr(vae, "_supports_gradient_checkpointing", False)) and hasattr(
        vae, "decoder"
    ):
        ckpt_fn = partial(checkpoint, use_reentrant=False)
        cloned_decoder, changed = _clone_with_gradient_checkpointing(
            vae.decoder, ckpt_fn
        )
        if changed:
            local = copy(vae)
            vae_modules = getattr(vae, "_modules", None)
            if isinstance(vae_modules, dict):
                local_modules = dict(vae_modules)
                object.__setattr__(local, "_modules", local_modules)
                if "decoder" in local_modules:
                    local_modules["decoder"] = cloned_decoder
                else:
                    object.__setattr__(local, "decoder", cloned_decoder)
            else:
                object.__setattr__(local, "decoder", cloned_decoder)
            return local, False

    # Path 4: Fallback for custom or non-checkpointable VAEs.
    return vae, True


def _decode_latents(
    decode_vae: Any, z: torch.Tensor, *, use_external_checkpoint: bool
) -> torch.Tensor:
    if use_external_checkpoint and torch.is_grad_enabled() and z.requires_grad:
        clear_cache = getattr(decode_vae, "clear_cache", None)

        def _run_decode(t: torch.Tensor) -> torch.Tensor:
            try:
                return decode_vae.decode(t, return_dict=False)[0]
            finally:
                if callable(clear_cache):
                    clear_cache()

        return checkpoint(_run_decode, z, use_reentrant=False)
    return decode_vae.decode(z, return_dict=False)[0]


def _limits(iterations, max_delta):
    if type(iterations) is not int or not 1 <= iterations <= 8:
        raise ValueError("iterations must be an integer from 1 to 8")
    if type(max_delta) not in (int, float) or not 0 < max_delta <= 1:
        raise ValueError("max_delta must be in (0, 1]")


def _latent_stats(vae, channels, device):
    stats = torch.tensor(
        [vae.config.latents_mean, vae.config.latents_std],
        device=device,
        dtype=vae.dtype,
    )
    if (
        stats.shape != (2, channels)
        or not torch.isfinite(stats).all()
        or not (stats[1] > 0).all()
    ):
        raise ValueError("invalid VAE normalization")
    return stats.view(2, 1, channels, 1, 1, 1)


def _bounded(candidate, grid, max_delta):
    start = grid.float()
    delta = (candidate - start).clamp(-max_delta, max_delta)
    result = (start + delta).to(grid.dtype)
    # Rounding to the scheduler dtype can otherwise exceed the budget.
    over = (result.float() - start).abs() > max_delta
    return torch.where(over, torch.nextafter(result, grid), result)


def decoder_refine(runtime, loss, *, iterations=1, max_delta=0.05):
    """Build a Runtime.run hook minimizing loss(RGB, mask) on a frozen VAE."""
    if not callable(loss):
        raise TypeError("loss must be callable")
    _limits(iterations, max_delta)
    model = runtime.adapter.model
    if not _is_supported_model(model):
        raise ValueError("unsupported model for decoder refinement")
    codec = get_codec(model)
    h3 = _is_h3_model(model)

    def hook(grid, step, sigma, inputs):
        if sigma != 0:
            raise ValueError(
                "decoder refinement requires a clean latent step (sigma == 0)"
            )
        vae = getattr(runtime.adapter.load(), "vae", None)
        if not isinstance(vae, torch.nn.Module) or not callable(
            getattr(vae, "decode", None)
        ):
            raise TypeError("decoder refinement requires a VAE")
        if vae.training or any(p.requires_grad for p in vae.parameters()):
            raise ValueError("decoder refinement requires a frozen VAE in eval mode")
        config = getattr(vae, "config", None)
        z_dim = getattr(config, codec.vae_channels_attr, None)
        if (
            z_dim is None
            or (
                codec.vae_stats_source == "config_mean_std"
                and not all(
                    hasattr(config, key) for key in ("latents_mean", "latents_std")
                )
            )
            or getattr(vae, "dtype", None)
            not in (torch.float32, torch.bfloat16, torch.float16)
        ):
            raise ValueError("unsupported VAE configuration")
        if grid.dtype not in (torch.float32, torch.bfloat16, torch.float16) or (
            grid.ndim != 5
        ):
            raise ValueError("unsupported refinement latent layout")
        expected_frames = _infer_expected_frames(model, codec, grid.shape[2])
        if expected_frames is None:
            raise ValueError("unsupported refinement latent layout")
        if h3:
            effective_model = h3_model(frames=expected_frames, exact=True)
            layout = grid.shape == effective_model.grid_shape(inputs.size)
        else:
            channels = z_dim * (codec.pixel_unshuffle_factor**2)
            layout = grid.shape[:3] == (
                1,
                channels,
                codec.video_latents(expected_frames),
            )
        if not layout:
            raise ValueError("unsupported refinement latent layout")
        checked(grid, grid)
        with torch.inference_mode(False), torch.enable_grad():
            denorm_z = _build_vae_denorm(
                vae, codec, z_dim, grid.device, vae.dtype, h3=h3
            )
            decode_vae, use_external_checkpoint = _checkpoint_vae(vae, h3=h3)
            mask = region_mask(grid, inputs, codec=codec)
            # An inference tensor cannot be used as the leaf for autograd.
            start = grid.detach().to(torch.float32, copy=True)
            candidate = start
            for _ in range(iterations):
                leaf = candidate.detach().requires_grad_(True)
                z = _pixel_shuffle_5d(leaf, codec.pixel_unshuffle_factor)
                z = denorm_z(z)
                decoded = _decode_latents(
                    decode_vae, z, use_external_checkpoint=use_external_checkpoint
                )
                if decoded.ndim != 5 or decoded.shape[:3] != (1, 3, expected_frames):
                    raise ValueError("expected decoded RGB in BCTHW layout")
                pixels = _decoded_to_pixels(decoded, codec, clamp_unit=False)
                value = loss(pixels, region_mask(pixels, inputs))
                if (
                    not isinstance(value, torch.Tensor)
                    or value.ndim != 0
                    or not value.is_floating_point()
                    or not value.requires_grad
                    or not torch.isfinite(value)
                ):
                    raise ValueError("loss must be a finite differentiable scalar")
                (grad,) = torch.autograd.grad(value, leaf, allow_unused=True)
                if grad is None or not torch.isfinite(grad).all():
                    raise ValueError("missing or non-finite latent gradient")
                grad = grad.masked_fill(~mask, 0)
                direction = grad / grad.abs().amax().clamp_min(1e-12)
                candidate = leaf.detach() - direction * (max_delta / iterations)

            result = _bounded(candidate, grid, max_delta)
            return checked(grid, torch.where(mask, result, grid))

    return hook


@torch.inference_mode(False)
def refine_return(
    vae, sample, reference_frames, *, frames=4, iterations=2, max_delta=0.04
):
    """Opt in for a shot returning to its reference framing. Fit the last H3 token.

    Score the final 1–4 frames as normalized MSE after RGB8 rounding. Attention
    inside the last decoder clip can also change earlier frames in that clip.
    """
    import numpy as np

    _limits(iterations, max_delta)
    if not _is_h3_model(sample.model) or sample.grid.dtype not in (
        torch.float32,
        torch.float16,
        torch.bfloat16,
    ):
        raise ValueError("expected a MiniMax H3 sample")
    if type(frames) is not int or not 1 <= frames <= 4:
        raise ValueError("the final H3 latent covers 1 to 4 requested frames")
    if len(reference_frames) not in (sample.model.frames, frames):
        raise ValueError("expected the full reference clip or its requested tail")
    rgb = np.asarray(reference_frames[-frames:])
    if rgb.dtype != np.uint8 or rgb.shape != (frames, *sample.size[::-1], 3):
        raise ValueError("expected matching RGB8 reference frames")
    if (
        vae.config.clip_length != 17
        or vae.config.token_drop != 3
        or vae.temporal_compression_ratio != 4
        or vae.spatial_compression_ratio != 16
    ):
        raise ValueError("unsupported H3 temporal or spatial layout")

    _ensure_vae_onloaded(vae, backward=True)
    vae = _checkpoint_h3(vae.eval().requires_grad_(False))
    mean, std = _latent_stats(vae, 24, vae.device)
    pixel_mean, pixel_std = _pixel_stats(mean)
    target = torch.tensor(rgb, device=vae.device, dtype=torch.float32).permute(
        3, 0, 1, 2
    )[None]
    # H3 decodes five tokens plus two of overlap. The last four frames are
    # outside the cross-fade and exactly match the tail of the full decode.
    span = vae.tokens_chunk_size + vae.token_overlap
    clip = sample.grid[:, :, -span:].to(device=vae.device, copy=True)
    context = clip[:, :, :-1].float()
    original = clip[:, :, -1:]
    candidate = best = original
    for step in range(iterations + 1):
        with torch.set_grad_enabled(step < iterations):
            leaf = candidate.float().detach().requires_grad_(step < iterations)
            z = torch.cat((context, leaf), dim=2) * std + mean
            decoded = vae.decode(z, return_dict=False)[0][:, :, -frames:]
            if decoded.shape != target.shape or not torch.isfinite(decoded).all():
                raise ValueError("invalid decoded H3 tail")
            pixels = (decoded.float() * pixel_std + pixel_mean).clamp(0, 1) * 255
            score = (pixels.detach().round() - target).square().mean(
                dtype=torch.float64
            ).item() / 255**2
            if step == 0:
                before = best_score = score
            elif score < best_score:
                best, best_score = candidate, score
            if step == iterations or score == 0:
                break
            (grad,) = torch.autograd.grad((pixels - target).square().mean(), leaf)
            if not torch.isfinite(grad).all():
                raise ValueError("non-finite H3 return gradient")
            direction = (grad / grad.square().mean().sqrt().clamp_min(1e-12)).clamp(
                -1, 1
            )
            candidate = _bounded(
                leaf.detach() - direction * (max_delta / iterations),
                original,
                max_delta,
            )

    result = sample
    if best_score < before:
        grid = sample.grid.clone()
        grid[:, :, -1:] = best.cpu()
        result = Sample(sample.model, grid)
    return result, {
        "frames": frames,
        "iterations": step,
        "before_mse": before,
        "after_mse": best_score,
        "max_abs_delta": (best.float() - original.float()).abs().max().item(),
        "applied": best_score < before,
    }


@torch.inference_mode(False)
def refine_region(
    vae, sample, reference_frames, mask, *, editable=None, iterations=2, max_delta=0.04
):
    """Fit selected RGB8 pixels anywhere in a shot, keeping only a strict improvement.

    The THW pixel mask selects the objective. An explicit THW latent mask replaces
    its default H3 projection as the write boundary.
    """
    import numpy as np

    from .camera import subject_mask

    _limits(iterations, max_delta)
    if not _is_h3_model(sample.model) or sample.grid.dtype not in (
        torch.float32,
        torch.float16,
        torch.bfloat16,
    ):
        raise ValueError("expected a MiniMax H3 sample")
    shape = (sample.model.frames, *sample.size[::-1])
    mask = torch.as_tensor(mask, device="cpu")
    if mask.dtype != torch.bool or mask.shape != shape or not mask.any():
        raise ValueError("expected nonempty boolean THW pixel mask")
    if editable is None:
        editable = subject_mask(mask.float())
    editable = torch.as_tensor(editable)
    if (
        editable.dtype != torch.bool
        or editable.shape != sample.grid.shape[2:]
        or not editable.any()
    ):
        raise ValueError("expected nonempty boolean THW latent editable mask")
    rgb = np.asarray(reference_frames)
    if rgb.dtype != np.uint8 or rgb.shape != (*shape, 3):
        raise ValueError("expected matching full RGB8 reference frames")
    if (
        vae.config.clip_length != 17
        or vae.config.token_drop != 3
        or vae.temporal_compression_ratio != 4
        or vae.spatial_compression_ratio != 16
        or vae.tokens_chunk_size != 5
        or vae.token_overlap != 2
        or vae.frame_overlap != 5
    ):
        raise ValueError("unsupported H3 temporal or spatial layout")

    _ensure_vae_onloaded(vae, backward=True)
    vae = _checkpoint_h3(vae.eval().requires_grad_(False))
    mean, std = _latent_stats(vae, 24, vae.device)
    pixel_mean, pixel_std = _pixel_stats(mean)
    original = sample.grid.to(device=vae.device, copy=True)
    active = editable.to(vae.device)
    frames = mask.flatten(1).any(1)
    count = 3 * int(torch.count_nonzero(mask))
    # Each 7-token decode advances by five tokens. The last owns the remaining
    # five frames. Include the previous clip for its native cross-fade.
    num_chunks = (sample.model.frames - 5) // 17
    spans = []
    for i in range(num_chunks):
        start = i * 17
        stop = start + 17 if i < num_chunks - 1 else len(mask)
        if not frames[start:stop].any():
            continue
        overlap = i > 0 and bool(frames[start : start + 5].any())
        tokens = slice((i - 1 if overlap else i) * 5, i * 5 + 7)
        selected = mask[start:stop].clone()  # Autograd must save a non-inference index.
        target = torch.from_numpy(rgb[start:stop][selected.numpy()])
        spans.append((tokens, 17 if overlap else 0, selected, target))

    def evaluate(candidate, grad):
        error = 0.0
        for tokens, offset, selected, target in spans:
            leaf = (
                candidate[:, :, tokens]
                .float()
                .detach()
                .requires_grad_(grad is not None)
            )
            decoded = vae.decode(leaf * std + mean, return_dict=False)[0]
            if decoded.shape != (1, 3, offset + 22, *shape[1:]):
                raise ValueError("invalid decoded H3 region")
            window = decoded[0, :, offset : offset + len(selected)]
            values = window.permute(1, 2, 3, 0)[selected.to(vae.device)]
            if not torch.isfinite(values).all():
                raise ValueError("non-finite H3 feedback pixels")
            pixels = (values * pixel_std.flatten() + pixel_mean.flatten()).clamp(
                0, 1
            ) * 255
            target = target.to(vae.device, dtype=torch.float32)
            error += (
                (pixels.detach().round() - target)
                .square()
                .sum(dtype=torch.float64)
                .item()
            )
            if grad is not None:
                (update,) = torch.autograd.grad(
                    (pixels - target).square().sum() / count, leaf
                )
                grad[:, :, tokens] += update
            del decoded, window, values, pixels
        return error / count / 255**2

    candidate = best = original
    for step in range(iterations + 1):
        with torch.set_grad_enabled(step < iterations):
            grad = (
                torch.zeros_like(original, dtype=torch.float32)
                if step < iterations
                else None
            )
            score = evaluate(candidate, grad)
            if step == 0:
                before = best_score = score
            elif score < best_score:
                best, best_score = candidate, score
            if grad is None or score == 0:
                break
            if not torch.isfinite(grad).all():
                raise ValueError("non-finite H3 region gradient")
            selected = grad[:, :, active]
            rms = selected.square().mean().sqrt()
            if not rms:
                break
            direction = (selected / rms.clamp_min(1e-12)).clamp(-1, 1)
            candidate = candidate.clone()
            candidate[:, :, active] = _bounded(
                candidate[:, :, active].float() - direction * (max_delta / iterations),
                original[:, :, active],
                max_delta,
            )
    result = Sample(sample.model, best) if best_score < before else sample
    return result, {
        "frames": int(frames.sum()),
        "iterations": step,
        "before_mse": before,
        "after_mse": best_score,
        "max_abs_delta": (best.float() - original.float()).abs().max().item(),
        "applied": best_score < before,
    }


def _loss_inputs(decoded, reference, mask=None):
    if (
        not isinstance(decoded, torch.Tensor)
        or not isinstance(reference, torch.Tensor)
        or decoded.ndim != 5
        or decoded.shape[1] != 3
        or decoded.shape != reference.shape
        or not decoded.numel()
        or not decoded.is_floating_point()
        or not reference.is_floating_point()
    ):
        raise ValueError("expected matching non-empty BCTHW floating RGB tensors")
    d = decoded.float()
    r = reference.to(device=decoded.device, dtype=torch.float32)
    if not torch.isfinite(d).all() or not torch.isfinite(r).all():
        raise ValueError("expected finite RGB tensors in [0, 1]")
    if (
        d.amin() < -1e-4
        or d.amax() > 1 + 1e-4
        or r.amin() < -1e-4
        or r.amax() > 1 + 1e-4
    ):
        raise ValueError("expected RGB tensors in [0, 1]")
    if mask is None:
        w = torch.ones(
            (d.shape[0], 1, *d.shape[2:]), device=d.device, dtype=torch.float32
        )
        return d, r, w
    m = torch.as_tensor(mask, device=d.device)
    if m.ndim == 3 and m.shape == d.shape[2:]:
        m = m[None, None].expand(d.shape[0], 1, -1, -1, -1)
    elif (
        m.ndim == 5
        and m.shape[1:] == (1, *d.shape[2:])
        and m.shape[0] in (1, d.shape[0])
    ):
        m = m.expand(d.shape[0], 1, -1, -1, -1)
    else:
        raise ValueError("expected a THW or B1THW pixel mask matching decoded frames")
    if m.dtype == torch.bool or (
        m.is_floating_point()
        and torch.isfinite(m).all()
        and m.amin() >= 0
        and m.amax() <= 1
    ):
        w = m.float()
    else:
        raise ValueError("expected a boolean mask or float weights in [0, 1]")
    if w.sum() <= 0:
        raise ValueError("expected nonempty pixel mask")
    return d, r, w


def detail_loss(decoded, reference, mask=None):
    """Masked per-pixel RGB reconstruction MSE on BCTHW tensors in [0, 1]."""
    d, r, w = _loss_inputs(decoded, reference, mask)
    return ((d - r).square() * w).sum() / (3 * w.sum())


def motion_loss(decoded, reference, mask=None):
    """Masked frame-to-frame temporal difference MSE on BCTHW tensors in [0, 1]."""
    d, r, w = _loss_inputs(decoded, reference, mask)
    if d.shape[2] < 2:
        return (d * 0).sum()
    wt = w[:, :, 1:] * w[:, :, :-1]
    denom = wt.sum()
    if denom <= 0:
        return (d * 0).sum()
    dt_d = d[:, :, 1:] - d[:, :, :-1]
    dt_r = r[:, :, 1:] - r[:, :, :-1]
    return ((dt_d - dt_r).square() * wt).sum() / (3 * denom)


def edge_loss(decoded, reference, mask=None):
    """Masked spatial gradient (dy, dx) MSE on BCTHW tensors in [0, 1]."""
    d, r, w = _loss_inputs(decoded, reference, mask)
    total_err = (d * 0).sum()
    total_w = d.new_tensor(0.0)
    if d.shape[3] >= 2:
        wy = w[..., 1:, :] * w[..., :-1, :]
        sy = wy.sum()
        if sy > 0:
            dy_d = d[..., 1:, :] - d[..., :-1, :]
            dy_r = r[..., 1:, :] - r[..., :-1, :]
            total_err = total_err + ((dy_d - dy_r).square() * wy).sum()
            total_w = total_w + sy
    if d.shape[4] >= 2:
        wx = w[..., :, 1:] * w[..., :, :-1]
        sx = wx.sum()
        if sx > 0:
            dx_d = d[..., :, 1:] - d[..., :, :-1]
            dx_r = r[..., :, 1:] - r[..., :, :-1]
            total_err = total_err + ((dx_d - dx_r).square() * wx).sum()
            total_w = total_w + sx
    if total_w <= 0:
        return (d * 0).sum()
    return total_err / (3 * total_w)


def color_loss(decoded, reference, mask=None):
    """Masked opponent chrominance and channel-mean MSE on BCTHW tensors in [0, 1]."""
    d, r, w = _loss_inputs(decoded, reference, mask)
    chroma_d = d - d.mean(dim=1, keepdim=True)
    chroma_r = r - r.mean(dim=1, keepdim=True)
    denom = w.sum()
    chroma_mse = ((chroma_d - chroma_r).square() * w).sum() / (3 * denom)
    batch_w = w.sum(dim=(2, 3, 4)).clamp_min(1e-12)
    mean_d = (d * w).sum(dim=(2, 3, 4)) / batch_w
    mean_r = (r * w).sum(dim=(2, 3, 4)) / batch_w
    mean_mse = (mean_d - mean_r).square().mean()
    return 0.5 * (chroma_mse + mean_mse)


_LOSS_TERMS = {
    "detail": detail_loss,
    "motion": motion_loss,
    "edge": edge_loss,
    "color": color_loss,
}
_VALID_STAGE_WEIGHTS = frozenset((*_LOSS_TERMS, "delta_l2"))


@dataclass
class RefineStage:
    """One Adam decoder-refinement stage with composable masked objectives."""

    name: str
    steps: int = 8
    lr: float = 0.02
    max_delta: float = 0.04
    mask: torch.Tensor | None = None
    editable: torch.Tensor | None = None
    weights: dict[str, float] = field(default_factory=lambda: {"detail": 1.0})
    loss_fn: Callable | None = None

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("stage name must be a non-empty string")
        if type(self.steps) is not int or not 1 <= self.steps <= 64:
            raise ValueError("stage steps must be an integer from 1 to 64")
        if (
            type(self.lr) not in (int, float)
            or not math.isfinite(self.lr)
            or self.lr <= 0
        ):
            raise ValueError("stage lr must be a positive finite number")
        if (
            type(self.max_delta) not in (int, float)
            or not math.isfinite(self.max_delta)
            or not 0 < self.max_delta <= 1
        ):
            raise ValueError("stage max_delta must be in (0, 1]")
        if not isinstance(self.weights, Mapping):
            raise TypeError("stage weights must be a mapping")
        clean = {}
        for key, value in self.weights.items():
            if key not in _VALID_STAGE_WEIGHTS:
                raise ValueError(f"unsupported stage loss term: {key!r}")
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"invalid weight for {key!r}")
            clean[key] = float(value)
        self.weights = clean
        if self.loss_fn is not None and not callable(self.loss_fn):
            raise TypeError("stage loss_fn must be callable")
        if self.loss_fn is None and not any(v > 0 for v in self.weights.values()):
            raise ValueError(
                "stage requires at least one positive loss weight or a custom loss_fn"
            )


def _reference_storage(reference_frames, expected_frames):
    """Validate reference frames and keep them CPU-staged (uint8 when possible to save RAM)."""
    import numpy as np

    if isinstance(reference_frames, torch.Tensor):
        t = reference_frames.detach()
        if t.ndim == 5 and t.shape[:3] == (1, 3, expected_frames):
            if t.dtype == torch.uint8:
                return t.cpu().contiguous(), True
            ref = t.float().cpu()
        elif t.ndim == 4 and t.shape[0] == expected_frames and t.shape[-1] == 3:
            if t.dtype == torch.uint8:
                return t.cpu().permute(3, 0, 1, 2)[None].contiguous(), True
            ref = t.float().cpu().permute(3, 0, 1, 2)[None]
        else:
            raise ValueError("expected matching reference frames")
    else:
        arr = np.asarray(reference_frames)
        if arr.ndim != 4 or arr.shape[0] != expected_frames or arr.shape[-1] != 3:
            raise ValueError("expected matching reference frames")
        if arr.dtype == np.uint8:
            ref_u8 = (
                torch.from_numpy(np.ascontiguousarray(arr))
                .permute(3, 0, 1, 2)[None]
                .contiguous()
            )
            if not ref_u8.numel():
                raise ValueError("expected finite reference RGB frames in [0, 1]")
            return ref_u8, True
        elif np.issubdtype(arr.dtype, np.floating):
            ref = (
                torch.from_numpy(np.ascontiguousarray(arr))
                .float()
                .permute(3, 0, 1, 2)[None]
            )
        else:
            raise ValueError("expected uint8 or floating RGB reference frames")
    if (
        not ref.numel()
        or not torch.isfinite(ref).all()
        or ref.amin() < 0
        or ref.amax() > 1
    ):
        raise ValueError("expected finite reference RGB frames in [0, 1]")
    return ref.cpu(), False


def _reference_tensor(reference_frames, expected_frames):
    ref, is_u8 = _reference_storage(reference_frames, expected_frames)
    return ref.float().div_(255.0) if is_u8 else ref


def _project_pixel_mask_to_latent(mask_thw, model, latent_shape):
    from .camera import subject_mask

    codec = get_codec(model)
    t_z, h_z, w_z = latent_shape
    active = mask_thw > 0 if mask_thw.is_floating_point() else mask_thw.bool()
    t, h, w = active.shape
    if _is_h3_model(model) and (t, h, w) == (
        model.frames,
        h_z * codec.grid_spatial_stride,
        w_z * codec.grid_spatial_stride,
    ):
        return subject_mask(active.to(device="cpu", dtype=torch.float32))
    active_cpu = active.to(device="cpu")
    if t == t_z:
        t_mask = active_cpu
    else:
        windows = None
        try:
            cand = codec.latent_windows(t)
            if len(cand) == t_z:
                windows = cand
        except ValueError:
            windows = None
        if windows is not None:
            t_mask = torch.stack([active_cpu[span].any(0) for span in windows])
        else:
            t_mask = (
                F.adaptive_max_pool3d(active_cpu[None, None].float(), (t_z, h, w))[0, 0]
                > 0
            )
    if (h, w) == (h_z, w_z):
        return t_mask
    if h % h_z == 0 and w % w_z == 0:
        return F.max_pool2d(t_mask.float(), (h // h_z, w // w_z)) > 0
    return F.adaptive_max_pool2d(t_mask.float(), (h_z, w_z)) > 0


def _compute_stage_loss(pixels, reference, mask_5d, eff_delta, active, stage):
    total = None
    for name, weight in stage.weights.items():
        if weight <= 0:
            continue
        if name == "delta_l2":
            term = eff_delta[:, :, active].square().mean()
        else:
            term = _LOSS_TERMS[name](pixels, reference, mask_5d)
        weighted = term * weight
        total = weighted if total is None else total + weighted
    if stage.loss_fn is not None:
        custom = stage.loss_fn(pixels, reference, mask_5d)
        if (
            not isinstance(custom, torch.Tensor)
            or custom.ndim != 0
            or not custom.is_floating_point()
            or not torch.isfinite(custom)
        ):
            raise ValueError("custom loss_fn must return a finite scalar tensor")
        total = custom if total is None else total + custom
    return total


@torch.inference_mode(False)
def refine_stages(vae, sample, reference_frames, stages, *, protect=None):
    """Run multi-stage Adam optimization on latents through a frozen checkpointed VAE.

    Each stage clamps updates to [-stage.max_delta, stage.max_delta], zeroes gradients
    and deltas outside editable cells and inside protected regions, keeps only strict
    improvements (keep_best), and chains accepted improvements into the next stage.
    """
    if not isinstance(vae, torch.nn.Module) or not callable(
        getattr(vae, "decode", None)
    ):
        raise TypeError("decoder refinement requires a VAE")
    if vae.training or any(p.requires_grad for p in vae.parameters()):
        raise ValueError("decoder refinement requires a frozen VAE in eval mode")
    if (
        not isinstance(sample, Sample)
        or not _is_supported_model(sample.model)
        or sample.grid.dtype not in (torch.float32, torch.float16, torch.bfloat16)
    ):
        raise ValueError("expected a supported sample with floating latents")
    if (
        not isinstance(stages, Sequence)
        or isinstance(stages, (str, bytes))
        or not stages
        or not all(isinstance(stage, RefineStage) for stage in stages)
    ):
        raise ValueError("expected a non-empty sequence of RefineStage")

    _ensure_vae_onloaded(vae, backward=True)
    model = sample.model
    codec = get_codec(model)
    h3 = _is_h3_model(model)
    config = getattr(vae, "config", None)
    z_dim = getattr(config, codec.vae_channels_attr, None)
    vae_params = tuple(vae.parameters())
    vae_dtype = getattr(vae, "dtype", None)
    if vae_dtype is None:
        vae_dtype = vae_params[0].dtype if vae_params else torch.float32
    vae_device = getattr(vae, "device", None)
    if not isinstance(vae_device, torch.device):
        vae_device = vae_params[0].device if vae_params else sample.grid.device
    if z_dim is None or vae_dtype not in (torch.float32, torch.bfloat16, torch.float16):
        raise ValueError("unsupported VAE configuration")

    denorm_z = _build_vae_denorm(vae, codec, z_dim, vae_device, vae_dtype, h3=h3)
    if h3:
        pixel_mean, pixel_std = _pixel_norm_stats(
            torch.empty((), device=vae_device, dtype=torch.float32), codec.pixel_norm
        )

    decode_vae, use_external_checkpoint = _checkpoint_vae(vae, h3=h3)

    can_chunk_h3 = (
        h3
        and not use_external_checkpoint
        and getattr(config, "clip_length", None) == 17
        and getattr(config, "token_drop", None) == 3
        and getattr(vae, "temporal_compression_ratio", None) == 4
        and getattr(vae, "spatial_compression_ratio", None) == 16
        and getattr(vae, "tokens_chunk_size", None) == 5
        and getattr(vae, "token_overlap", None) == 2
        and getattr(vae, "frame_overlap", None) == 5
    )

    # Keep reference and masks staged on CPU so full-clip FP32 RGB never pins VRAM.
    reference_cpu, ref_is_u8 = _reference_storage(reference_frames, model.frames)
    ref_thw = reference_cpu.shape[2:]
    latent_thw = sample.grid.shape[2:]

    if protect is None:
        protect_latent = torch.zeros(latent_thw, device=vae_device, dtype=torch.bool)
    else:
        p = torch.as_tensor(protect)
        if p.dtype != torch.bool or p.ndim != 3:
            raise ValueError("expected a boolean THW protect mask")
        if p.shape == latent_thw:
            protect_latent = p.to(device=vae_device, copy=True)
        elif p.shape == ref_thw:
            protect_latent = _project_pixel_mask_to_latent(p, model, latent_thw).to(
                device=vae_device
            )
        else:
            raise ValueError("protect mask must match latent or reference THW shape")

    prepared = []
    for stage in stages:
        if stage.mask is None:
            mask_5d_cpu = None
            stage_mask_thw = None
        else:
            m = torch.as_tensor(stage.mask)
            if m.ndim != 3 or m.shape != ref_thw:
                raise ValueError(
                    f"stage {stage.name!r}: expected THW pixel mask matching reference"
                )
            if m.dtype == torch.bool:
                if not m.any():
                    raise ValueError(f"stage {stage.name!r}: empty pixel mask")
                mask_5d_cpu = m[None, None].to(device="cpu", copy=True)
                stage_mask_thw = m
            elif (
                m.is_floating_point()
                and torch.isfinite(m).all()
                and m.amin() >= 0
                and m.amax() <= 1
                and m.sum() > 0
            ):
                mask_5d_cpu = m[None, None].to(
                    device="cpu", dtype=torch.float32, copy=True
                )
                stage_mask_thw = m
            else:
                raise ValueError(
                    f"stage {stage.name!r}: expected boolean or [0, 1] pixel mask"
                )
        if stage.editable is None:
            if stage_mask_thw is None:
                editable = torch.ones(latent_thw, device=vae_device, dtype=torch.bool)
            else:
                editable = _project_pixel_mask_to_latent(
                    stage_mask_thw, model, latent_thw
                ).to(device=vae_device)
        else:
            e = torch.as_tensor(stage.editable)
            if e.dtype != torch.bool or e.shape != latent_thw or not e.any():
                raise ValueError(
                    f"stage {stage.name!r}: expected nonempty boolean THW latent editable mask"
                )
            editable = e.to(device=vae_device, copy=True)
        prepared.append((stage, mask_5d_cpu, editable))

    def _ref_slice(start: int, stop: int):
        chunk = reference_cpu[:, :, start:stop].to(
            device=vae_device, dtype=torch.float32
        )
        if ref_is_u8:
            chunk.div_(255.0)
        return chunk

    def _mask_slice(mask_5d_cpu, start: int, stop: int):
        if mask_5d_cpu is None:
            return torch.ones(
                (1, 1, stop - start, *ref_thw[1:]),
                device=vae_device,
                dtype=torch.float32,
            )
        return mask_5d_cpu[:, :, start:stop].to(device=vae_device, dtype=torch.float32)

    def _decode_pixels(z_f32):
        z_in = _pixel_shuffle_5d(z_f32, codec.pixel_unshuffle_factor)
        z_in = denorm_z(z_in)
        decoded = _decode_latents(
            decode_vae, z_in, use_external_checkpoint=use_external_checkpoint
        )
        if decoded.shape != reference_cpu.shape or not torch.isfinite(decoded).all():
            raise ValueError("invalid decoded RGB frames during refinement")
        return _decoded_to_pixels(decoded, codec, clamp_unit=True)

    def _stage_denominators(mask_5d_cpu, *, need_motion: bool, need_edge: bool):
        t_len, h_len, w_len = ref_thw
        if mask_5d_cpu is None:
            total_w = float(t_len * h_len * w_len)
            total_motion_w = (
                float(max(0, t_len - 1) * h_len * w_len) if need_motion else 0.0
            )
            total_edge_w = (
                float(t_len * (max(0, h_len - 1) * w_len + h_len * max(0, w_len - 1)))
                if need_edge
                else 0.0
            )
            return total_w, total_motion_w, total_edge_w
        if mask_5d_cpu.dtype == torch.bool:
            total_w = float(mask_5d_cpu.count_nonzero().item())
        else:
            total_w = float(mask_5d_cpu.sum(dtype=torch.float64).item())
        total_motion_w = 0.0
        if need_motion and t_len >= 2:
            for t in range(1, t_len):
                pair = mask_5d_cpu[0, 0, t].float() * mask_5d_cpu[0, 0, t - 1].float()
                total_motion_w += float(pair.sum(dtype=torch.float64).item())
        total_edge_w = 0.0
        if need_edge:
            for t in range(t_len):
                frame_w = mask_5d_cpu[0, 0, t].float()
                if h_len >= 2:
                    total_edge_w += float(
                        (frame_w[1:, :] * frame_w[:-1, :])
                        .sum(dtype=torch.float64)
                        .item()
                    )
                if w_len >= 2:
                    total_edge_w += float(
                        (frame_w[:, 1:] * frame_w[:, :-1])
                        .sum(dtype=torch.float64)
                        .item()
                    )
        return total_w, total_motion_w, total_edge_w

    def _build_h3_chunks(mask_5d_cpu, *, has_motion: bool):
        num_chunks = (model.frames - 5) // 17
        chunks = []
        for i in range(num_chunks):
            start = i * 17
            stop = start + 17 if i < num_chunks - 1 else model.frames
            if mask_5d_cpu is None:
                has_mask = True
                has_boundary_motion = has_motion and i > 0
                need_overlap = i > 0
            else:
                has_mask = bool((mask_5d_cpu[:, :, start:stop] > 0).any().item())
                has_boundary_motion = (
                    has_motion
                    and i > 0
                    and bool(
                        (
                            (mask_5d_cpu[:, :, start - 1] > 0)
                            & (mask_5d_cpu[:, :, start] > 0)
                        )
                        .any()
                        .item()
                    )
                )
                if not has_mask and not has_boundary_motion:
                    continue
                need_overlap = i > 0 and (
                    bool((mask_5d_cpu[:, :, start : start + 5] > 0).any().item())
                    or has_boundary_motion
                )
            tokens = slice((i - 1 if need_overlap else i) * 5, i * 5 + 7)
            offset = 17 if need_overlap else 0
            chunks.append((i, tokens, offset, start, stop, has_boundary_motion))
        return chunks

    def _evaluate_chunked(
        z_f32,
        eff_delta_f32,
        active,
        active_5d,
        stage,
        mask_5d_cpu,
        chunks,
        denoms,
        *,
        training_step: bool,
        constant_cache: dict,
    ):
        total_w, total_motion_w, total_edge_w = denoms
        detail_w = stage.weights.get("detail", 0.0)
        motion_w = stage.weights.get("motion", 0.0)
        edge_w = stage.weights.get("edge", 0.0)
        color_w = stage.weights.get("color", 0.0)
        delta_l2_w = stage.weights.get("delta_l2", 0.0)
        has_pixel_terms = (
            detail_w > 0
            or motion_w > 0
            or edge_w > 0
            or color_w > 0
            or stage.loss_fn is not None
        )
        grad_accum = (
            torch.zeros_like(z_f32, dtype=torch.float32) if training_step else None
        )
        total_loss = 0.0

        if has_pixel_terms:
            for chunk_idx, tokens, offset, start, stop, has_boundary_motion in chunks:
                chunk_editable = bool(active[tokens].any().item())
                if not chunk_editable and chunk_idx in constant_cache:
                    total_loss += constant_cache[chunk_idx]
                    continue
                needs_grad = training_step and chunk_editable
                chunk_len = stop - start
                lead = 1 if has_boundary_motion else 0
                with torch.set_grad_enabled(needs_grad):
                    leaf = z_f32[:, :, tokens].detach().requires_grad_(needs_grad)
                    z_in = denorm_z(leaf)
                    decoded = decode_vae.decode(z_in, return_dict=False)[0]
                    if (
                        decoded.shape
                        != (
                            1,
                            3,
                            offset + 22,
                            *ref_thw[1:],
                        )
                        or not torch.isfinite(decoded).all()
                    ):
                        raise ValueError("invalid decoded RGB frames during refinement")
                    window = decoded[:, :, offset - lead : offset + chunk_len]
                    pix_ext = (window.float() * pixel_std + pixel_mean).clamp(0, 1)
                    ref_ext = _ref_slice(start - lead, stop)
                    w_ext = _mask_slice(mask_5d_cpu, start - lead, stop)
                    pix = pix_ext[:, :, lead:]
                    ref_c = ref_ext[:, :, lead:]
                    w_c = w_ext[:, :, lead:]

                    chunk_loss = None
                    if detail_w > 0 and total_w > 0:
                        term = ((pix - ref_c).square() * w_c).sum() / (3.0 * total_w)
                        wterm = term * detail_w
                        chunk_loss = wterm if chunk_loss is None else chunk_loss + wterm
                    if motion_w > 0 and total_motion_w > 0 and pix_ext.shape[2] >= 2:
                        wt = w_ext[:, :, 1:] * w_ext[:, :, :-1]
                        dt_d = pix_ext[:, :, 1:] - pix_ext[:, :, :-1]
                        dt_r = ref_ext[:, :, 1:] - ref_ext[:, :, :-1]
                        term = ((dt_d - dt_r).square() * wt).sum() / (
                            3.0 * total_motion_w
                        )
                        wterm = term * motion_w
                        chunk_loss = wterm if chunk_loss is None else chunk_loss + wterm
                    if edge_w > 0 and total_edge_w > 0:
                        err = (pix * 0).sum()
                        if pix.shape[3] >= 2:
                            wy = w_c[..., 1:, :] * w_c[..., :-1, :]
                            dy_d = pix[..., 1:, :] - pix[..., :-1, :]
                            dy_r = ref_c[..., 1:, :] - ref_c[..., :-1, :]
                            err = err + ((dy_d - dy_r).square() * wy).sum()
                        if pix.shape[4] >= 2:
                            wx = w_c[..., :, 1:] * w_c[..., :, :-1]
                            dx_d = pix[..., :, 1:] - pix[..., :, :-1]
                            dx_r = ref_c[..., :, 1:] - ref_c[..., :, :-1]
                            err = err + ((dx_d - dx_r).square() * wx).sum()
                        term = err / (3.0 * total_edge_w)
                        wterm = term * edge_w
                        chunk_loss = wterm if chunk_loss is None else chunk_loss + wterm
                    if color_w > 0 and total_w > 0:
                        chroma_d = pix - pix.mean(dim=1, keepdim=True)
                        chroma_r = ref_c - ref_c.mean(dim=1, keepdim=True)
                        chroma_mse = ((chroma_d - chroma_r).square() * w_c).sum() / (
                            3.0 * total_w
                        )
                        cw = w_c.sum(dim=(2, 3, 4))
                        cw_scalar = float(cw.item())
                        if cw_scalar > 0:
                            mean_d = (pix * w_c).sum(dim=(2, 3, 4)) / cw.clamp_min(
                                1e-12
                            )
                            mean_r = (ref_c * w_c).sum(dim=(2, 3, 4)) / cw.clamp_min(
                                1e-12
                            )
                            mean_mse = (mean_d - mean_r).square().mean() * (
                                cw_scalar / total_w
                            )
                        else:
                            mean_mse = (pix * 0).sum()
                        term = 0.5 * (chroma_mse + mean_mse)
                        wterm = term * color_w
                        chunk_loss = wterm if chunk_loss is None else chunk_loss + wterm
                    if stage.loss_fn is not None:
                        cw_scalar = float(w_c.sum().item())
                        if cw_scalar > 0:
                            custom = stage.loss_fn(pix, ref_c, w_c)
                            if (
                                not isinstance(custom, torch.Tensor)
                                or custom.ndim != 0
                                or not custom.is_floating_point()
                                or not torch.isfinite(custom)
                            ):
                                raise ValueError(
                                    "custom loss_fn must return a finite scalar tensor"
                                )
                            wterm = custom * (cw_scalar / total_w)
                            chunk_loss = (
                                wterm if chunk_loss is None else chunk_loss + wterm
                            )

                    if chunk_loss is not None:
                        if (
                            not isinstance(chunk_loss, torch.Tensor)
                            or chunk_loss.ndim != 0
                            or not chunk_loss.is_floating_point()
                            or not torch.isfinite(chunk_loss)
                            or (needs_grad and not chunk_loss.requires_grad)
                        ):
                            raise ValueError(
                                "stage loss must be a finite differentiable scalar"
                            )
                        val = float(chunk_loss.detach().item())
                        total_loss += val
                        if not chunk_editable:
                            constant_cache[chunk_idx] = val
                        if needs_grad:
                            (g_chunk,) = torch.autograd.grad(
                                chunk_loss, leaf, allow_unused=True
                            )
                            if g_chunk is not None:
                                if not torch.isfinite(g_chunk).all():
                                    raise ValueError(
                                        "missing or non-finite latent gradient"
                                    )
                                grad_accum[:, :, tokens] += g_chunk
                    del (
                        decoded,
                        window,
                        pix_ext,
                        ref_ext,
                        w_ext,
                        pix,
                        ref_c,
                        w_c,
                        chunk_loss,
                        z_in,
                        leaf,
                    )

        if delta_l2_w > 0:
            with torch.set_grad_enabled(training_step):
                d_leaf = (
                    eff_delta_f32.detach().requires_grad_(training_step)
                    if training_step
                    else eff_delta_f32
                )
                l2 = d_leaf[:, :, active].square().mean() * delta_l2_w
                total_loss += float(l2.detach().item())
                if training_step:
                    (g_l2,) = torch.autograd.grad(l2, d_leaf)
                    if not torch.isfinite(g_l2).all():
                        raise ValueError("missing or non-finite latent gradient")
                    grad_accum += g_l2
        return total_loss, grad_accum

    original = sample.grid.detach().to(device=vae_device, copy=True)
    current = original.clone()
    stage_reports = []
    any_applied = False

    try:
        with torch.enable_grad():
            for stage, mask_5d_cpu, editable in prepared:
                active = editable & ~protect_latent
                editable_cells = int(active.count_nonzero().item())
                if editable_cells == 0:
                    stage_reports.append(
                        {
                            "name": stage.name,
                            "steps": stage.steps,
                            "lr": float(stage.lr),
                            "max_delta": float(stage.max_delta),
                            "weights": dict(stage.weights),
                            "before_loss": None,
                            "after_loss": None,
                            "best_step": 0,
                            "loss_curve": [],
                            "editable_cells": 0,
                            "changed_cells": 0,
                            "max_abs_delta": 0.0,
                            "applied": False,
                            "reason": "protected_cells",
                        }
                    )
                    continue

                active_5d = active[None, None]
                base = current.detach().clone()
                base_f32 = base.float()
                delta = torch.zeros_like(base_f32, requires_grad=True)
                optimizer = torch.optim.Adam([delta], lr=stage.lr)

                loss_curve = []
                before_loss = 0.0
                best_loss = 0.0
                best_delta = torch.zeros_like(base_f32)
                best_step = 0

                if can_chunk_h3:
                    has_motion = stage.weights.get("motion", 0.0) > 0
                    has_edge = stage.weights.get("edge", 0.0) > 0
                    denoms = _stage_denominators(
                        mask_5d_cpu, need_motion=has_motion, need_edge=has_edge
                    )
                    chunks = _build_h3_chunks(mask_5d_cpu, has_motion=has_motion)
                    constant_cache = {}

                for step in range(stage.steps + 1):
                    training_step = step < stage.steps
                    if training_step:
                        optimizer.zero_grad(set_to_none=True)
                    if can_chunk_h3:
                        eff_delta = delta.detach() * active_5d.float()
                        value, grad_accum = _evaluate_chunked(
                            base_f32 + eff_delta,
                            eff_delta,
                            active,
                            active_5d,
                            stage,
                            mask_5d_cpu,
                            chunks,
                            denoms,
                            training_step=training_step,
                            constant_cache=constant_cache,
                        )
                        loss_curve.append(value)
                        if step == 0:
                            before_loss = best_loss = value
                            best_delta = eff_delta.detach().clone()
                            best_step = 0
                        elif value < best_loss:
                            best_loss = value
                            best_delta = eff_delta.detach().clone()
                            best_step = step
                        if not training_step:
                            break
                        grad_accum.masked_fill_(~active_5d, 0.0)
                        delta.grad = grad_accum
                        optimizer.step()
                        with torch.no_grad():
                            delta.clamp_(-stage.max_delta, stage.max_delta)
                            delta.masked_fill_(~active_5d, 0.0)
                    else:
                        with torch.set_grad_enabled(training_step):
                            eff_delta = delta * active_5d.float()
                            pixels = _decode_pixels(base_f32 + eff_delta)
                            ref_dev = _ref_slice(0, model.frames)
                            mask_dev = (
                                torch.ones(
                                    (1, 1, *ref_thw),
                                    device=vae_device,
                                    dtype=torch.bool,
                                )
                                if mask_5d_cpu is None
                                else mask_5d_cpu.to(device=vae_device)
                            )
                            loss = _compute_stage_loss(
                                pixels, ref_dev, mask_dev, eff_delta, active, stage
                            )
                            if (
                                not isinstance(loss, torch.Tensor)
                                or loss.ndim != 0
                                or not loss.is_floating_point()
                                or not torch.isfinite(loss)
                                or (training_step and not loss.requires_grad)
                            ):
                                raise ValueError(
                                    "stage loss must be a finite differentiable scalar"
                                )
                            value = float(loss.detach().item())
                            loss_curve.append(value)
                            if step == 0:
                                before_loss = best_loss = value
                                best_delta = eff_delta.detach().clone()
                                best_step = 0
                            elif value < best_loss:
                                best_loss = value
                                best_delta = eff_delta.detach().clone()
                                best_step = step
                            if not training_step:
                                del pixels, ref_dev, mask_dev, loss
                                break
                            loss.backward()
                            del pixels, ref_dev, mask_dev, loss
                            if (
                                delta.grad is None
                                or not torch.isfinite(delta.grad).all()
                            ):
                                raise ValueError(
                                    "missing or non-finite latent gradient"
                                )
                            delta.grad.masked_fill_(~active_5d, 0.0)
                            optimizer.step()
                            with torch.no_grad():
                                delta.clamp_(-stage.max_delta, stage.max_delta)
                                delta.masked_fill_(~active_5d, 0.0)

                stage_applied = False
                if best_loss < before_loss:
                    candidate = torch.where(
                        active_5d,
                        _bounded(base_f32 + best_delta, base, stage.max_delta),
                        base,
                    )
                    final_loss = best_loss
                    if base.dtype != torch.float32:
                        with torch.no_grad():
                            q_delta = candidate.float() - base_f32
                            if can_chunk_h3:
                                final_loss, _ = _evaluate_chunked(
                                    candidate.float(),
                                    q_delta,
                                    active,
                                    active_5d,
                                    stage,
                                    mask_5d_cpu,
                                    chunks,
                                    denoms,
                                    training_step=False,
                                    constant_cache=constant_cache,
                                )
                            else:
                                q_pixels = _decode_pixels(candidate.float())
                                ref_dev = _ref_slice(0, model.frames)
                                mask_dev = (
                                    torch.ones(
                                        (1, 1, *ref_thw),
                                        device=vae_device,
                                        dtype=torch.bool,
                                    )
                                    if mask_5d_cpu is None
                                    else mask_5d_cpu.to(device=vae_device)
                                )
                                final_loss = float(
                                    _compute_stage_loss(
                                        q_pixels,
                                        ref_dev,
                                        mask_dev,
                                        q_delta,
                                        active,
                                        stage,
                                    ).item()
                                )
                                del q_pixels, ref_dev, mask_dev
                    if final_loss < before_loss:
                        current = candidate
                        best_loss = final_loss
                        stage_applied = True
                        any_applied = True

                if stage_applied:
                    stage_diff = current.float() - base_f32
                    changed_cells = int(
                        (stage_diff != 0).any(dim=(0, 1)).count_nonzero().item()
                    )
                    max_abs_delta = float(stage_diff.abs().max().item())
                    reason = "improved"
                else:
                    changed_cells = 0
                    max_abs_delta = 0.0
                    best_loss = before_loss
                    best_step = 0
                    reason = "no_improvement"

                stage_reports.append(
                    {
                        "name": stage.name,
                        "steps": stage.steps,
                        "lr": float(stage.lr),
                        "max_delta": float(stage.max_delta),
                        "weights": dict(stage.weights),
                        "before_loss": before_loss,
                        "after_loss": best_loss,
                        "best_step": best_step,
                        "loss_curve": loss_curve,
                        "editable_cells": editable_cells,
                        "changed_cells": changed_cells,
                        "max_abs_delta": max_abs_delta,
                        "applied": stage_applied,
                        "reason": reason,
                    }
                )
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    total_diff = current.float() - original.float()
    total_changed_cells = int((total_diff != 0).any(dim=(0, 1)).count_nonzero().item())
    total_cells = int(latent_thw[0] * latent_thw[1] * latent_thw[2])
    total_max_abs_delta = float(total_diff.abs().max().item())
    result = Sample(sample.model, current.cpu()) if any_applied else sample
    return result, {
        "applied": any_applied,
        "stages": stage_reports,
        "changed_cells": total_changed_cells,
        "total_cells": total_cells,
        "max_abs_delta": total_max_abs_delta,
    }
