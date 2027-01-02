"""Trusted local programs. A sample holds clean, normalized latents on CPU."""

import hashlib
import json
import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .audio import read_regular_bytes, write_private_exclusive
from .contracts import Model, Program, is_h3
from .offload import ensure_vae_onloaded
from .ops import checked, region_mask
from .specs import CodecSpec, PixelNormSpec, get_codec, is_registered_model


@dataclass
class _CleanAnchor:
    """A four-argument hook bound to H3's actual video noise for one run."""

    seed: int
    prepare: Callable
    post: Callable | None = None

    def __call__(self, grid, step, sigma, inputs):
        if self.post is None:
            raise RuntimeError("clean anchors require a live H3 denoising run")
        return self.post(grid, step, sigma, inputs)


def _clean_anchor(hook):
    anchor = getattr(hook, "_h3_anchor", hook)
    return anchor if isinstance(anchor, _CleanAnchor) else None


def compose(*hooks):
    """Run edits in order on the same step, checking each boundary."""
    if not hooks or not all(callable(h) for h in hooks):
        raise ValueError("provide at least one callable")

    def program(grid, step, sigma, inputs):
        x = grid
        for hook in hooks:
            x = checked(grid, hook(x, step, sigma, inputs))
        return x

    anchors = [anchor for h in hooks if (anchor := _clean_anchor(h)) is not None]
    if len(anchors) > 1:
        raise ValueError("compose accepts at most one H3 clean anchor")
    if anchors:
        program._h3_anchor = anchors[0]
    return program


@dataclass(frozen=True)
class Sample:
    model: Model
    grid: torch.Tensor

    def __post_init__(self):
        x = self.grid
        if x.ndim != 5 or x.shape != self.model.grid_shape(self.size):
            raise ValueError("incompatible sample grid")
        object.__setattr__(self, "grid", checked(x, x).detach().to("cpu", copy=True))

    @property
    def size(self):
        return get_codec(self.model).size_from_grid(self.grid.shape)

    def save(self, path):
        """Save a portable clean grid and its exact adapter contract, without pickle."""
        from safetensors.torch import save

        data = save(
            {"grid": self.grid.contiguous()},
            metadata={"model": self.model.model_dump_json()},
        )
        return write_private_exclusive(path, data)

    @classmethod
    def load(cls, path, *, expected_digest: str | None = None):
        from safetensors import SafetensorError
        from safetensors.torch import load

        raw = read_regular_bytes(path)
        if expected_digest is not None and (
            not isinstance(expected_digest, str)
            or hashlib.sha256(raw).hexdigest() != expected_digest
        ):
            raise ValueError("untrusted sample digest")
        if len(raw) < 8:
            raise ValueError("unsupported sample format or model")
        header_len = int.from_bytes(raw[:8], "little")
        if 8 + header_len > len(raw):
            raise ValueError("unsupported sample format or model")
        try:
            header = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
            tensors = load(raw)
        except (UnicodeDecodeError, json.JSONDecodeError, SafetensorError) as exc:
            raise ValueError("unsupported sample format or model") from exc
        metadata = header.get("__metadata__") if isinstance(header, dict) else None
        model = Model.model_validate_json(
            (metadata or {}).get("model", "") if isinstance(metadata, dict) else ""
        )
        if not is_registered_model(model) or set(tensors.keys()) != {"grid"}:
            raise ValueError("unsupported sample format or model")
        grid = tensors["grid"]
        shape = tuple(grid.shape)
        codec = get_codec(model)
        if len(shape) != 5 or shape != model.grid_shape(codec.size_from_grid(shape)):
            raise ValueError("incompatible sample grid")
        return cls(model, grid)

    def guide(self, release, *, seed, clean=False):
        """Hold a cell while sigma > release. Zero keeps it through the final step.

        With clean=True, H3 uses its own initial video noise and treats zero-release
        cells as keyframe context before the first active step and after each update.
        The seed must match the request.
        """
        release = torch.as_tensor(release)
        if (
            type(clean) is not bool
            or release.shape != self.grid.shape[2:]
            or not release.is_floating_point()
            or not torch.isfinite(release).all()
            or (release < 0).any()
            or (release > 1).any()
            or type(seed) is not int
            or not 0 <= seed < 2**63
        ):
            raise ValueError("expected a THW release map in [0, 1] and a valid seed")
        levels = release.detach().clone()
        if clean:
            if not is_h3(self.model):
                raise ValueError("clean anchors require MiniMax H3")

            def prepare(x, noise, step, sigma, inputs, anchor_time):
                source = checked(x, self.grid.to(x))
                threshold = levels.to(x.device)
                locked = threshold == 0
                fixed = source * anchor_time + noise * (1 - anchor_time)

                def hold_clean(x, step, sigma, inputs):
                    draft = torch.where(
                        sigma > threshold, torch.lerp(source, noise, sigma), x
                    )
                    return torch.where(locked, source if sigma == 0 else fixed, draft)

                return hold_clean(x, step, sigma, inputs), locked, hold_clean

            return _CleanAnchor(seed, prepare)
        noise = torch.randn(
            self.grid.shape, generator=torch.Generator().manual_seed(seed)
        )

        def hold(x, step, sigma, inputs):
            if not 0 <= sigma <= 1:
                raise ValueError("invalid flow sigma")
            threshold = levels.to(x.device)
            clean = checked(x, self.grid.to(x))
            source = torch.lerp(clean, noise.to(x), sigma)
            return torch.where((threshold == 0) | (sigma > threshold), source, x)

        return hold

    def reuse(self, source_frame, target_frame, *, strength=1.0):
        """Copy a saved patch at a clean step, including between generations."""
        if not 0 < strength <= 1 or any(
            type(i) is not int or not 0 <= i < self.grid.shape[2]
            for i in (source_frame, target_frame)
        ):
            raise ValueError("invalid latent frame or strength")

        codec = get_codec(self.model)

        def insert(x, step, sigma, inputs):
            if sigma != 0:
                raise ValueError("reuse requires the final, clean step")
            src = checked(x, self.grid.to(x))
            mask = region_mask(x, inputs, codec=codec)
            result = x.clone()
            result[:, :, target_frame] = torch.where(
                mask[:, :, target_frame],
                torch.lerp(x[:, :, target_frame], src[:, :, source_frame], strength),
                x[:, :, target_frame],
            )
            return result

        return insert

    def repair(self, capability, *, seed, reset=1.0, feather=1, frames=None, mask=None):
        """Re-noise the selected region once and anchor the rest on every step."""
        p = capability.program
        if (
            capability.model != self.model
            or not isinstance(p, Program)
            or p.stop != capability.steps
            or p.start >= p.stop - 1
        ):
            raise ValueError(
                "repair needs a matching model and at least two steps ending at the final step"
            )
        first, last = (0, self.grid.shape[2]) if frames is None else frames
        if (
            type(first) is not int
            or type(last) is not int
            or not 0 <= first < last <= self.grid.shape[2]
            or type(seed) is not int
            or not 0 <= seed < 2**63
            or not 0 <= reset <= 1
            or type(feather) is not int
            or not 0 <= feather <= 8
            or 2 * feather + 1 > min(self.grid.shape[-2:])
        ):
            raise ValueError("invalid repair window, seed, strength or feather")
        if mask is not None:
            if (
                mask.dtype != torch.bool
                or mask.shape != self.grid.shape[2:]
                or not mask[first:last].any()
            ):
                raise ValueError("expected non-empty boolean THW repair mask")
            mask = mask.detach().clone()
        noise = torch.randn(
            self.grid.shape, generator=torch.Generator().manual_seed(seed)
        )

        codec = get_codec(self.model)

        def anchor(x, step, sigma, inputs):
            if not p.start <= step < p.stop or not 0 <= sigma <= 1:
                raise ValueError("repair schedule mismatch")
            clean = checked(x, self.grid.to(x))
            source = torch.lerp(clean, noise.to(x), sigma)
            active = (
                region_mask(x, inputs, codec=codec)
                if mask is None
                else mask[None, None].to(x.device, copy=True)
            )
            active[:, :, :first] = False
            active[:, :, last:] = False
            alpha = active.float()
            if feather:
                alpha *= F.avg_pool3d(
                    alpha,
                    (1, 2 * feather + 1, 2 * feather + 1),
                    stride=1,
                    padding=(0, feather, feather),
                    count_include_pad=False,
                )
            if step == p.start:
                # Replace the initial patch with a seeded forward-flow sample.
                fresh = torch.randn(
                    x.shape,
                    device=x.device,
                    dtype=x.dtype,
                    generator=torch.Generator(device=x.device).manual_seed(
                        seed ^ 0x4C5350
                    ),
                )
                # Combine independent unit noises without reducing variance at partial reset.
                mixed = noise.to(x) * (1 - reset**2) ** 0.5 + fresh * reset
                x = torch.lerp(clean, mixed, sigma)
            return checked(x, torch.lerp(source, x, alpha.to(x)))

        return anchor


def _pixel_norm_stats(x: torch.Tensor, pixel_norm: PixelNormSpec) -> torch.Tensor:
    return x.new_tensor([list(pixel_norm.mean), list(pixel_norm.std)]).view(
        2, 1, 3, 1, 1, 1
    )


def _normalize_pixels(pixels: torch.Tensor, pixel_norm: PixelNormSpec) -> torch.Tensor:
    if pixel_norm.kind == "minus_one_to_one":
        return pixels.div_(127.5).sub_(1)
    mean, std = _pixel_norm_stats(pixels, pixel_norm)
    return pixels.div_(255).sub_(mean).div_(std)


def _denormalize_pixels(rgb: torch.Tensor, pixel_norm: PixelNormSpec) -> torch.Tensor:
    rgb = rgb.float()
    if pixel_norm.kind == "minus_one_to_one":
        return rgb.add_(1).div_(2).clamp_(0, 1)
    mean, std = _pixel_norm_stats(rgb, pixel_norm)
    rgb.mul_(std).add_(mean).clamp_(0, 1).mul_(255).round_()
    return rgb.byte()


def _parse_scaling_shift(config) -> tuple[float, float]:
    if config is None:
        raise ValueError("VAE config is required for scaling_shift normalization")
    raw_scaling = getattr(config, "scaling_factor", None)
    if (
        raw_scaling is None
        or isinstance(raw_scaling, bool)
        or not isinstance(raw_scaling, (int, float))
    ):
        raise ValueError("invalid VAE scaling_factor")
    raw_shift = getattr(config, "shift_factor", 0.0)
    if raw_shift is None:
        raw_shift = 0.0
    elif isinstance(raw_shift, bool) or not isinstance(raw_shift, (int, float)):
        raise ValueError("invalid VAE shift_factor")
    scaling = float(raw_scaling)
    shift = float(raw_shift)
    if not math.isfinite(scaling) or scaling <= 0 or not math.isfinite(shift):
        raise ValueError("invalid VAE scaling_factor or shift_factor")
    return scaling, shift


def _parse_mean_std(z: torch.Tensor, config) -> tuple[torch.Tensor, torch.Tensor]:
    if config is None or not (
        hasattr(config, "latents_mean") and hasattr(config, "latents_std")
    ):
        raise ValueError("VAE config must provide latents_mean and latents_std")
    raw_mean = config.latents_mean
    raw_std = config.latents_std
    if raw_mean is None or raw_std is None:
        raise ValueError("invalid VAE normalization")
    try:
        mean_1d = z.new_tensor(raw_mean)
        std_1d = z.new_tensor(raw_std)
    except (TypeError, ValueError, RuntimeError) as exc:
        raise ValueError("invalid VAE normalization") from exc
    if (
        mean_1d.ndim != 1
        or std_1d.ndim != 1
        or mean_1d.numel() != z.shape[1]
        or std_1d.numel() != z.shape[1]
        or not torch.isfinite(mean_1d).all()
        or not torch.isfinite(std_1d).all()
        or not (std_1d > 0).all()
    ):
        raise ValueError("invalid VAE normalization")
    return mean_1d.view(1, z.shape[1], 1, 1, 1), std_1d.view(1, z.shape[1], 1, 1, 1)


def _normalize_latents(z: torch.Tensor, vae, codec: CodecSpec) -> torch.Tensor:
    config = getattr(vae, "config", None)
    source = codec.vae_stats_source
    if source == "none":
        return z
    if source == "config_mean_std":
        mean, std = _parse_mean_std(z, config)
        return (z - mean).div_(std)
    if source == "config_scaling_shift":
        scaling, shift = _parse_scaling_shift(config)
        return (z - shift) * scaling
    raise ValueError(f"unsupported vae_stats_source: {source!r}")


def _denormalize_latents(z: torch.Tensor, vae, codec: CodecSpec) -> torch.Tensor:
    config = getattr(vae, "config", None)
    source = codec.vae_stats_source
    if source == "none":
        return z
    if source == "config_mean_std":
        mean, std = _parse_mean_std(z, config)
        return z * std + mean
    if source == "config_scaling_shift":
        scaling, shift = _parse_scaling_shift(config)
        return z / scaling + shift
    raise ValueError(f"unsupported vae_stats_source: {source!r}")


def _pixel_unshuffle_5d(z: torch.Tensor, factor: int) -> torch.Tensor:
    if factor <= 1:
        return z
    if z.shape[2] == 1:
        return F.pixel_unshuffle(z.squeeze(2), factor).unsqueeze(2)
    b, c, t, h, w = z.shape
    flat = z.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
    out = F.pixel_unshuffle(flat, factor)
    return out.reshape(b, t, c * factor * factor, h // factor, w // factor).permute(
        0, 2, 1, 3, 4
    )


def _pixel_shuffle_5d(z: torch.Tensor, factor: int) -> torch.Tensor:
    if factor <= 1:
        return z
    if z.shape[2] == 1:
        return F.pixel_shuffle(z.squeeze(2), factor).unsqueeze(2)
    b, c, t, h, w = z.shape
    flat = z.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
    out = F.pixel_shuffle(flat, factor)
    return out.reshape(b, t, c // (factor * factor), h * factor, w * factor).permute(
        0, 2, 1, 3, 4
    )


@torch.no_grad()
def encode(vae, model, frames, *, edit_features=None, separate_time=False):
    """Edit early features by frame offset, optionally with one hook per causal delay."""
    if len(frames) != model.frames or any(f.size != frames[0].size for f in frames):
        raise ValueError("expected a full sample with equal-sized frames")
    codec = get_codec(model)
    model.grid_shape(frames[0].size)
    ensure_vae_onloaded(vae)
    vae.eval().requires_grad_(False)
    from torchvision.transforms.functional import pil_to_tensor

    pixels = torch.stack(
        [pil_to_tensor(f.convert("RGB")) for f in frames], dim=1
    ).unsqueeze(0)
    pixels = pixels.to(device=vae.device, dtype=vae.dtype)
    pixels = _normalize_pixels(pixels, codec.pixel_norm)
    h3 = is_h3(model)
    if separate_time and edit_features is None:
        raise ValueError("separate_time needs a feature editor")
    if isinstance(edit_features, tuple) and (
        not separate_time
        or len(edit_features) != 3
        or not all(map(callable, edit_features))
    ):
        raise ValueError("expected a separate editor for each of three time taps")
    tiles = None
    if h3 and edit_features is not None:
        # Pad once as H3 would, so the hooks can share the encoder's pixel storage.
        pad = -len(frames) % vae.config.clip_length
        if pad:
            pixels = torch.cat(
                (pixels, pixels[:, :, -1:].expand(-1, -1, pad, -1, -1)), 2
            )
        tiles = _h3_stem_tiles(
            vae, pixels[:, :, : len(frames)], edit_features, separate_time
        )
    elif separate_time:
        bank = _edit_temporal_taps(vae.encoder.conv_in, pixels, edit_features)
    offset = 0

    def edit(module, args, features):
        nonlocal offset
        if h3:
            tile, offset = next(tiles)
            # Keep the model's reflected padding on each tile, even across an edit.
            return checked(features, features + tile)
        edited = (
            bank[:, :, offset : offset + features.shape[2]]
            if separate_time
            else edit_features(features.clone(), offset)
        )
        result = checked(features, edited)
        offset += features.shape[2]
        return result

    handle = (
        vae.encoder.conv_in.register_forward_hook(edit)
        if edit_features is not None
        else None
    )
    try:
        z = vae.encode(pixels).latent_dist.mode()
    finally:
        if handle is not None:
            handle.remove()
        if tiles is not None:
            tiles.close()
    if edit_features is not None and offset != len(frames):
        raise RuntimeError("unsupported VAE chunking")
    z = _normalize_latents(z, vae, codec)
    z = _pixel_unshuffle_5d(z, codec.pixel_unshuffle_factor)
    return Sample(model, z)


@torch.no_grad()
def decode(vae, sample):
    """Decode normalized source latents without loading a denoiser."""
    from torchvision.transforms.functional import to_pil_image

    codec = get_codec(sample.model)
    ensure_vae_onloaded(vae)
    z = sample.grid.to(device=vae.device, dtype=vae.dtype)
    z = _pixel_shuffle_5d(z, codec.pixel_unshuffle_factor)
    z = _denormalize_latents(z, vae, codec)
    rgb = vae.eval().requires_grad_(False).decode(z, return_dict=False)[0]
    if (
        rgb.shape != (1, 3, sample.model.frames, *sample.size[::-1])
        or not torch.isfinite(rgb).all()
    ):
        raise ValueError("invalid decoded media")
    rgb = _denormalize_pixels(rgb, codec.pixel_norm)
    return [to_pil_image(frame) for frame in rgb[0].cpu().unbind(1)]


def _pixel_stats(x):
    return x.new_tensor([[0.485, 0.456, 0.406], [0.229, 0.224, 0.225]]).view(
        2, 1, 3, 1, 1, 1
    )


def _h3_stem_tiles(vae, pixels, edit, separate_time):
    """Compute the edit delta in canvas coordinates for each H3 encoder tile."""
    stem = vae.encoder.conv_in
    _, _, total, h, w = pixels.shape
    ys, xs = [0], [0]
    heights, widths = [h], [w]
    if vae.use_tiling:
        ys, heights, _ = vae._split_tiles(
            h, vae.tile_sample_min_height, vae.tile_sample_min_overlap_height
        )
        xs, widths, _ = vae._split_tiles(
            w, vae.tile_sample_min_width, vae.tile_sample_min_overlap_width
        )
    for offset in range(0, total, vae.config.clip_length):
        clip = pixels[:, :, offset : offset + vae.config.clip_length]
        count = clip.shape[2]
        if separate_time:
            bank = _edit_temporal_taps(stem, clip, edit, offset=offset, delta_only=True)
        else:
            bank = _edit_stem_chunked(stem, clip, edit, offset=offset)
        for y, tile_h in zip(ys, heights):
            for x, tile_w in zip(xs, widths):
                tile = bank[..., y : y + tile_h, x : x + tile_w]
                pad = vae.config.clip_length - count
                if pad:
                    tile = torch.cat(
                        (tile, tile[:, :, -1:].expand(-1, -1, pad, -1, -1)), 2
                    )
                yield tile.to(pixels.device), offset + count
                del tile
        del bank


_STEM_CHUNK_ELEMENTS = 16 * 1024**2


def _edit_stem_chunked(stem, clip, edit, *, offset=0):
    """Chunk separate_time=False stem edits along T with host staging to cap peak GPU VRAM."""
    count = clip.shape[2]
    per_frame = clip.shape[0] * stem.out_channels * clip.shape[-2] * clip.shape[-1]
    span = min(count, max(1, _STEM_CHUNK_ELEMENTS // per_frame))
    device = "cpu" if per_frame > _STEM_CHUNK_ELEMENTS else clip.device
    temporal_pad = getattr(stem, "temporal_padding", None)
    can_causal_chunk = (
        temporal_pad is not None
        and getattr(stem, "stride", None) == (1, 1, 1)
        and getattr(stem, "dilation", None) == (1, 1, 1)
    )
    can_conv_chunk = (
        not can_causal_chunk
        and isinstance(stem, torch.nn.Conv3d)
        and stem.stride == (1, 1, 1)
        and stem.dilation == (1, 1, 1)
    )
    if span >= count or not (can_causal_chunk or can_conv_chunk):
        # Call forward directly so this whole-canvas stem doesn't re-enter the tile hook.
        raw = stem.forward(clip)
        edited = checked(raw, edit(raw.clone(), offset))
        bank = (edited - raw).to(device)
        del edited, raw
        return bank

    bank = clip.new_zeros(
        clip.shape[0], stem.out_channels, *clip.shape[2:], device=device
    )
    for start in range(0, count, span):
        end = min(start + span, count)
        if can_causal_chunk:
            hist = min(start, temporal_pad)
            left_zeros = temporal_pad - hist
            window = clip[:, :, start - hist : end]
            sp = getattr(stem, "spatial_padding", 0)
            if sp > 0:
                window = F.pad(
                    window,
                    (sp, sp, sp, sp, 0, 0),
                    mode=getattr(stem, "spatial_padding_mode", "constant"),
                )
            if left_zeros > 0:
                window = F.pad(window, (0, 0, 0, 0, left_zeros, 0), mode="constant")
            raw = F.conv3d(
                window,
                stem.weight,
                stem.bias,
                stride=stem.stride,
                padding=0,
                dilation=stem.dilation,
                groups=stem.groups,
            )
            del window
        else:
            pt, ph, pw = stem.padding
            lo = max(0, start - pt)
            hi = min(count, end + pt)
            left_pad = max(0, pt - start)
            right_pad = max(0, end + pt - count)
            window = clip[:, :, lo:hi]
            if left_pad or right_pad:
                window = F.pad(
                    window, (0, 0, 0, 0, left_pad, right_pad), mode="constant"
                )
            raw = F.conv3d(
                window,
                stem.weight,
                stem.bias,
                stride=stem.stride,
                padding=(0, ph, pw),
                dilation=stem.dilation,
                groups=stem.groups,
            )
            del window
        edited = checked(raw, edit(raw.clone(), offset + start))
        bank[:, :, start:end] = (edited - raw).to(device)
        del edited, raw
    return bank


def _edit_temporal_taps(layer, pixels, edit, *, offset=0, delta_only=False):
    """Transport each spatial response before summing the causal filter's time taps."""
    if (
        layer.kernel_size != (3, 3, 3)
        or layer.stride != (1, 1, 1)
        or layer.dilation != (1, 1, 1)
        or layer.groups != 1
    ):
        raise ValueError("expected a 3x3x3 causal stem")
    per_frame = (
        pixels.shape[0] * layer.out_channels * pixels.shape[-2] * pixels.shape[-1]
    )
    span = min(pixels.shape[2], max(1, _STEM_CHUNK_ELEMENTS // per_frame))
    # Native H3 deltas occupy 8.37 GiB per clip. Stage them on the host, then upload only the current tile.
    device = "cpu" if delta_only and per_frame > _STEM_CHUNK_ELEMENTS else pixels.device
    result = pixels.new_zeros(
        pixels.shape[0], layer.out_channels, *pixels.shape[2:], device=device
    )
    padding = (0, 1, 1)
    if getattr(layer, "spatial_padding_mode", None) == "reflect":
        pixels = F.pad(pixels, (1, 1, 1, 1, 0, 0), mode="reflect")
        padding = 0
    for delay in range(min(3, pixels.shape[2])):
        # A whole-frame displacement applied after temporal mixing creates a motion trail.
        kernel = layer.weight[:, :, 2 - delay : 3 - delay]
        project = edit[delay] if isinstance(edit, tuple) else edit
        for start in range(0, pixels.shape[2] - delay, span):
            taps = F.conv3d(pixels[:, :, start : start + span], kernel, padding=padding)
            end = min(start + span + delay, pixels.shape[2])
            projected = checked(
                taps, project(taps.clone() if delta_only else taps, offset + start)
            )
            if delta_only:
                projected = projected - taps
            result[:, :, start + delay : end] += projected[
                :, :, : end - start - delay
            ].to(result.device)
            del projected, taps
    if not delta_only and layer.bias is not None:
        result += layer.bias.view(1, -1, 1, 1, 1)
    return result
