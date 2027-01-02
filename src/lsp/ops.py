"""Operations on a single BCTHW latent grid. Qwen cells contain packed 2x2 patches."""

import itertools
import math
from typing import Literal

import torch


def checked(original, updated):
    if not isinstance(updated, torch.Tensor) or (
        updated.shape,
        updated.dtype,
        updated.device,
    ) != (original.shape, original.dtype, original.device):
        raise ValueError("latent shape, dtype or device changed")
    if not updated.is_floating_point() or not torch.isfinite(updated).all():
        raise ValueError("non-finite or non-floating latent")
    return updated


def blend(x, other, mask, strength):
    checked(x, other)
    if (
        mask.dtype != torch.bool
        or mask.device != x.device
        or mask.shape != (1, 1, *x.shape[2:])
        or not 0 <= strength <= 1
    ):
        raise ValueError("invalid blend mask or strength")
    return checked(x, torch.where(mask, torch.lerp(x, other, strength), x))


def align_drift(
    new,
    draft,
    *,
    mask=None,
    mode="mean_std",
    strength=1.0,
    per_frame=False,
    eps=1e-6,
):
    """Align low-frequency per-channel latent mean/std drift to draft without touching pixels.

    Statistics are measured over `mask` (anchor/protected or selected cells) when supplied,
    or globally across all cells otherwise, then applied smoothly across the BCTHW grid.
    """
    if not isinstance(draft, torch.Tensor) or draft.ndim != 5:
        raise ValueError("expected 5D BCTHW latent tensors")
    checked(draft, draft)
    checked(draft, new)
    if mode not in ("mean_std", "mean"):
        raise ValueError("align_drift mode must be 'mean_std' or 'mean'")
    if type(per_frame) is not bool:
        raise TypeError("per_frame must be a boolean")
    if (
        type(strength) not in (int, float)
        or not math.isfinite(strength)
        or not 0 <= strength <= 1
    ):
        raise ValueError("strength must be a finite number in [0, 1]")
    if type(eps) not in (int, float) or not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be a positive finite number")

    b, _, t, h, w = new.shape
    if mask is not None:
        if (
            not isinstance(mask, torch.Tensor)
            or mask.dtype != torch.bool
            or mask.device != new.device
        ):
            raise ValueError(
                "align_drift mask must be a bool tensor on the same device"
            )
        if mask.shape == (t, h, w):
            mask_5d = mask[None, None].expand(b, 1, t, h, w)
        elif mask.shape == (1, 1, t, h, w):
            mask_5d = mask.expand(b, 1, t, h, w)
        elif mask.shape == (b, 1, t, h, w):
            mask_5d = mask
        else:
            raise ValueError("align_drift mask shape does not match BCTHW grid")
        if not mask_5d.any():
            raise ValueError("align_drift mask must select at least one cell")
        if per_frame and not mask_5d.any(dim=(3, 4)).all():
            raise ValueError(
                "per_frame align_drift requires at least one masked cell per frame"
            )
    else:
        mask_5d = None

    if strength == 0:
        return checked(new, new.clone())

    new_f = new.float()
    draft_f = draft.float()
    reduce_dims = (3, 4) if per_frame else (2, 3, 4)

    if mask_5d is None:
        new_mean = new_f.mean(dim=reduce_dims, keepdim=True)
        draft_mean = draft_f.mean(dim=reduce_dims, keepdim=True)
        if mode == "mean_std":
            new_var = (new_f - new_mean).square().mean(dim=reduce_dims, keepdim=True)
            draft_var = (
                (draft_f - draft_mean).square().mean(dim=reduce_dims, keepdim=True)
            )
            new_std = new_var.sqrt()
            draft_std = draft_var.sqrt()
            valid = (new_std >= eps) & (draft_std >= eps)
            scale = torch.where(
                valid,
                draft_std / new_std.clamp_min(eps),
                torch.ones_like(new_std),
            )
            aligned = (new_f - new_mean) * scale + draft_mean
        else:
            aligned = new_f - new_mean + draft_mean
    else:
        weights = mask_5d.float()
        count = weights.sum(dim=reduce_dims, keepdim=True)
        if not (count > 0).all():
            raise ValueError("align_drift mask must select at least one cell")
        new_mean = (new_f * weights).sum(dim=reduce_dims, keepdim=True) / count
        draft_mean = (draft_f * weights).sum(dim=reduce_dims, keepdim=True) / count
        if mode == "mean_std":
            new_var = ((new_f - new_mean).square() * weights).sum(
                dim=reduce_dims, keepdim=True
            ) / count
            draft_var = ((draft_f - draft_mean).square() * weights).sum(
                dim=reduce_dims, keepdim=True
            ) / count
            new_std = new_var.sqrt()
            draft_std = draft_var.sqrt()
            valid = (new_std >= eps) & (draft_std >= eps)
            scale = torch.where(
                valid,
                draft_std / new_std.clamp_min(eps),
                torch.ones_like(new_std),
            )
            aligned = (new_f - new_mean) * scale + draft_mean
        else:
            aligned = new_f - new_mean + draft_mean

    updated = torch.lerp(new_f, aligned, float(strength)).to(new.dtype)
    return checked(new, updated)


def center(path, t):
    for (a, x, y), (b, u, v) in itertools.pairwise(path):
        if a <= t <= b:
            w = (t - a) / (b - a)
            return x + w * (u - x), y + w * (v - y)
    raise ValueError("time outside path")


def frame_end(index):
    """Last pixel frame in each H3 causal window of 1, 4, 4, 4, 4 frames."""
    return 17 * (index // 5) + 4 * (index % 5)


def _validate_patch_size(patch_size: tuple[int, int]) -> tuple[int, int]:
    if (
        not isinstance(patch_size, tuple)
        or len(patch_size) != 2
        or any(type(v) is not int or v < 1 for v in patch_size)
    ):
        raise ValueError("patch_size must be a 2-tuple of positive integers")
    return patch_size


def _expand_to_patches(
    mask: torch.Tensor, patch_size: tuple[int, int] = (2, 2)
) -> torch.Tensor:
    """Expand boolean THW latent cells outward to full spatial patches."""
    ph, pw = _validate_patch_size(patch_size)
    if not isinstance(mask, torch.Tensor) or mask.ndim != 3:
        raise ValueError("expected a 3D THW tensor")
    if ph == 1 and pw == 1:
        return mask.to(dtype=torch.bool, copy=True)
    cells = mask.bool()
    t, h, w = cells.shape
    if h % ph or w % pw:
        raise ValueError(
            f"expected spatial dimensions ({h}, {w}) divisible by {ph}x{pw} patch grid"
        )
    return (
        cells.reshape(t, h // ph, ph, w // pw, pw)
        .any(dim=(2, 4))
        .repeat_interleave(ph, dim=1)
        .repeat_interleave(pw, dim=2)
    )


def _align_release_to_patches(
    release: torch.Tensor, patch_size: tuple[int, int] = (2, 2)
) -> torch.Tensor:
    """Conservatively lock any spatial patch touching a locked (0) cell."""
    ph, pw = _validate_patch_size(patch_size)
    if not isinstance(release, torch.Tensor) or release.ndim != 3:
        raise ValueError("expected a 3D THW tensor")
    if ph == 1 and pw == 1:
        return release.clone()
    t, h, w = release.shape
    if h % ph or w % pw:
        raise ValueError(
            f"expected spatial dimensions ({h}, {w}) divisible by {ph}x{pw} patch grid"
        )
    patch_locked = (release == 0).reshape(t, h // ph, ph, w // pw, pw).any(dim=(2, 4))
    cell_locked = patch_locked.repeat_interleave(ph, dim=1).repeat_interleave(pw, dim=2)
    return torch.where(cell_locked, torch.zeros_like(release), release)


def time_at(
    index,
    frames,
    *,
    clock: Literal["auto", "uniform", "h3_latent"] = "auto",
    codec=None,
):
    if clock not in ("auto", "uniform", "h3_latent"):
        raise ValueError("clock must be 'auto', 'uniform', or 'h3_latent'")
    if codec is not None:
        from .specs import CodecSpec

        if not isinstance(codec, CodecSpec):
            raise TypeError("codec must be a CodecSpec")
        if clock == "auto":
            return codec.time_at(index, frames)
    if clock == "uniform":
        return index / max(frames - 1, 1)
    if clock == "h3_latent":
        if frames <= 1:
            return 0.0
        return frame_end(index) / frame_end(frames - 1)
    if 37 <= frames <= 102 and (frames - 2) % 5 == 0:
        return frame_end(index) / frame_end(frames - 1)
    return index / max(frames - 1, 1)


def _regions(x, inputs, *, codec=None):
    if codec is not None:
        from .specs import CodecSpec

        if not isinstance(codec, CodecSpec):
            raise TypeError("codec must be a CodecSpec")
    _, _, frames, h, w = x.shape
    l, t, r, b = inputs.target_region
    width, height = math.ceil((r - l) * w), math.ceil((b - t) * h)

    for i in range(frames):
        cx, cy = (
            center(inputs.path, time_at(i, frames, codec=codec))
            if inputs.path
            else ((l + r) / 2, (t + b) / 2)
        )
        left = max(0, min(w - width, round(cx * w - width / 2)))
        top = max(0, min(h - height, round(cy * h - height / 2)))
        dst = (..., i, slice(top, top + height), slice(left, left + width))
        sy, sx = (h - height) // 2, (w - width) // 2
        yield dst, (..., i, slice(sy, sy + height), slice(sx, sx + width))


def region_mask(x, inputs, *, codec=None):
    mask = torch.zeros((1, 1, *x.shape[2:]), device=x.device, dtype=torch.bool)
    for dst, _ in _regions(x, inputs, codec=codec):
        mask[dst] = True
    return mask


def intervene(x, inputs, program, sigma, generator, *, codec=None):
    checked(x, x)
    mask = region_mask(x, inputs, codec=codec)
    if program.op == "transport":
        other = x.clone()
        for dst, src in _regions(x, inputs, codec=codec):
            other[dst] = x[src]
        return blend(x, other, mask, program.strength)
    if (
        type(sigma) not in (int, float)
        or not math.isfinite(sigma)
        or not 0 <= sigma <= 1
    ):
        raise ValueError("invalid flow sigma")
    weight = float(program.strength) * float(sigma)
    if weight == 0.0 or not mask.any():
        return checked(x, x.clone())
    x_f = x.float()
    mask_f = mask.float()
    count = mask_f.sum(dim=(2, 3, 4), keepdim=True).clamp_min(1.0)
    # Variance-preserving spherical perturbation matched to per-channel masked RMS
    # so repeated renoise steps preserve E[||x'||^2] == E[||x||^2] without signal decay.
    rms = ((x_f.square() * mask_f).sum(dim=(2, 3, 4), keepdim=True) / count).sqrt()
    scale = torch.where(rms > 0, rms, torch.ones_like(rms))
    keep = math.sqrt(max(0.0, 1.0 - weight * weight))
    noise = torch.randn(
        x.shape, device=x.device, dtype=torch.float32, generator=generator
    )
    perturbed = (x_f * keep + noise * (weight * scale)).to(dtype=x.dtype)
    return checked(x, torch.where(mask, perturbed, x))
