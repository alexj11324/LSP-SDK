"""Operations on a single BCTHW latent grid. Qwen cells contain packed 2x2 patches."""

import itertools
import math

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


def center(path, t):
    for (a, x, y), (b, u, v) in itertools.pairwise(path):
        if a <= t <= b:
            w = (t - a) / (b - a)
            return x + w * (u - x), y + w * (v - y)
    raise ValueError("time outside path")


def frame_end(index):
    """Last pixel frame in each H3 causal window of 1, 4, 4, 4, 4 frames."""
    return 17 * (index // 5) + 4 * (index % 5)


def time_at(index, frames):
    if frames == 37:  # H3's 124-frame clip
        return frame_end(index) / 123
    return index / max(frames - 1, 1)


def _regions(x, inputs):
    _, _, frames, h, w = x.shape
    l, t, r, b = inputs.target_region
    width, height = math.ceil((r - l) * w), math.ceil((b - t) * h)

    for i in range(frames):
        cx, cy = (
            center(inputs.path, time_at(i, frames))
            if inputs.path
            else ((l + r) / 2, (t + b) / 2)
        )
        left = max(0, min(w - width, round(cx * w - width / 2)))
        top = max(0, min(h - height, round(cy * h - height / 2)))
        dst = (..., i, slice(top, top + height), slice(left, left + width))
        sy, sx = (h - height) // 2, (w - width) // 2
        yield dst, (..., i, slice(sy, sy + height), slice(sx, sx + width))


def region_mask(x, inputs):
    mask = torch.zeros((1, 1, *x.shape[2:]), device=x.device, dtype=torch.bool)
    for dst, _ in _regions(x, inputs):
        mask[dst] = True
    return mask


def intervene(x, inputs, program, sigma, generator):
    mask = region_mask(x, inputs)
    if program.op == "transport":
        other = x.clone()
        for dst, src in _regions(x, inputs):
            other[dst] = x[src]
    else:
        if not 0 <= sigma <= 1:
            raise ValueError("invalid flow sigma")
        noise = torch.randn(
            x.shape, device=x.device, dtype=x.dtype, generator=generator
        )
        # Mix a fresh flow sample based on the current latent as a clean estimate.
        other = torch.lerp(x, noise, sigma)
    return blend(x, other, mask, program.strength)
