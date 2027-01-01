"""Trusted local feature transport on the runtime's BCTHW latent snapshot."""

from itertools import pairwise

import torch
from pydantic import Field, field_validator
from torch.nn.functional import grid_sample

from .contracts import Contract, Inputs, Unit
from .ops import center, checked


class FeatureTransport(Contract):
    """Copy a moving patch or anchor its appearance to one latent frame."""

    source_path: tuple[tuple[Unit, Unit, Unit], ...] = Field(
        default=((0, 0.5, 0.5), (1, 0.5, 0.5)), min_length=2, max_length=64
    )
    reference_frame: int | None = Field(default=None, ge=0)
    strength: float = Field(default=1.0, gt=0, le=1)
    feather: float = Field(default=0.25, gt=0, le=1)

    @field_validator("source_path")
    @classmethod
    def increasing(cls, path):
        if (
            path[0][0] != 0
            or path[-1][0] != 1
            or any(a[0] >= b[0] for a, b in pairwise(path))
        ):
            raise ValueError("source path must increase strictly from time 0 to 1")
        return path

    def plan(self, inputs: Inputs, frames: int):
        """Return (source, target) center pairs in normalized latent-frame time."""
        ref = self.reference_frame
        if type(frames) is not int or frames < 1 or (ref is not None and ref >= frames):
            raise ValueError("invalid latent frame count or reference frame")
        left, top, right, bottom = inputs.target_region
        fixed = ((left + right) / 2, (top + bottom) / 2)
        span = max(frames - 1, 1)
        return tuple(
            (
                center(self.source_path, (i if ref is None else ref) / span),
                center(inputs.path, i / span) if inputs.path else fixed,
            )
            for i in range(frames)
        )

    def __call__(self, x, step, sigma, inputs: Inputs):
        if not isinstance(x, torch.Tensor) or x.ndim != 5 or min(x.shape) < 1:
            raise ValueError("expected a nonempty BCTHW latent grid")
        checked(x, x)
        batch, channels, frames, h, w = x.shape
        dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        src, dst = x.new_tensor(self.plan(inputs, frames), dtype=dtype).unbind(1)
        y, u = torch.meshgrid(
            (torch.arange(h, device=x.device, dtype=dtype) + 0.5) / h,
            (torch.arange(w, device=x.device, dtype=dtype) + 0.5) / w,
            indexing="ij",
        )
        cells = torch.stack((u, y), dim=-1)
        grid = cells + (src - dst)[:, None, None]
        left, top, right, bottom = inputs.target_region
        size = cells.new_tensor((right - left, bottom - top))
        offset = (cells - dst[:, None, None]).abs()
        edge = 1 - 2 * offset / size.clamp_min(torch.finfo(dtype).tiny)
        z = (edge / self.feather).clamp(0, 1)
        mask = (z.square() * (3 - 2 * z)).prod(-1) * self.strength
        mask = mask * ((grid >= 0) & (grid <= 1)).all(-1)

        # Fold batch and channels together so each frame gets its own sampling grid.
        base = x.permute(2, 0, 1, 3, 4).reshape(frames, -1, h, w).to(dtype)
        ref = self.reference_frame
        source = base if ref is None else base[ref : ref + 1].expand_as(base)
        sampled = grid_sample(
            source, 2 * grid - 1, padding_mode="border", align_corners=False
        )
        # Avoid round-off from resampling exact identities on non-power-of-two grids.
        sampled = torch.where(
            (src == dst).all(-1)[:, None, None, None], source, sampled
        )
        out = torch.lerp(base, sampled, mask[:, None]).to(x.dtype)
        out = out.reshape(frames, batch, channels, h, w).permute(1, 2, 0, 3, 4)
        return checked(x, torch.where(mask[None, None] > 0, out, x))


def move_features(transport: FeatureTransport, inputs: Inputs, frame_count: int):
    """Move an encoder patch and stretch the surrounding features to fill gaps."""
    if transport.reference_frame is not None:
        raise ValueError("chunked encoder transport requires a source per frame")
    plan = transport.plan(inputs, frame_count)
    l, t, r, b = inputs.target_region
    half = ((r - l) / 2, (b - t) / 2)
    if any(
        not d < c < 1 - d
        for pair in plan
        for point in pair
        for c, d in zip(point, half)
    ):
        raise ValueError("encoder patches must fit inside the frame")

    def shift(features, offset):
        _, _, count, h, w = features.shape
        if offset < 0 or offset + count > len(plan):
            raise ValueError("encoder chunk outside plan")
        src, dst = features.new_tensor(
            plan[offset : offset + count], dtype=torch.float32
        ).unbind(1)
        src = src[:, None, None]
        dst = dst[:, None, None]
        radius = src.new_tensor(half)
        y, x = torch.meshgrid(
            (torch.arange(h, device=features.device) + 0.5) / h,
            (torch.arange(w, device=features.device) + 0.5) / w,
            indexing="ij",
        )
        grid = torch.stack((x, y), dim=-1)
        # At the patch use rigid translation, tapering to zero at frame boundaries.
        taper = torch.minimum(
            grid / (dst - radius), (1 - grid) / (1 - dst - radius)
        ).clamp(0, 1)
        coords = grid + (src - dst) * taper * transport.strength
        moved = grid_sample(
            features[0].transpose(0, 1).float(),
            2 * coords - 1,
            padding_mode="border",
            align_corners=False,
        )
        return moved.transpose(0, 1).unsqueeze(0).to(features.dtype)

    return shift
