"""Trusted local feature transport on the runtime's BCTHW latent snapshot."""

from itertools import pairwise

import torch
from pydantic import Field, field_validator
from torch.nn.functional import grid_sample

from .contracts import H3_MAX_FRAMES, Contract, Inputs, Unit
from .ops import center, checked, time_at


class FeatureTransport(Contract):
    """Copy a moving patch or anchor its appearance to one latent frame."""

    source_path: tuple[tuple[Unit, Unit, Unit], ...] = Field(
        default=((0, 0.5, 0.5), (1, 0.5, 0.5)), min_length=2, max_length=H3_MAX_FRAMES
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
        return tuple(
            (
                center(self.source_path, time_at(i if ref is None else ref, frames)),
                center(inputs.path, time_at(i, frames)) if inputs.path else fixed,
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


def _translate(field, displacement):
    """Move TCHW values by each frame's normalized (right, down) displacement."""
    h, w = field.shape[-2:]
    y, x = torch.meshgrid(
        (torch.arange(h, device=field.device) + 0.5) / h,
        (torch.arange(w, device=field.device) + 0.5) / w,
        indexing="ij",
    )
    coords = torch.stack((x, y), dim=-1) - displacement[:, None, None]
    return grid_sample(field, 2 * coords - 1, align_corners=False)


def move_features(
    transport: FeatureTransport,
    inputs: Inputs,
    frame_count: int,
    *,
    matte=None,
    background=None,
):
    """Translate masked features over a clean plate, or warp the whole field without a matte."""
    if (matte is None) != (background is None):
        raise ValueError("provide both a THW matte and a background feature callback")
    if matte is not None and (
        matte.ndim != 3
        or matte.shape[0] != frame_count
        or not torch.isfinite(matte).all()
        or (matte < 0).any()
        or (matte > 1).any()
    ):
        raise ValueError("invalid foreground matte")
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
        if matte is not None:
            if matte.shape[1:] != (h, w) or features.shape[0] != 1:
                raise ValueError("expected one clip with a matching matte")
            plate = checked(features, background(features.clone(), offset))
            alpha = matte[offset : offset + count].to(
                device=features.device, dtype=torch.float32
            )[:, None]
            # Premultiply to avoid pulling unrelated background across the silhouette.
            fg = features[0].transpose(0, 1).float() * alpha
            sample = _translate(
                torch.cat((fg, alpha), 1), (dst - src) * transport.strength
            )
            out = (
                sample[:, :-1] + (1 - sample[:, -1:]) * plate[0].transpose(0, 1).float()
            )
            return out.transpose(0, 1).unsqueeze(0).to(features.dtype)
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


def parallax(disparity, camera_offsets, foreground):
    """Inverse-sample an aligned background by relative inverse depth, locking the subject."""
    if (
        disparity.ndim != 3
        or not disparity.is_floating_point()
        or not torch.isfinite(disparity).all()
        or (disparity < 0).any()
        or foreground.shape != disparity.shape
        or foreground.dtype != torch.bool
    ):
        raise ValueError(
            "expected finite nonnegative THW disparity and a boolean subject mask"
        )
    positions = torch.as_tensor(camera_offsets, dtype=torch.float32)
    if positions.shape != (len(disparity), 2) or not torch.isfinite(positions).all():
        raise ValueError("provide one normalized camera translation per frame")

    def edit(features, offset):
        batch, _, count, h, w = features.shape
        span = slice(offset, offset + count)
        if batch != 1 or offset < 0 or disparity[span].shape != (count, h, w):
            raise ValueError("depth maps must match the encoder feature frames")
        y, x = torch.meshgrid(
            (torch.arange(h, device=features.device) + 0.5) / h,
            (torch.arange(w, device=features.device) + 0.5) / w,
            indexing="ij",
        )
        delta = positions[span, None, None].to(features.device) * disparity[
            span, :, :, None
        ].to(features.device, torch.float32)
        coords = 2 * (torch.stack((x, y), -1) - delta) - 1
        source = features[0].transpose(0, 1).float()
        locked = foreground[span, None].to(features.device)
        # Reject samples from the foreground or outside the source. Leave holes for local repair.
        valid = grid_sample((~locked).float(), coords, align_corners=False) > 0.9999
        moved = grid_sample(source, coords, align_corners=False)
        return (
            torch.where(valid & ~locked, moved, source)
            .transpose(0, 1)
            .unsqueeze(0)
            .to(features.dtype)
        )

    return edit
