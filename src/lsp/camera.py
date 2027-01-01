"""Six-plane H3 camera edit on normalized BCTHW features, before post_quant_conv.

Adapted from chenelex5-gif/whitebox-latent-space-programming,
run_r1_h3_v2v_3d_recamera.py (C1) and run_anima_lsp_poc.py (pull-push).
Copyright (c) 2026 chenelex5-gif, MIT, see whitebox.LICENSE.
"""

import torch
import torch.nn.functional as F

from .ops import checked, frame_end
from .transport import parallax


def encoder_camera(foreground, disparity, offsets):
    """Build a full-resolution stem edit for fine lines that cross H3 patch boundaries."""
    mask, depth = map(torch.as_tensor, (foreground, disparity))
    if (
        mask.ndim != 3
        or mask.shape != depth.shape
        or min(mask.shape[-2:]) < 16
        or mask.device != depth.device
        or any(
            field.dtype != torch.float32 or not (field.min() >= 0 and field.max() <= 1)
            for field in (mask, depth)
        )
    ):
        raise ValueError("expected aligned float32 THW maps in [0, 1]")
    # Keep the depth discontinuity at hair and clothing out of the camera field.
    occupied = F.max_pool2d(mask[:, None], 8, ceil_mode=True) >= 0.35
    low = F.avg_pool2d(depth[:, None], 8, ceil_mode=True)
    clean = _fill(low, (~occupied).float())
    smooth = F.avg_pool2d(clean, 9, 1, 4, count_include_pad=False)
    guard = F.max_pool2d(occupied.float(), 5, 1, 2)
    guard = F.avg_pool2d(guard, 9, 1, 4, count_include_pad=False)
    relative = (0.24 + 0.76 * smooth) * (1 - guard)
    relative = F.interpolate(
        relative, mask.shape[-2:], mode="bilinear", align_corners=False
    )[:, 0]
    return parallax(relative, offsets, mask >= 0.2)


def subject_mask(foreground):
    """Protect the union of all silhouettes inside each H3 causal window."""
    field = torch.as_tensor(foreground)
    if (
        field.ndim != 3
        or field.dtype != torch.float32
        or min(field.shape) < 1
        or field.shape[-1] % 16
        or field.shape[-2] % 16
        or not torch.isfinite(field).all()
        or field.min() < 0
        or field.max() > 1
    ):
        raise ValueError("expected THW foreground probabilities on a 16-pixel grid")
    ends = [
        frame_end(i)
        for i in range((len(field) + 16) // 17 * 5)
        if frame_end(i) < len(field)
    ]
    if ends[-1] != len(field) - 1:
        raise ValueError("incomplete H3 time window")
    # Trace fine moving strands across the window before measuring patch coverage.
    union = torch.stack(
        [field[a + 1 : b + 1].amax(0) for a, b in zip([-1] + ends, ends)]
    )
    return (F.max_pool2d(union, 16) >= 0.35) | (F.avg_pool2d(union, 16) >= 0.10)


def _fill(features, valid):
    """Pull weighted features to 1x1, then push only into missing cells."""
    levels = []
    weighted = torch.cat((features * valid, valid), 1)
    while max(weighted.shape[-2:]) > 1:
        levels.append(weighted)
        weighted = F.avg_pool2d(weighted, 2, ceil_mode=True)
    filled = weighted[:, :-1] / weighted[:, -1:].clamp_min(1e-8)
    for level in reversed(levels):
        up = F.interpolate(
            filled, level.shape[-2:], mode="bilinear", align_corners=False
        )
        weight = level[:, -1:]
        filled = torch.where(weight > 0, level[:, :-1] / weight.clamp_min(1e-8), up)
    return filled


def reframe(grid, foreground, disparity, offsets):
    """Translate background planes by frame-relative (right, down) offsets.

    Supply THW probabilities and temporally stabilized relative disparity (near=1).
    The nearest plane follows the path, the most distant travels 22% as far.
    """
    if grid.ndim != 5 or grid.shape[:2] != (1, 24) or min(grid.shape) < 1:
        raise ValueError("expected one 24-channel H3 latent clip")
    checked(grid, grid)
    _, _, count, h, w = grid.shape
    ends = [frame_end(i) for i in range(count)]
    frames = ends[-1] + 1
    foreground, disparity = map(torch.as_tensor, (foreground, disparity))
    for field in (foreground, disparity):
        if field.shape != (frames, h * 16, w * 16) or field.dtype != torch.float32:
            raise ValueError(
                "expected float32 THW maps aligned with H3 windows and patches"
            )
        low, high = torch.aminmax(field)
        if not (low >= 0 and high <= 1):
            raise ValueError("expected probabilities and disparity in [0, 1]")
    path = torch.as_tensor(offsets, dtype=torch.float32, device=grid.device)
    if path.shape != (frames, 2) or not torch.isfinite(path).all():
        raise ValueError("expected one finite (dx, dy) per video frame")
    delta = path[ends, None, None]
    if not delta.any():
        return grid

    # Reduce on the maps' own device before transferring any data to the VAE.
    depth = F.avg_pool2d(disparity, 16)
    windows = [slice(a + 1, b + 1) for a, b in zip([-1] + ends, ends)]
    locked = subject_mask(foreground)[:, None].to(grid.device)
    depth = torch.stack([depth[s].mean(0) for s in windows])[:, None].to(grid.device)
    guard = F.max_pool2d(locked.float(), 3, 1, 1)
    stripped = F.max_pool2d(locked.float(), 7, 1, 3).bool()

    y, x = torch.meshgrid(
        (torch.arange(h, device=grid.device) + 0.5) / h,
        (torch.arange(w, device=grid.device) + 0.5) / w,
        indexing="ij",
    )
    centers = torch.stack((x, y), -1)
    source = grid[0].transpose(0, 1).float()
    # Stable clip-wide depth bins. The farthest occupied plane in each slice
    # supplies a complete plate behind disocclusions, even for flat depth maps.
    bands = (depth * 4).round().masked_fill(locked, 5)
    far = bands.amin((-2, -1), keepdim=True)
    result = source
    for index in range(5):
        visible = bands == index
        representative = (depth * visible).sum() / visible.sum().clamp_min(1)
        coords = 2 * (centers - delta * (0.22 + 0.78 * representative)) - 1
        clean = visible & ~stripped
        seeds = torch.where(clean.any((-2, -1), keepdim=True), clean, visible)
        plate = _fill(source, seeds.float())
        moved = F.grid_sample(
            plate, coords, mode="bicubic", padding_mode="border", align_corners=False
        )
        alpha = F.grid_sample(
            visible.float(), coords, padding_mode="border", align_corners=False
        )
        result = torch.lerp(result, moved, torch.where(far == index, 1.0, alpha))
    result = torch.lerp(result, source, 0.72 * guard)
    keep = locked | (delta == 0).all(-1, keepdim=True)
    output = torch.where(keep, grid[0].transpose(0, 1), result.to(grid.dtype))
    return checked(grid, output.transpose(0, 1).unsqueeze(0))
