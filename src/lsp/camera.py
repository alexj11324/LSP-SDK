"""Six-plane H3 camera edit on normalized BCTHW features, before post_quant_conv.

Adapted from chenelex5-gif/whitebox-latent-space-programming,
run_r1_h3_v2v_3d_recamera.py (C1) and run_anima_lsp_poc.py (pull-push).
Copyright (c) 2026 chenelex5-gif, MIT, see whitebox.LICENSE.
"""

from functools import partial

import torch
import torch.nn.functional as F

from .ops import checked, frame_end


def _continue_edges(plate, known, hidden):
    """Extend supported horizontal and vertical edges through short disocclusions."""
    plate = filled = plate.nan_to_num()
    distance = torch.full_like(known, torch.inf, dtype=plate.dtype)
    # Look for strong transverse contrast along a whole H3 cell. Both the
    # contrast and the longitudinal variation must come from observed pixels.
    run = 16
    for turn in range(4):
        rgb, ok, gap, out, best = (
            field.rot90(turn, (-2, -1))
            for field in (plate, known, hidden, filled, distance)
        )
        width = rgb.shape[-1]
        if width < 2 * run:
            continue
        means = F.avg_pool2d(torch.cat([rgb, rgb.square(), ok.float()]), (1, run), 1)
        color, square, seen = means.split([3, 3, 1])
        noise = (square - color.square()).clamp_min(0).mean(0, keepdim=True).sqrt()
        stable = (seen == 1) & (noise < 0.045)
        hi = F.max_pool2d(color.masked_fill(~stable, -2), (17, 1), 1, (8, 0))
        lo = -F.max_pool2d((-color).masked_fill(~stable, -2), (17, 1), 1, (8, 0))
        flank = F.pad(stable, (0, 0, 1, 1))
        # A glint can raise variance on one row inside an otherwise stable line.
        support = stable | (flank[:, 2:] & flank[:, :-2] & (seen == 1))
        line = support & ((hi - lo).mean(0, keepdim=True) > 0.15)
        x = torch.arange(width, device=rgb.device)
        anchor = torch.where(F.pad(line, (run - 1, 0)), x, -1).cummax(-1).values
        last = torch.where(ok, x, -1).cummax(-1).values
        offset = x - anchor
        use = (
            gap
            & ~ok
            & (anchor >= 0)
            & (last - anchor <= run // 2)
            & (offset <= width / 12)
            & (offset < best)
        )
        sample = color.gather(2, (anchor - run + 1).clamp_min(0).expand_as(rgb))
        filled = torch.where(use, sample, out).rot90(-turn, (-2, -1))
        distance = torch.where(use, offset, best).rot90(-turn, (-2, -1))
    return filled, known | distance.isfinite()


def _move_plate(rgb, clear, shifts):
    """A bilinear sample is supported only when all contributors are clear and in frame."""
    from .transport import _translate

    fields = torch.cat((rgb, clear), 1).expand(len(shifts), -1, -1, -1)
    moved = _translate(fields, shifts.clamp(-1, 1))
    h, w = rgb.shape[-2:]
    tolerance = 2 * max(h, w) * torch.finfo(rgb.dtype).eps
    valid = moved[:, 3:] >= 1 - tolerance

    # The interpolation tolerance must never admit even a sliver of padding.
    def inside(delta, size):
        pixels = delta[:, None] * size
        axis = torch.arange(size, device=rgb.device)
        return (pixels <= axis) & (pixels >= axis - (size - 1))

    valid &= inside(shifts[:, 0], w)[:, None, None, :]
    valid &= inside(shifts[:, 1], h)[:, None, :, None]
    return moved[:, :3], valid


@torch.no_grad()
def background_taps(frames, foreground, stem, *, offsets=None):
    """Recover a static plate or a lazy (delay, offset, count) camera-aligned provider."""
    import numpy as np

    from .scene import _pixel_stats

    device = stem.weight.device
    if offsets is not None:
        offsets = torch.as_tensor(offsets, device=device, dtype=torch.float32).clone()
        if (
            not len(frames)
            or offsets.shape != (len(frames), 2)
            or not offsets.isfinite().all()
            or offsets[0].any()
        ):
            raise ValueError(
                "expected finite T×2 image shifts relative to the first frame"
            )
    # A bounded, evenly spaced sample covers both entrances and exits.
    indices = np.linspace(0, len(frames) - 1, min(len(frames), 21)).round().astype(int)
    rgb = torch.as_tensor(np.asarray([frames[i] for i in indices]), device=device)
    if offsets is not None and (
        rgb.ndim != 4
        or rgb.shape[-1] != 3
        or rgb.dtype != torch.uint8
        or foreground.shape != (len(frames), *rgb.shape[1:3])
    ):
        raise ValueError("expected aligned uint8 RGB frames and THW foreground")
    rgb = rgb.permute(0, 3, 1, 2).float() / 255
    mask = torch.as_tensor(foreground[indices], device=device)[:, None]
    if offsets is not None and not ((mask >= 0) & (mask <= 1)).all():
        raise ValueError("expected foreground probabilities in [0, 1]")
    clear = F.max_pool2d(mask.float(), 11, 1, 5) < 0.15
    if offsets is not None:
        rgb, clear = _move_plate(rgb, clear, -offsets[indices])
    plate = rgb.masked_fill(~clear, torch.nan).nanmedian(0).values
    # Never trust a single glimpse, a moving edge or the neighbors of a missing tap.
    agreement = ((rgb - plate).abs().amax(1, keepdim=True) < 0.08) & clear
    observations = clear.sum(0)
    reliable = agreement.sum(0) >= (observations * 0.6).clamp_min(3)
    reflect = getattr(stem, "spatial_padding_mode", None) == "reflect"

    def prepare(image, valid):
        valid = F.max_pool2d((~valid).float(), 3, 1, 1) == 0
        image = image[:, :, None].to(stem.weight.dtype)
        mean, std = _pixel_stats(image)
        image = ((image - mean) / std).squeeze(2)
        if reflect:
            image = F.pad(image, (1, 1, 1, 1), mode="reflect")
        return image, valid

    def tap(image, delay):
        return F.conv2d(
            image, stem.weight[:, :, 2 - delay], padding=0 if reflect else 1
        )

    if offsets is None:
        plate, reliable = _continue_edges(plate, reliable, observations < 3)
        image, reliable = prepare(plate[None], reliable)
        return reliable, tuple(tap(image, delay) for delay in range(3))

    # Keep only RGB and its measured support. Filter in each frame's coordinates
    # so the stem's padding and 3×3 footprint agree with the original image.
    plate = plate.nan_to_num()

    @torch.no_grad()
    def background(delay, offset, count):
        if (
            any(type(n) is not int for n in (delay, offset, count))
            or delay not in (0, 1, 2)
            or offset < 0
            or count < 1
            or offset + count > len(offsets)
        ):
            raise ValueError("expected a causal delay and an in-range background chunk")
        aligned, valid = _move_plate(
            plate[None], reliable[None], offsets[offset : offset + count]
        )
        image, valid = prepare(aligned, valid)
        return valid, tap(image, delay)

    return background


def encoder_camera(
    foreground, disparity, offsets, *, background=None, rigid_layers=(), exposure=None
):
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
    positions = torch.as_tensor(offsets, dtype=torch.float32)
    if positions.shape != (len(mask), 2) or not torch.isfinite(positions).all():
        raise ValueError("expected one finite camera displacement per frame")
    layers = sorted(rigid_layers, key=lambda item: item[0])
    silhouettes = mask
    for distance, layer in layers:
        if (
            not 0 <= distance <= 1
            or layer.shape != mask.shape
            or not (layer.min() >= 0 and layer.max() <= 1)
        ):
            raise ValueError("invalid tracked layer or disparity")
        silhouettes = torch.maximum(silhouettes, layer)
    if exposure is not None and (
        exposure.shape != (2, *mask.shape) or exposure.dtype != torch.bool
    ):
        raise ValueError("expected two Boolean THW visibility maps")
    # Estimate background depth without dragging hair or a passing object into it.
    occupied = F.max_pool2d(silhouettes[:, None], 8, ceil_mode=True) >= 0.45
    low = F.avg_pool2d(depth[:, None], 8, ceil_mode=True)
    clean = _fill(low, (~occupied).float())
    smooth = F.avg_pool2d(clean, 15, 1, 7, count_include_pad=False)
    relative = 0.72 + 0.28 * smooth
    h, w = mask.shape[-2:]

    def edit(features, offset, *, delay=0):
        batch, _, count, height, width = features.shape
        span = slice(offset, offset + count)
        if batch != 1 or offset < 0 or mask[span].shape != (count, height, width):
            raise ValueError("expected a matching encoder feature chunk")
        device = features.device
        delta = positions[span, None, None].to(device)
        if not delta.any():
            return features
        z = F.interpolate(
            relative[span].to(device), (h, w), mode="bilinear", align_corners=False
        )
        y, x = torch.meshgrid(
            (torch.arange(h, device=device) + 0.5) * 2 / h - 1,
            (torch.arange(w, device=device) + 0.5) * 2 / w - 1,
            indexing="ij",
        )
        # Uniform overscan keeps the newly revealed edge inside the original field of view.
        zoom = 1 + 2 * delta.abs().amax(-1, keepdim=True)
        canvas = torch.stack((x, y), -1)
        coords = (canvas - 2 * delta * z.permute(0, 2, 3, 1)) / zoom
        alpha = mask[span, None].to(device)
        lock = F.max_pool2d((alpha >= 0.45).float(), 5, 1, 2)
        weight = torch.maximum(
            alpha, F.avg_pool2d(lock, 5, 1, 2, count_include_pad=False)
        )
        base = features[0].transpose(0, 1).float()
        # Reconstruct occluded features before projection. Fading the camera path at
        # moving silhouettes bends stationary poles and makes them follow the subject.
        visible = 1 - (
            F.max_pool2d((silhouettes[span, None].to(device) >= 0.45).float(), 5, 1, 2)
            if layers
            else lock
        )
        if background is None:
            plate = _fill(base, visible)
        else:
            reliable, taps = background
            recover = reliable & (visible == 0)
            visible = visible + recover
            plate = _fill(torch.where(recover, taps[delay], base), visible)
        moved = F.grid_sample(plate, coords, padding_mode="border", align_corners=False)
        uncovered = 1 - weight
        for distance, layer in layers:
            # One projection for all parts of a rigid object, ordered far to near.
            xy = (canvas - 2 * delta * (0.72 + 0.28 * distance)) / zoom
            matte = layer[span, None].to(device) * (1 - weight)
            cover = F.grid_sample(matte, xy, padding_mode="border", align_corners=False)
            part = F.grid_sample(
                base * matte, xy, padding_mode="border", align_corners=False
            )
            moved = part + (1 - cover) * moved
            uncovered = uncovered * (1 - cover)
        if exposure is not None and delay == 0:
            # Only unsupported background belongs to the denoiser. Coordinates
            # are those of the rendered camera, not of the input silhouette.
            missing = F.grid_sample(
                1 - visible, coords, padding_mode="border", align_corners=False
            )
            exposure[0, span].copy_(
                ((missing * uncovered > 0.25) & (delta != 0).any(-1, keepdim=True))[
                    :, 0
                ]
            )
            exposure[1, span].copy_(uncovered[:, 0] < 0.65)
        out = torch.lerp(moved, base, weight)
        out = torch.where((delta == 0).all(-1, keepdim=True), base, out)
        return out.transpose(0, 1).unsqueeze(0).to(features.dtype)

    if background is None:
        return edit
    return tuple(partial(edit, delay=d) for d in range(3))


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
