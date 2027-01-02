"""Transform tracked foreground features over static or aligned H3 backgrounds."""

import math
from collections.abc import Sequence
from functools import partial
from numbers import Real

import numpy as np
import torch
import torch.nn.functional as F

from .camera import _fill, subject_mask
from .contracts import H3_MAX_FRAMES
from .motion import track_centroids
from .ops import _expand_to_patches, center, checked
from .transport import _translate


def clean_track(matte):
    """Discard tiny, disconnected tracker specks before measuring the bounding extent."""
    for plane in matte:
        for axis in (0, 1):
            counts = (plane >= 0.5).sum(axis=axis)
            if not counts.any():
                raise ValueError("lost subject in the motion window")
            # Split only at empty scan lines, so thin strokes of a connected object survive.
            groups = (counts == 0).cumsum()
            mass = np.bincount(groups, weights=counts)
            dust = (counts > 0) & (mass[groups] < 0.01 * counts.sum())
            if dust.any():
                plane.swapaxes(0, 1 - axis)[dust] = 0
    return matte


def _support(matte):
    field = torch.as_tensor(matte, device="cpu")
    if (
        field.ndim != 3
        or field.dtype != torch.float32
        or not (field.numel() and field.min() >= 0 and field.max() <= 1)
    ):
        raise ValueError("expected float32 THW tracking probabilities in [0, 1]")
    # SAM2 sigmoid tails extend across the entire background.
    return field >= 0.5


def _poses(frames, angles, scales, mode, warp, framing):
    if framing not in ("strict", "clip"):
        raise ValueError("expected strict or clip framing")
    if mode not in ("move", "copy", "remove"):
        raise ValueError("expected move, copy or remove")

    if warp is not None and (not callable(warp) or mode == "remove"):
        raise ValueError("warp must be callable and used with move or copy")

    def values(seq, default):
        if seq is None:
            return np.full(frames, default)
        if isinstance(seq, (np.ndarray, torch.Tensor)):
            seq = seq.tolist()
        if not (
            isinstance(seq, Sequence)
            and not isinstance(seq, (str, bytes, bytearray))
            and len(seq) == frames
            and all(isinstance(v, Real) and not isinstance(v, bool) for v in seq)
        ):
            raise ValueError("expected one numeric angle or scale per frame")
        try:
            return np.asarray(seq, dtype=float)
        except OverflowError as exc:
            raise ValueError("angle or scale out of range") from exc

    angle = values(angles, 0.0)
    scale = values(scales, 1.0)
    if (
        not np.isfinite(angle).all()
        or not np.isfinite(scale).all()
        or (scale <= 0).any()
    ):
        raise ValueError("expected finite angles and finite positive scales")
    angle %= 360
    posed = torch.from_numpy((angle != 0) | (scale != 1))
    if warp is not None:
        posed.fill_(True)
    return angle, scale, posed


def _projection(mask, source_path, path, angles, scales, posed, warp, strict):
    """Check occupied pixels in the forward direction, sample in the inverse."""
    _, height, width = mask.shape
    size = np.array((width, height))
    transforms = []
    displacements = []
    affine = posed.any().item()
    for i, (t, x, y) in enumerate(source_path):
        u, v = center(path, t) if path else (x, y)
        dx, dy = u - x, v - y
        displacements.append((dx, dy))
        if not affine:
            if not strict:
                continue
            for occupied, shift in ((mask[i].any(0), dx), (mask[i].any(1), dy)):
                indices = occupied.nonzero().flatten()
                offset = shift * len(occupied)
                if (
                    indices[0].item() + offset < -1e-6
                    or indices[-1].item() + offset > len(occupied) - 1 + 1e-6
                ):
                    raise ValueError(f"object path clips the subject at frame {i}")
            continue

        src, dst = np.array((x, y)), np.array((u, v))
        radians = np.deg2rad(angles[i])
        c, s = np.cos(radians), np.sin(radians)
        rotation = np.array(((c, -s), (s, c)))
        # The mask need not fill its bounding box. Check the actual rotated pixel squares.
        if strict and warp is None:
            pixels = np.stack(np.nonzero(mask[i].numpy())[::-1]).T + 0.5
            mapped = ((pixels - src * size) @ rotation.T) * scales[i] + dst * size
            radius = (abs(c) + abs(s)) * scales[i] / 2
            if (mapped.min(0) < radius - 1e-6).any() or (
                mapped.max(0) > size - radius + 1e-6
            ).any():
                raise ValueError(f"object transform clips the subject at frame {i}")
        # Conjugate by width/height so rotations are rigid in pixels on non-square shots.
        inverse = rotation.T * size / size[:, None] / scales[i]
        bias = src - inverse @ dst
        transforms.append(np.column_stack((inverse, bias)))

    delta = torch.tensor(displacements, dtype=torch.float32)
    if not torch.isfinite(delta).all():
        raise ValueError("expected finite object positions")
    moving = (delta.abs().amax(1) > 1e-8) | posed
    theta = (
        torch.as_tensor(np.asarray(transforms), dtype=torch.float32) if affine else None
    )

    if theta is not None and not torch.isfinite(theta).all():
        raise ValueError("scale outside sampling precision")

    def project(field, span, *, guard=False):
        if theta is None:
            return _translate(field, delta[span].to(field.device))
        matrix = theta[span].to(field.device)
        # Keep pixel centers identical when testing the extra ring outside the frame.
        pad = int(guard)

        def centers(n):
            axis = torch.arange(-pad, n + pad, device=field.device, dtype=field.dtype)
            return (axis + 0.5) / n

        y, x = torch.meshgrid(centers(height), centers(width), indexing="ij")
        points = torch.stack((x, y), -1).view(1, -1, 2)
        grid = torch.baddbmm(
            matrix[:, :, 2].unsqueeze(1),
            points.expand(len(matrix), -1, -1),
            matrix[:, :, :2].transpose(1, 2),
        ).view(len(matrix), *x.shape, 2)
        if warp is not None:
            coords = warp(grid, span.start)
            if (
                not isinstance(coords, torch.Tensor)
                or coords.shape != (len(matrix), *x.shape, 2)
                or coords.device != field.device
                or coords.dtype != field.dtype
                or coords.layout != torch.strided
            ):
                raise ValueError("warp must preserve grid shape, dtype and device")
            grid = coords
        grid = 2 * grid - 1
        if not torch.isfinite(grid).all():
            raise ValueError("expected finite sampling coordinates")
        return F.grid_sample(field, grid, align_corners=False)

    return moving, project


def object_transport(
    inputs,
    matte,
    background,
    *,
    protected=None,
    destination_protected=None,
    margin=0,
    angles=None,
    scales=None,
    mode="move",
    warp=None,
    framing="strict",
):
    """Move, copy or erase a subject. Rotate clockwise in degrees about each source centroid."""
    mask = _support(matte)
    frames, height, width = mask.shape
    if type(margin) is not int or not 0 <= margin < min(height, width):
        raise ValueError("expected a nonnegative feature margin smaller than the frame")
    if not 2 <= frames <= H3_MAX_FRAMES:
        raise ValueError(f"expected 2 to {H3_MAX_FRAMES} frames")
    angle, scale, posed = _poses(frames, angles, scales, mode, warp, framing)
    locked = _support(protected) if protected is not None else None
    if locked is not None:
        if locked.shape != mask.shape:
            raise ValueError("expected aligned protection and subject tracks")
        mask &= ~locked
    destination_lock = locked
    if destination_protected is not None:
        if mode != "copy":
            raise ValueError("a separate destination mask requires a projected canvas")
        destination_lock = _support(destination_protected)
        if destination_lock.shape != mask.shape:
            raise ValueError("expected aligned destination protection")
    if not callable(background):
        valid, taps = background
        if (
            valid.shape != (1, height, width)
            or valid.dtype != torch.bool
            or len(taps) != 3
        ):
            raise ValueError(
                "expected H3 background reliability and three temporal taps"
            )

    source_path = tuple(
        (i / (frames - 1), x, y) for i, (x, y) in enumerate(track_centroids(mask))
    )
    if mode == "remove":
        moving = torch.ones(frames, dtype=torch.bool)
        target = torch.zeros_like(mask, dtype=torch.float32)
    else:
        strict = framing == "strict"
        guard = strict and warp is not None
        moving, project = _projection(
            mask, source_path, inputs.path, angle, scale, posed, warp, strict
        )
        target = torch.empty_like(mask, dtype=torch.float32)
        # Normalized grid rounding can leave nonzero opacity one pixel beyond an edge.
        tolerance = 2 * max(height, width) * torch.finfo(target.dtype).eps
        for start in range(0, frames, 4):
            span = slice(start, start + 4)
            moved = project(mask[span, None].float(), span, guard=guard)[:, 0]
            moved.masked_fill_(moved <= tolerance, 0)
            moved.masked_fill_(moved >= 1 - tolerance, 1)
            if guard:
                if moved[:, [0, -1], :].any() or moved[:, :, [0, -1]].any():
                    raise ValueError("warp clips the subject at the frame boundary")
                moved = moved[:, 1:-1, 1:-1]
            target[span] = torch.where(
                moving[span, None, None], moved, mask[span].float()
            )
        if strict and posed.any() and not (target.amax((1, 2)) > 0).all():
            raise ValueError("transform leaves no visible subject")
        if destination_lock is not None:
            target.masked_fill_(destination_lock, 0)
            if strict and not target.amax((1, 2)).all():
                raise ValueError("protected region hides the target")

    def edit(features, offset, *, delay, canvas=None):
        if canvas is not None:
            if mode != "copy":
                raise ValueError("canvas is only supported in copy mode")
            checked(features, canvas)
        batch, channels, count, h, w = features.shape
        span = slice(offset, offset + count)
        if batch != 1 or offset < 0 or mask[span].shape != (count, h, w):
            raise ValueError("expected a matching H3 stem chunk and background tap")
        active = moving[span]
        if canvas is None and not active.any():
            return features
        device = features.device
        base = features[0].transpose(0, 1)
        origin = mask[span, None].to(device)
        alpha = target[span, None].to(device)
        erase, paste = origin, alpha > 0
        if margin:
            # A spatial convolution sees the object just outside the tracker mask.
            erase = F.max_pool2d(origin.float(), 2 * margin + 1, 1, margin).bool()
            paste = F.max_pool2d(alpha, 2 * margin + 1, 1, margin).bool()
            if locked is not None:
                erase &= ~locked[span, None].to(device)
            if destination_lock is not None:
                paste &= ~destination_lock[span, None].to(device)
        plate = base
        if mode != "copy" or margin:
            if callable(background):
                reliable, tap = background(delay, offset, count)
                rows = count
            else:
                reliable, tap, rows = valid[None], taps[delay], 1
            if (
                reliable.shape != (rows, 1, h, w)
                or reliable.dtype != torch.bool
                or tap.shape != (rows, channels, h, w)
                or not tap.is_floating_point()
            ):
                raise ValueError("expected an aligned H3 background tap")
            recover = erase & reliable.to(device)
            plate = torch.where(recover, tap.to(device), base)
            if (erase & ~recover).any():
                visible = ~erase | recover
                if locked is not None:
                    visible &= ~locked[span, None].to(device)
                plate = _fill(plate.float(), visible.float())
        if mode == "remove":
            out = torch.where(erase, plate.to(base.dtype), base)
            return out.transpose(0, 1).unsqueeze(0)
        # Carry only the difference from the clean plate around the silhouette.
        # Copying full features in this band would drag the old background along.
        subject = torch.where(origin, base, base - plate) if margin else base
        subject = subject.masked_fill(~erase, 0)
        shifted = project(subject.float(), span)
        if canvas is not None and not active.all():
            # Exact identity rows must paste the donor even into an empty canvas.
            shifted = torch.where(
                active[:, None, None, None].to(device), shifted, subject
            )
        destination = base if canvas is None else canvas[0].transpose(0, 1)
        shifted.masked_fill_(~paste, 0)
        out = shifted + (1 - alpha) * (destination if mode == "copy" else plate)
        affected = paste if mode == "copy" else erase | paste
        if canvas is None:
            affected &= active[:, None, None, None].to(device)
        out = torch.where(affected, out.to(base.dtype), destination)
        return out.transpose(0, 1).unsqueeze(0)

    return tuple(partial(edit, delay=d) for d in range(3)), target, source_path


def within_window(editors, first, stop):
    """Map global causal-tap offsets into a local interval, including straddling chunks."""

    def edit(features, offset, *, project, canvas=None):
        destination = features if canvas is None else checked(features, canvas)
        lo = max(first, offset)
        hi = min(stop, offset + features.shape[2])
        if lo >= hi:
            return destination
        span = slice(lo - offset, hi - offset)
        kwargs = {} if canvas is None else {"canvas": canvas[:, :, span]}
        edited = project(features[:, :, span], lo - first, **kwargs)
        if hi - lo == features.shape[2]:
            return edited
        out = destination.clone()
        out[:, :, span] = edited
        return out

    return tuple(partial(edit, project=project) for project in editors)


def motion_support(
    matte,
    target,
    protected,
    *,
    angles=None,
    scales=None,
    mode="move",
    warp=None,
    framing="strict",
):
    """Cover edited pixels, including turns that keep the same silhouette."""
    source = _support(matte)
    _, _, posed = _poses(len(source), angles, scales, mode, warp, framing)
    if protected is not None:
        source &= ~_support(protected)
    if mode == "remove":
        return source
    if mode == "copy":
        return target > 0
    changed = (source != target).flatten(1).any(1) | posed
    return (source | (target > 0)) & changed[:, None, None]


def motion_release(
    support,
    target,
    protected,
    start,
    frame_count,
    strength,
    *,
    shadow_halo=1,
    halo_strength=None,
):
    """Denoise vacated and contact-shadow halos while anchoring target and protected patches."""
    if (
        type(strength) not in (int, float)
        or not math.isfinite(strength)
        or not 0 < strength <= 1
    ):
        raise ValueError("expected strength in (0, 1]")
    if type(shadow_halo) is not int or not 0 <= shadow_halo <= 4:
        raise ValueError("shadow_halo must be an integer in [0, 4]")
    if halo_strength is not None:
        if (
            type(halo_strength) not in (int, float)
            or not math.isfinite(halo_strength)
            or not 0 < halo_strength <= 1
        ):
            raise ValueError("expected halo_strength in (0, 1]")
        if shadow_halo == 0:
            raise ValueError("halo_strength requires shadow_halo > 0")
    effective_halo = (
        None
        if shadow_halo == 0
        else (
            min(float(strength), 0.65)
            if halo_strength is None
            else float(halo_strength)
        )
    )

    def cells(region):
        full = torch.zeros((frame_count, *region.shape[1:]), dtype=torch.float32)
        full[start : start + len(region)] = region
        return subject_mask(full)

    locked = cells(target > 0)
    if protected is not None:
        locked = locked | cells(_support(protected))
    patch_locked = _expand_to_patches(locked)
    support_cells = cells(support)
    radius = 2 * shadow_halo if shadow_halo > 0 else 1
    editable = F.max_pool2d(support_cells.float(), 2 * radius + 1, 1, radius).bool()
    editable = _expand_to_patches(editable) & ~patch_locked
    if effective_halo is None:
        return editable.float() * float(strength)
    core_patches = _expand_to_patches(support_cells) & ~patch_locked
    halo_only_patches = editable & ~core_patches
    release = core_patches.float() * float(strength)
    return torch.where(
        halo_only_patches,
        torch.full_like(release, effective_halo),
        release,
    )
