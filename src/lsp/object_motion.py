"""Translate a continuously visible subject in a fixed-camera H3 shot."""

from functools import partial

import numpy as np
import torch
import torch.nn.functional as F

from .camera import _fill, subject_mask
from .motion import track_centroids
from .ops import center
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


def object_transport(inputs, matte, background, *, protected=None, margin=0):
    """Move masked features plus the foreground response in a surrounding pixel band."""
    mask = _support(matte)
    frames, height, width = mask.shape
    if type(margin) is not int or not 0 <= margin < min(height, width):
        raise ValueError("expected a nonnegative feature margin smaller than the frame")
    if not inputs.path or not 2 <= frames <= 124:
        raise ValueError("expected an absolute object path and 2 to 124 frames")
    locked = _support(protected) if protected is not None else None
    if locked is not None:
        if locked.shape != mask.shape:
            raise ValueError("expected aligned protection and subject tracks")
        mask &= ~locked
    reliable, taps = background
    if (
        reliable.shape != (1, height, width)
        or reliable.dtype != torch.bool
        or len(taps) != 3
    ):
        raise ValueError("expected H3 background reliability and three temporal taps")

    source_path = tuple(
        (i / (frames - 1), x, y) for i, (x, y) in enumerate(track_centroids(mask))
    )
    displacements = []
    for i, (t, x, y) in enumerate(source_path):
        u, v = center(inputs.path, t)
        dx, dy = u - x, v - y
        for occupied, shift in ((mask[i].any(0), dx), (mask[i].any(1), dy)):
            indices = occupied.nonzero().flatten()
            offset = shift * len(occupied)
            if (
                indices[0].item() + offset < -1e-6
                or indices[-1].item() + offset > len(occupied) - 1 + 1e-6
            ):
                raise ValueError(f"object path clips the subject at frame {i}")
        displacements.append((dx, dy))
    delta = torch.tensor(displacements, dtype=torch.float32)
    moving = delta.abs().amax(1) > 1e-8
    target = torch.empty_like(mask, dtype=torch.float32)
    # Normalized grid rounding can leave nonzero opacity one pixel beyond an edge.
    tolerance = 2 * max(height, width) * torch.finfo(target.dtype).eps
    for start in range(0, frames, 4):
        span = slice(start, start + 4)
        moved = _translate(mask[span, None].float(), delta[span])[:, 0]
        moved.masked_fill_(moved <= tolerance, 0)
        moved.masked_fill_(moved >= 1 - tolerance, 1)
        target[span] = torch.where(moving[span, None, None], moved, mask[span].float())
    if locked is not None:
        target.masked_fill_(locked, 0)
        if not target.amax((1, 2)).all():
            raise ValueError("protected region hides the target")

    def edit(features, offset, *, delay):
        batch, channels, count, h, w = features.shape
        span = slice(offset, offset + count)
        tap = taps[delay]
        if (
            batch != 1
            or offset < 0
            or mask[span].shape != (count, h, w)
            or tap.shape != (1, channels, h, w)
        ):
            raise ValueError("expected a matching H3 stem chunk and background tap")
        if not moving[span].any():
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
                lock = locked[span, None].to(device)
                erase &= ~lock
                paste &= ~lock
        recover = erase & reliable.to(device)
        plate = torch.where(recover, tap.to(device), base)
        if (erase & ~recover).any():
            visible = ~erase | recover
            if locked is not None:
                visible &= ~locked[span, None].to(device)
            plate = _fill(plate.float(), visible.float())
        # Carry only the difference from the clean plate around the silhouette.
        # Copying full features in this band would drag the old background along.
        subject = torch.where(origin, base, base - plate) if margin else base
        subject = subject.masked_fill(~erase, 0)
        shifted = _translate(subject.float(), delta[span].to(device))
        shifted.masked_fill_(~paste, 0)
        out = shifted + (1 - alpha) * plate
        affected = (erase | paste) & moving[span, None, None, None].to(device)
        out = torch.where(affected, out.to(base.dtype), base)
        return out.transpose(0, 1).unsqueeze(0)

    return tuple(partial(edit, delay=d) for d in range(3)), target, source_path


def within_window(editors, first, stop):
    """Map global causal-tap offsets into a local interval, including straddling chunks."""

    def edit(features, offset, *, project):
        lo = max(first, offset)
        hi = min(stop, offset + features.shape[2])
        if lo >= hi:
            return features
        span = slice(lo - offset, hi - offset)
        if hi - lo == features.shape[2]:
            return project(features, lo - first)
        out = features.clone()
        out[:, :, span] = project(features[:, :, span], lo - first)
        return out

    return tuple(partial(edit, project=project) for project in editors)


def motion_support(matte, target, protected):
    """Include both the old footprint and the destination, only on changed frames."""
    source = _support(matte)
    if protected is not None:
        source &= ~_support(protected)
    changed = (source != target).flatten(1).any(1)
    return (source | (target > 0)) & changed[:, None, None]


def motion_release(support, target, protected, start, frame_count, strength):
    """Denoise the vacated patch and a local halo. Anchor target and protected cells."""

    def cells(region):
        full = torch.zeros((frame_count, *region.shape[1:]), dtype=torch.float32)
        full[start : start + len(region)] = region
        return subject_mask(full)

    editable = F.max_pool2d(cells(support).float(), 3, 1, 1).bool()
    editable &= ~cells(target > 0)
    if protected is not None:
        editable &= ~cells(_support(protected))
    return editable.float() * strength


def keep_surroundings(frames, edited, support, protected, start, *, radius):
    """Limit decoder drift to the moving edit and feather only outside its silhouette."""
    from PIL import Image
    from PIL.ImageFilter import BoxBlur, MaxFilter

    if len(edited) != len(frames):
        raise ValueError("decoded frame count changed")
    output = list(frames)
    for j, changed in enumerate(support):
        if not changed.any():
            continue
        i = start + j
        mask = Image.fromarray(changed.numpy()).convert("L")
        # Don't blend the old antialiased outline back into the recovered background.
        solid = mask.filter(MaxFilter(5))
        alpha = Image.composite(solid, solid.filter(BoxBlur(radius)), solid)
        if protected is not None:
            alpha.paste(0, mask=Image.fromarray(protected[j] >= 0.5))
        output[i] = Image.composite(edited[i], frames[i], alpha)
    return output
