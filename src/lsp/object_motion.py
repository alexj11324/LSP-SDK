"""Translate a continuously visible subject in a fixed-camera H3 shot."""

from functools import partial

import torch

from .camera import _fill
from .motion import track_centroids
from .ops import center
from .transport import _translate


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


def object_transport(inputs, matte, background, *, protected=None):
    """Return three H3 stem editors, the visible destination matte and the source path."""
    mask = _support(matte)
    frames, height, width = mask.shape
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
        recover = origin & reliable.to(device)
        plate = torch.where(recover, tap.to(device), base)
        if (origin & ~recover).any():
            visible = ~origin | recover
            if locked is not None:
                visible &= ~locked[span, None].to(device)
            plate = _fill(plate.float(), visible.float())
        shifted = _translate(base.float() * origin, delta[span].to(device))
        shifted.masked_fill_(alpha == 0, 0)
        out = shifted + (1 - alpha) * plate
        affected = (origin | (alpha > 0)) & moving[span, None, None, None].to(device)
        out = torch.where(affected, out.to(base.dtype), base)
        return out.transpose(0, 1).unsqueeze(0)

    return tuple(partial(edit, delay=d) for d in range(3)), target, source_path
