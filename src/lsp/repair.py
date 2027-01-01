"""Inspect pixel evidence, then repair selected aligned features or H3 cells."""

import torch

from .camera import subject_mask
from .motion import track_centroids
from .ops import center, checked
from .transport import FeatureTransport, _translate


def _rgb(value):
    x = torch.as_tensor(value)
    if x.ndim != 4 or not x.numel() or x.shape[-1] != 3:
        raise ValueError("expected nonempty THWC RGB")
    if x.dtype != torch.uint8 and not (
        x.is_floating_point() and x.amin() >= 0 and x.amax() <= 1
    ):
        raise ValueError("expected uint8 RGB or floating RGB in [0, 1]")
    return x


def _pixels(x):
    return x.float() / 255 if x.dtype == torch.uint8 else x.float()


def _mask(value, shape=None, *, device=None, matte=False):
    mask = torch.as_tensor(value, device=device)
    if (
        mask.ndim != 3
        or not mask.numel()
        or (shape is not None and mask.shape != shape)
    ):
        raise ValueError("expected a matching nonempty THW mask")
    if mask.dtype == torch.bool:
        return mask
    if matte and mask.is_floating_point() and mask.amin() >= 0 and mask.amax() <= 1:
        return mask >= 0.5
    raise ValueError(
        "expected a boolean mask or a [0, 1] detection matte"
        if matte
        else "expected a boolean mask"
    )


def _project(source, path):
    """Predict the silhouette for a rigid translation of a visible source track."""
    path = FeatureTransport(source_path=path).source_path
    count = len(source)
    origins = track_centroids(source.cpu())
    offsets = []
    for i, (x, y) in enumerate(origins):
        u, v = center(path, i / max(1, count - 1))
        offsets.append((u - x, v - y))
    delta = torch.tensor(offsets, device=source.device, dtype=torch.float32)
    expected = torch.empty_like(source)
    for start in range(0, count, 4):
        span = slice(start, start + 4)
        expected[span] = (
            _translate(source[span, None].float(), delta[span])[:, 0] >= 0.5
        )
    return expected


@torch.no_grad()
def detect_artifacts(
    rgb,
    *,
    subject=None,
    expected=None,
    source=None,
    path=None,
    reference=None,
    occluder=None,
    threshold=0.12,
):
    """Return boolean THW candidates for review, keyed by available evidence.

    RGB is THWC uint8 or floating [0, 1]. Supply observed, intended and original
    silhouettes as subject, expected and source. A normalized path plus source
    can predict expected for translations. Reference RGB is the original clip.
    """
    rgb = _rgb(rgb)
    if type(threshold) not in (int, float) or not 0 < threshold <= 1:
        raise ValueError("expected threshold in (0, 1]")
    shape = rgb.shape[:3]

    def matte(value):
        return (
            None
            if value is None
            else _mask(value, shape, device=rgb.device, matte=True)
        )

    subject, expected, source, occluder = map(
        matte, (subject, expected, source, occluder)
    )
    if path is not None:
        if source is None or expected is not None:
            raise ValueError("path needs source and replaces expected")
        expected = _project(source, path)
    if occluder is not None and subject is None:
        raise ValueError("occlusion checks require an observed subject")
    if source is not None and expected is None and subject is None:
        raise ValueError("source needs a target silhouette or path")
    if reference is not None:
        reference = _rgb(reference)
        if (
            reference.shape != rgb.shape
            or reference.device != rgb.device
            or source is None
        ):
            raise ValueError("expected aligned reference RGB and source silhouette")

    flicker = torch.zeros(shape, device=rgb.device, dtype=torch.bool)
    issues = {"flicker": flicker}
    if occluder is not None:
        issues["occlusion"] = subject & occluder
    if subject is not None and expected is not None:
        issues["shape"] = subject ^ expected
        if occluder is not None:
            issues["shape"] &= ~occluder
    if source is not None:
        vacated = source & ~(expected if expected is not None else subject)
        if occluder is not None:
            vacated &= ~occluder
        issues["disocclusion"] = vacated
        if reference is not None:
            ghost = issues["ghost"] = torch.empty_like(vacated)
            for start in range(0, len(rgb), 4):
                span = slice(start, start + 4)
                delta = _pixels(rgb[span]) - _pixels(reference[span])
                ghost[span] = vacated[span] & (delta.abs().amax(-1) <= threshold)

    # Require agreement on both sides of an impulse. Avoid full-clip RGB temporaries.
    for start in range(1, len(rgb) - 1, 4):
        end = min(start + 4, len(rgb) - 1)
        chunk = _pixels(rgb[start - 1 : end + 1])
        before, now, after = chunk[:-2], chunk[1:-1], chunk[2:]
        stable = (before - after).abs().amax(-1) <= threshold / 2
        spike = (now - (before + after) / 2).abs().amax(-1) >= threshold
        flicker[start:end] = stable & spike
    for moving in (subject, expected, occluder):
        if moving is not None:
            flicker[1:-1] &= (moving[:-2] == moving[1:-1]) & (
                moving[1:-1] == moving[2:]
            )
    return issues


def _strength(value):
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError("expected strength in [0, 1]")
    return float(value)


def repair_release(mask, *, protect=None, strength=1.0):
    """Project boolean pixel selections to H3 THW. Any protected pixel vetoes its cell."""
    strength = _strength(strength)
    mask = _mask(mask)
    active = subject_mask(mask.float())
    if protect is not None:
        locked = _mask(protect, mask.shape, device=mask.device)
        active &= ~subject_mask(locked.float())
    return active.float() * strength


def restore_temporal(grid, mask, *, protect=None, strength=1.0):
    """Interpolate selected BCTHW features from the nearest valid times at each site.

    Operate on static or already aligned features. THW masks share the grid's
    resolution. Protected cells are neither written nor used as donors.
    """
    if not isinstance(grid, torch.Tensor) or grid.ndim != 5 or not grid.numel():
        raise ValueError("expected nonempty BCTHW features")
    checked(grid, grid)
    strength = _strength(strength)
    mask = _mask(mask, grid.shape[2:], device=grid.device)
    valid = ~mask
    if protect is not None:
        locked = _mask(protect, mask.shape, device=grid.device)
        mask = mask & ~locked
        valid &= ~locked

    output = grid.clone()
    # Only index columns with both a requested change and a usable donor.
    y, x = (mask.any(0) & valid.any(0)).nonzero(as_tuple=True)
    if not len(y) or not strength:
        return output
    times = torch.arange(len(mask), device=grid.device)[:, None]
    known = valid[:, y, x]
    t, col = mask[:, y, x].nonzero(as_tuple=True)
    left = torch.where(known, times, -1).cummax(0).values[t, col]
    right = (
        torch.where(known, times, len(mask)).flip(0).cummin(0).values.flip(0)[t, col]
    )
    left = torch.where(left < 0, right, left)
    right = torch.where(right == len(mask), left, right)
    y, x = y[col], x[col]
    weight = (t - left).to(grid.dtype) / (right - left).clamp_min(1)
    restored = torch.lerp(grid[:, :, left, y, x], grid[:, :, right, y, x], weight)
    output[:, :, t, y, x] = torch.lerp(grid[:, :, t, y, x], restored, strength)
    return checked(grid, output)
