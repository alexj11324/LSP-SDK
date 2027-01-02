"""Retarget projected joint motion to local feature-deformation landmarks."""

from itertools import pairwise
from numbers import Real

import numpy as np

from .contracts import H3_MAX_FRAMES

COCO_LIMBS = ((5, 7, 9), (6, 8, 10), (11, 13, 15), (12, 14, 16))


def _pose(value, size):
    if (
        not isinstance(size, (tuple, list))
        or len(size) != 2
        or any(type(n) is not int or n <= 0 for n in size)
    ):
        raise ValueError("expected a positive pixel width and height")
    data = np.asarray(value)
    if (
        data.ndim != 3
        or not data.size
        or data.shape[2] != 3
        or data.dtype.kind not in "iuf"
        or not ((0 <= data) & (data <= 1)).all()
    ):
        raise ValueError("expected normalized TK3 poses with x, y and confidence")
    return data.astype(float, copy=False)


def _observed(visible, max_gap, label):
    frames = np.flatnonzero(visible)
    if not visible[0] or not visible[-1] or (np.diff(frames) > max_gap + 1).any():
        raise ValueError(f"missing or low-confidence {label} outside allowed gap")
    return frames


def _angle(delta):
    if (np.linalg.norm(delta, axis=1) < 1e-9).any():
        raise ValueError("cannot infer a direction from a zero-length bone")
    return np.unwrap(np.arctan2(delta[:, 1], delta[:, 0]))


def transfer_pose(
    source,
    reference,
    *,
    size,
    reference_size=None,
    chains=COCO_LIMBS,
    pins=(),
    times=None,
    strength=1.0,
    min_confidence=0.5,
    max_gap=0,
):
    """Return normalized (source, target) TK2 landmarks for Subject.deform.

    Each chain starts at a stationary source joint. Transfer reference bone
    angles in display pixels while keeping each frame's source bone lengths.
    Times map source frames to normalized reference time. A one-frame
    reference holds its pose. Only bounded low-score gaps may be interpolated.
    """
    if reference_size is None:
        reference_size = size
    source = _pose(source, size)
    reference = _pose(reference, reference_size)
    if (
        len(source) > H3_MAX_FRAMES
        or type(max_gap) is not int
        or max_gap < 0
        or any(
            isinstance(x, bool) or not isinstance(x, Real)
            for x in (strength, min_confidence)
        )
        or not 0 <= strength <= 1
        or not 0 < min_confidence <= 1
    ):
        raise ValueError("invalid frame count, strength, confidence or gap limit")
    count = len(source)
    if times is None:
        samples = np.linspace(0, len(reference) - 1, count)
    else:
        times = np.asarray(times)
        if (
            times.shape != (count,)
            or times.dtype.kind not in "iuf"
            or not ((0 <= times) & (times <= 1)).all()
        ):
            raise ValueError("expected one normalized reference time per source frame")
        samples = times.astype(float) * (len(reference) - 1)

    try:
        chains = tuple(map(tuple, chains))
        pins = tuple(pins)
    except TypeError as exc:
        raise ValueError("expected joint chains and a sequence of source pins") from exc
    joints = tuple(j for chain in chains for j in chain)
    if (
        not chains
        or any(len(chain) < 2 for chain in chains)
        or any(
            type(j) is not int or not 0 <= j < source.shape[1] for j in joints + pins
        )
        or any(j >= reference.shape[1] for j in joints)
    ):
        raise ValueError("expected chains of matching joint indices and source pins")
    roots = {chain[0] for chain in chains}
    moving = [j for chain in chains for j in chain[1:]]
    order = tuple(dict.fromkeys(joints + pins))
    if (
        len(order) > 128
        or len(set(moving)) != len(moving)
        or set(moving) & (roots | set(pins))
    ):
        raise ValueError("too many landmarks or conflicting joint constraints")

    indices = {joint: i for i, joint in enumerate(order)}
    original = source[:, order, :2].copy()
    for joint, i in indices.items():
        good = _observed(
            source[:, joint, 2] >= min_confidence, max_gap, f"source joint {joint}"
        )
        if len(good) < count:
            for axis in original[:, i].T:
                axis[:] = np.interp(np.arange(count), good, axis[good])

    target = original.copy()
    for chain in chains:
        for parent, child in pairwise(chain):
            good = _observed(
                (reference[:, (parent, child), 2] >= min_confidence).all(axis=1),
                max_gap,
                f"reference bone {parent}–{child}",
            )
            direction = (
                reference[good, child, :2] - reference[good, parent, :2]
            ) * reference_size
            i, j = indices[parent], indices[child]
            bone = (original[:, j] - original[:, i]) * size
            rotation = np.interp(samples, good, _angle(direction)) - _angle(bone)
            if strength == 0:
                continue
            # Start on the nearest turn, then keep the reference's winding through ±π.
            rotation -= 2 * np.pi * np.rint(rotation[0] / (2 * np.pi))
            cos, sin = np.cos(strength * rotation), np.sin(strength * rotation)
            x, y = bone.T
            target[:, j] = (
                target[:, i]
                + np.column_stack((x * cos - y * sin, x * sin + y * cos)) / size
            )
    if ((target < -1e-12) | (target > 1 + 1e-12)).any():
        raise ValueError("transferred pose falls outside the source frame")
    return original, target.clip(0, 1)
