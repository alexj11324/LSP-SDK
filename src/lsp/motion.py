"""Plan normalized video paths under constant acceleration and camera translation."""

from pydantic import ConfigDict, StrictFloat, TypeAdapter

_point = TypeAdapter(
    tuple[StrictFloat, StrictFloat], config=ConfigDict(allow_inf_nan=False)
)


def _offsets(camera_offsets, frames):
    if camera_offsets is None:
        return ((0.0, 0.0),) * frames
    if len(camera_offsets) != frames:
        raise ValueError("expected one camera offset per frame")
    return map(_point.validate_python, camera_offsets)


def track_centroids(masks, *, camera_offsets=None):
    """Measure stabilized (x, y) pixel centers from nonnegative THW masks."""
    import numpy as np

    masks = np.asarray(masks)
    if masks.ndim != 3 or not masks.size or masks.dtype.kind not in "buif":
        raise ValueError("expected nonempty THW masks")
    if not np.isfinite(masks).all() or (masks < 0).any():
        raise ValueError("mask weights must be finite and nonnegative")
    frames, height, width = masks.shape
    mass = masks.sum(axis=(1, 2), dtype=float)
    if not np.isfinite(mass).all() or (mass == 0).any():
        raise ValueError("each frame needs a visible object with finite mass")
    x = masks.sum(axis=1, dtype=float) @ ((np.arange(width) + 0.5) / width) / mass
    y = masks.sum(axis=2, dtype=float) @ ((np.arange(height) + 0.5) / height) / mass
    return tuple(
        (float(u) - dx, float(v) - dy)
        for u, v, (dx, dy) in zip(x, y, _offsets(camera_offsets, frames))
    )


def plan_path(start, end, frames=17, *, acceleration=(0.0, 0.0), camera_offsets=None):
    """Solve for the initial velocity given two stabilized endpoints and acceleration."""
    if type(frames) is not int or not 2 <= frames <= 124:
        raise ValueError("a path requires 2 to 124 frames")
    x0, y0 = _point.validate_python(start)
    x1, y1 = _point.validate_python(end)
    ax, ay = _point.validate_python(acceleration)
    path = []
    for i, (dx, dy) in enumerate(_offsets(camera_offsets, frames)):
        t = i / (frames - 1)
        curve = 0.5 * t * (t - 1)
        x = (1 - t) * x0 + t * x1 + curve * ax + dx
        y = (1 - t) * y0 + t * y1 + curve * ay + dy
        if not (0 <= x <= 1 and 0 <= y <= 1):
            raise ValueError(f"projected center outside frame {i}")
        path.append((t, x, y))
    return tuple(path)
