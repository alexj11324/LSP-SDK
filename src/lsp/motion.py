"""Plan normalized video paths under constant acceleration and camera translation."""

import math

from pydantic import ConfigDict, StrictFloat, TypeAdapter

_scalar = TypeAdapter(StrictFloat, config=ConfigDict(allow_inf_nan=False))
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


def _check_apex(y, vy, g, duration):
    # A short arc may leave the picture and return between two sampled frames.
    if vy < 0 < vy + g * duration and y < 0.5 * vy * (vy / g):
        raise ValueError("arc rises outside the frame")


def _bounce_height(elapsed, speed, g, restitution):
    """Height above the floor, starting just after the first floor impact."""
    if not speed or not g:
        return speed * elapsed
    period = 2 * speed / g
    if period == 0:
        return 0.0
    if restitution == 1:
        elapsed %= period
    elif elapsed >= period:
        # Successive flight times form a geometric series, including infinitely many low hops.
        fraction = elapsed * (1 - restitution) / period
        if fraction >= 1:
            return 0.0
        decay = math.log(restitution)
        hops = math.floor(math.log1p(-fraction) / decay)
        elapsed += period * math.expm1(hops * decay) / (1 - restitution)
        speed *= restitution**hops
    return max(0.0, elapsed * (speed - 0.5 * g * elapsed))


def plan_rebound(
    start,
    contact,
    *,
    contact_frame,
    frames=124,
    fps=24,
    normal=(1.0, 0.0),
    gravity=0.0,
    restitution=0.65,
    ground_y=None,
):
    """Hit contact at a zero-based frame, then reflect in normalized image space.

    Gravity acts downward in image heights/s². The normal need not be unit length.
    Restitution scales only normal speed at contact and at subsequent floor hits.
    ground_y is the center's floor limit; horizontal sliding is frictionless.
    """
    if type(frames) is not int or not 3 <= frames <= 124:
        raise ValueError("a rebound requires 3 to 124 frames")
    if type(contact_frame) is not int or not 0 < contact_frame < frames - 1:
        raise ValueError("contact_frame must be strictly inside the clip")
    fps, gravity = _point.validate_python((fps, gravity))
    restitution = _scalar.validate_python(restitution)
    if fps <= 0 or not math.isfinite(frames / fps) or gravity < 0:
        raise ValueError("expected positive fps and nonnegative gravity")
    if not 0 <= restitution <= 1:
        raise ValueError("restitution must be between 0 and 1")
    nx, ny = _point.validate_python(normal)
    length = math.hypot(nx, ny)
    if not 0 < length < math.inf:
        raise ValueError("expected a finite nonzero normal")
    nx, ny = nx / length, ny / length

    # Work in frames internally. plan_path takes acceleration per squared segment.
    n = contact_frame
    g = gravity / fps / fps
    approach = plan_path(start, contact, n + 1, acceleration=(0, g * n * n))
    _, x0, y0 = approach[0]
    _, x, y = approach[-1]
    vx, vy = (x - x0) / n, (y - y0) / n + 0.5 * g * n
    _check_apex(y, -vy, g, n)
    impulse = (1 + restitution) * (vx * nx + vy * ny)
    vx, vy = vx - impulse * nx, vy - impulse * ny

    remaining = frames - 1 - n
    _check_apex(y, vy, g, remaining)
    landing = math.inf
    if ground_y is not None:
        ground_y = _scalar.validate_python(ground_y)
        if not max(y0, y) <= ground_y <= 1:
            raise ValueError("ground_y must be in frame and below both endpoints")
        gap = ground_y - y
        if (vy + 0.5 * g * remaining) * remaining > gap:
            speed = math.sqrt(vy * vy + 2 * g * gap)
            landing = 2 * gap / (speed + vy) if vy > 0 else (speed - vy) / g
            rebound = restitution * speed
            _check_apex(ground_y, -rebound, g, remaining - landing)

    path = [(i / (frames - 1), u, v) for i, (_, u, v) in enumerate(approach)]
    for i in range(1, remaining + 1):
        u = x + vx * i
        if i < landing:
            v = y + i * (vy + 0.5 * g * i)
        else:
            v = ground_y - _bounce_height(i - landing, rebound, g, restitution)
        if not (0 <= u <= 1 and 0 <= v <= 1):
            raise ValueError(f"projected center outside frame {n + i}")
        path.append(((n + i) / (frames - 1), u, v))
    return tuple(path)
