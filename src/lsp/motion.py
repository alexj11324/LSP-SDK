"""Plan and measure motion in image coordinates."""

import math
from itertools import pairwise, repeat
from typing import NamedTuple

from pydantic import ConfigDict, StrictFloat, TypeAdapter

from .contracts import H3_MAX_FRAMES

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


_LIMIT = 10_000


def _bounds(framing):
    if framing == "strict":
        return 0, 1
    if framing == "clip":
        return -_LIMIT, _LIMIT
    raise ValueError("framing must be strict or clip")


def plan_path(
    start,
    end,
    frames=17,
    *,
    acceleration=(0.0, 0.0),
    camera_offsets=None,
    framing="strict",
):
    """Solve for the initial velocity given two stabilized endpoints and acceleration."""
    if type(frames) is not int or not 2 <= frames <= H3_MAX_FRAMES:
        raise ValueError(f"a path requires 2 to {H3_MAX_FRAMES} frames")
    low, high = _bounds(framing)
    x0, y0 = _point.validate_python(start)
    x1, y1 = _point.validate_python(end)
    if framing == "clip" and max(map(abs, (x0, y0, x1, y1))) > _LIMIT:
        raise ValueError("center exceeds coordinate limit")
    ax, ay = _point.validate_python(acceleration)
    path = []
    for i, (dx, dy) in enumerate(_offsets(camera_offsets, frames)):
        t = i / (frames - 1)
        curve = 0.5 * t * (t - 1)
        x = (1 - t) * x0 + t * x1 + curve * ax + dx
        y = (1 - t) * y0 + t * y1 + curve * ay + dy
        if not (low <= x <= high and low <= y <= high):
            raise ValueError(f"projected center outside frame {i}")
        path.append((t, x, y))
    return tuple(path)


def _fps(value):
    value = _scalar.validate_python(value)
    if value <= 0 or not math.isfinite(H3_MAX_FRAMES / value):
        raise ValueError("expected a positive frame rate")
    return value


def _timeline(times, fps, unit):
    if unit not in ("frames", "seconds"):
        raise ValueError("unit must be frames or seconds")
    ticks = []
    for time in times:
        frame = _scalar.validate_python(time)
        if unit == "seconds":
            frame *= fps
        if (
            not 0 <= frame <= H3_MAX_FRAMES - 1 + 1e-9
            or abs(frame - round(frame)) > 1e-9
        ):
            raise ValueError(
                f"event must fall exactly on frame 0 to {H3_MAX_FRAMES - 1}"
            )
        if ticks and round(frame) <= ticks[-1]:
            raise ValueError("event times must increase strictly")
        ticks.append(round(frame))
    if len(ticks) < 2 or ticks[0] != 0:
        raise ValueError("expected at least two events starting at frame zero")
    return ticks


def plan_waypoints(
    points, *, fps=24, unit="frames", accelerations=None, framing="strict"
):
    """Hit (time, x, y) points exactly. Segment acceleration is in image units/s²."""
    fps = _fps(fps)
    low, high = _bounds(framing)
    points = tuple(points)
    ticks = _timeline((t for t, x, y in points), fps, unit)
    if accelerations is None:
        accelerations = [(0, 0)] * (len(ticks) - 1)
    path = []
    for (i, j), (p, q), acc in zip(
        pairwise(ticks), pairwise(points), accelerations, strict=True
    ):
        seconds = (j - i) / fps
        scaled = tuple(a * seconds * seconds for a in _point.validate_python(acc))
        segment = plan_path(
            p[1:], q[1:], j - i + 1, acceleration=scaled, framing=framing
        )
        # A sub-frame extremum can leave the view even when both samples fit.
        for a, start, end in zip(scaled, segment[0][1:], segment[-1][1:]):
            if a:
                u = 0.5 - (end - start) / a
                if 0 < u < 1 and not low <= start - 0.5 * a * u * u <= high:
                    raise ValueError(f"arc outside the frame between {i} and {j}")
        path.extend(
            ((i + k) / ticks[-1], x, y) for k, (_, x, y) in enumerate(segment[:-1])
        )
    return (*path, segment[-1])


def plan_inertia(
    start, velocity, frames, *, fps=24, acceleration=(0, 0), framing="strict"
):
    """Continue from a known velocity in normalized image units/s."""
    if type(frames) is not int or not 2 <= frames <= H3_MAX_FRAMES:
        raise ValueError(f"a path requires 2 to {H3_MAX_FRAMES} frames")
    dt = (frames - 1) / _fps(fps)
    p, v, a = map(_point.validate_python, (start, velocity, acceleration))
    end = tuple(x + dt * (u + 0.5 * dt * g) for x, u, g in zip(p, v, a))
    return plan_waypoints(
        [(0, *p), (frames - 1, *end)], fps=fps, accelerations=[a], framing=framing
    )


def synchronize(events, *, fps=24, unit="frames", framing="strict"):
    """Make one path per subject from shared (time, {name: (x, y)}) events."""
    events = tuple(events)
    ticks = _timeline((t for t, positions in events), _fps(fps), unit)
    starts = events[0][1]
    if not all(isinstance(positions, dict) and positions for _, positions in events):
        raise ValueError("each event needs a mapping of subjects to centers")
    if starts.keys() != events[-1][1].keys():
        raise ValueError("all subjects need a start and end")
    points = {name: [] for name in starts}
    for tick, (_, positions) in zip(ticks, events):
        for name, xy in positions.items():
            if name not in points:
                raise ValueError(f"missing start for {name}")
            points[name].append((tick, *_point.validate_python(xy)))
    return {
        name: plan_waypoints(keys, fps=fps, framing=framing)
        for name, keys in points.items()
    }


def _rates(rate, frames):
    if type(frames) is not int or frames < 1:
        raise ValueError("expected a positive number of frames")
    if isinstance(rate, (tuple, list)):
        if len(rate) != frames - 1:
            raise ValueError("expected one rate per frame interval")
        return map(_scalar.validate_python, rate)
    return repeat(_scalar.validate_python(rate), frames - 1)


def retime(source_frames, *, speed=1.0, start=None, frames=None):
    """Return fractional source indices. Each signed rate spans one output interval."""
    if type(source_frames) is not int or source_frames < 1:
        raise ValueError("expected a positive source frame count")
    last = source_frames - 1
    variable = isinstance(speed, (tuple, list))
    if variable:
        speed = tuple(map(_scalar.validate_python, speed))
        first = next((s for s in speed if s), 0)
    else:
        first = _scalar.validate_python(speed)
    if start is None:
        start = last if first < 0 else 0
    start = _scalar.validate_python(start)
    if not 0 <= start <= last:
        raise ValueError("start outside source")
    if frames is None:
        if variable:
            frames = len(speed) + 1
        elif first:
            distance = start if first < 0 else last - start
            intervals = distance / abs(first)
            if not math.isfinite(intervals):
                raise ValueError("supply an explicit output frame count")
            frames = math.floor(intervals + 1e-10) + 1
        else:
            frames = source_frames
    samples = [start]
    for i, rate in enumerate(_rates(speed, frames), 1):
        index = samples[-1] + rate if variable else start + i * rate
        if not -1e-9 <= index <= last + 1e-9:
            raise ValueError("sample outside source")
        samples.append(min(last, max(0.0, index)))
    return tuple(samples)


def orientation(start, frames, *, fps=24, angular_velocity=0.0):
    """Integrate clockwise degrees/s without wrapping at 360 degrees."""
    angle = _scalar.validate_python(start)
    fps = _fps(fps)
    result = [angle]
    for rate in _rates(angular_velocity, frames):
        angle = _scalar.validate_python(angle + rate / fps)
        result.append(angle)
    return tuple(result)


class MotionSample(NamedTuple):
    speed: float
    direction: float | None
    slip: float | None


def kinematics(path, *, size, fps=24, headings=None, pixel_aspect=1.0):
    """Measure outgoing motion per frame in display pixels/s and clockwise degrees."""
    fps = _fps(fps)
    width, height = _point.validate_python(size)
    aspect = _scalar.validate_python(pixel_aspect)
    if min(width, height, aspect) <= 0:
        raise ValueError("size and pixel aspect must be positive")
    path = tuple(path)
    if len(path) < 2:
        raise ValueError("expected at least two samples")
    points = []
    for i, (t, x, y) in enumerate(path):
        x, y = _point.validate_python((x, y))
        if max(abs(x), abs(y)) > _LIMIT:
            raise ValueError("center exceeds coordinate limit")
        t = _scalar.validate_python(t)
        if not 0 <= t <= 1 or not math.isclose(t, i / (len(path) - 1), abs_tol=1e-9):
            raise ValueError("expected uniformly sampled normalized time")
        points.append((x, y))
    headings = (
        repeat(None, len(path))
        if headings is None
        else map(_scalar.validate_python, headings)
    )
    result = []
    intervals = [*pairwise(points), (points[-2], points[-1])]
    for ((x, y), (u, v)), heading in zip(intervals, headings, strict=True):
        # Interpolating a fixed waypoint can leave a few ulps of numerical noise.
        dx = 0.0 if abs(u - x) <= 1e-15 else (u - x) * width * aspect
        dy = 0.0 if abs(v - y) <= 1e-15 else (v - y) * height
        if dx == dy == 0:
            result.append(MotionSample(0.0, None, None))
            continue
        speed = _scalar.validate_python(math.hypot(dx, dy) * fps)
        direction = math.degrees(math.atan2(dy, dx)) % 360
        slip = None if heading is None else (direction - heading + 180) % 360 - 180
        result.append(MotionSample(speed, direction, slip))
    return tuple(result)


def _resolve(v1, v2, normal, restitution, share, *, two_sided=False):
    nx, ny = _point.validate_python(normal)
    length = math.hypot(nx, ny)
    if not 0 < length < math.inf:
        raise ValueError("expected a finite nonzero normal")
    nx, ny = nx / length, ny / length
    restitution = _scalar.validate_python(restitution)
    if not 0 <= restitution <= 1:
        raise ValueError("restitution must be between 0 and 1")
    closing = (v1[0] - v2[0]) * nx + (v1[1] - v2[1]) * ny
    if not two_sided and closing <= 0:
        return v1, v2
    delta = (1 + restitution) * closing
    return tuple(
        _point.validate_python((x + k * nx, y + k * ny))
        for (x, y), k in ((v1, -share * delta), (v2, (1 - share) * delta))
    )


def collision(v1, v2, normal, *, masses=(1.0, 1.0), restitution=1.0):
    """Resolve frictionless contact. Normal points from body one to body two."""
    m1, m2 = masses
    m1 = _scalar.validate_python(m1)
    if m1 <= 0:
        raise ValueError("expected a positive first mass")
    share = 1.0
    if m2 is not None:
        m2 = _scalar.validate_python(m2)
        if m2 <= 0 or not math.isfinite(m1 + m2):
            raise ValueError("expected positive masses with finite total")
        share = m2 / (m1 + m2)
    return _resolve(
        _point.validate_python(v1),
        _point.validate_python(v2),
        normal,
        restitution,
        share,
    )


def _check_apex(y, vy, g, duration, low):
    # A short arc may leave the picture and return between two sampled frames.
    if vy < 0 < vy + g * duration and y - low < 0.5 * vy * (vy / g):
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
    framing="strict",
):
    """Hit contact at a zero-based frame, then reflect in normalized image space.

    Gravity acts downward in image heights/s². The normal need not be unit length.
    Restitution scales only normal speed at contact and at subsequent floor hits.
    ground_y is the center's floor limit; horizontal sliding is frictionless.
    """
    if type(frames) is not int or not 3 <= frames <= H3_MAX_FRAMES:
        raise ValueError(f"a rebound requires 3 to {H3_MAX_FRAMES} frames")
    if type(contact_frame) is not int or not 0 < contact_frame < frames - 1:
        raise ValueError("contact_frame must be strictly inside the clip")
    low, high = _bounds(framing)
    fps, gravity = _point.validate_python((fps, gravity))
    if fps <= 0 or not math.isfinite(frames / fps) or gravity < 0:
        raise ValueError("expected positive fps and nonnegative gravity")

    # Work in frames internally. plan_path takes acceleration per squared segment.
    n = contact_frame
    g = gravity / fps / fps
    approach = plan_path(
        start, contact, n + 1, acceleration=(0, g * n * n), framing=framing
    )
    _, x0, y0 = approach[0]
    _, x, y = approach[-1]
    vx, vy = (x - x0) / n, (y - y0) / n + 0.5 * g * n
    _check_apex(y, -vy, g, n, low)
    (vx, vy), _ = _resolve((vx, vy), (0, 0), normal, restitution, 1, two_sided=True)

    remaining = frames - 1 - n
    _check_apex(y, vy, g, remaining, low)
    landing = math.inf
    if ground_y is not None:
        ground_y = _scalar.validate_python(ground_y)
        if not max(y0, y) <= ground_y <= high:
            raise ValueError("ground_y must be within bounds and below both endpoints")
        gap = ground_y - y
        if (vy + 0.5 * g * remaining) * remaining > gap:
            speed = math.sqrt(vy * vy + 2 * g * gap)
            landing = 2 * gap / (speed + vy) if vy > 0 else (speed - vy) / g
            rebound = restitution * speed
            _check_apex(ground_y, -rebound, g, remaining - landing, low)

    path = [(i / (frames - 1), u, v) for i, (_, u, v) in enumerate(approach)]
    for i in range(1, remaining + 1):
        u = x + vx * i
        if i < landing:
            v = y + i * (vy + 0.5 * g * i)
        else:
            v = ground_y - _bounce_height(i - landing, rebound, g, restitution)
        if not (low <= u <= high and low <= v <= high):
            raise ValueError(f"projected center outside frame {n + i}")
        path.append(((n + i) / (frames - 1), u, v))
    return tuple(path)
