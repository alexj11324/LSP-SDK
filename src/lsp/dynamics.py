"""Plan frictionless disc motion in a rectangular plane. SI units, x right and y down."""

import math
from itertools import combinations
from typing import Literal

from pydantic import ConfigDict, Field

from .contracts import H3_MAX_FRAMES, Contract, Unit
from .motion import _fps, _point, _scalar, collision

_XY = tuple[float, float]
_WALLS = ((0, -1, "left"), (0, 1, "right"), (1, -1, "top"), (1, 1, "bottom"))
_EPS = 1e-10


class Body(Contract):
    """A disc with a center and radius in m, velocity in m/s, gravity in m/s² and mass in kg."""

    model_config = ConfigDict(revalidate_instances="always")
    position: _XY
    radius: float = Field(gt=_EPS)
    velocity: _XY = (0.0, 0.0)
    gravity: _XY = (0.0, 0.0)
    mass: float = Field(default=1.0, gt=0)


class Contact(Contract):
    """An impulse. The normal points from first to second or to a stationary wall."""

    seconds: float
    frame: float
    first: str
    second: str | None
    wall: Literal["left", "right", "top", "bottom"] | None
    point: _XY
    normal: _XY
    before: tuple[_XY, _XY]
    after: tuple[_XY, _XY]


class DynamicsPlan(Contract):
    """Initial conditions, per-frame centers in meters and a sub-frame impact log."""

    bodies: dict[str, Body]
    size: _XY
    fps: float
    frames: int
    restitution: Unit
    positions: dict[str, tuple[_XY, ...]]
    contacts: tuple[Contact, ...]

    @property
    def paths(self):
        """Normalized (time, x, y) samples accepted by Subject.move."""
        w, h = self.size
        return {
            name: tuple(
                (i / (self.frames - 1), x / w, y / h) for i, (x, y) in enumerate(points)
            )
            for name, points in self.positions.items()
        }


def _wall_time(gap, speed, acceleration):
    """First closing root of gap - speed*t - acceleration*t²/2."""
    if speed <= 0 and acceleration <= 0:
        return math.inf
    squared = speed * speed + 2 * acceleration * gap
    if squared <= 0:
        return math.inf
    impact = math.sqrt(squared)
    if speed > 0:
        return 2 * gap / (speed + impact)
    return (impact - speed) / acceleration


def _pair_time(p, v, a, radius, duration):
    """Bracket the first inward crossing between extrema of squared separation."""
    import numpy as np

    gap = math.hypot(*p) - radius
    if gap < -_EPS:
        raise ValueError("disc centers overlap")
    slope = p @ v
    curvature = v @ v + p @ a
    if gap <= _EPS:
        if slope < -_EPS * radius:
            return 0.0
        if duration > 0 and abs(slope) <= _EPS * radius and curvature < -_EPS:
            raise ValueError(
                "sustained accelerating contact between discs is unsupported"
            )

    if a.any():
        roots = np.roots([0.5 * (a @ a), 1.5 * (v @ a), curvature, slope])
        cuts = sorted(t.real for t in roots if t.imag == 0 and 0 < t.real < duration)
    elif slope < 0:
        cuts = [-slope / curvature] if -slope < duration * curvature else []
    else:
        return math.inf

    def relative(t):
        return p + t * (v + 0.5 * t * a)

    lo = 0.0
    for hi in [*cuts, duration]:
        delta = relative(hi)
        gap = math.hypot(*delta) - radius
        if gap < -_EPS:
            for _ in range(60):
                mid = (lo + hi) / 2
                if math.hypot(*relative(mid)) > radius:
                    lo = mid
                else:
                    hi = mid
            return hi
        if hi == duration and gap <= _EPS and delta @ (v + hi * a) < -_EPS * radius:
            return hi
        lo = hi
    return math.inf


def _hits(p, v, a, radii, size, now, end):
    duration = end - now
    for i, radius in enumerate(radii):
        for axis, side, wall in _WALLS:
            limit = radius if side < 0 else size[axis] - radius
            gap = side * (limit - p[i, axis])
            if gap < -_EPS:
                raise ValueError("disc outside the rectangular bounds")
            t = _wall_time(max(0, gap), side * v[i, axis], side * a[i, axis])
            if t <= duration + 2 * math.ulp(end):
                yield min(duration, t), i, None, (axis, side, wall)
    for i, j in combinations(range(len(p)), 2):
        t = _pair_time(
            p[j] - p[i], v[j] - v[i], a[j] - a[i], radii[i] + radii[j], duration
        )
        if t <= duration:
            yield t, i, j, None


def plan_dynamics(bodies, *, size, frames, fps=24, restitution=1.0) -> DynamicsPlan:
    """Advance to each impact in continuous time, then sample the shared frame clock."""
    import numpy as np

    if (
        not isinstance(bodies, dict)
        or not bodies
        or not all(isinstance(k, str) and k.strip() for k in bodies)
    ):
        raise ValueError("expected named bodies")
    bodies = {k: Body.model_validate(bodies[k]) for k in sorted(bodies)}
    names = tuple(bodies)
    size = _point.validate_python(size)
    fps = _fps(fps)
    restitution = _scalar.validate_python(restitution)
    if not 0 <= restitution <= 1:
        raise ValueError("restitution must be between 0 and 1")
    if type(frames) is not int or not 2 <= frames <= H3_MAX_FRAMES:
        raise ValueError(f"a path requires 2 to {H3_MAX_FRAMES} frames")
    radii = np.array([b.radius for b in bodies.values()])
    if min(size) <= 2 * max(radii):
        raise ValueError("each diameter must be smaller than both dimensions")
    p = np.array([b.position for b in bodies.values()])
    v = np.array([b.velocity for b in bodies.values()])
    gravity = np.array([b.gravity for b in bodies.values()])
    samples = np.empty((frames, len(p), 2))
    contacts = []
    now, clock_error, frame = 0.0, 0.0, 0
    end = (frames - 1) / fps
    while True:
        # A wall supports a resting disc until another impulse lifts it away.
        resting = ((p == radii[:, None]) & (gravity < 0)) | (
            (p == size - radii[:, None]) & (gravity > 0)
        )
        a = np.where(resting & (v == 0), 0, gravity)
        event = min(
            _hits(p, v, a, radii, size, now, end), key=lambda e: e[0], default=None
        )
        stop = end
        if event:
            # Compensate accumulated rounding so a final-frame impact stays on the clock.
            dt = event[0]
            step = dt - clock_error
            stop = min(end, now + step)
            clock_error = (stop - now) - step
        while frame < frames and (event is None or frame / fps < stop):
            t = frame / fps - now
            samples[frame] = p + t * (v + 0.5 * t * a)
            frame += 1
        if event is None:
            break
        if len(contacts) >= 4096:
            raise ValueError("too many simultaneous or repeated impacts")
        now = stop
        p += dt * (v + 0.5 * dt * a)
        v += dt * a
        _, i, j, boundary = event
        first = bodies[names[i]]
        if boundary:
            axis, side, wall = boundary
            p[i, axis] = first.radius if side < 0 else size[axis] - first.radius
            normal = np.zeros(2)
            normal[axis] = side
            second, mass, other = None, None, (0.0, 0.0)
        else:
            wall = None
            normal = p[j] - p[i]
            normal /= math.hypot(*normal)
            second, mass, other = names[j], bodies[names[j]].mass, tuple(v[j])
        before = tuple(v[i]), other
        v[i], other = collision(
            *before, normal, masses=(first.mass, mass), restitution=restitution
        )
        if boundary:
            # The remaining geometric series of bounces is below spatial precision.
            if v[i, axis] ** 2 < 2 * side * gravity[i, axis] * _EPS:
                v[i, axis] = 0
        else:
            v[j] = other
        contacts.append(
            Contact(
                seconds=now,
                frame=now * fps,
                first=names[i],
                second=second,
                wall=wall,
                point=tuple(p[i] + first.radius * normal),
                normal=tuple(normal),
                before=before,
                after=(tuple(v[i]), other),
            )
        )

    return DynamicsPlan(
        bodies=bodies,
        size=size,
        frames=frames,
        fps=fps,
        restitution=restitution,
        positions={
            name: tuple(map(tuple, samples[:, i])) for i, name in enumerate(names)
        },
        contacts=tuple(contacts),
    )
