"""Screen-space motion constraints shared by planning and output measurement."""

import math
from itertools import pairwise
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator

_Unit = Annotated[float, Field(ge=0, le=1)]
_Direction = Literal["left", "right", "up", "down"]
_strict = ConfigDict(strict=True, allow_inf_nan=False)
_point = TypeAdapter(tuple[float, float], config=_strict)
_Coordinate = Annotated[float, Field(ge=-1e4, le=1e4)]
_waypoint = TypeAdapter(tuple[_Unit, _Coordinate, _Coordinate], config=_strict)


class _Constraint(BaseModel):
    model_config = ConfigDict(
        **_strict, frozen=True, extra="forbid", revalidate_instances="always"
    )


class PathTarget(_Constraint):
    """A required normalized position at one output frame or time in seconds."""

    xy: tuple[_Unit, _Unit]
    tolerance_px: float = Field(ge=0)
    frame: int | None = Field(default=None, ge=0)
    seconds: float | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def one_time(self):
        if (self.frame is None) == (self.seconds is None):
            raise ValueError("provide exactly one frame or time")
        return self


def _axis(points, axis, negative, positive, minimum, direction, reasons):
    values = [p[axis] for p in points if p is not None]
    span = max(values) - min(values) if values else 0.0
    actual = None
    if len(values) >= 2:
        delta = values[-1] - values[0]
        actual = positive if delta > 0 else negative if delta < 0 else "stationary"
    distance = span
    label = "span_x" if axis == 0 else "span_y"
    if direction in (negative, positive):
        if actual != direction:
            reasons.append(f"expected {direction} motion between visible centers")
        # A large excursion in the opposite direction cannot earn a crossing.
        label = f"{direction}ward span"
        distance = 0.0
        low = math.inf
        for value in values:
            signed = value if direction == positive else -value
            low = min(low, signed)
            distance = max(distance, signed - low)
    if (
        minimum is not None
        and distance < minimum
        and not math.isclose(distance, minimum, rel_tol=1e-12)
    ):
        reasons.append(f"{label} below {minimum}")
    return span, actual


class MotionGoal(_Constraint):
    min_span_x: float | None = Field(default=None, gt=0, le=1)
    min_span_y: float | None = Field(default=None, gt=0, le=1)
    direction: _Direction | None = None
    targets: tuple[PathTarget, ...] = Field(default=(), max_length=345)

    @model_validator(mode="after")
    def constrained(self):
        if not (self.min_span_x or self.min_span_y or self.direction or self.targets):
            raise ValueError("provide at least one motion constraint")
        return self

    @classmethod
    def crossing(cls, direction: _Direction):
        if direction is None:
            raise ValueError("crossing requires a direction")
        axis = "min_span_x" if direction in ("left", "right") else "min_span_y"
        return cls(direction=direction, **{axis: 0.5})

    def check(self, points, *, size, fps=24, start=0, hidden_frames=()):
        """Evaluate independently observed centers, one per frame including losses."""
        return self._report(points, size, fps, start, "observed", hidden_frames)

    def require_path(self, path, *, frames, size, fps=24, start=0, occluded=None):
        """Sample the proposed path at actual frame times before rendering."""
        if type(frames) is not int or frames < 2:
            raise ValueError("expected at least two active frames")
        knots = [
            _waypoint.validate_python(tuple(p) if isinstance(p, list) else p)
            for p in path
        ]
        if (
            not knots
            or knots[0][0] != 0
            or knots[-1][0] != 1
            or any(a[0] >= b[0] for a, b in pairwise(knots))
        ):
            raise ValueError("path must increase strictly from time 0 to 1")
        points = []
        j = 1
        for i in range(frames):
            t = i / (frames - 1)
            while knots[j][0] < t:
                j += 1
            a, x, y = knots[j - 1]
            b, u, v = knots[j]
            w = (t - a) / (b - a)
            points.append((u, v) if t == b else (x + w * (u - x), y + w * (v - y)))
        if occluded is not None:
            if len(occluded) != frames or any(type(v) is not bool for v in occluded):
                raise ValueError("expected a boolean occlusion flag per frame")
            points = [None if hidden else p for p, hidden in zip(points, occluded)]
        report = self._report(points, size, fps, start, "planned", ())
        if not report["passed"]:
            detail = " with occluded frames" if occluded and any(occluded) else ""
            raise ValueError(
                "planned motion failed" + detail + ": " + ", ".join(report["reasons"])
            )
        return report

    def _report(self, points, size, fps, start, kind, hidden_frames):
        MotionGoal.model_validate(self)
        width, height = size
        if any(type(n) is not int or n <= 0 for n in (width, height)):
            raise ValueError("expected positive pixel dimensions")
        if type(fps) not in (int, float) or not math.isfinite(fps) or fps <= 0:
            raise ValueError("expected positive finite fps")
        if type(start) is not int or start < 0:
            raise ValueError("expected a nonnegative window start")
        visible = []
        for p in points:
            if p is not None:
                p = _point.validate_python(tuple(p) if isinstance(p, list) else p)
                if not all(0 <= c <= 1 for c in p):
                    p = None
            visible.append(p)
        if not visible:
            raise ValueError("expected one center or None per frame")

        def distance(a, b):
            return math.hypot((a[0] - b[0]) * width, (a[1] - b[1]) * height)

        reasons = []
        visibility = {}
        if kind == "observed":
            hidden = set(hidden_frames)
            if any(
                type(i) is not int or not start <= i < start + len(visible)
                for i in hidden
            ):
                raise ValueError(
                    "hidden frames must be absolute indices within the window"
                )
            missing = [
                i for i, p in enumerate(visible, start) if p is None and i not in hidden
            ]
            if missing:
                reasons.append(f"missing {len(missing)} required in-view observations")
            visibility["missing_in_view"] = missing
            for i in hidden:
                visible[i - start] = None
        else:
            visibility["hidden_frames"] = [
                i for i, p in enumerate(visible, start) if p is None
            ]
        sx, dx = _axis(
            visible, 0, "left", "right", self.min_span_x, self.direction, reasons
        )
        sy, dy = _axis(
            visible, 1, "up", "down", self.min_span_y, self.direction, reasons
        )
        hits = []
        for target in self.targets:
            frame = target.frame
            if frame is None:
                tick = target.seconds * fps
                if not math.isfinite(tick):
                    raise ValueError("invalid target time")
                frame = math.floor(tick + 0.5)
            i = frame - start
            point = visible[i] if 0 <= i < len(visible) else None
            error = distance(point, target.xy) if point is not None else None
            passed = error is not None and error <= target.tolerance_px
            if not passed:
                reasons.append(
                    f"frame {frame}: "
                    + ("not visible" if error is None else "outside tolerance")
                )
            hits.append({"frame": frame, "error_px": error, "passed": passed})
        return {
            **visibility,
            "kind": kind,
            "passed": not reasons,
            "reasons": reasons,
            "targets": hits,
            "span_x": sx,
            "span_y": sy,
            "direction_x": dx,
            "direction_y": dy,
            "visible_frames": len(visible) - visible.count(None),
            "travel_px": sum(
                distance(a, b)
                for a, b in pairwise(visible)
                if a is not None and b is not None
            ),
        }
