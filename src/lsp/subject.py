"""Compose motion, pose and visibility for one named track."""

import numpy as np

from .contracts import H3_MAX_FRAMES, Inputs
from .deform import landmark_warp
from .goals import MotionGoal
from .motion import kinematics, orientation, plan_inertia, plan_waypoints
from .ops import center


def _values(value, count):
    a = np.asarray(value)
    if (
        a.dtype.kind not in "iuf"
        or a.shape not in ((), (count,))
        or not np.isfinite(a).all()
    ):
        raise ValueError("expected a finite number or one value per frame")
    return np.broadcast_to(a, (count,)).astype(float)


class Subject:
    """An editable reference to a track. All times are relative to its active window."""

    def __init__(self, track, fps):
        self.track = track
        self.fps = fps
        self.name = track.name
        self.first, self.stop = 0, len(track.matte)
        self.mode = None
        self.locked = False
        self._path = ()
        self._angles = ()
        self._scales = ()
        self._warp = None
        self._framing = "clip"
        self._space = "screen"
        self.goal = None
        self._occluded = None
        self._world = None

    @property
    def matte(self):
        return self.track.matte[self.first : self.stop]

    @property
    def centers(self):
        return self.track.centers[self.first : self.stop]

    @property
    def size(self):
        return self.matte.shape[2:0:-1]

    def during(self, first, stop):
        """Select a half-open interval before specifying the motion."""
        if (
            self.mode is not None
            or type(first) is not int
            or type(stop) is not int
            or not (
                0 <= first < stop - 1 < len(self.track.matte)
                and stop - first <= H3_MAX_FRAMES
            )
        ):
            raise ValueError(f"select a 2–{H3_MAX_FRAMES} frame window before editing")
        self.first, self.stop = first, stop
        return self

    def during_trusted(self):
        """Select the longest continuous non-leaked visible interval on this track."""
        spans = [span for span in self.track.trusted if span[1] - span[0] >= 2]
        if not spans:
            raise ValueError(f"{self.name} has no continuous trusted tracking interval")
        start, stop = max(spans, key=lambda span: span[1] - span[0])
        if stop - start > H3_MAX_FRAMES:
            stop = start + H3_MAX_FRAMES
        return self.during(start, stop)

    def _enable(self):
        if self.mode == "remove":
            raise ValueError("cannot transform a removed subject")
        self.mode = self.mode or "move"
        return self

    def move(self, path, *, space="screen", framing="clip"):
        """Set absolute centers on the output screen or in pre-camera scene space."""
        if space not in ("scene", "screen"):
            raise ValueError("expected scene or screen coordinates")
        route = Inputs(
            prompt=self.name,
            target_region=(0, 0, 1, 1),
            path=tuple(tuple(p) for p in path),
            framing=framing,
        )
        if not route.path:
            raise ValueError("provide an object path")
        self._enable()
        self._occluded = None
        self._world = None
        self._path, self._space, self._framing = route.path, space, framing
        return self

    def move_3d(
        self, cameras, positions, *, depth=None, tolerance=0.0, scale_with_depth=False
    ):
        """Project a world-space center path. Depth may occlude the whole subject."""
        from .spatial import project_track

        cameras = tuple(cameras)
        if (
            len(cameras) < 2
            or len(cameras) != len(self.matte)
            or any(c.size != self.size for c in cameras)
            or type(scale_with_depth) is not bool
        ):
            raise ValueError("expected one matching camera per active frame")
        projected = project_track(cameras, positions, depth=depth, tolerance=tolerance)
        if (projected.z <= 0).any():
            raise ValueError("split the window where a point crosses the camera plane")
        n = len(cameras)
        self.move(
            ((i / (n - 1), *p) for i, p in enumerate(projected.uv)), framing="clip"
        )
        self._occluded = projected.occluded
        self._world = (
            cameras,
            np.broadcast_to(np.asarray(positions), (n, 3)).copy(),
            depth,
            tolerance,
            scale_with_depth,
        )
        if scale_with_depth:
            magnification = (
                np.array([c.intrinsics[0, 0] for c in cameras]) / projected.z
            )
            self.scale(magnification / magnification[0])
        return self

    def through(
        self,
        points,
        *,
        unit="frames",
        accelerations=None,
        space="screen",
        framing="clip",
    ):
        """Visit each point on its specified frame, without stretching the clock."""
        path = plan_waypoints(
            points,
            fps=self.fps,
            unit=unit,
            accelerations=accelerations,
            framing=framing,
        )
        if len(path) != len(self.matte):
            raise ValueError("the final waypoint must be on the last active frame")
        return self.move(path, space=space, framing=framing)

    def require(self, goal):
        """Attach visible travel and timed contact constraints to this edit."""
        if not isinstance(goal, MotionGoal):
            raise TypeError("expected MotionGoal")
        self._enable()
        self.goal = goal
        return self

    def velocity(
        self, velocity, *, acceleration=(0, 0), space="screen", framing="clip"
    ):
        path = plan_inertia(
            self.path[0][1:],
            velocity,
            len(self.matte),
            fps=self.fps,
            acceleration=acceleration,
            framing=framing,
        )
        return self.move(path, space=space, framing=framing)

    @property
    def path(self):
        """The requested centers before camera projection, one per active frame."""
        n = len(self.matte)
        if n < 2 or any(p is None for p in self.centers):
            raise ValueError("select a window with a continuously visible source")
        ticks = (i / (n - 1) for i in range(n))
        if self._path:
            return tuple((t, *center(self._path, t)) for t in ticks)
        return tuple((t, *p) for t, p in zip(ticks, self.centers))

    def speed(self, factor):
        """Retime travel only. Hold the destination after the route is exhausted."""
        if type(factor) not in (int, float) or not np.isfinite(factor) or factor < 0:
            raise ValueError("expected a finite nonnegative travel rate")
        if factor == 1:
            return self
        if self._world is not None:
            cameras, points, depth, tolerance, scale = self._world
            times = np.arange(len(points))
            xyz = np.stack(
                [np.interp(times * factor, times, axis) for axis in points.T], axis=1
            )
            return self.move_3d(
                cameras, xyz, depth=depth, tolerance=tolerance, scale_with_depth=scale
            )
        path = self._path or self.path
        points = ((t, *center(path, min(1, t * factor))) for t, *_ in self.path)
        return self.move(points, space=self._space, framing=self._framing)

    def rotate(self, angle):
        values = _values(angle, len(self.matte))
        self._enable()
        self._angles = tuple(values.tolist())
        return self

    def orientation(self, direction, *, source, angular_velocity=None):
        """Set absolute clockwise headings using measured source headings."""
        n = len(self.matte)
        if angular_velocity is not None:
            direction = orientation(
                direction, n, fps=self.fps, angular_velocity=angular_velocity
            )
        return self.rotate(_values(direction, n) - _values(source, n))

    def face_motion(self, *, source):
        """Follow travel direction in image pixels and hold heading while at rest."""
        heading = _values(source, len(self.matte))[0]
        angles = []
        for sample in kinematics(self.path, size=self.size, fps=self.fps):
            if sample.direction is not None:
                heading = sample.direction
            angles.append(heading)
        return self.orientation(angles, source=source)

    def scale(self, factor):
        values = _values(factor, len(self.matte))
        if (values <= 0).any():
            raise ValueError("scale must be positive")
        self._enable()
        self._scales = tuple(values.tolist())
        return self

    def deform(self, source, target, *, radius):
        """Move control points in local source pose before applying global motion."""
        if len(source) != len(self.matte):
            raise ValueError("expected landmarks for each active frame")
        warp = landmark_warp(source, target, size=self.size, radius=radius)
        self._enable()
        self._warp = warp
        return self

    def transfer_pose(self, reference, *, radius, **options):
        """Retarget a reference skeleton in local coordinates before moving the subject."""
        from .pose import transfer_pose

        pose = self.track.pose
        if pose is None:
            raise ValueError(
                "enable pose estimation or supply a pose callback during analysis"
            )
        if isinstance(reference, Subject):
            options.setdefault("reference_size", reference.size)
            if reference.track.pose is None:
                raise ValueError("missing reference pose")
            reference = reference.track.pose[reference.first : reference.stop]
        a, b = transfer_pose(
            pose[self.first : self.stop], reference, size=self.size, **options
        )
        distances = np.linalg.norm((a - b) * self.size, axis=-1)
        if (distances >= radius).any():
            raise ValueError(
                "the deformation radius must cover the full motion of each joint"
            )
        return self.deform(a, b, radius=radius)

    def lock_identity(self):
        """Exclude the tracked subject from subsequent generative redrawing."""
        if self.mode == "remove":
            raise ValueError("cannot lock a removed subject")
        self.locked = True
        return self

    def copy(self, path, **options):
        self.move(path, **options)
        self.mode = "copy"
        return self

    def remove(self):
        if self.mode or self.locked:
            raise ValueError("cannot remove an edited or locked subject")
        self.mode = "remove"
        return self

    def plan(self, camera=None, *, disparity=None):
        """Compile the screen-space input. Camera motion never clips an intermediate path."""
        if self.size == (1344, 768):
            resolution = "1344x768"
        elif self.size == (384, 256):
            resolution = "384x256"
        else:
            raise ValueError(
                f"unsupported H3 resolution {self.size}; expected (384, 256) or (1344, 768)"
            )
        if self.mode == "remove":
            return Inputs(
                prompt=self.name,
                target_region=self._box(),
                resolution=resolution,
            )
        path = self.path
        scales = self._scales
        if camera is not None and self._space == "scene":
            xy = [p[1:] for p in path]
            view = camera.window(self.first, self.stop)
            positions, zoom = view.project(xy, disparity=disparity)
            path = tuple((t, *p) for (t, *_), p in zip(path, positions.tolist()))
            scales = tuple((zoom.numpy() * _values(scales or 1, len(path))).tolist())
        if self.goal:
            self.goal.require_path(
                path,
                frames=len(path),
                size=self.size,
                fps=self.fps,
                start=self.first,
                occluded=None if self._occluded is None else self._occluded.tolist(),
            )
        return Inputs(
            prompt=self.name,
            target_region=self._box(),
            path=path,
            framing=self._framing,
            resolution=resolution,
            angles=self._angles,
            scales=scales,
            goal=self.goal,
        )

    def _box(self):
        y, x = np.nonzero(self.matte[0] >= 0.5)
        if not len(x):
            raise ValueError("missing subject at the start of the edit")
        w, h = self.size
        return (x.min() / w, y.min() / h, (x.max() + 1) / w, (y.max() + 1) / h)
