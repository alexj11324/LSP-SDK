"""Calibrated pinhole geometry in one right/down/forward world coordinate system."""

from dataclasses import dataclass

import numpy as np


def _array(value, shape=None):
    x = np.asarray(value)
    if x.dtype.kind not in "iuf" or (shape is not None and x.shape != shape):
        raise ValueError("unexpected camera data type or shape")
    x = x.astype(float, copy=False)
    if not np.isfinite(x).all():
        raise ValueError("expected finite coordinates")
    return x


def _rotation(axis, angle):
    x, y, z = axis
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * (cross @ cross)


def _unit(v):
    length = np.linalg.norm(v)
    if not np.isfinite(length) or length == 0:
        raise ValueError("a direction must have nonzero finite length")
    return v / length


@dataclass(frozen=True, eq=False)
class Camera:
    """Pixel intrinsics with centers at (x+.5, y+.5) and a rigid camera-to-world pose."""

    size: tuple[int, int]
    intrinsics: np.ndarray
    camera_to_world: np.ndarray | None = None

    def __post_init__(self):
        size = _array(self.size, (2,))
        if np.asarray(self.size).dtype.kind not in "iu" or (size <= 0).any():
            raise ValueError("expected positive integer width and height")
        k = _array(self.intrinsics, (3, 3)).copy()
        if (
            k[0, 0] <= 0
            or k[1, 1] <= 0
            or k[1, 0] != 0
            or not np.array_equal(k[2], [0, 0, 1])
        ):
            raise ValueError(
                "expected upper triangular pixel intrinsics with positive focal lengths"
            )
        pose = (
            np.eye(4)
            if self.camera_to_world is None
            else _array(self.camera_to_world, (4, 4)).copy()
        )
        r = pose[:3, :3]
        if (
            not np.array_equal(pose[3], [0, 0, 0, 1])
            or not np.allclose(r.T @ r, np.eye(3), rtol=0, atol=1e-6)
            or np.linalg.det(r) <= 0
        ):
            raise ValueError("camera_to_world must be a proper rigid transform")
        k.flags.writeable = pose.flags.writeable = False
        object.__setattr__(self, "size", tuple(map(int, size)))
        object.__setattr__(self, "intrinsics", k)
        object.__setattr__(self, "camera_to_world", pose)

    @classmethod
    def from_fov(cls, size, horizontal_fov, *, camera_to_world=None):
        """Construct a centered camera with square pixels and horizontal FOV in degrees."""
        w, h = _array(size, (2,))
        angle = _array(horizontal_fov, ())
        if not 0 < angle < 180:
            raise ValueError(
                "horizontal field of view must be between 0 and 180 degrees"
            )
        f = w / (2 * np.tan(np.deg2rad(angle) / 2))
        return cls(size, [[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], camera_to_world)

    @property
    def position(self):
        return self.camera_to_world[:3, 3]

    @property
    def rotation(self):
        return self.camera_to_world[:3, :3]

    def project(self, xyz):
        """Return normalized uv and signed optical-axis z. Nonpositive z gives NaN uv."""
        xyz = _array(xyz)
        if xyz.shape[-1:] != (3,):
            raise ValueError("expected world points ending in three coordinates")
        local = (xyz - self.position) @ self.rotation
        z = local[..., 2]
        pixel = local @ self.intrinsics[:2].T
        uv = np.divide(pixel, np.where(z > 0, z, np.nan)[..., None]) / self.size
        return uv, z

    def unproject(self, uv, z):
        """Back-project normalized uv using positive axial depth in the pose's units."""
        uv, z = _array(uv), _array(z)
        if uv.shape[-1:] != (2,) or (z <= 0).any():
            raise ValueError("expected uv pairs and positive optical-axis depth")
        k = self.intrinsics
        xy = (uv * self.size - k[:2, 2]) @ np.linalg.inv(k[:2, :2]).T
        rays = np.concatenate((xy, np.ones_like(xy[..., :1])), axis=-1)
        return (rays * z[..., None]) @ self.rotation.T + self.position

    def _pose(self, rotation, position):
        pose = np.eye(4)
        pose[:3, :3], pose[:3, 3] = rotation, position
        return Camera(self.size, self.intrinsics, pose)

    def translate(self, delta, *, local=False):
        delta = _array(delta, (3,))
        return self._pose(
            self.rotation, self.position + (self.rotation @ delta if local else delta)
        )

    def turn(self, yaw=0, pitch=0, roll=0):
        """Local yaw right, pitch up, roll clockwise, in degrees."""
        yaw, pitch, roll = np.deg2rad(_array([yaw, pitch, roll], (3,)))
        x, y, z = np.eye(3)
        r = self.rotation @ _rotation(y, yaw) @ _rotation(x, pitch) @ _rotation(z, roll)
        return self._pose(r, self.position)

    def look_at(self, target, *, up=(0, -1, 0)):
        """Point the optical axis at target using a world-space up direction."""
        forward = _unit(_array(target, (3,)) - self.position)
        right = _unit(np.cross(forward, _array(up, (3,))))
        down = np.cross(forward, right)
        return self._pose(np.column_stack((right, down, forward)), self.position)

    def orbit(self, target, yaw=0, pitch=0, roll=0):
        """Rotate the pose around a world point, preserving its camera coordinates."""
        target = _array(target, (3,))
        anchor = self.rotation.T @ (target - self.position)
        r = self.turn(yaw, pitch, roll).rotation
        return self._pose(r, target - r @ anchor)


def camera_path(keyframes, times):
    """Sample (time, Camera) keys with linear translation/intrinsics and shortest-arc rotation."""
    keys = tuple(keyframes)
    if not keys or not all(
        isinstance(c, Camera) and c.size == keys[0][1].size for _, c in keys
    ):
        raise ValueError("expected camera keys on a shared canvas")
    ticks = _array([t for t, _ in keys], (len(keys),))
    times = _array(tuple(times))
    if (
        times.ndim != 1
        or not len(times)
        or (np.diff(ticks) <= 0).any()
        or (times < ticks[0]).any()
        or (times > ticks[-1]).any()
    ):
        raise ValueError("expected increasing keys covering every sample time")

    result = []
    for t in times:
        i = np.searchsorted(ticks, t)
        b = keys[i][1]
        if t == ticks[i]:
            result.append(b)
            continue
        a = keys[i - 1][1]
        u = (t - ticks[i - 1]) / (ticks[i] - ticks[i - 1])
        relative = a.rotation.T @ b.rotation
        # The fixed axis remains well-defined at a half turn where the skew part vanishes.
        axis = np.linalg.svd(relative - np.eye(3))[2][-1]
        skew = (relative - relative.T)[[2, 0, 1], [1, 2, 0]]
        angle = np.arctan2(axis @ skew, np.trace(relative) - 1)
        pose = np.eye(4)
        pose[:3, :3] = a.rotation @ _rotation(axis, u * angle)
        pose[:3, 3] = (1 - u) * a.position + u * b.position
        result.append(Camera(a.size, (1 - u) * a.intrinsics + u * b.intrinsics, pose))
    return tuple(result)


@dataclass(frozen=True, eq=False)
class Projection:
    uv: np.ndarray
    z: np.ndarray
    size: np.ndarray
    in_frame: np.ndarray
    occluded: np.ndarray

    @property
    def visible(self):
        return self.in_frame & ~self.occluded


def project_track(cameras, xyz, *, size=(0, 0), depth=None, tolerance=0):
    """Project one world center per frame and its camera-facing width and height."""
    cameras = tuple(cameras)
    n = len(cameras)
    if not n or not all(
        isinstance(c, Camera) and c.size == cameras[0].size for c in cameras
    ):
        raise ValueError("expected cameras on a shared canvas")
    points, extents = _array(xyz), _array(size)
    if points.shape[-1:] != (3,) or extents.shape[-1:] != (2,):
        raise ValueError("expected xyz centers and width-height pairs")
    points = np.broadcast_to(points, (n, 3))
    extents = np.broadcast_to(extents, (n, 2))
    tolerance = _array(tolerance, ())
    if (extents < 0).any() or tolerance < 0:
        raise ValueError("size and occlusion tolerance must be nonnegative")
    uv, z = map(np.asarray, zip(*(c.project(p) for c, p in zip(cameras, points))))
    wh = cameras[0].size
    pixels = np.stack([abs(c.intrinsics[:2, :2]) @ s for c, s in zip(cameras, extents)])
    relative = pixels / np.where(z > 0, z, np.nan)[:, None] / wh
    inside = (z > 0) & ((uv >= 0) & (uv < 1)).all(1)
    hidden = np.zeros(n, dtype=bool)
    if depth is not None:
        depth = np.asarray(depth)
        if (
            depth.shape != (n, wh[1], wh[0])
            or depth.dtype.kind not in "iuf"
            or not (depth > 0).all()
        ):
            raise ValueError("expected aligned positive THW axial depth")
        x, y = (uv[inside] * wh).astype(int).T
        hidden[inside] = z[inside] > depth[inside, y, x] + tolerance
    return Projection(uv, z, relative, inside, hidden)


def triangulate(cameras, uv):
    """Fit one world point to at least two calibrated rays by least squares."""
    cameras = tuple(cameras)
    if len(cameras) < 2 or not all(isinstance(c, Camera) for c in cameras):
        raise ValueError("expected at least two calibrated cameras")
    uv = _array(uv, (len(cameras), 2))
    rays = np.stack(
        [_unit(c.unproject(p, 1) - c.position) for c, p in zip(cameras, uv)]
    )
    normal = np.eye(3) - rays[:, :, None] * rays[:, None, :]
    origins = np.stack([c.position for c in cameras])
    if not (origins != origins[0]).any():
        raise ValueError("triangulation requires a camera baseline")
    rhs = (normal @ origins[..., None]).ravel()
    point, _, rank, _ = np.linalg.lstsq(normal.reshape(-1, 3), rhs, rcond=1e-7)
    if rank < 3 or any(c.project(point)[1] <= 0 for c in cameras):
        raise ValueError("rays do not constrain a point in front of every camera")
    return point
