"""Register a pinhole camera to static world landmarks using NumPy."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .spatial import Camera, _array, _rotation


@dataclass(frozen=True, eq=False)
class CameraFit:
    """Reprojection evidence follows the input order. RMS uses only inliers."""

    camera: Camera
    errors_px: np.ndarray
    inliers: np.ndarray

    @property
    def rms_px(self):
        return float(np.sqrt(np.mean(self.errors_px[self.inliers] ** 2)))

    @property
    def inlier_fraction(self):
        return float(self.inliers.mean())


def _linear_pose(camera, xyz, rays):
    # Center and scale the landmarks before solving the direct linear transform.
    center = xyz.mean(axis=0)
    spread = np.linalg.norm(xyz - center) / np.sqrt(len(xyz))
    if not spread:
        return None
    points = np.column_stack(((xyz - center) / spread, np.ones(len(xyz))))
    zeros = np.zeros_like(points)
    design = np.block(
        [
            [points, zeros, -rays[:, :1] * points],
            [zeros, points, -rays[:, 1:2] * points],
        ]
    )
    _, s, vt = np.linalg.svd(design, full_matrices=False)
    if s[-2] <= s[0] * 1e-7:
        return None
    matrix = vt[-1].reshape(3, 4)
    if np.linalg.det(matrix[:, :3]) < 0:
        matrix = -matrix
    u, s, vt = np.linalg.svd(matrix[:, :3])
    if s[-1] <= s[0] * 1e-7:
        return None
    rotation = (u @ vt).T
    return camera._pose(
        rotation, center - rotation @ matrix[:, 3] * (spread / s.mean())
    )


def _errors(camera, xyz, uv):
    projected, z = camera.project(xyz)
    return np.where(
        z > 0, np.linalg.norm((projected - uv) * camera.size, axis=1), np.inf
    )


def _refine(camera, xyz, uv):
    # Gauss-Newton in the local camera frame. Preserve the supplied intrinsics.
    k = camera.intrinsics
    for _ in range(12):
        local = (xyz - camera.position) @ camera.rotation
        z = local[:, 2:]
        if (z <= 0).any():
            raise ValueError("landmarks behind the fitted camera")
        pixel = (local @ k[:2].T) / z
        derivative = (k[:2] - pixel[..., None] * k[2]) / z[..., None]
        # Keep the six columns comparable when changing world length units.
        scale = z.mean()
        jac = np.concatenate(
            (np.cross(local[:, None], derivative), derivative * scale), axis=2
        )
        residual = uv * camera.size - pixel
        step, _, rank, _ = np.linalg.lstsq(
            jac.reshape(-1, 6), residual.ravel(), rcond=1e-10
        )
        if rank < 6:
            raise ValueError("landmarks do not constrain a camera pose")
        angle = np.linalg.norm(step[:3])
        rotation = camera.rotation
        if angle:
            rotation = rotation @ _rotation(step[:3] / angle, -angle)
        candidate = camera._pose(
            rotation, camera.position - rotation @ step[3:] * scale
        )
        errors = _errors(candidate, xyz, uv)
        if errors @ errors >= np.sum(residual**2):
            break
        camera = candidate
    return camera


def _samples(n):
    yield slice(None)
    if n == 6:
        return
    if n <= 11:
        for indices in combinations(range(n), 6):
            yield list(indices)
    else:
        rng = np.random.default_rng(0)
        for _ in range(512):
            yield rng.choice(n, 6, replace=False)


def fit_camera(camera, xyz, uv, *, max_error_px=2.0):
    """Estimate a pose from at least six noncoplanar XYZ to normalized UV matches.

    Only the target camera's size and intrinsics are used. The world frame and
    translation units come from xyz. A strict majority must agree in pixels.
    """
    if not isinstance(camera, Camera):
        raise TypeError("expected a target Camera")
    xyz = _array(xyz)
    threshold = _array(max_error_px, ())
    if xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) < 6 or threshold <= 0:
        raise ValueError(
            "expected at least six XYZ points and a positive pixel tolerance"
        )
    n = len(xyz)
    uv = _array(uv, (n, 2))
    if (uv < 0).any() or (uv >= 1).any():
        raise ValueError("expected observed UVs inside the target frame")
    if len(np.unique(xyz, axis=0)) != n or len(np.unique(uv, axis=0)) != n:
        raise ValueError("expected distinct one-to-one landmark matches")
    rays = Camera(camera.size, camera.intrinsics).unproject(uv, 1)
    required = max(6, n // 2 + 1)
    # Use the majority residual so a bad correspondence cannot dominate the fit.
    best = np.inf
    for indices in _samples(n):
        candidate = _linear_pose(camera, xyz[indices], rays[indices])
        if candidate is None:
            continue
        errors = _errors(candidate, xyz, uv)
        score = np.partition(errors, required - 1)[required - 1]
        if score < best:
            best, pose = score, candidate
            keep = errors <= max(score, threshold)
            if (errors <= threshold).all():
                break
    if not np.isfinite(best):
        raise ValueError("expected noncoplanar landmarks in front of the camera")

    for _ in range(6):
        pose = _refine(pose, xyz[keep], uv[keep])
        errors = _errors(pose, xyz, uv)
        inliers = errors <= threshold
        if inliers.sum() < required:
            raise ValueError("insufficient agreement on a camera pose")
        if np.array_equal(inliers, keep):
            break
        keep = inliers
    else:
        raise ValueError("camera inliers did not stabilize")
    if _linear_pose(camera, xyz[inliers], rays[inliers]) is None:
        raise ValueError("degenerate inlier geometry")
    errors.flags.writeable = inliers.flags.writeable = False
    return CameraFit(pose, errors, inliers)
