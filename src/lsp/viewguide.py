"""Reproject calibrated RGB observations without inventing unseen surfaces."""

from typing import NamedTuple

import numpy as np

from .spatial import Camera


class View:
    """An RGB observation with optional optical-axis depth and a valid-pixel mask."""

    def __init__(self, image, camera, *, depth=None, mask=None):
        if not isinstance(camera, Camera):
            raise TypeError("expected a calibrated camera")
        self.camera = camera
        shape = camera.size[::-1]
        self.image = np.asarray(image, order="C")
        if (
            self.image.shape != (*shape, 3)
            or self.image.dtype != np.uint8
            or getattr(image, "mode", "RGB") != "RGB"
        ):
            raise ValueError("expected a camera-sized uint8 RGB image")
        self.mask = np.ones(shape, dtype=bool) if mask is None else np.asarray(mask)
        if self.mask.shape != shape or self.mask.dtype != bool:
            raise ValueError("expected a camera-sized boolean mask")
        self.depth = None
        if depth is not None:
            z = np.asarray(depth)
            if z.shape != shape or z.dtype.kind not in "fiu":
                raise ValueError("expected a camera-sized depth map")
            if (self.mask & (~np.isfinite(z) | (z <= 0))).any():
                raise ValueError("expected finite positive depth at valid pixels")
            self.depth = z


class Guide(NamedTuple):
    image: np.ndarray
    known: np.ndarray
    depth: np.ndarray
    source: np.ndarray


def _pixels(size):
    """Bound scratch memory independently of image resolution and reference count."""
    w, h = size
    for first in range(0, w * h, 65536):
        ids = np.arange(first, min(first + 65536, w * h))
        y, x = np.divmod(ids, w)
        yield ids, (np.stack((x, y), axis=1) + 0.5) / size


def _project(camera, world):
    uv, z = camera.project(world)
    # Test visibility before integer conversion. Behind-camera projections can be NaN.
    valid = np.flatnonzero(
        (z > 0) & np.isfinite(z) & ((uv >= 0) & (uv < 1)).all(axis=1)
    )
    x, y = (uv[valid] * camera.size).astype(np.intp).T
    return valid, y * camera.size[0] + x, z[valid]


def project_views(views, target):
    """Return the nearest observed surfaces and fill uncovered rays from co-located views."""
    views = tuple(views)
    if (
        not isinstance(target, Camera)
        or not views
        or not all(isinstance(v, View) for v in views)
    ):
        raise ValueError("expected reference views and a target camera")
    rays = [(i, v) for i, v in enumerate(views) if v.depth is None]
    for _, view in rays:
        # Pose interpolation can round a shared nonzero center by a few ulps.
        if not np.allclose(
            view.camera.position, target.position, rtol=4 * np.finfo(float).eps, atol=0
        ):
            raise ValueError("translating a reference camera requires depth")

    w, h = target.size
    rgb = np.zeros((w * h, 3), dtype=np.uint8)
    depth = np.full(w * h, np.inf)
    source = np.full(w * h, -1, dtype=np.int32)
    for i, view in enumerate(views):
        if view.depth is None:
            continue
        for pixels, uv in _pixels(view.camera.size):
            valid = view.mask.flat[pixels]
            if not valid.any():
                continue
            pixels = pixels[valid]
            world = view.camera.unproject(uv[valid], view.depth.flat[pixels])
            visible, dst, z = _project(target, world)
            src = pixels[visible]
            nearer = z < depth[dst]
            # Resolve collisions within the same view too, before assigning any colors.
            np.minimum.at(depth, dst, z)
            take = nearer & (z == depth[dst])
            dst, first = np.unique(dst[take], return_index=True)
            rgb[dst] = view.image.reshape(-1, 3)[src[take][first]]
            source[dst] = i

    if rays:
        for pixels, uv in _pixels(target.size):
            missing = source[pixels] < 0
            if not missing.any():
                continue
            world = target.unproject(uv[missing], 1.0)
            pixels = pixels[missing]
            best = np.zeros(len(pixels))
            for i, view in rays:
                visible, src, z = _project(view.camera, world)
                # Each ray has the same length in all these cameras. Larger z is more frontal.
                take = view.mask.flat[src] & (z > best[visible])
                best[visible[take]] = z[take]
                dst = pixels[visible[take]]
                rgb[dst] = view.image.reshape(-1, 3)[src[take]]
                source[dst] = i

    depth[depth == np.inf] = np.nan
    source = source.reshape(h, w)
    return Guide(rgb.reshape(h, w, 3), source >= 0, depth.reshape(h, w), source)
