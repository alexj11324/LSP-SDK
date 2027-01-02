"""Compute visibility from geometry, then route VAE latents between calibrated views."""

import hashlib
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
    index: np.ndarray
    known: np.ndarray
    depth: np.ndarray
    source: np.ndarray


def _pose(camera):
    return {
        "size": camera.size,
        "intrinsics": camera.intrinsics.tolist(),
        "camera_to_world": camera.camera_to_world.tolist(),
    }


def _digest(view):
    h = hashlib.sha256(view.image)
    h.update(np.ascontiguousarray(view.mask))
    if view.depth is not None:
        h.update(np.ascontiguousarray(view.depth, dtype="<f8"))
    return h.hexdigest()


class ViewPlan:
    """Visibility and source coordinates only. No RGB proxy is rendered."""

    def __init__(self, views, cameras, *, min_coverage=0.0):
        from .ops import frame_end

        self.views, self.cameras = tuple(views), tuple(cameras)
        if (
            not self.views
            or not all(isinstance(v, View) for v in self.views)
            or not self.cameras
            or not all(
                isinstance(c, Camera) and c.size == self.cameras[0].size
                for c in self.cameras
            )
            or type(min_coverage) not in (int, float)
            or not 0 <= min_coverage <= 1
        ):
            raise ValueError(
                "expected references, matching camera sizes and a coverage fraction"
            )
        self.size = self.cameras[0].size
        self.missing = np.empty((len(self.cameras), *self.size[::-1]), dtype=bool)
        coverage, cells = [], []
        assigned = np.zeros(len(self.views), dtype=np.int64)
        previous = None
        for i, camera in enumerate(self.cameras):
            if camera is not previous:
                guide = project_views(self.views, camera)
                previous = camera
            fraction = float(guide.known.mean())
            if not fraction or fraction < min_coverage:
                raise ValueError(
                    f"view {i} has insufficient reference coverage ({fraction:.1%})"
                )
            self.missing[i] = ~guide.known
            coverage.append(fraction)
            assigned += np.bincount(guide.source[guide.known], minlength=len(assigned))
            # H3's 16x16 cells follow its causal time grid. Keep indices only.
            if i == frame_end(len(cells)):
                cells.append(
                    (
                        guide.source[8::16, 8::16].copy(),
                        guide.index[8::16, 8::16].copy(),
                    )
                )
        self.coverage = tuple(coverage)
        self._source, self._index = map(np.stack, zip(*cells))
        self.references = tuple(
            {
                "sha256": _digest(v),
                "camera": _pose(v.camera),
                "has_depth": v.depth is not None,
                "assigned_pixels": int(assigned[j]),
                "assigned_cells": int((self._source == j).sum()),
            }
            for j, v in enumerate(self.views)
        )

    def report(self):
        return {
            "references": self.references,
            "cameras": list(map(_pose, self.cameras)),
            "coverage": self.coverage,
            "missing_pixels": int(self.missing.sum()),
            "stage": "vae.normalized_latents",
        }

    def _draft(self, vae, model):
        import torch

        from .offload import ensure_vae_onloaded
        from .scene import Sample, _pixel_stats

        ensure_vae_onloaded(vae)
        grid = torch.zeros(model.grid_shape(self.size), dtype=torch.float32)
        with torch.no_grad():
            for i, view in enumerate(self.views):
                use = self._source == i
                if not use.any():
                    continue
                raw = (
                    torch.from_numpy(view.image.copy())
                    .permute(2, 0, 1)[None, :, None]
                    .to(device=vae.device, dtype=vae.dtype)
                )
                mean, std = _pixel_stats(raw)
                z = vae.encode((raw / 255 - mean) / std).latent_dist.mode()
                w, h = view.camera.size
                if z.shape != (1, 24, 1, h // 16, w // 16):
                    raise ValueError("unsupported H3 reference grid")
                z = z[0, :, 0].float().cpu()
                z = (
                    z - z.new_tensor(vae.config.latents_mean)[:, None, None]
                ) / z.new_tensor(vae.config.latents_std)[:, None, None]
                y, x = np.divmod(self._index[use], w)
                grid[0, :, use] = z[:, y // 16, x // 16]
        return Sample(model, grid)

    def render(self, *, redraw=None, vae=None, runtime=None, seed=42, max_steps=0):
        import torch

        from .camera import subject_mask
        from .contracts import h3_model, is_valid_h3_frames
        from .control import _Draft, _mask, _render
        from .ops import _align_release_to_patches, _expand_to_patches

        if not is_valid_h3_frames(len(self.cameras)):
            raise ValueError(
                "H3 rendering requires a valid H3 view count (124..345, 17*n+5) at 24 fps"
            )
        model = h3_model(frames=len(self.cameras))
        model.grid_shape(self.size)
        for ref, view in zip(self.references, self.views, strict=True):
            if _digest(view) != ref["sha256"] or _pose(view.camera) != ref["camera"]:
                raise ValueError("reference changed after planning")
            if ref["assigned_cells"] and any(n % 16 for n in view.camera.size):
                raise ValueError("H3 reference dimensions must be multiples of 16")
        missing = torch.from_numpy(self.missing)
        if redraw is None:
            if missing.any():
                raise ValueError("unseen regions require a redraw instruction")
            non_chunk_start = np.arange(len(self._source)) % 5 != 0
            if (self._source[non_chunk_start] >= 0).any():
                raise ValueError(
                    "still-encoded H3 latents on non-chunk-start slices (t % 5 != 0) require a redraw instruction"
                )
        release = None
        metadata = {"views": self.report(), "edit": "calibrated H3 latent projection"}
        if redraw is not None:
            missing_cells = subject_mask(missing.float())
            missing_patches = _expand_to_patches(missing_cells)
            if redraw.mask is None:
                release = missing_patches.float()
            else:
                selected = _mask(redraw.mask, missing.shape)
                if (missing & ~selected).any():
                    raise ValueError("redraw must cover all unseen reference regions")
                release = subject_mask(selected.float()).float() * float(
                    redraw.strength
                )
                release = release.masked_fill(missing_patches, 1.0)
            release = _align_release_to_patches(release)
            if ((release == 0) & missing_cells).any():
                raise ValueError(
                    "unseen reference cells cannot remain locked after 2x2 patch alignment"
                )
            if not release.any() or (release == 1).all():
                raise ValueError("need both editable cells and reference context")
            metadata["redraw"] = {"prompt": redraw.prompt, "strength": redraw.strength}

        def prepare(encoder):
            return _Draft(self._draft(encoder, model), metadata, release)

        return _render(
            self.size, prepare, redraw, vae, runtime, seed, max_steps, model=model
        )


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
    index = np.full(w * h, -1, dtype=np.int64)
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
            # Resolve collisions within the same view too, before assigning a source.
            np.minimum.at(depth, dst, z)
            take = nearer & (z == depth[dst])
            dst, first = np.unique(dst[take], return_index=True)
            index[dst] = src[take][first]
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
                index[dst] = src[take]
                source[dst] = i

    depth[depth == np.inf] = np.nan
    source = source.reshape(h, w)
    return Guide(index.reshape(h, w), source >= 0, depth.reshape(h, w), source)
