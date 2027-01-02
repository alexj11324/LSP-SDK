"""Composable, frame-sampled camera controls on H3 spatial stem responses."""

from copy import copy

import torch
import torch.nn.functional as F

from .camera import _fill


def _blur_plane(pixels, visible, radius):
    """Normalize a separable box filter within the plane to avoid silhouette bleed."""
    if radius > max(pixels.shape[-2:]):
        raise ValueError("blur exceeds the frame size")
    k = 2 * radius + 1
    mass = visible
    for kernel, pad in (((1, k), (0, radius)), ((k, 1), (radius, 0))):
        pixels = F.avg_pool2d(pixels, kernel, 1, pad)
        mass = F.avg_pool2d(mass, kernel, 1, pad)
    return pixels / mass.clamp_min(1e-8) * visible


class CameraPath:
    """Frame-relative image motion. Each control returns a new path on the same clock."""

    def __init__(self, frames):
        if type(frames) is not int or frames < 1:
            raise ValueError("expected a positive frame count")
        self.frames = frames
        self._center = torch.full((frames, 2), 0.5)
        self._pan = torch.zeros(frames, 2)
        self._orbit = torch.zeros(frames, 2)
        self._zoom = torch.ones(frames)
        self._dolly = torch.zeros(frames)
        self._focus = torch.zeros(frames)
        self._blur = torch.zeros(frames)

    @property
    def time(self):
        return torch.linspace(0, 1, self.frames)

    def window(self, start, stop):
        """Slice a camera path without renormalizing any motion."""
        if (
            type(start) is not int
            or type(stop) is not int
            or not 0 <= start < stop <= self.frames
        ):
            raise ValueError("camera window outside the source clock")
        path = CameraPath(stop - start)
        for name, values in vars(self).items():
            if isinstance(values, torch.Tensor):
                setattr(path, name, values[start:stop].clone())
        return path

    def describe(self):
        return {
            key.removeprefix("_"): value.tolist()
            for key, value in vars(self).items()
            if isinstance(value, torch.Tensor)
        }

    def _curve(self, value, *, unit=False):
        x = torch.as_tensor(value, dtype=torch.float32, device="cpu")
        if x.ndim == 0:
            x = x.expand(self.frames)
        if x.shape != (self.frames,) or not torch.isfinite(x).all():
            raise ValueError("expected a finite scalar or one value per frame")
        if unit and not ((x >= 0) & (x <= 1)).all():
            raise ValueError("expected values in [0, 1]")
        return x

    def _track(self, points):
        xy = torch.as_tensor(points, dtype=torch.float32, device="cpu")
        if xy.shape != (self.frames, 2) or not torch.isfinite(xy).all():
            raise ValueError("expected one finite (x, y) per frame")
        return xy

    def pan(self, dx=0, dy=0):
        """Move the image right and down by fractions of the output canvas."""
        path = copy(self)
        path._pan = self._pan + torch.stack((self._curve(dx), self._curve(dy)), 1)
        return path

    def zoom(self, factor):
        """Scale all planes uniformly around the tracked point."""
        path = copy(self)
        path._zoom = self._zoom * self._curve(factor)
        if not (path._zoom > 0).all() or not path._zoom.isfinite().all():
            raise ValueError("zoom must be finite and positive")
        return path

    def lens(self, focal_length, reference=50):
        """Set relative magnification using two focal lengths in the same units."""
        length, base = self._curve(focal_length), self._curve(reference)
        if not (base > 0).all():
            raise ValueError("reference focal length must be positive")
        return self.zoom(length / base)

    def dolly(self, amount):
        """Advance by a fraction of the nearest plane's distance. Negative pulls back."""
        path = copy(self)
        path._dolly = self._dolly + self._curve(amount)
        if not (path._dolly < 1).all() or not path._dolly.isfinite().all():
            raise ValueError("dolly must stay short of the nearest plane")
        return path

    def follow(self, centers, target=(0.5, 0.5), *, framing="strict"):
        """Recenter the supplied normalized subject positions on an output point."""
        xy = self._track(centers)
        if framing not in ("strict", "clip") or xy.abs().max() > 1e4:
            raise ValueError("invalid framing or follow coordinates")
        if framing == "strict" and not ((xy >= 0) & (xy <= 1)).all():
            raise ValueError("offscreen tracking requires clip framing")
        point = torch.as_tensor(target, dtype=torch.float32, device="cpu")
        if point.shape != (2,) or not ((point >= 0) & (point <= 1)).all():
            raise ValueError("follow target must be in frame")
        path = self.pan(*(point - 0.5))
        path._center = self._center + (xy - 0.5)
        return path

    def stabilize(self, offsets):
        """Cancel observed image drift relative to a fixed reference before zoom."""
        path = copy(self)
        path._center = self._center + self._track(offsets)
        return path

    def orbit(self, dx=0, dy=0, pivot=0.5):
        """Shift near relative to far, keeping the chosen disparity plane fixed."""
        delta = torch.stack((self._curve(dx), self._curve(dy)), 1)
        path = self.pan(*(-delta * self._curve(pivot, unit=True)[:, None]).T)
        path._orbit = self._orbit + delta
        return path

    def focus(self, plane, blur=4):
        """Set the sharp disparity and maximum source-space blur radius in pixels."""
        path = copy(self)
        path._focus = self._curve(plane, unit=True).clone()
        path._blur = self._curve(blur).clone()
        if (path._blur < 0).any():
            raise ValueError("blur radius cannot be negative")
        return path

    def project(self, centers, *, disparity=None):
        """Project a rigid layer to screen centers and relative magnifications.

        A center may be outside the source frame. Compose the view before
        clipping the subject, so a tracking camera can follow it past an edge.
        """
        xy = self._track(centers)
        if disparity is None and (self._orbit.any() or self._dolly.any()):
            raise ValueError("depth-dependent motion requires a subject disparity")
        z = self._curve(0 if disparity is None else disparity, unit=True)
        scale = self._zoom / (1 - self._dolly * (0.22 + 0.78 * z))
        position = (xy - self._center) * scale[:, None] + 0.5
        position = position + self._pan + self._orbit * z[:, None]
        if not (
            position.isfinite().all() and scale.isfinite().all() and (scale > 0).all()
        ):
            raise ValueError("invalid camera projection")
        return position, scale

    def project_mask(self, mask, disparity=None):
        """Map a source-space selection to the output without inventing edge coverage."""
        mask = torch.as_tensor(mask)
        if mask.ndim != 3 or mask.shape[0] != self.frames or mask.dtype != torch.bool:
            raise ValueError("expected a boolean THW mask on the camera clock")
        edit = self.editor(disparity, _mask_only=True)
        output = torch.empty_like(mask)
        for i in range(0, self.frames, 4):
            span = slice(i, i + 4)
            projected = edit(mask[None, None, span].float(), i)
            output[span] = projected[0, 0] >= 0.5
        return output

    def editor(self, disparity=None, *, missing=None, _mask_only=False):
        """Return a causal stem editor. Optionally write unsupported pixels to bool THW."""
        depth = None if disparity is None else torch.as_tensor(disparity)
        if depth is not None and (
            depth.ndim != 3
            or depth.shape[0] != self.frames
            or not min(depth.shape)
            or not depth.is_floating_point()
            or not ((depth >= 0) & (depth <= 1)).all()
        ):
            raise ValueError("expected aligned floating THW disparity in [0, 1]")
        if missing is not None and (
            not isinstance(missing, torch.Tensor)
            or missing.ndim != 3
            or missing.dtype != torch.bool
            or missing.shape[0] != self.frames
            or (depth is not None and missing.shape != depth.shape)
        ):
            raise ValueError("expected an aligned Boolean THW missing mask")
        layered = self._orbit.any(1) | (self._dolly != 0) | (self._blur != 0)
        if depth is None and layered.any():
            raise ValueError("orbit, dolly and depth of field require disparity")
        if not all(v.isfinite().all() for v in (self._center, self._pan, self._orbit)):
            raise ValueError("camera displacement overflow")

        def edit(features, offset, *, delay=0):
            if features.ndim != 5 or not features.is_floating_point():
                raise ValueError("expected floating BCTHW features")
            batch, _, count, h, w = features.shape
            if (
                batch != 1
                or not min(features.shape)
                or type(offset) is not int
                or offset < 0
                or offset + count > self.frames
                or delay not in (0, 1, 2)
                or any(
                    m is not None and m.shape[1:] != (h, w) for m in (depth, missing)
                )
            ):
                raise ValueError("expected a matching H3 feature chunk")
            device = features.device
            y, x = torch.meshgrid(
                (torch.arange(h, device=device) + 0.5) / h - 0.5,
                (torch.arange(w, device=device) + 0.5) / w - 0.5,
                indexing="ij",
            )
            canvas = torch.stack((x, y), -1)
            out = torch.empty_like(features)
            for j, source in enumerate(features[0].unbind(1)):
                i = offset + j
                z = depth[i].to(device) if layered[i] else None
                image, gap = self._project(source, canvas, i, z, _mask_only)
                out[0, :, j].copy_(image)
                if missing is not None and delay == 0:
                    missing[i].copy_(gap)
            return out

        return edit

    def _project(self, source, canvas, i, depth, mask_only=False):
        center = self._center[i] - 0.5
        pan = self._pan[i]
        zoom = self._zoom[i].item()
        if depth is None and zoom == 1 and (pan == center).all():
            return source, torch.zeros_like(canvas[..., 0], dtype=torch.bool)

        base = source[None].float()
        support = torch.zeros_like(base[:, :1])
        result = None
        # Use the same five relative disparity planes as camera.reframe.
        bands = (depth * 4).round() if depth is not None else None
        for index in range(5 if bands is not None else 1):
            if bands is None:
                visible = torch.ones_like(support)
                count, z = visible.numel(), 0
            else:
                visible = (bands == index)[None, None].float()
                count = visible.sum().item()
                if not count:
                    continue
                z = (depth * visible).sum().item() / count
            translation = (pan + self._orbit[i] * z).to(source.device)
            inv_scale = (1 - self._dolly[i].item() * (0.22 + 0.78 * z)) / zoom
            grid = 2 * ((canvas - translation) * inv_scale + center.to(source.device))
            grid = grid[None]
            if not grid.isfinite().all():
                raise ValueError("camera projection overflow")

            alpha = F.grid_sample(visible, grid, align_corners=False)
            support += alpha
            pixels = base * visible if bands is not None else base
            radius = round(abs(z - self._focus[i].item()) * self._blur[i].item())
            if radius and not mask_only:
                pixels = _blur_plane(pixels, visible, radius)
            if result is None:
                plate = (
                    _fill(pixels, visible)
                    if not mask_only and count < visible.numel()
                    else pixels
                )
                result = F.grid_sample(
                    plate,
                    grid,
                    padding_mode="zeros" if mask_only else "border",
                    align_corners=False,
                )
                del plate
            else:
                layer = F.grid_sample(pixels, grid, align_corners=False)
                result = layer + (1 - alpha) * result
                del layer
        return result[0], support[0, 0] < 0.999
