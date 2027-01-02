"""H3 region rules for Sample.guide, reimplemented in PyTorch from the semantics of
haoz19/agentic-video-control-cookbook, h3control/regions.py (074b38c, Apache-2.0).
"""

import itertools
import math

import torch
from pydantic import Field
from torch.nn import functional as F

from .contracts import Contract, Model, Unit
from .ops import center, frame_end, time_at
from .specs import CodecSpec, get_codec


class _Rule(Contract):
    region: str | list[str]
    noise: Unit
    cover: Unit = 0.08
    grow: int = Field(default=0, ge=0)
    hull: bool = False
    touching: str | None = None


class _Change(Contract):
    frame: int = Field(ge=0)
    ramp: int = Field(default=10, gt=0)
    before: Unit = 0.3


def _resolve_codec(codec) -> CodecSpec | None:
    if codec is None:
        return None
    if isinstance(codec, CodecSpec):
        return codec
    if isinstance(codec, (Model, str)):
        return get_codec(codec)
    raise TypeError("codec must be a CodecSpec, Model, or model key")


def _windows(n, *, codec=None):
    resolved = _resolve_codec(codec)
    if resolved is not None:
        return list(resolved.latent_windows(n))
    windows = []
    start = 0
    while start < n:
        stop = frame_end(len(windows)) + 1
        if stop > n:
            raise ValueError("clip ends inside an H3 causal window")
        windows.append(slice(start, stop))
        start = stop
    return windows


def _pool(frames, *, codec=None):
    return torch.stack(
        [frames[span].mean(0) for span in _windows(len(frames), codec=codec)]
    )


def _pixel_frames_for_latents(latent_frames: int, codec: CodecSpec | None) -> int:
    if codec is None:
        return frame_end(latent_frames - 1) + 1
    if codec.frame_end_fn is not None:
        return codec.frame_end_fn(latent_frames - 1) + 1
    if codec.temporal_compression == 1:
        return latent_frames
    return 1 + (latent_frames - 1) * codec.temporal_compression


def time_ramp(levels, change, *, codec=None):
    """Ramp THW release levels from 'before' to their targets in pixel-frame time.

    'frame' is zero-based. Average the linear ramp over each causal window.
    Set before=0 for an initially locked source. Return float32 on the same device.
    """
    if (
        not isinstance(levels, torch.Tensor)
        or levels.ndim != 3
        or not all(levels.shape)
        or not levels.is_floating_point()
        or not ((levels >= 0) & (levels <= 1)).all()
    ):
        raise ValueError("expected floating THW levels in [0, 1]")
    resolved = _resolve_codec(codec)
    spec = _Change.model_validate(change)
    frames = _pixel_frames_for_latents(len(levels), resolved)
    if spec.frame >= frames:
        raise ValueError("change frame outside clip")
    t = torch.arange(frames, device=levels.device, dtype=torch.float32)
    weight = _pool(((t - spec.frame) / spec.ramp).clamp(0, 1), codec=resolved)
    target = levels.float()
    # Cap the pre-transition floor by each cell's target and keep locked (0) cells locked.
    start = torch.minimum(target, target.new_tensor(spec.before))
    ramped = torch.lerp(start, target, weight[:, None, None])
    return torch.where(
        target == 0, torch.zeros_like(ramped), torch.minimum(ramped, target)
    )


def _hull(mask):
    from PIL import Image, ImageDraw

    # Only row endpoints can be vertices of the convex hull.
    rows = mask.cpu().numpy()
    h, w = rows.shape
    left, right = rows.argmax(1), w - 1 - rows[:, ::-1].argmax(1)

    def chain(points):
        edge = []
        for x, y in points:
            while len(edge) >= 2:
                (a, b), (c, d) = edge[-2:]
                if (c - a) * (y - b) > (d - b) * (x - a):
                    break
                edge.pop()
            edge.append((x, y))
        return edge

    ys = rows.any(1).nonzero()[0].tolist()
    points = chain((int(right[y]), y) for y in ys) + chain(
        (int(left[y]), y) for y in reversed(ys)
    )
    image = Image.new("L", (w, h))
    ImageDraw.Draw(image).polygon(points, fill=1)
    return (
        torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
        .view(h, w)
        .to(mask.device)
    )


def _cover(mask, grow=0, hull=False, *, codec=None, token_size=None):
    resolved = _resolve_codec(codec)
    if token_size is None:
        if resolved is not None:
            stride = resolved.grid_spatial_stride
            _, ph, pw = resolved.grid_patch_size
            th, tw = stride * ph, stride * pw
        else:
            th, tw = 32, 32
    else:
        th, tw = token_size
    n, h, w = mask.shape
    if grow or hull:
        for frame in mask:
            if frame.sum() < 50:
                frame.zero_()
            elif hull:
                frame.copy_(_hull(frame))
    pixels = mask.float()
    if grow:
        # Separable square dilation avoids a quadratic kernel for large margins.
        for axis in (1, 2):
            radius = min(grow, pixels.shape[axis] - 1)
            kernel = [1, 1]
            kernel[axis - 1] = 2 * radius + 1
            pixels = F.max_pool2d(
                pixels, kernel, stride=1, padding=[k // 2 for k in kernel]
            )
    return _pool(
        pixels.reshape(n, h // th, th, w // tw, tw).mean((2, 4)),
        codec=resolved,
    )


def release_map(labels, names, rules, change=None, *, codec=None):
    """Convert uint8 FHW labels to float32 THW levels for Sample.guide.

    Start with 'all'. Later rules win when their share of a patch token exceeds
    cover, and touching (if supplied) covers over 45% of the same token.
    Higher noise releases earlier. Zero keeps the source through the last step.
    """
    resolved = _resolve_codec(codec)
    if resolved is not None:
        stride = resolved.grid_spatial_stride
        _, ph, pw = resolved.grid_patch_size
        th, tw = stride * ph, stride * pw
    else:
        ph, pw = 2, 2
        th, tw = 32, 32
    if (
        not isinstance(labels, torch.Tensor)
        or labels.ndim != 3
        or labels.dtype != torch.uint8
        or not all(labels.shape)
        or labels.shape[1] % th
        or labels.shape[2] % tw
    ):
        raise ValueError(
            f"expected uint8 FHW labels with H divisible by {th} and W divisible by {tw}"
        )
    if (
        not isinstance(names, dict)
        or any(
            not isinstance(k, str)
            or not k.strip()
            or k == "all"
            or type(v) is not int
            or not 0 <= v <= 255
            for k, v in names.items()
        )
        or len(set(names.values())) != len(names)
    ):
        raise ValueError("expected unique named uint8 labels, excluding 'all'")
    if not isinstance(rules, (list, tuple)) or not rules:
        raise ValueError("expected at least one region rule")
    n, h, w = labels.shape
    for i, raw in enumerate(rules):
        rule = _Rule.model_validate(raw)
        if rule.region == "all":
            if rule.model_fields_set != {"region", "noise"}:
                raise ValueError("'all' accepts only noise")
            t = len(_windows(n, codec=resolved))
            levels = torch.full(
                (t, h // th, w // tw),
                rule.noise,
                device=labels.device,
                dtype=torch.float32,
            )
            continue
        if i == 0:
            raise ValueError("first rule must target 'all'")
        regions = [rule.region] if isinstance(rule.region, str) else rule.region
        if (
            not regions
            or len(set(regions)) != len(regions)
            or not set(regions) <= names.keys()
        ):
            raise ValueError("expected distinct known regions")
        mask = labels == names[regions[0]]
        for region in regions[1:]:
            mask |= labels == names[region]
        claimed = (
            _cover(mask, rule.grow, rule.hull, codec=resolved, token_size=(th, tw))
            > rule.cover
        )
        if "touching" in rule.model_fields_set:
            if rule.touching not in names:
                raise ValueError("unknown touching region")
            claimed &= (
                _cover(
                    labels == names[rule.touching],
                    codec=resolved,
                    token_size=(th, tw),
                )
                > 0.45
            )
        levels[claimed] = rule.noise
    if change is not None:
        levels = time_ramp(levels, change, codec=resolved)
    if ph == 1 and pw == 1:
        return levels
    return levels.repeat_interleave(ph, 1).repeat_interleave(pw, 2)


def _unit_float(value, name):
    if (
        type(value) not in (int, float)
        or not math.isfinite(value)
        or not 0 <= value <= 1
    ):
        raise ValueError(f"{name} must be a finite number in [0, 1]")
    return float(value)


def _positive_shape(shape, length, name):
    if (
        not isinstance(shape, (tuple, list))
        or len(shape) != length
        or any(type(dim) is not int or dim <= 0 for dim in shape)
    ):
        raise ValueError(f"{name} must be a tuple of {length} positive integers")
    return tuple(shape)


def validate_schedule(levels, *, shape=None):
    """Validate a continuous spatio-temporal g(t, h, w) schedule in [0, 1].

    Returns a float32 tensor on the same device.
    """
    if (
        not isinstance(levels, torch.Tensor)
        or levels.ndim != 3
        or not all(levels.shape)
        or not levels.is_floating_point()
        or not torch.isfinite(levels).all()
        or not ((levels >= 0) & (levels <= 1)).all()
    ):
        raise ValueError("expected finite floating THW schedule in [0, 1]")
    if shape is not None:
        expected = _positive_shape(shape, 3, "shape")
        if tuple(levels.shape) != expected:
            raise ValueError(
                f"expected schedule shape {expected}, got {tuple(levels.shape)}"
            )
    return levels.float()


def _validate_patch_size(patch_size) -> tuple[int, int]:
    if (
        not isinstance(patch_size, (tuple, list))
        or len(patch_size) != 2
        or any(type(dim) is not int or dim <= 0 for dim in patch_size)
    ):
        raise ValueError("patch_size must be a (ph, pw) pair of positive integers")
    return int(patch_size[0]), int(patch_size[1])


def patch_schedule(levels, *, reduce="max", patch_size=(2, 2)):
    """Reduce a cell-grid THW schedule to a patch grid (T, H//ph, W//pw)."""
    levels = validate_schedule(levels)
    if reduce not in ("max", "mean"):
        raise ValueError("reduce must be 'max' or 'mean'")
    ph, pw = _validate_patch_size(patch_size)
    t, h, w = levels.shape
    if h % ph or w % pw:
        raise ValueError(
            f"expected spatial dimensions divisible by patch size {(ph, pw)}"
        )
    if ph == 1 and pw == 1:
        return levels.clone()
    blocks = levels.reshape(t, h // ph, ph, w // pw, pw)
    return blocks.amax(dim=(2, 4)) if reduce == "max" else blocks.mean(dim=(2, 4))


def resolve_schedule_grids(levels, cell_shape, *, reduce="max", patch_size=(2, 2)):
    """Resolve a cell-grid (T, H, W) or patch-grid (T, H//ph, W//pw) schedule into both."""
    t, h, w = _positive_shape(cell_shape, 3, "cell_shape")
    ph, pw = _validate_patch_size(patch_size)
    if h % ph or w % pw:
        raise ValueError(
            f"expected spatial dimensions divisible by patch size {(ph, pw)}"
        )
    if reduce not in ("max", "mean"):
        raise ValueError("reduce must be 'max' or 'mean'")
    levels = validate_schedule(levels)
    patch_shape = (t, h // ph, w // pw)
    if tuple(levels.shape) == (t, h, w):
        return levels, patch_schedule(levels, reduce=reduce, patch_size=(ph, pw))
    if tuple(levels.shape) == patch_shape:
        if ph == 1 and pw == 1:
            return levels, levels
        cell = levels.repeat_interleave(ph, dim=1).repeat_interleave(pw, dim=2)
        return cell, levels
    raise ValueError(
        f"expected schedule shape {(t, h, w)} or {patch_shape}, got {tuple(levels.shape)}"
    )


def temporal_ramp(
    frames,
    *,
    start,
    stop,
    low=0.0,
    high=1.0,
    kind="linear",
    reverse=False,
    shape=None,
    device=None,
):
    """Build a continuous latent-time ramp of shape (T, H, W) in [0, 1].

    When shape is omitted, returns (frames, 1, 1); pass (H, W) or (T, H, W) to broadcast.
    """
    if type(frames) is not int or frames < 1:
        raise ValueError("frames must be a positive integer")
    if (
        type(start) is not int
        or type(stop) is not int
        or not 0 <= start <= stop <= frames
    ):
        raise ValueError(
            "expected integer ramp bounds with 0 <= start <= stop <= frames"
        )
    low_v = _unit_float(low, "low")
    high_v = _unit_float(high, "high")
    if kind not in ("linear", "cosine", "smoothstep"):
        raise ValueError("kind must be 'linear', 'cosine' or 'smoothstep'")
    if type(reverse) is not bool:
        raise TypeError("reverse must be a boolean")
    h, w = _resolve_spatial_shape(frames, shape)
    t = torch.arange(frames, device=device, dtype=torch.float32)
    if start == stop:
        alpha = (t >= start).float()
    else:
        u = ((t - start) / (stop - start)).clamp(0.0, 1.0)
        if kind == "linear":
            alpha = u
        elif kind == "cosine":
            alpha = 0.5 - 0.5 * torch.cos(math.pi * u)
        else:
            alpha = u * u * (3.0 - 2.0 * u)
    if reverse:
        alpha = 1.0 - alpha
    curve = (low_v + (high_v - low_v) * alpha).clamp(0.0, 1.0)
    return curve[:, None, None].expand(frames, h, w).contiguous()


def _resolve_spatial_shape(frames, shape):
    if shape is None:
        return 1, 1
    if not isinstance(shape, (tuple, list)) or any(
        type(dim) is not int or dim <= 0 for dim in shape
    ):
        raise ValueError("shape must contain positive integers")
    if len(shape) == 2:
        return int(shape[0]), int(shape[1])
    if len(shape) == 3:
        if shape[0] != frames:
            raise ValueError("shape frame count disagrees with frames")
        return int(shape[1]), int(shape[2])
    if len(shape) == 5:
        if shape[2] != frames:
            raise ValueError("shape frame count disagrees with frames")
        return int(shape[3]), int(shape[4])
    raise ValueError("shape must be (H, W), (T, H, W), or (B, C, T, H, W)")


def _parse_radius(radius, *, allow_zero=False):
    if isinstance(radius, (tuple, list)):
        if len(radius) != 2:
            raise ValueError("radius must be a number or a (ry, rx) pair")
        ry, rx = radius
    else:
        ry = rx = radius
    for val in (ry, rx):
        if type(val) not in (int, float) or not math.isfinite(val):
            raise ValueError("radius values must be finite numbers")
        if allow_zero:
            if val < 0:
                raise ValueError("radius values must be non-negative")
        elif val <= 0:
            raise ValueError("radius values must be positive")
    return float(ry), float(rx)


def moving_envelope(
    shape,
    path,
    *,
    radius=None,
    value=1.0,
    base=0.0,
    feather=0.0,
    frames=None,
    clock="auto",
    codec=None,
    device=None,
):
    """Build a continuous moving-region schedule g(t, h, w) in [0, 1].

    `path` may be:
    - normalized `(time, cx, cy)` waypoints with strictly increasing time in [0, 1],
    - a per-frame sequence of `T` normalized `(cx, cy)` centers, or
    - a per-frame sequence of `T` normalized `(left, top, right, bottom)` boxes.
    """
    t_len, h, w = _positive_shape(shape, 3, "shape")
    val_v = _unit_float(value, "value")
    base_v = _unit_float(base, "base")
    if type(feather) not in (int, float) or not math.isfinite(feather) or feather < 0:
        raise ValueError("feather must be a non-negative finite number")
    feather_v = float(feather)

    if frames is not None:
        if (
            not isinstance(frames, (tuple, list))
            or len(frames) != 2
            or type(frames[0]) is not int
            or type(frames[1]) is not int
            or not 0 <= frames[0] < frames[1] <= t_len
        ):
            raise ValueError("frames must be (start, stop) with 0 <= start < stop <= T")
        active_start, active_stop = frames
    else:
        active_start, active_stop = 0, t_len

    if not isinstance(path, (list, tuple)) or not path:
        raise ValueError("path must be a non-empty sequence")
    widths = {len(item) if isinstance(item, (list, tuple)) else -1 for item in path}
    if len(widths) != 1 or next(iter(widths)) not in (2, 3, 4):
        raise ValueError(
            "path entries must all be (cx, cy), (time, cx, cy), or (l, t, r, b)"
        )
    arity = next(iter(widths))
    for item in path:
        if any(type(v) not in (int, float) or not math.isfinite(v) for v in item):
            raise ValueError("path coordinates must be finite numbers")

    if arity == 3:
        if (
            len(path) < 2
            or path[0][0] != 0
            or path[-1][0] != 1
            or any(a[0] >= b[0] for a, b in itertools.pairwise(path))
        ):
            raise ValueError("waypoint path must increase strictly from time 0 to 1")
        if radius is None:
            raise ValueError("center paths require a positive radius")
        ry, rx = _parse_radius(radius, allow_zero=False)
        if clock not in ("auto", "uniform", "h3_latent"):
            raise ValueError("clock must be 'auto', 'uniform', or 'h3_latent'")
        resolved_codec = _resolve_codec(codec)
        if resolved_codec is not None and clock == "auto":
            centers = [
                center(path, time_at(i, t_len, clock="auto", codec=resolved_codec))
                for i in range(t_len)
            ]
        else:
            resolved_clock = (
                (
                    "h3_latent"
                    if 37 <= t_len <= 102 and (t_len - 2) % 5 == 0
                    else "uniform"
                )
                if clock == "auto"
                else clock
            )
            centers = [
                center(path, time_at(i, t_len, clock=resolved_clock))
                for i in range(t_len)
            ]
        boxes = None
    elif arity == 2:
        if len(path) != t_len:
            raise ValueError("per-frame center path must match shape T")
        if radius is None:
            raise ValueError("center paths require a positive radius")
        ry, rx = _parse_radius(radius, allow_zero=False)
        centers = [(float(cx), float(cy)) for cx, cy in path]
        boxes = None
    else:
        if len(path) != t_len:
            raise ValueError("per-frame box path must match shape T")
        ry, rx = (
            (0.0, 0.0) if radius is None else _parse_radius(radius, allow_zero=True)
        )
        boxes = []
        for left, top, right, bottom in path:
            if left >= right or top >= bottom:
                raise ValueError("empty region box in moving_envelope path")
            boxes.append((float(left), float(top), float(right), float(bottom)))
        centers = None

    ys = (torch.arange(h, device=device, dtype=torch.float32) + 0.5) / h
    xs = (torch.arange(w, device=device, dtype=torch.float32) + 0.5) / w
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    out = torch.full((t_len, h, w), base_v, device=device, dtype=torch.float32)

    for i in range(active_start, active_stop):
        if boxes is not None:
            left, top, right, bottom = boxes[i]
            dx = (left - rx - xx).clamp_min(0.0) + (xx - (right + rx)).clamp_min(0.0)
            dy = (top - ry - yy).clamp_min(0.0) + (yy - (bottom + ry)).clamp_min(0.0)
            dist = torch.hypot(dx, dy)
        else:
            cx, cy = centers[i]
            if ry == rx:
                dist = (torch.hypot(xx - cx, yy - cy) - rx).clamp_min(0.0)
            else:
                norm_d = torch.hypot((yy - cy) / ry, (xx - cx) / rx)
                dist = (norm_d - 1.0).clamp_min(0.0) * min(ry, rx)
        if feather_v == 0.0:
            weight = (dist == 0.0).float()
        else:
            u = (dist / feather_v).clamp(0.0, 1.0)
            weight = 0.5 * (1.0 + torch.cos(math.pi * u))
        out[i] = (base_v + (val_v - base_v) * weight).clamp(0.0, 1.0)
    return validate_schedule(out, shape=(t_len, h, w))


def schedule_map(
    shape,
    *,
    base=0.0,
    layers=(),
    temporal=None,
    change=None,
    reduce=None,
    codec=None,
    patch_size=None,
    device=None,
):
    """Compose a continuous spatio-temporal schedule g(t, h, w) in [0, 1].

    Each entry in `layers` is either a THW (or broadcastable 3D) tensor combined with
    elementwise maximum, or a `(op, tensor)` pair with `op` in `('max', 'min', 'mul',
    'replace')`. Optionally modulate by `temporal` (1D or 3D), apply pixel-time
    `change` via `time_ramp`, or reduce to a patch grid via `reduce`.
    """
    resolved_codec = _resolve_codec(codec)
    t_len, h, w = _positive_shape(shape, 3, "shape")
    base_v = _unit_float(base, "base")
    grid = torch.full((t_len, h, w), base_v, device=device, dtype=torch.float32)

    if not isinstance(layers, (list, tuple)):
        raise TypeError("layers must be a list or tuple")
    for entry in layers:
        if isinstance(entry, tuple) and len(entry) == 2 and isinstance(entry[0], str):
            op, raw = entry
        else:
            op, raw = "max", entry
        if op not in ("max", "min", "mul", "replace"):
            raise ValueError("layer op must be 'max', 'min', 'mul' or 'replace'")
        layer = validate_schedule(raw).to(device=grid.device)
        try:
            expanded = torch.broadcast_to(layer, (t_len, h, w))
        except RuntimeError as exc:
            raise ValueError("layer shape cannot broadcast to schedule shape") from exc
        if op == "max":
            grid = torch.maximum(grid, expanded)
        elif op == "min":
            grid = torch.minimum(grid, expanded)
        elif op == "mul":
            grid = grid * expanded
        else:
            grid = expanded.clone()

    if temporal is not None:
        if not isinstance(temporal, torch.Tensor) or not temporal.is_floating_point():
            raise ValueError("temporal must be a floating tensor in [0, 1]")
        if (
            not torch.isfinite(temporal).all()
            or not ((temporal >= 0) & (temporal <= 1)).all()
        ):
            raise ValueError("temporal values must be finite and in [0, 1]")
        if temporal.ndim == 1 and temporal.shape == (t_len,):
            mod = temporal.float().to(grid.device)[:, None, None]
        elif temporal.ndim == 3:
            try:
                mod = torch.broadcast_to(
                    temporal.float().to(grid.device), (t_len, h, w)
                )
            except RuntimeError as exc:
                raise ValueError(
                    "temporal shape cannot broadcast to schedule shape"
                ) from exc
        else:
            raise ValueError("temporal must be 1D (T,) or broadcastable 3D (T, H, W)")
        grid = grid * mod

    if change is not None:
        grid = time_ramp(grid, change, codec=resolved_codec)

    grid = validate_schedule(grid, shape=(t_len, h, w))
    if reduce is not None:
        resolved_patch = (
            patch_size
            if patch_size is not None
            else (
                resolved_codec.grid_patch_size[1:]
                if resolved_codec is not None
                else (2, 2)
            )
        )
        return patch_schedule(grid, reduce=reduce, patch_size=resolved_patch)
    return grid


def normalize_holes(frames, holes):
    """Validate one or more strictly interior, non-adjacent (start, stop) hole spans."""
    if type(frames) is not int or frames < 3:
        raise ValueError("hole completion requires at least 3 latent frames")
    if (
        isinstance(holes, tuple)
        and len(holes) == 2
        and all(type(x) is int for x in holes)
    ):
        spans = (holes,)
    elif isinstance(holes, (list, tuple)) and holes:
        spans = tuple(holes)
    else:
        raise ValueError("holes must be (start, stop) or a non-empty sequence of spans")

    normalized = []
    prev_stop = 0
    for span in spans:
        if (
            not isinstance(span, (list, tuple))
            or len(span) != 2
            or type(span[0]) is not int
            or type(span[1]) is not int
        ):
            raise ValueError("each hole must be a (start, stop) integer pair")
        start, stop = span
        if not 0 < start < stop < frames:
            raise ValueError(
                "each hole must be strictly interior (0 < start < stop < frames)"
            )
        if normalized and start <= prev_stop:
            raise ValueError(
                "holes must be strictly ordered and separated by at least one anchor frame"
            )
        normalized.append((start, stop))
        prev_stop = stop
    return tuple(normalized)


def hole_release(frames, holes, *, shape=None, feather=0, strength=1.0, device=None):
    """Build a bidirectional latent-time hole release map g(t, h, w) in [0, 1].

    Leading prefix (`[:start]`), interior anchors between holes, and trailing suffix
    (`[stop:]`) remain strictly locked at 0.0. Optional `feather` softens edges inward
    inside each hole span without ever unlocking anchor frames.
    """
    spans = normalize_holes(frames, holes)
    if type(feather) is not int or feather < 0:
        raise ValueError("feather must be a non-negative integer")
    strength_v = _unit_float(strength, "strength")
    if strength_v == 0.0:
        raise ValueError("strength must be strictly positive")
    h, w = _resolve_spatial_shape(frames, shape)

    curve = torch.zeros(frames, device=device, dtype=torch.float32)
    for start, stop in spans:
        for t in range(start, stop):
            if feather == 0:
                weight = 1.0
            else:
                dist = min(t - start + 1, stop - t)
                weight = min(1.0, dist / (feather + 1))
            curve[t] = strength_v * weight
    return curve[:, None, None].expand(frames, h, w).contiguous()
