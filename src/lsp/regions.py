"""H3 region rules for Sample.guide, reimplemented in PyTorch from the semantics of
haoz19/agentic-video-control-cookbook, h3control/regions.py (074b38c, Apache-2.0).
"""

import torch
from pydantic import Field
from torch.nn import functional as F

from .contracts import Contract, Unit
from .ops import frame_end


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


def _windows(n):
    windows = []
    start = 0
    while start < n:
        stop = frame_end(len(windows)) + 1
        if stop > n:
            raise ValueError("clip ends inside an H3 causal window")
        windows.append(slice(start, stop))
        start = stop
    return windows


def _pool(frames):
    return torch.stack([frames[span].mean(0) for span in _windows(len(frames))])


def time_ramp(levels, change):
    """Ramp THW release levels from 'before' to their targets in pixel-frame time.

    'frame' is zero-based. Average the linear ramp over each H3 causal window.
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
    spec = _Change.model_validate(change)
    frames = frame_end(len(levels) - 1) + 1
    if spec.frame >= frames:
        raise ValueError("change frame outside clip")
    t = torch.arange(frames, device=levels.device, dtype=torch.float32)
    weight = _pool(((t - spec.frame) / spec.ramp).clamp(0, 1))
    return torch.lerp(
        levels.new_tensor(spec.before, dtype=torch.float32),
        levels.float(),
        weight[:, None, None],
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


def _cover(mask, grow=0, hull=False):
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
    return _pool(pixels.reshape(n, h // 32, 32, w // 32, 32).mean((2, 4)))


def release_map(labels, names, rules, change=None):
    """Convert uint8 FHW labels to float32 THW levels for H3 Sample.guide.

    Start with 'all'. Later rules win when their share of a 32x32 token exceeds
    cover, and touching (if supplied) covers over 45% of the same token.
    Higher noise releases earlier. Zero keeps the source through the last step.
    """
    if (
        not isinstance(labels, torch.Tensor)
        or labels.ndim != 3
        or labels.dtype != torch.uint8
        or not all(labels.shape)
        or labels.shape[1] % 32
        or labels.shape[2] % 32
    ):
        raise ValueError("expected uint8 FHW labels with H and W divisible by 32")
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
            t = len(_windows(n))
            levels = torch.full(
                (t, h // 32, w // 32),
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
        claimed = _cover(mask, rule.grow, rule.hull) > rule.cover
        if "touching" in rule.model_fields_set:
            if rule.touching not in names:
                raise ValueError("unknown touching region")
            claimed &= _cover(labels == names[rule.touching]) > 0.45
        levels[claimed] = rule.noise
    if change is not None:
        levels = time_ramp(levels, change)
    return levels.repeat_interleave(2, 1).repeat_interleave(2, 2)
