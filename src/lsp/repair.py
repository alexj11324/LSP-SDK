"""Inspect pixel evidence, then repair selected aligned features or H3 cells."""

import hashlib
import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from pydantic import Field, model_validator

from .camera import subject_mask
from .contracts import MODELS, Contract, Model, Unit
from .motion import track_centroids
from .ops import center, checked, frame_end
from .transport import FeatureTransport, _translate


def _is_h3_frames(frames: int) -> bool:
    return type(frames) is int and 124 <= frames <= 345 and (frames - 5) % 17 == 0


def _is_h3_model(model: Model) -> bool:
    base = MODELS["minimax-h3"]
    return (
        isinstance(model, Model)
        and model.id == base.id
        and model.revision == base.revision
        and model.adapter == base.adapter
        and model.layout == base.layout
        and model.scheduler == base.scheduler
        and model.license == base.license
        and model.hook == base.hook
        and _is_h3_frames(model.frames)
    )


def _rgb(value):
    x = torch.as_tensor(value)
    if x.ndim != 4 or not x.numel() or x.shape[-1] != 3:
        raise ValueError("expected nonempty THWC RGB")
    if x.dtype != torch.uint8 and not (
        x.is_floating_point() and x.amin() >= 0 and x.amax() <= 1
    ):
        raise ValueError("expected uint8 RGB or floating RGB in [0, 1]")
    return x


def _pixels(x):
    return x.float() / 255 if x.dtype == torch.uint8 else x.float()


def _mask(value, shape=None, *, device=None, matte=False):
    mask = torch.as_tensor(value, device=device)
    if (
        mask.ndim != 3
        or not mask.numel()
        or (shape is not None and mask.shape != shape)
    ):
        raise ValueError("expected a matching nonempty THW mask")
    if mask.dtype == torch.bool:
        return mask
    if matte and mask.is_floating_point() and mask.amin() >= 0 and mask.amax() <= 1:
        return mask >= 0.5
    raise ValueError(
        "expected a boolean mask or a [0, 1] detection matte"
        if matte
        else "expected a boolean mask"
    )


def _project(source, path):
    """Predict the silhouette for a rigid translation of a visible source track."""
    path = FeatureTransport(source_path=path).source_path
    count = len(source)
    origins = track_centroids(source.cpu())
    offsets = []
    for i, (x, y) in enumerate(origins):
        u, v = center(path, i / max(1, count - 1))
        offsets.append((u - x, v - y))
    delta = torch.tensor(offsets, device=source.device, dtype=torch.float32)
    expected = torch.empty_like(source)
    for start in range(0, count, 4):
        span = slice(start, start + 4)
        expected[span] = (
            _translate(source[span, None].float(), delta[span])[:, 0] >= 0.5
        )
    return expected


def _evidence(shape, device, subject, expected, source, path, occluder, threshold):
    if type(threshold) not in (int, float) or not 0 < threshold <= 1:
        raise ValueError("expected threshold in (0, 1]")

    def matte(value):
        return None if value is None else _mask(value, shape, device=device, matte=True)

    subject, expected, source, occluder = map(
        matte, (subject, expected, source, occluder)
    )
    if path is not None:
        if source is None or expected is not None:
            raise ValueError("path needs source and replaces expected")
        expected = _project(source, path)
    if source is not None and expected is None and subject is None:
        raise ValueError("source needs a target silhouette or path")
    return subject, expected, source, occluder


@torch.no_grad()
def detect_artifacts(
    rgb,
    *,
    subject=None,
    expected=None,
    source=None,
    path=None,
    reference=None,
    occluder=None,
    threshold=0.12,
):
    """Return boolean THW candidates for review, keyed by available evidence.

    RGB is THWC uint8 or floating [0, 1]. Supply observed, intended and original
    silhouettes as subject, expected and source. A normalized path plus source
    can predict expected for translations. Reference RGB is the original clip.
    """
    rgb = _rgb(rgb)
    shape = rgb.shape[:3]
    subject, expected, source, occluder = _evidence(
        shape, rgb.device, subject, expected, source, path, occluder, threshold
    )
    if occluder is not None and subject is None:
        raise ValueError("occlusion checks require an observed subject")
    if reference is not None:
        reference = _rgb(reference)
        if (
            reference.shape != rgb.shape
            or reference.device != rgb.device
            or source is None
        ):
            raise ValueError("expected aligned reference RGB and source silhouette")
    return _issues(rgb, subject, expected, source, reference, occluder, threshold)


def _issues(rgb, subject, expected, source, reference, occluder, threshold):
    flicker = torch.zeros(rgb.shape[:3], device=rgb.device, dtype=torch.bool)
    issues = {"flicker": flicker}
    if occluder is not None and subject is not None:
        issues["occlusion"] = subject & occluder
    if subject is not None and expected is not None:
        issues["shape"] = subject ^ expected
        if occluder is not None:
            issues["shape"] &= ~occluder
    if source is not None:
        vacated = source & ~(expected if expected is not None else subject)
        if occluder is not None:
            vacated &= ~occluder
        issues["disocclusion"] = vacated
        if reference is not None:
            ghost = issues["ghost"] = torch.empty_like(vacated)
            for start in range(0, len(rgb), 4):
                span = slice(start, start + 4)
                delta = _pixels(rgb[span]) - _pixels(reference[span])
                ghost[span] = vacated[span] & (delta.abs().amax(-1) <= threshold)

    # Require agreement on both sides of an impulse. Avoid full-clip RGB temporaries.
    for start in range(1, len(rgb) - 1, 4):
        end = min(start + 4, len(rgb) - 1)
        chunk = _pixels(rgb[start - 1 : end + 1])
        before, now, after = chunk[:-2], chunk[1:-1], chunk[2:]
        stable = (before - after).abs().amax(-1) <= threshold / 2
        spike = (now - (before + after) / 2).abs().amax(-1) >= threshold
        flicker[start:end] = stable & spike
    for moving in (subject, expected, occluder):
        if moving is not None:
            flicker[1:-1] &= (moving[:-2] == moving[1:-1]) & (
                moving[1:-1] == moving[2:]
            )
    return issues


def _strength(value):
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError("expected strength in [0, 1]")
    return float(value)


def repair_release(mask, *, protect=None, strength=1.0):
    """Project boolean pixel selections to H3 THW. Any protected pixel vetoes its cell."""
    strength = _strength(strength)
    mask = _mask(mask)
    active = subject_mask(mask.float())
    if protect is not None:
        locked = _mask(protect, mask.shape, device=mask.device)
        active &= ~subject_mask(locked.float())
    return active.float() * strength


def _scores(rgb, reference, selected):
    """Keep both objectives fixed to the initial sites, even if a spike moves."""
    t, y, x = selected.nonzero(as_tuple=True)
    now = rgb[t, y, x].float()
    neighbors = (rgb[t - 1, y, x].float() + rgb[t + 1, y, x].float()) / 2
    return tuple(
        (now - target).square().mean(dtype=torch.float64).item() / 255**2
        for target in (reference[t, y, x], neighbors)
    )


def auto_repair(
    vae,
    sample,
    reference_frames,
    *,
    subject=None,
    expected=None,
    source=None,
    path=None,
    occluder=None,
    protect=None,
    threshold=0.12,
    iterations=2,
    max_delta=0.04,
):
    """Repair confirmed background flicker in an H3 sample with aligned RGB8 evidence.

    All supplied silhouettes and protected pixels veto writes. A source silhouette
    marks original content, so a matching ghost there is diagnostic only.
    Return (sample, report), retaining the original on any failed acceptance check.
    """
    import numpy as np

    from .refine import _limits, refine_region
    from .scene import Sample, decode

    _limits(iterations, max_delta)
    if (
        not isinstance(sample, Sample)
        or not _is_h3_model(sample.model)
        or sample.grid.dtype not in (torch.float32, torch.float16, torch.bfloat16)
    ):
        raise ValueError("expected a MiniMax H3 sample")
    shape = (sample.model.frames, *sample.size[::-1])
    frames = np.asarray(reference_frames)
    if frames.dtype != np.uint8 or frames.shape != (*shape, 3):
        raise ValueError("expected matching full RGB8 reference frames")
    frames = np.ascontiguousarray(frames)
    reference = torch.from_numpy(frames)
    subject, expected, source, occluder = _evidence(
        shape, "cpu", subject, expected, source, path, occluder, threshold
    )
    locked = torch.zeros(shape, dtype=torch.bool)
    if protect is not None:
        locked |= _mask(protect, shape, device="cpu")
    for field in (subject, expected, source, occluder):
        if field is not None:
            locked |= field
    locked_pixels = int(locked.count_nonzero())

    def inspect(current):
        rgb = torch.from_numpy(np.asarray(decode(vae, current)))
        issues = _issues(rgb, subject, expected, source, reference, occluder, threshold)
        counts = {key: int(mask.count_nonzero()) for key, mask in issues.items()}
        confirmed = issues["flicker"]
        # Trust a reference only where both observed neighbors corroborate it.
        for t in range(1, len(rgb) - 1):
            confirmed[t] &= ~(locked[t - 1] | locked[t] | locked[t + 1])
            y, x = confirmed[t].nonzero(as_tuple=True)
            delta = (
                (rgb[t - 1 : t + 2, y, x].float() - reference[t, y, x]).abs().amax(-1)
            )
            confirmed[t, y, x] = (
                (delta[1] >= threshold * 255)
                & (delta[0] <= threshold * 255 / 2)
                & (delta[2] <= threshold * 255 / 2)
            )
        counts["confirmed"] = int(confirmed.count_nonzero())
        counts["clip_mse"] = sum(
            (a.float() - b).square().sum(dtype=torch.float64).item()
            for a, b in zip(rgb, reference)
        ) / (rgb.numel() * 255**2)
        return rgb, counts, confirmed

    rgb, before, confirmed = inspect(sample)
    report = {
        "reference_sha256": hashlib.sha256(frames).hexdigest(),
        "locked_sha256": hashlib.sha256(locked.numpy()).hexdigest(),
        "locked_pixels": locked_pixels,
        "threshold": threshold,
        "max_delta": max_delta,
        "before": before,
        "after": before,
        "before_mse": None,
        "after_mse": None,
        "before_flicker_mse": None,
        "after_flicker_mse": None,
        "selected_pixels": 0,
        "editable_cells": 0,
        "iterations": 0,
        "max_abs_delta": 0.0,
        "stage": None,
        "applied": False,
    }
    if not before["confirmed"]:
        return sample, dict(report, reason="no_confirmed_flicker")
    editable = repair_release(
        confirmed, protect=locked if locked_pixels else None
    ).bool()
    if not editable.any():
        return sample, dict(report, reason="protected_cells")

    # A locked cell must also veto its other pixels in the loss.
    selected = confirmed.clone()
    start = 0
    for i, cells in enumerate(editable):
        stop = frame_end(i) + 1
        selected[start:stop] &= cells.repeat_interleave(16, 0).repeat_interleave(16, 1)
        start = stop
    mse, flicker = _scores(rgb, reference, selected)
    candidate, fit = refine_region(
        vae,
        sample,
        frames,
        selected,
        editable=editable,
        iterations=iterations,
        max_delta=max_delta,
    )
    report.update(
        selected_pixels=int(selected.count_nonzero()),
        selection_sha256=hashlib.sha256(selected.numpy()).hexdigest(),
        editable_cells=int(editable.count_nonzero()),
        iterations=fit["iterations"],
        stage="h3_latent_decoder_feedback",
        before_mse=mse,
        after_mse=mse,
        before_flicker_mse=flicker,
        after_flicker_mse=flicker,
    )
    if not fit["applied"]:
        return sample, dict(report, reason="no_improvement")

    output, after, remaining = inspect(candidate)
    error, residual = _scores(output, reference, selected)
    report["candidate"] = dict(after, mse=error, flicker_mse=residual)
    if locked_pixels and any(
        ((a != b).any(-1) & mask).any() for a, b, mask in zip(rgb, output, locked)
    ):
        return sample, dict(report, reason="protected_output_changed")
    if (remaining & ~confirmed).any():
        return sample, dict(report, reason="new_flicker")
    if error >= mse or residual >= flicker or after["clip_mse"] > before["clip_mse"]:
        return sample, dict(report, reason="no_improvement")
    return candidate, dict(
        report,
        applied=True,
        reason="improved",
        after=after,
        after_mse=error,
        after_flicker_mse=residual,
        max_abs_delta=fit["max_abs_delta"],
    )


def restore_temporal(grid, mask, *, protect=None, strength=1.0):
    """Interpolate selected BCTHW features from the nearest valid times at each site.

    Operate on static or already aligned features. THW masks share the grid's
    resolution. Protected cells are neither written nor used as donors.
    """
    if not isinstance(grid, torch.Tensor) or grid.ndim != 5 or not grid.numel():
        raise ValueError("expected nonempty BCTHW features")
    checked(grid, grid)
    strength = _strength(strength)
    mask = _mask(mask, grid.shape[2:], device=grid.device)
    valid = ~mask
    if protect is not None:
        locked = _mask(protect, mask.shape, device=grid.device)
        mask = mask & ~locked
        valid &= ~locked

    output = grid.clone()
    # Only index columns with both a requested change and a usable donor.
    y, x = (mask.any(0) & valid.any(0)).nonzero(as_tuple=True)
    if not len(y) or not strength:
        return output
    times = torch.arange(len(mask), device=grid.device)[:, None]
    known = valid[:, y, x]
    t, col = mask[:, y, x].nonzero(as_tuple=True)
    left = torch.where(known, times, -1).cummax(0).values[t, col]
    right = (
        torch.where(known, times, len(mask)).flip(0).cummin(0).values.flip(0)[t, col]
    )
    left = torch.where(left < 0, right, left)
    right = torch.where(right == len(mask), left, right)
    y, x = y[col], x[col]
    weight = (t - left).to(grid.dtype) / (right - left).clamp_min(1)
    restored = torch.lerp(grid[:, :, left, y, x], grid[:, :, right, y, x], weight)
    output[:, :, t, y, x] = torch.lerp(grid[:, :, t, y, x], restored, strength)
    return checked(grid, output)


class FeedbackPatch(Contract):
    """One human-pointed localized defect region and repair instruction."""

    frame_span: tuple[int, int]
    region_xyxy: tuple[Unit, Unit, Unit, Unit]
    defect: str = Field(min_length=1, max_length=256, pattern=r"\S")
    instruction: str = Field(min_length=1, max_length=1000, pattern=r"\S")
    strength: float = Field(default=0.85, gt=0, le=1)
    protect_margin_px: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def geometry(self):
        start, stop = self.frame_span
        if start < 0 or start >= stop:
            raise ValueError("frame_span must satisfy 0 <= start < stop")
        x0, y0, x1, y1 = self.region_xyxy
        if x0 >= x1 or y0 >= y1:
            raise ValueError("region_xyxy must satisfy x0 < x1 and y0 < y1")
        return self


def _merge_frame_spans(spans):
    merged = []
    for start, stop in spans:
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], stop)
        else:
            merged.append([start, stop])
    return merged


def plan_feedback_repair(shape, patches, *, protect=None, fps=24) -> dict:
    """Map human-pointed defect patches to H3 latent slices, release map and audit record.

    Fails closed with an explicit empty-region notice and all-zero release tensor
    when protected masks cover the entire flagged patch.
    """
    if (
        not isinstance(shape, (tuple, list))
        or len(shape) != 3
        or any(type(n) is not int or n < 1 for n in shape)
    ):
        raise ValueError("shape must be a positive (T, H, W) pixel triple")
    frames, height, width = shape
    if height % 16 or width % 16:
        raise ValueError("shape spatial dimensions must be multiples of 16 for H3")
    ends = [
        frame_end(i) for i in range((frames + 16) // 17 * 5) if frame_end(i) < frames
    ]
    if not ends or ends[-1] != frames - 1:
        raise ValueError("shape frame count does not align with H3 causal windows")
    latent_t, latent_h, latent_w = len(ends), height // 16, width // 16
    slice_spans = [
        (frame_end(i - 1) + 1 if i else 0, frame_end(i) + 1) for i in range(latent_t)
    ]

    if type(fps) not in (int, float) or not math.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be a positive finite number")
    if (
        not isinstance(patches, Sequence)
        or isinstance(patches, (str, bytes))
        or not patches
        or not all(isinstance(p, FeedbackPatch) for p in patches)
    ):
        raise ValueError("expected a non-empty sequence of FeedbackPatch")
    for patch in patches:
        if patch.frame_span[1] > frames:
            raise ValueError("patch frame_span exceeds clip frame count")

    if protect is None:
        protect_kind = None
        protect_px = None
        base_locked = torch.zeros((latent_t, latent_h, latent_w), dtype=torch.bool)
    else:
        p = torch.as_tensor(protect, device="cpu")
        if p.dtype != torch.bool or p.ndim != 3:
            raise ValueError("expected a boolean THW protect mask")
        if p.shape == (frames, height, width):
            protect_kind = "pixel"
            protect_px = p.clone()
            base_locked = subject_mask(protect_px.float())
        elif p.shape == (latent_t, latent_h, latent_w):
            protect_kind = "latent"
            protect_px = None
            base_locked = p.clone()
        else:
            raise ValueError("protect mask must match pixel or H3 latent THW shape")

    def locked_for_margin(margin_px: int) -> torch.Tensor:
        if protect_kind is None or margin_px == 0 or not base_locked.any():
            return base_locked
        if protect_kind == "pixel":
            if margin_px >= max(height, width):
                dilated = (
                    protect_px.flatten(1)
                    .any(1)[:, None, None]
                    .expand(frames, height, width)
                )
            else:
                dilated = (
                    F.max_pool2d(
                        protect_px[:, None].float(),
                        kernel_size=2 * margin_px + 1,
                        stride=1,
                        padding=margin_px,
                    )[:, 0]
                    > 0
                )
            return subject_mask(dilated.float())
        cell_margin = math.ceil(margin_px / 16)
        if cell_margin >= max(latent_h, latent_w):
            return (
                base_locked.flatten(1)
                .any(1)[:, None, None]
                .expand(latent_t, latent_h, latent_w)
            )
        return (
            F.max_pool2d(
                base_locked[:, None].float(),
                kernel_size=2 * cell_margin + 1,
                stride=1,
                padding=cell_margin,
            )[:, 0]
            > 0
        )

    release = torch.zeros((latent_t, latent_h, latent_w), dtype=torch.float32)
    all_locked = base_locked.clone()
    all_blocked = torch.zeros_like(base_locked)
    patch_records = []

    for patch in patches:
        t0, t1 = patch.frame_span
        x0, y0, x1, y1 = patch.region_xyxy
        px0 = max(0, min(width - 1, math.floor(x0 * width)))
        py0 = max(0, min(height - 1, math.floor(y0 * height)))
        px1 = max(px0 + 1, min(width, math.ceil(x1 * width)))
        py1 = max(py0 + 1, min(height, math.ceil(y1 * height)))

        pixel_mask = torch.zeros((frames, height, width), dtype=torch.bool)
        pixel_mask[t0:t1, py0:py1, px0:px1] = True
        flagged = subject_mask(pixel_mask.float())
        locked = locked_for_margin(patch.protect_margin_px)
        all_locked |= locked
        editable = flagged & ~locked
        blocked = flagged & locked
        all_blocked |= blocked
        release = torch.maximum(release, editable.float() * float(patch.strength))

        t_indices = flagged.flatten(1).any(1).nonzero(as_tuple=True)[0].tolist()
        y_indices = flagged.any(dim=(0, 2)).nonzero(as_tuple=True)[0].tolist()
        x_indices = flagged.any(dim=(0, 1)).nonzero(as_tuple=True)[0].tolist()
        patch_editable_cells = int(editable.count_nonzero().item())
        patch_records.append(
            {
                "defect": patch.defect,
                "instruction": patch.instruction,
                "frame_span": [t0, t1],
                "time_span_s": [t0 / fps, t1 / fps],
                "region_xyxy": [float(x0), float(y0), float(x1), float(y1)],
                "pixel_box_xyxy": [px0, py0, px1, py1],
                "latent_t_indices": t_indices,
                "latent_y_span": [y_indices[0], y_indices[-1] + 1] if y_indices else [],
                "latent_x_span": [x_indices[0], x_indices[-1] + 1] if x_indices else [],
                "strength": float(patch.strength),
                "protect_margin_px": int(patch.protect_margin_px),
                "flagged_cells": int(flagged.count_nonzero().item()),
                "editable_cells": patch_editable_cells,
                "protected_blocked_cells": int(blocked.count_nonzero().item()),
                "empty": patch_editable_cells == 0,
            }
        )

    editable_mask = release > 0
    editable_cells = int(editable_mask.count_nonzero().item())
    protected_cells = int(all_locked.count_nonzero().item())
    protected_blocked_cells = int(all_blocked.count_nonzero().item())
    latent_slices = editable_mask.flatten(1).any(1).nonzero(as_tuple=True)[0].tolist()
    affected_frame_spans = _merge_frame_spans([slice_spans[i] for i in latent_slices])

    if editable_cells == 0:
        actionable = False
        reason = "empty_editable_region"
        notice = (
            "Protected masks cover the entire flagged patch; refusing repair "
            "with zero editable H3 cells."
        )
    else:
        actionable = True
        reason = "ready"
        notice = None

    return {
        "human_intervention": True,
        "actionable": actionable,
        "reason": reason,
        "notice": notice,
        "fps": float(fps),
        "pixel_shape": [frames, height, width],
        "latent_shape": [latent_t, latent_h, latent_w],
        "release": release,
        "editable_mask": editable_mask,
        "latent_slices": latent_slices,
        "affected_frame_spans": affected_frame_spans,
        "editable_cells": editable_cells,
        "protected_cells": protected_cells,
        "protected_blocked_cells": protected_blocked_cells,
        "patches": patch_records,
    }
