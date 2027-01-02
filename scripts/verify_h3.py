"""First-principles real-GPU verification and showcase runner for MiniMax-H3.

Replaces the legacy silent 0-step probe harness:
- Preserves original source stereo audio by loading MP4 sources directly into lsp.Scene.
- Reuses a single warm hybrid-offloaded H3 runtime & VAE (zero duplicate 9.7 GiB VAE loads).
- Supports real H3 DiT local denoising (--steps > 0) for camera border completion and
  scene-aligned object motion, as well as isolated VAE operator verification (--steps 0).
- Verifies photometric exposure brightening direction (luminance delta > 0 at +1 EV).
- Optional --compare writes separate synchronized side-by-side review MP4s with a single
  primary stereo soundtrack (never baked into model output).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import subprocess
from pathlib import Path
from types import SimpleNamespace

import imageio_ffmpeg
import numpy as np
import torch
from PIL import Image

import lsp
from lsp import community, shot, vision
from lsp.analysis import _camera, _intervals
from lsp.audio import _local
from lsp.contracts import Inputs, h3_model, is_valid_h3_frames
from lsp.control import Redraw, Scene
from lsp.motion import plan_rebound
from lsp.observation import observe_motion
from lsp.quality import (
    DEFAULT_MIN_ACCEPTANCE_STEPS,
    assess_media,
    classify_quality_tier,
    is_sha256_hex,
    probe_streams,
    strobe_amplitude,
    verify_runtime_integrity,
)
from lsp.runtime import Runtime, weights
from lsp.scene import decode, encode
from lsp.shot import read_clip

MODULES = ("scene", "camera", "object", "motion", "appearance", "repair", "memory")
MIN_ACCEPTANCE_STEPS = DEFAULT_MIN_ACCEPTANCE_STEPS

# Preserve module-level aliases backed by the canonical lsp.quality implementation.
_is_sha256_hex = is_sha256_hex
_probe_streams = probe_streams
_strobe_amplitude = strobe_amplitude
_media_quality_gate = assess_media
_check_runtime_integrity = verify_runtime_integrity


def _save_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


def _weights_source_for(model, *, vae=None, runtime=None) -> dict:
    for obj in (
        vae,
        getattr(getattr(runtime, "adapter", None), "pipe", None),
        getattr(getattr(getattr(runtime, "adapter", None), "pipe", None), "vae", None),
    ):
        stamped = getattr(obj, "_lsp_weights_source", None)
        if (
            isinstance(stamped, dict)
            and stamped.get("repo")
            and stamped.get("revision")
        ):
            return dict(stamped)
    if community.community_only():
        return community.community_source()
    return {"repo": model.id, "revision": model.revision}


def _validate_steps_arg(steps: int, *, allow_smoke: bool) -> None:
    if type(steps) is not int or steps < 0 or steps > 50:
        raise ValueError(f"--steps must be an integer in [0, 50], got {steps!r}")
    if 0 < steps < MIN_ACCEPTANCE_STEPS and not allow_smoke:
        raise ValueError(
            f"--steps {steps} is below the {MIN_ACCEPTANCE_STEPS}-step acceptance minimum "
            "(use --steps 0 for VAE isolation, --steps >= 16 for acceptance, or pass --allow-smoke)"
        )


def _make_comparison(source: Path, edited: Path, out: Path) -> Path:
    """Create a separate synchronized side-by-side review MP4 with one stereo audio track."""
    src = _local(source)
    edt = _local(edited)
    out.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    edited_info = _probe_streams(edt)
    source_info = _probe_streams(src)
    edited_video = edited_info.get("video")
    source_video = source_info.get("video")
    if (
        not edited_video
        or not source_video
        or not isinstance(edited_video, dict)
        or not isinstance(source_video, dict)
    ):
        raise ValueError(
            "comparison requires valid video streams in both source and edited clips"
        )

    def _valid_frame_count(value) -> int | None:
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return int(value)
        return None

    edited_frames = _valid_frame_count(edited_video.get("nb_frames"))
    source_frames = _valid_frame_count(source_video.get("nb_frames"))
    video_frames = (
        min(edited_frames, source_frames)
        if edited_frames is not None and source_frames is not None
        else None
    )

    fps = 24.0
    for candidate in (edited_video.get("fps"), source_video.get("fps")):
        if (
            isinstance(candidate, (int, float))
            and not isinstance(candidate, bool)
            and math.isfinite(candidate)
            and candidate > 0
        ):
            fps = float(candidate)
            break

    input_flags = [
        "-protocol_whitelist",
        "file",
        "-f",
        "mov",
        "-enable_drefs",
        "0",
    ]
    audio_input = (
        "1:a:0"
        if edited_info.get("has_audio")
        else "0:a:0"
        if source_info.get("has_audio")
        else None
    )
    filter_parts = [
        "[0:v]setpts=PTS-STARTPTS[v0]",
        "[1:v]setpts=PTS-STARTPTS[v1]",
        "[v0][v1]hstack=inputs=2:shortest=1[v]",
    ]
    if audio_input is not None:
        if video_frames is not None:
            target_duration = video_frames / fps
            filter_parts.append(
                f"[{audio_input}]asetpts=PTS-STARTPTS,atrim=0:{target_duration:.6f}[a]"
            )
        else:
            filter_parts.append(f"[{audio_input}]asetpts=PTS-STARTPTS[a]")
    cmd = [
        ffmpeg,
        "-y",
        "-v",
        "error",
        "-nostdin",
        "-xerror",
        *input_flags,
        "-i",
        str(src),
        *input_flags,
        "-i",
        str(edt),
        "-filter_complex",
        ";".join(filter_parts),
        "-map",
        "[v]",
    ]
    if video_frames is not None:
        cmd += ["-frames:v", str(video_frames)]
    if audio_input is not None:
        cmd += ["-map", "[a]", "-c:a", "aac", "-b:a", "192k"]
    else:
        cmd += ["-an"]
    if video_frames is None:
        cmd += ["-shortest"]
    cmd += [
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "18",
        "-movflags",
        "+faststart",
        str(out),
    ]
    subprocess.run(cmd, check=True, timeout=180)
    return out


def _ensure_vae_cuda(vae):
    ensure = getattr(vae, "_lsp_ensure_onloaded", None)
    if callable(ensure):
        ensure()
    if (
        vae.dtype != torch.float32
        or getattr(vae.config, "decoder_num_layers", None) != 36
    ):
        raise ValueError("expected the frozen H3 FP32 Video VAE")
    return vae


def _scene_check(scene, folder: Path) -> dict:
    analysis = scene.analysis
    tracks = {}
    for name, track in analysis.tracks.items():
        tracks[name] = {
            **track.describe(),
            "centers": track.centers,
            "visible": track.visible,
            "lost": track.lost,
            "foreground_pixels": (track.matte >= 0.5).sum((1, 2)).tolist(),
        }
    order = analysis.occlusions if len(tracks) > 1 else None
    pairs = [] if order is None else sorted({pair for frame in order for pair in frame})
    overlap = [
        {
            "front": pair[0],
            "back": pair[1],
            "intervals": _intervals([pair in frame for frame in order]),
        }
        for pair in pairs
    ]
    _save_json(folder / "tracks.json", {"tracks": tracks, "occlusions": overlap})
    depth = analysis.depth
    limits = [float(depth.min()), float(depth.max())]
    return {
        "checks_met": bool(
            limits[1] > limits[0] and all(t["visible"] for t in tracks.values())
        ),
        "sam2_revision": vision.SAM2_REVISION,
        "depth_revision": vision.DEPTH_REVISION,
        "relative_disparity_range": limits,
        "cuts": analysis.cuts,
        "visible": tracks["lead"]["visible"],
        "lost": tracks["lead"]["lost"],
        "leaked": tracks["lead"]["leaked"],
        "trusted": tracks["lead"]["trusted"],
        "occlusions": overlap,
    }


def _along_track_path(
    xy: np.ndarray, *, advance_scale: float = 1.45, margin: float = 0.08
):
    """Build a physically grounded acceleration path staying strictly on the observed track line."""
    n = len(xy)
    start = xy[0]
    end = xy[-1]
    delta = end - start
    if float(np.linalg.norm(delta)) < 0.05:
        raise ValueError(
            "observed subject has too little travel for along-track acceleration"
        )
    # Smoothly advance further along the same line of travel while staying inside frame margins.
    target_end = start + delta * advance_scale
    for axis in (0, 1):
        lo, hi = margin, 1.0 - margin
        if target_end[axis] < lo and delta[axis] < 0:
            scale = (lo - start[axis]) / delta[axis]
            target_end = start + delta * max(1.05, scale)
        elif target_end[axis] > hi and delta[axis] > 0:
            scale = (hi - start[axis]) / delta[axis]
            target_end = start + delta * max(1.05, scale)
    u = np.linspace(0.0, 1.0, n)
    # Ease-in acceleration along the exact observed curve tangent.
    s = 0.7 * u + 0.3 * (u**2)
    pts = start[None, :] + s[:, None] * (target_end - start)[None, :]
    pts = np.clip(pts, margin, 1.0 - margin)
    return tuple((float(u[i]), float(pts[i, 0]), float(pts[i, 1])) for i in range(n))


def _along_track_goal(path) -> lsp.MotionGoal:
    """Build a MotionGoal aligned with the dominant travel axis of an along-track path."""
    dx = path[-1][1] - path[0][1]
    dy = path[-1][2] - path[0][2]
    if abs(dx) >= abs(dy):
        direction = "right" if dx >= 0 else "left"
        return lsp.MotionGoal(min_span_x=max(0.05, abs(dx) * 0.75), direction=direction)
    direction = "down" if dy >= 0 else "up"
    return lsp.MotionGoal(min_span_y=max(0.05, abs(dy) * 0.75), direction=direction)


def _check_border_outpaint(output: np.ndarray, dx: int) -> dict:
    """Verify synthesized pan border is textured, continuous, and not edge-clamped streaks."""
    arr = np.asarray(output)
    if (
        arr.ndim != 3
        or arr.shape[2] != 3
        or arr.shape[0] < 2
        or arr.shape[1] < 4
        or arr.dtype != np.uint8
    ):
        raise ValueError("expected uint8 HWC RGB frame with H >= 2 and W >= 4")
    h, w, _ = arr.shape
    if isinstance(dx, bool) or not isinstance(dx, (int, np.integer)):
        raise TypeError(f"expected integer pixel shift dx, got {dx!r}")
    dx = int(dx)
    if abs(dx) < 2 or abs(dx) > w - 2:
        raise ValueError(f"expected pixel shift with 2 <= |dx| <= {w - 2}, got {dx}")

    luma = (
        0.2126 * arr[..., 0].astype(np.float32)
        + 0.7152 * arr[..., 1].astype(np.float32)
        + 0.0722 * arr[..., 2].astype(np.float32)
    )
    row_means = luma.mean(axis=1)
    active_rows = row_means >= 8.0
    if int(active_rows.sum()) < 2:
        active_rows = np.ones(h, dtype=bool)
    active_pairs = active_rows[:-1] & active_rows[1:]
    if not active_pairs.any():
        active_rows = np.ones(h, dtype=bool)
        active_pairs = np.ones(h - 1, dtype=bool)

    if dx > 0:
        border_slice = slice(0, dx)
        seam_col = dx
        int_lo = dx + 16
        int_hi = min(w, dx + 144)
        if int_hi - int_lo < 2:
            int_lo, int_hi = dx, w
    else:
        seam_col = w + dx
        border_slice = slice(seam_col, w)
        int_hi = seam_col - 16
        int_lo = max(0, seam_col - 144)
        if int_hi - int_lo < 2:
            int_lo, int_hi = 0, seam_col
    interior_slice = slice(int_lo, int_hi)

    border_active = luma[active_rows, border_slice]
    border_mean = float(border_active.mean())
    border_std = float(border_active.std())
    seam_mae = float(
        np.abs(
            arr[active_rows, seam_col - 1].astype(np.int16)
            - arr[active_rows, seam_col].astype(np.int16)
        ).mean()
    )

    gx_border = float(np.abs(border_active[:, 1:] - border_active[:, :-1]).mean())
    gy_border = float(
        np.abs(luma[1:, border_slice] - luma[:-1, border_slice])[active_pairs].mean()
    )
    interior_active = luma[active_rows, interior_slice]
    gx_int = float(np.abs(interior_active[:, 1:] - interior_active[:, :-1]).mean())
    gy_int = float(
        np.abs(luma[1:, interior_slice] - luma[:-1, interior_slice])[
            active_pairs
        ].mean()
    )

    border_anisotropy = gy_border / max(gx_border, 1e-3)
    interior_anisotropy = gy_int / max(gx_int, 1e-3)
    gx_ratio = gx_border / max(gx_int, 1e-3)

    anisotropy_ok = border_anisotropy <= max(3.5, interior_anisotropy * 2.5)
    gx_ok = gx_ratio >= 0.35
    border_ok = (
        8.0 <= border_mean <= 247.0
        and border_std >= 4.0
        and seam_mae < 60.0
        and anisotropy_ok
        and gx_ok
    )
    return {
        "border_luma_mean": round(border_mean, 3),
        "border_luma_std": round(border_std, 3),
        "border_seam_mae": round(seam_mae, 3),
        "border_gx": round(gx_border, 3),
        "border_gy": round(gy_border, 3),
        "interior_gx": round(gx_int, 3),
        "interior_gy": round(gy_int, 3),
        "border_anisotropy": round(border_anisotropy, 3),
        "interior_anisotropy": round(interior_anisotropy, 3),
        "border_gx_ratio": round(gx_ratio, 3),
        "border_ok": bool(border_ok),
    }


def _camera_check(
    scene, folder: Path, get_runtime, get_vae, *, steps: int, prompt: str
) -> dict:
    size = scene.size
    frame_count = len(scene.frames)
    view = scene.camera.pan(dx=0.08 * scene.camera.time)
    points = [(x, y) for y in (0.25, 0.75) for x in (1 / 6, 0.5, 5 / 6)]
    planned = np.stack(
        [view.project([p] * frame_count)[0].numpy() for p in points], axis=1
    )
    _save_json(
        folder / "plan.json", {"landmarks": points, "projected": planned.tolist()}
    )
    kwargs = {"camera": view, "vae": get_vae()}
    if steps > 0:
        kwargs["redraw"] = Redraw(
            prompt=prompt,
            strength=1.0,
            steps=steps,
        )
        kwargs["runtime"] = get_runtime()
        kwargs["max_steps"] = steps
    result = scene.render(**kwargs)
    media = result.save(folder / "render")
    _, decoded, _ = read_clip(media, size, frames=frame_count)
    sample_frames = sorted(
        {0, frame_count // 4, frame_count // 2, (3 * frame_count) // 4, frame_count - 1}
    )
    checks = []
    for frame in sample_frames:
        source, output = scene.frames[frame], np.asarray(decoded[frame])
        observed = []
        for x, y in points:
            cx, cy = round(x * size[0]), round(y * size[1])
            crop_h, crop_w = min(192, cy, size[1] - cy), min(224, cx, size[0] - cx)
            crops = np.stack(
                [
                    f[cy - crop_h : cy + crop_h, cx - crop_w : cx + crop_w]
                    for f in (source, output)
                ]
            )
            observed.append(_camera(crops, (), ())[1] * (2 * crop_w, 2 * crop_h))
        shift = np.asarray(observed)
        expected = (planned[frame] - points) * size
        errors = np.linalg.norm(shift - expected, axis=1)
        dx = round(float(expected[0, 0]))
        retained = np.abs(
            source[:, : size[0] - dx].astype(np.int16) - output[:, dx:]
        ).mean()
        row = {
            "frame": frame,
            "expected_dx": float(expected[0, 0]),
            "shifts_px": shift.tolist(),
            "within_8px": int((errors <= 8).sum()),
            "retained_mae": float(retained),
            "border_width_px": abs(dx),
            "border_ok": True,
        }
        if abs(dx) >= 8:
            row.update(_check_border_outpaint(output, dx))
        checks.append(row)
    integrity = _check_runtime_integrity(result, steps=steps)
    return {
        "checks_met": bool(
            integrity["passed"]
            and all(
                row["within_8px"] >= 4
                and row["retained_mae"] < 25.5
                and (steps == 0 or row["border_ok"])
                for row in checks
            )
        ),
        "steps": steps,
        "integrity": integrity,
        "audio_source": result.metrics.get("audio_source"),
        "streams": _probe_streams(media),
        "landmark_patches": checks,
        "missing_pixels": result.metrics.get("missing_pixels"),
    }


def _motion_check(
    scene,
    lead,
    folder: Path,
    get_runtime,
    get_vae,
    *,
    rebound: bool,
    path_mode: str,
    contact: int | None,
    steps: int,
    prompt: str,
    tracker=None,
    device: str = "cuda",
) -> dict:
    size = scene.size
    spans = lead.track.trusted if lead.track.leaked else lead.track.visible
    first, stop = max(spans, key=lambda span: span[1] - span[0])
    lead.during(first, stop)
    n = stop - first
    if n < 24:
        raise ValueError("need at least one second of continuously tracked motion")
    xy = np.asarray(lead.centers)
    columns = (lead.matte >= 0.5).any(axis=1)
    left = max(0.12, float((xy[:, 0] - columns.argmax(1) / size[0]).max()) + 0.02)
    right = min(
        0.88, float((xy[:, 0] + columns[:, ::-1].argmax(1) / size[0]).min()) - 0.02
    )
    tick = None
    if rebound:
        tick = (contact - first) if contact is not None else round(0.6 * (n - 1))
        end = right if right - xy[0, 0] >= xy[0, 0] - left else left
        wall = (end, float(xy[0, 1]))
        path = plan_rebound(
            lead.centers[0], wall, contact_frame=tick, frames=n, restitution=0.75
        )
        direction = "right" if end > xy[0, 0] else "left"
        goal = lsp.MotionGoal(min_span_x=0.30, direction=direction)
        targets = (0, tick, n - 1)
    elif path_mode == "along-track":
        path = _along_track_path(xy)
        goal = _along_track_goal(path)
        targets = (0, n // 2, n - 1)
    else:
        direction = "left" if xy[-1, 0] >= xy[0, 0] else "right"
        a, b = (right, left) if direction == "left" else (left, right)
        path = tuple(
            (i / (n - 1), float(x), float(xy[i, 1]))
            for i, x in enumerate(np.linspace(a, b, n))
        )
        goal = lsp.MotionGoal.crossing(direction)
        targets = (0, n // 2, n - 1)

    goal = goal.model_copy(
        update={
            "targets": tuple(
                lsp.PathTarget(frame=first + i, xy=path[i][1:], tolerance_px=36)
                for i in targets
            )
        }
    )
    lead.move(path).require(goal)
    plan = scene.plan()["lead"]
    _save_json(
        folder / "plan.json",
        {
            "frames": [first, stop],
            "path_mode": "rebound" if rebound else path_mode,
            "original": lead.centers,
            "target": plan.path,
            "goal": goal.model_dump(mode="json"),
            "rebound_frame": first + tick if rebound else None,
        },
    )
    kwargs = {"vae": get_vae()}
    if steps > 0:
        kwargs["redraw"] = Redraw(
            prompt=prompt,
            strength=0.60,
            steps=steps,
        )
        kwargs["runtime"] = get_runtime()
        kwargs["max_steps"] = steps
    result = scene.render(**kwargs)
    media = result.save(folder / "render")
    measured = observe_motion(
        scene.frames,
        folder / "render",
        subject="lead",
        tracker=tracker,
        device=device,
    )
    _save_json(folder / "observed.json", measured)
    evaluation = measured["evaluation"]
    integrity = _check_runtime_integrity(result, steps=steps)
    report = {
        "checks_met": bool(evaluation["passed"] and integrity["passed"]),
        "steps": steps,
        "integrity": integrity,
        "path_mode": "rebound" if rebound else path_mode,
        "audio_source": result.metrics.get("audio_source"),
        "streams": _probe_streams(media),
        "planned": measured["plan"],
        "measured": evaluation,
    }
    if measured["complete"]:
        actual = np.asarray(measured["observed"])
        report["max_original_separation_px"] = float(
            np.linalg.norm((actual - xy) * size, axis=1).max()
        )
        if rebound:
            axis = actual[:, 0] * (1 if direction == "right" else -1)
            report["turn_error_frames"] = int(axis.argmax()) - tick
            report["return_widths"] = float(axis[tick] - axis[-1])
            report["checks_met"] &= (
                abs(report["turn_error_frames"]) <= 3
                and report["return_widths"] >= 0.10
            )
        elif path_mode == "crossing":
            report["checks_met"] &= (
                report["max_original_separation_px"] >= 0.25 * size[0]
            )
        else:
            report["checks_met"] &= report["max_original_separation_px"] >= 40.0
    else:
        report["checks_met"] = False
    return report


def _appearance_check(scene, lead, folder: Path, vae) -> dict:
    if lead.track.leaked:
        lead.during_trusted()
    size = scene.size
    frame_count = len(scene.frames)
    model = h3_model(frames=frame_count)
    frames = [Image.fromarray(frame) for frame in scene.frames]
    baseline = decode(vae, encode(vae, model, frames))
    result = scene.render(grade={"mask": lead, "exposure": 1.0}, vae=vae)
    media = result.save(folder / "render")
    _, saved, _ = read_clip(media, size, frames=frame_count)
    sums = np.zeros(2)
    counts = np.zeros(2)
    luma_before = 0.0
    luma_after = 0.0
    for ref, new, matte in zip(
        baseline[lead.first : lead.stop],
        saved[lead.first : lead.stop],
        lead.matte,
        strict=True,
    ):
        ref_f = np.asarray(ref, dtype=np.float32)
        new_f = np.asarray(new, dtype=np.float32)
        delta = np.abs(new_f - ref_f).mean(2)
        mask = matte >= 0.5
        for i, area in enumerate((mask, ~mask)):
            sums[i] += delta[area].sum()
            counts[i] += area.sum()
        if mask.any():
            luma_before += float(ref_f[mask].mean(1).sum())
            luma_after += float(new_f[mask].mean(1).sum())
    if not counts.all():
        raise ValueError("need both tracked and unselected pixels")
    inside, outside = (sums / counts).tolist()
    luma_delta = (luma_after - luma_before) / float(counts[0])
    integrity = _check_runtime_integrity(result, steps=0)
    return {
        "checks_met": bool(
            integrity["passed"]
            and inside > max(5, 2 * outside)
            and outside < 12
            and luma_delta > 5.0
        ),
        "integrity": integrity,
        "inside_mae": inside,
        "outside_mae": outside,
        "inside_luma_delta": luma_delta,
        "audio_source": result.metrics.get("audio_source"),
        "streams": _probe_streams(media),
        "reference": "unedited VAE reconstruction",
        "stage": result.metrics["grade"]["stage"],
    }


def _repair_check(scene, lead, folder: Path, vae) -> dict:
    if lead.track.leaked:
        lead.during_trusted()
    full_mask = np.zeros(scene.frames.shape[:3], dtype=bool)
    full_mask[lead.first : lead.stop] = lead.matte >= 0.5
    frame = int(full_mask.sum((1, 2)).argmax())
    mask = np.zeros_like(full_mask)
    mask[frame] = full_mask[frame]
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    result = scene.render(feedback=mask, vae=vae)
    media = result.save(folder / "render")
    peak_mib = (
        round(torch.cuda.max_memory_allocated() / 2**20, 1)
        if torch.cuda.is_available()
        else 0.0
    )
    info = result.metrics["feedback"]
    error = np.asarray(result.frames[frame], dtype=float) - scene.frames[frame]
    mse = float(np.square(error[mask[frame]] / 255).mean())
    integrity = _check_runtime_integrity(result, steps=0)
    return {
        "checks_met": bool(
            integrity["passed"] and info["applied"] and mse < info["before_mse"]
        ),
        "integrity": integrity,
        "frame": frame,
        "decoded_mse": mse,
        "peak_mib": peak_mib,
        "audio_source": result.metrics.get("audio_source"),
        "streams": _probe_streams(media),
        "feedback": info,
        "encoder": result.metrics["encoder"],
    }


def _memory_check(scene, lead, folder: Path, vae) -> dict:
    from lsp.memory import SceneMemory, SubjectView

    if lead.track.leaked:
        lead.during_trusted()
    model = h3_model(frames=len(scene.frames))
    parts = SimpleNamespace(components={"vae": vae})
    before = weights(parts)
    frames = [Image.fromarray(f) for f in scene.frames]
    sample = encode(vae, model, frames)
    mem = SceneMemory()
    selection = Inputs(
        prompt="lead",
        target_region=lead._box(),
        resolution=f"{scene.size[0]}x{scene.size[1]}",
    )
    spans = lead.track.trusted if lead.track.leaked else lead.track.visible
    view = SubjectView(selection, tuple(spans))
    mem.remember("lead", sample, view)
    match = mem.match("lead", sample, {"lead": view})
    after = weights(parts)
    if after != before:
        raise RuntimeError("memory check changed frozen VAE weights")
    return {
        "checks_met": bool(match.candidate == "lead" and match.reason is None),
        "vae_sha256": before,
        "weights_before": before,
        "weights_after": after,
        "matched_name": match.candidate,
        "matched_score": float(match.scores[0][1]) if match.scores else 0.0,
    }


def main(
    argv=None, *, runtime=None, vae=None, tracker=None, depth_estimator=None
) -> dict:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Source MP4 clip")
    parser.add_argument(
        "--box",
        type=float,
        nargs=4,
        action="append",
        required=True,
        help="First-frame xyxy, normalized [0,1] or pixels. Repeat for occluders.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--only", type=str.lower, nargs="+", choices=MODULES, default=MODULES
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=16,
        help="H3 DiT denoising steps for camera/object/motion (0 = VAE-only isolation, >= 16 for acceptance)",
    )
    parser.add_argument(
        "--allow-smoke",
        action="store_true",
        help="Explicitly allow under-sampled 1..15 step smoke runs (not valid for acceptance)",
    )
    parser.add_argument(
        "--path-mode",
        choices=("along-track", "crossing"),
        default="along-track",
        help="Motion route strategy for object edit",
    )
    parser.add_argument(
        "--prompt",
        default="Natural cinema shot with coherent lighting, contact shadows, and continuous scenery.",
        help="Denoising prompt when --steps > 0",
    )
    parser.add_argument("--contact-frame", type=int)
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Write separate side-by-side Original|Edited review MP4s under review/compare.mp4",
    )
    args = parser.parse_args(argv)
    _validate_steps_arg(args.steps, allow_smoke=args.allow_smoke)

    source_streams = _probe_streams(args.source)
    source_has_audio = bool(source_streams["has_audio"])
    _, probe_images, source_info = read_clip(args.source)
    frame_count = len(probe_images)
    size = probe_images[0].size
    del probe_images
    if not is_valid_h3_frames(frame_count):
        raise ValueError(
            f"source frame count {frame_count} is not on the H3 17*n+5 grid"
        )
    model = h3_model(frames=frame_count)
    boxes = {
        "lead" if i == 0 else f"other-{i}": np.asarray(box)
        * ((*size, *size) if max(box) <= 1 else 1)
        for i, box in enumerate(args.box)
    }

    def get_runtime():
        nonlocal runtime, vae
        if runtime is None:
            runtime = Runtime.local(
                model.id, model.revision, int8_offload=True, frames=frame_count
            )
            pipe = runtime.adapter.load()
            if vae is None:
                vae = pipe.vae
        return runtime

    def get_vae():
        nonlocal vae
        if vae is None:
            if args.steps > 0:
                vae = get_runtime().adapter.load().vae
            else:
                vae = shot.load_vae()
        return _ensure_vae_cuda(vae)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    matte = None
    summary = {}
    for name in dict.fromkeys(args.only):
        folder = args.output / name
        folder.mkdir(parents=True, exist_ok=False)
        report = {
            "module": name,
            "visual_review": "pending",
            "source_sha256": source_info["sha256"],
            "size": list(size),
            "frames": frame_count,
            "fps": 24,
        }
        scene = None
        try:
            if runtime is None and vae is None and not torch.cuda.is_available():
                raise RuntimeError("verification requires a CUDA GPU")
            subjects = (
                {}
                if name == "camera"
                else {"lead": matte if matte is not None else boxes["lead"]}
            )
            if name == "scene":
                subjects = boxes
            depth_arg = (
                depth_estimator
                if (name == "scene" and depth_estimator is not None)
                else (name == "scene")
            )
            # Pass the MP4 Path directly so Scene preserves source stereo audio!
            scene = Scene(
                args.source,
                subjects=subjects,
                depth=depth_arg,
                tracker=tracker,
                device=device,
            )
            if subjects:
                matte = scene.find("lead").track.matte
            if name == "scene":
                report.update(_scene_check(scene, folder))
            elif name == "camera":
                report.update(
                    _camera_check(
                        scene,
                        folder,
                        get_runtime,
                        get_vae,
                        steps=args.steps,
                        prompt=args.prompt,
                    )
                )
            elif name in ("object", "motion"):
                report.update(
                    _motion_check(
                        scene,
                        scene.find("lead"),
                        folder,
                        get_runtime,
                        get_vae,
                        rebound=name == "motion",
                        path_mode=args.path_mode,
                        contact=args.contact_frame,
                        steps=args.steps,
                        prompt=args.prompt,
                        tracker=tracker,
                        device=device,
                    )
                )
            elif name == "appearance":
                report.update(
                    _appearance_check(scene, scene.find("lead"), folder, get_vae())
                )
            elif name == "repair":
                report.update(
                    _repair_check(scene, scene.find("lead"), folder, get_vae())
                )
            else:
                report.update(
                    _memory_check(scene, scene.find("lead"), folder, get_vae())
                )
            if name != "scene":
                report["weights_source"] = _weights_source_for(
                    model, vae=vae, runtime=runtime
                )
            render_mp4 = folder / "render" / "video.mp4"
            if render_mp4.is_file():
                expect_audio = bool(
                    source_has_audio or report.get("audio_source") == "generated"
                )
                quality = _media_quality_gate(
                    render_mp4,
                    expected_frames=frame_count,
                    expected_size=size,
                    expect_audio=expect_audio,
                )
                report["quality"] = quality
                if not quality["passed"]:
                    report["checks_met"] = False
                eff_steps = args.steps if name in ("camera", "object", "motion") else 0
                pinned_sources = (
                    {"repo": model.id, "revision": model.revision},
                    community.community_source(),
                )
                weights_source_verified = report.get("weights_source") in pinned_sources
                tier_info = classify_quality_tier(
                    steps=eff_steps,
                    size=size,
                    quality_passed=bool(quality["passed"]),
                    integrity_passed=bool(
                        report.get("integrity", {}).get("passed", False)
                    ),
                    checks_met=bool(report.get("checks_met", False)),
                    weights_source_verified=weights_source_verified,
                )
                report["quality_tier"] = tier_info["tier"]
                report["acceptance_ready"] = tier_info["acceptance_ready"]
                report["acceptance_reasons"] = tier_info["reasons"]
            if args.compare and render_mp4.is_file():
                cmp_mp4 = _make_comparison(
                    args.source, render_mp4, folder / "review" / "compare.mp4"
                )
                report["comparison_video"] = cmp_mp4.relative_to(folder).as_posix()
            report["status"] = "measured" if report["checks_met"] else "failed"
        except Exception as exc:  # noqa: BLE001 - isolate each module check.
            report.update(
                status="failed", error=type(exc).__name__, detail=str(exc)[:800]
            )
        finally:
            del scene
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        _save_json(folder / "check.json", report)
        summary[name] = report["status"]
        print(
            json.dumps(
                {
                    "module": name,
                    "status": report["status"],
                    "audio_source": report.get("audio_source"),
                    "detail": report.get("detail"),
                }
            ),
            flush=True,
        )
    return summary


if __name__ == "__main__":
    raise SystemExit(int("failed" in main().values()))
