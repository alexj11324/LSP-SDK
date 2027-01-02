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
import itertools
import json
import math
import subprocess
from pathlib import Path
from types import SimpleNamespace

import imageio_ffmpeg
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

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
_DEFAULT_PROMPTS = {
    "camera": (
        "Natural cinema shot with coherent lighting, continuous scenery, and "
        "uninterrupted background geometry."
    ),
    "object": (
        "Clean continuous surface with unbroken background markings and geometry in "
        "the vacated area, and a natural directional contact shadow matching the "
        "scene lighting beneath the moved subject."
    ),
    "motion": (
        "Clean continuous surface with unbroken background markings and geometry in "
        "the vacated area, and a natural directional contact shadow matching the "
        "scene lighting beneath the moved subject."
    ),
}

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


def _write_preview_grid(
    frames,
    out_path: Path,
    *,
    matte=None,
    original_path=None,
    target_path=None,
    frame_offset: int = 0,
) -> Path:
    """Write a 2x2 diagnostic contact sheet to disk without mutating source frames."""
    n = len(frames)
    if n < 1:
        raise ValueError("preview grid requires at least one frame")
    if matte is not None and len(matte) != n:
        raise ValueError("preview matte length must match frame count")
    indices = [0, n // 3, (2 * n) // 3, n - 1]
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def _to_rgb_array(frame) -> np.ndarray:
        if isinstance(frame, Image.Image):
            return np.asarray(frame.convert("RGB"), dtype=np.uint8).copy()
        arr = np.asarray(frame, dtype=np.uint8)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError("expected HWC RGB frames for preview grid")
        return arr.copy()

    def _extract_xy(seq):
        if seq is None:
            return None
        pts = []
        for item in seq:
            if item is None:
                pts.append(None)
            else:
                pts.append((float(item[-2]), float(item[-1])))
        return pts

    orig_pts = _extract_xy(original_path)
    targ_pts = _extract_xy(target_path)

    sample0 = _to_rgb_array(frames[0])
    h0, w0 = sample0.shape[:2]
    max_tile_w = 672
    if w0 > max_tile_w:
        scale = max_tile_w / float(w0)
        tw = max_tile_w
        th = max(2, round(h0 * scale))
    else:
        tw, th = w0, h0

    tiles = []
    for idx in indices:
        tile_arr = _to_rgb_array(frames[idx])
        if (tile_arr.shape[1], tile_arr.shape[0]) != (tw, th):
            tile_arr = np.asarray(
                Image.fromarray(tile_arr).resize((tw, th), Image.Resampling.BILINEAR),
                dtype=np.uint8,
            ).copy()
        if matte is not None:
            m = np.asarray(matte[idx]) >= 0.5
            if (m.shape[1], m.shape[0]) != (tw, th):
                m = (
                    np.asarray(
                        Image.fromarray(m.astype(np.uint8) * 255).resize(
                            (tw, th), Image.Resampling.NEAREST
                        )
                    )
                    > 127
                )
            if m.any():
                cyan = np.array([0.0, 220.0, 255.0], dtype=np.float32)
                tile_arr[m] = np.clip(
                    0.65 * tile_arr[m].astype(np.float32) + 0.35 * cyan, 0, 255
                ).astype(np.uint8)
                interior = np.zeros_like(m)
                if th >= 3 and tw >= 3:
                    interior[1:-1, 1:-1] = (
                        m[1:-1, 1:-1]
                        & m[:-2, 1:-1]
                        & m[2:, 1:-1]
                        & m[1:-1, :-2]
                        & m[1:-1, 2:]
                    )
                edge = m & ~interior
                tile_arr[edge] = (0, 255, 255)
        tile_img = Image.fromarray(tile_arr)
        draw = ImageDraw.Draw(tile_img)

        def _draw_track(pts, color, *, _draw=draw, _idx=idx):
            if not pts:
                return
            px_pts = [(p[0] * tw, p[1] * th) if p is not None else None for p in pts]
            for a, b in itertools.pairwise(px_pts):
                if a is not None and b is not None:
                    _draw.line((a, b), fill=color, width=3)
            if _idx < len(px_pts) and px_pts[_idx] is not None:
                cx, cy = px_pts[_idx]
                r = 5
                _draw.ellipse(
                    (cx - r, cy - r, cx + r, cy + r),
                    fill=color,
                    outline=(0, 0, 0),
                    width=2,
                )

        _draw_track(orig_pts, (40, 230, 80))
        _draw_track(targ_pts, (255, 230, 40))

        label = f"f{frame_offset + idx}"
        box_w = 12 + len(label) * 7
        draw.rectangle((4, 4, 4 + box_w, 22), fill=(0, 0, 0))
        draw.text((8, 7), label, fill=(255, 255, 255))
        tiles.append(tile_img)

    grid = Image.new("RGB", (tw * 2, th * 2))
    grid.paste(tiles[0], (0, 0))
    grid.paste(tiles[1], (tw, 0))
    grid.paste(tiles[2], (0, th))
    grid.paste(tiles[3], (tw, th))
    grid.save(out_path)
    return out_path


def _scene_check(scene, folder: Path) -> dict:
    analysis = scene.analysis
    lead_track = analysis.tracks.get("lead")
    preview_path = _write_preview_grid(
        scene.frames,
        folder / "review" / "preview.png",
        matte=lead_track.matte if lead_track is not None else None,
        original_path=lead_track.centers if lead_track is not None else None,
    )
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
        "preview_image": preview_path.relative_to(folder).as_posix(),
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


def _min_along_track_sep_px(size: tuple[int, int]) -> float:
    return max(12.0, 40.0 * (size[0] / 1344.0))


def _along_track_path(xy: np.ndarray, *, max_lead: float = 0.22):
    """Build a curved-lane time-lead path lying strictly on the observed polyline."""
    arr = np.asarray(xy, dtype=np.float64)
    if (
        arr.ndim != 2
        or arr.shape[1] != 2
        or arr.shape[0] < 2
        or not np.isfinite(arr).all()
    ):
        raise ValueError("expected finite (N, 2) track coordinates with N >= 2")
    if (
        type(max_lead) not in (int, float)
        or not math.isfinite(max_lead)
        or not 0.0 < max_lead <= 0.22
    ):
        raise ValueError("max_lead must be a finite number in (0, 0.22]")
    seg_len = np.linalg.norm(np.diff(arr, axis=0), axis=1)
    cum_s = np.concatenate(([0.0], np.cumsum(seg_len)))
    total_arc = float(cum_s[-1])
    if total_arc < 0.05:
        raise ValueError(
            "observed subject has too little travel for along-track acceleration"
        )
    s_norm = cum_s / total_arc
    s_norm[-1] = 1.0
    n = arr.shape[0]
    u = np.linspace(0.0, 1.0, n)
    tau = s_norm + float(max_lead) * np.sin(np.pi * s_norm)
    tau[0] = 0.0
    tau[-1] = 1.0
    xs = np.interp(tau, s_norm, arr[:, 0])
    ys = np.interp(tau, s_norm, arr[:, 1])
    return tuple((float(u[i]), float(xs[i]), float(ys[i])) for i in range(n))


def _along_track_goal(path) -> lsp.MotionGoal:
    """Build a MotionGoal aligned with the dominant travel axis of an along-track path."""
    xs = [p[1] for p in path]
    ys = [p[2] for p in path]
    dx = xs[-1] - xs[0]
    dy = ys[-1] - ys[0]
    if max(abs(dx), abs(dy)) >= 0.05:
        if abs(dx) >= abs(dy):
            direction = "right" if dx >= 0 else "left"
            return lsp.MotionGoal(
                min_span_x=max(0.05, abs(dx) * 0.75), direction=direction
            )
        direction = "down" if dy >= 0 else "up"
        return lsp.MotionGoal(min_span_y=max(0.05, abs(dy) * 0.75), direction=direction)
    span_x = max(xs) - min(xs)
    span_y = max(ys) - min(ys)
    if span_x >= span_y:
        return lsp.MotionGoal(min_span_x=max(1e-3, span_x * 0.75))
    return lsp.MotionGoal(min_span_y=max(1e-3, span_y * 0.75))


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
        "guided_cells": result.metrics.get("guided_cells"),
        "integrity": integrity,
        "audio_source": result.metrics.get("audio_source"),
        "streams": _probe_streams(media),
        "landmark_patches": checks,
        "missing_pixels": result.metrics.get("missing_pixels"),
    }


def _plan_motion(
    scene,
    lead,
    folder: Path,
    *,
    rebound: bool,
    path_mode: str,
    contact: int | None,
) -> dict:
    size = scene.size
    spans = lead.track.trusted if lead.track.leaked else lead.track.visible
    first, stop = max(spans, key=lambda span: span[1] - span[0])
    lead.during(first, stop)
    n = stop - first
    if n < 24:
        raise ValueError("need at least one second of continuously tracked motion")
    xy = np.asarray(lead.centers, dtype=np.float64)
    columns = (lead.matte >= 0.5).any(axis=1)
    left = max(0.12, float((xy[:, 0] - columns.argmax(1) / size[0]).max()) + 0.02)
    right = min(
        0.88, float((xy[:, 0] + columns[:, ::-1].argmax(1) / size[0]).min()) - 0.02
    )
    tick = None
    direction = None
    if rebound:
        tick = (contact - first) if contact is not None else round(0.6 * (n - 1))
        end = right if right - xy[0, 0] >= xy[0, 0] - left else left
        wall = (end, float(xy[0, 1]))
        path = plan_rebound(
            lead.centers[0], wall, contact_frame=tick, frames=n, restitution=0.75
        )
        direction = "right" if end > xy[0, 0] else "left"
        goal = lsp.MotionGoal(min_span_x=0.30, direction=direction)
        targets = tuple(sorted({0, n // 4, n // 2, (3 * n) // 4, tick, n - 1}))
    elif path_mode == "along-track":
        path = _along_track_path(xy)
        planned_xy = np.asarray([(x, y) for _, x, y in path], dtype=np.float64)
        planned_sep_px = float(np.linalg.norm((planned_xy - xy) * size, axis=1).max())
        min_sep_px = _min_along_track_sep_px(size)
        if planned_sep_px < min_sep_px:
            raise ValueError(
                f"planned along-track separation {planned_sep_px:.1f} px is below "
                f"minimum {min_sep_px:.1f} px for {size[0]}x{size[1]}"
            )
        goal = _along_track_goal(path)
        targets = (0, n // 4, n // 2, (3 * n) // 4, n - 1)
    else:
        direction = "left" if xy[-1, 0] >= xy[0, 0] else "right"
        a, b = (right, left) if direction == "left" else (left, right)
        path = tuple(
            (i / (n - 1), float(x), float(xy[i, 1]))
            for i, x in enumerate(np.linspace(a, b, n))
        )
        goal = lsp.MotionGoal.crossing(direction)
        targets = (0, n // 4, n // 2, (3 * n) // 4, n - 1)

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
    preview_path = _write_preview_grid(
        scene.frames[first:stop],
        folder / "review" / "preview.png",
        matte=lead.matte,
        original_path=lead.centers,
        target_path=plan.path,
        frame_offset=first,
    )
    return {
        "plan": plan,
        "first": first,
        "stop": stop,
        "xy": xy,
        "direction": direction,
        "tick": tick,
        "preview_image": preview_path.relative_to(folder).as_posix(),
    }


def _shift_mask_2d(mask: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """Translate a 2D boolean mask by integer pixel offsets without border wrap-around."""
    if dy == 0 and dx == 0:
        return mask
    h, w = mask.shape
    out = np.zeros_like(mask)
    sy0, sy1 = max(0, -dy), min(h, h - dy)
    sx0, sx1 = max(0, -dx), min(w, w - dx)
    if sy0 < sy1 and sx0 < sx1:
        out[sy0 + dy : sy1 + dy, sx0 + dx : sx1 + dx] = mask[sy0:sy1, sx0:sx1]
    return out


def _dilate_mask_2d(mask: np.ndarray, radius: int) -> np.ndarray:
    """Exact O(H*W) square max-dilation via cropped separable 1D cumsum passes."""
    if radius <= 0 or not mask.any():
        return mask.astype(bool, copy=False)
    h, w = mask.shape
    ys = np.flatnonzero(mask.any(axis=1))
    xs = np.flatnonzero(mask.any(axis=0))
    y0 = max(0, int(ys[0]) - radius)
    y1 = min(h, int(ys[-1]) + radius + 1)
    x0 = max(0, int(xs[0]) - radius)
    x1 = min(w, int(xs[-1]) + radius + 1)
    sub = mask[y0:y1, x0:x1]
    sh, sw = sub.shape

    hp = np.zeros((sh, sw + 2 * radius + 1), dtype=np.int32)
    hp[:, radius + 1 : radius + 1 + sw] = sub
    hc = np.cumsum(hp, axis=1)
    h_dil = (hc[:, 2 * radius + 1 :] - hc[:, :sw]) > 0

    vp = np.zeros((sh + 2 * radius + 1, sw), dtype=np.int32)
    vp[radius + 1 : radius + 1 + sh, :] = h_dil
    vc = np.cumsum(vp, axis=0)
    v_dil = (vc[2 * radius + 1 :, :] - vc[:sh, :]) > 0

    out = np.zeros((h, w), dtype=bool)
    out[y0:y1, x0:x1] = v_dil
    return out


def _check_vacated_anomalies(
    source_frames,
    edited_frames,
    original_matte,
    moved_matte,
) -> dict:
    """Detect spurious bright glare plumes and dark blobs in the vacated shadow halo."""
    orig_m = np.asarray(original_matte)
    if (
        orig_m.ndim != 3
        or not orig_m.size
        or not (orig_m.dtype == np.bool_ or np.isfinite(orig_m).all())
    ):
        raise ValueError("expected nonempty finite THW original matte")
    n, h, w = orig_m.shape
    if len(source_frames) != n or len(edited_frames) != n:
        raise ValueError("source and edited frame counts must match matte length")

    if isinstance(moved_matte, (np.ndarray, torch.Tensor)):
        moved_arr = np.asarray(moved_matte)
        if moved_arr.shape != (n, h, w) or not (
            moved_arr.dtype == np.bool_ or np.isfinite(moved_arr).all()
        ):
            raise ValueError("expected aligned finite THW moved matte")
        moved_iter = iter(moved_arr)
    else:
        if hasattr(moved_matte, "__len__") and len(moved_matte) != n:
            raise ValueError("moved matte length must match original matte")
        moved_iter = iter(moved_matte)

    min_px = max(16, round(40 * (h * w) / (1344 * 768)))
    moved_frames = 0
    glare_frames = 0
    dark_frames = 0
    bad_frames = 0
    max_glare_delta = 0.0
    max_glare_pixels = 0
    max_dark_delta = 0.0
    max_dark_pixels = 0

    for i in range(n):
        try:
            moved_plane = np.asarray(next(moved_iter))
        except StopIteration as exc:
            raise ValueError("moved matte length must match original matte") from exc
        if moved_plane.shape != (h, w) or not (
            moved_plane.dtype == np.bool_ or np.isfinite(moved_plane).all()
        ):
            raise ValueError("expected aligned finite HW moved matte per frame")

        src_raw = np.asarray(source_frames[i])
        edt_raw = np.asarray(edited_frames[i])
        for arr in (src_raw, edt_raw):
            if arr.shape != (h, w, 3):
                raise ValueError("expected aligned HWC RGB frames matching matte shape")
            if arr.dtype != np.uint8 and not (
                np.issubdtype(arr.dtype, np.floating)
                and np.isfinite(arr).all()
                and float(arr.min()) >= 0.0
                and float(arr.max()) <= 255.0
            ):
                raise ValueError("expected uint8 or finite [0, 255] HWC RGB frames")

        orig_bool = orig_m[i] >= 0.5
        moved_bool = moved_plane >= 0.5
        if np.array_equal(orig_bool, moved_bool):
            continue
        moved_frames += 1

        orig_dil_36 = _dilate_mask_2d(orig_bool, 36)
        moved_dil_20 = _dilate_mask_2d(moved_bool, 20)
        vacated_ring = orig_dil_36 & ~orig_bool & ~moved_dil_20
        if not vacated_ring.any():
            continue

        orig_dil_56 = _dilate_mask_2d(orig_bool, 56)
        bg_ring = orig_dil_56 & ~orig_dil_36 & ~moved_dil_20
        if not bg_ring.any():
            bg_ring = ~orig_dil_36 & ~moved_dil_20
        if not bg_ring.any():
            bg_ring = ~orig_bool & ~moved_bool

        src_f = src_raw.astype(np.float32)
        edt_f = edt_raw.astype(np.float32)
        orig_luma = (
            0.2126 * src_f[..., 0] + 0.7152 * src_f[..., 1] + 0.0722 * src_f[..., 2]
        )
        edit_luma = (
            0.2126 * edt_f[..., 0] + 0.7152 * edt_f[..., 1] + 0.0722 * edt_f[..., 2]
        )
        bg_samples = orig_luma[bg_ring] if bg_ring.any() else orig_luma.ravel()
        bg_p10, bg_p90 = np.percentile(bg_samples, (10.0, 90.0))

        delta = edit_luma - orig_luma
        glare = (
            vacated_ring
            & (delta > 70.0)
            & (edit_luma > 130.0)
            & (edit_luma > bg_p90 + 40.0)
        )
        dark = (
            vacated_ring
            & (delta < -70.0)
            & (edit_luma < 50.0)
            & (edit_luma < bg_p10 - 35.0)
        )
        glare_px = int(glare.sum())
        dark_px = int(dark.sum())
        frame_bad = False
        if glare_px > 0:
            max_glare_pixels = max(max_glare_pixels, glare_px)
            max_glare_delta = max(max_glare_delta, float(delta[glare].max()))
            if glare_px >= min_px:
                glare_frames += 1
                frame_bad = True
        if dark_px > 0:
            max_dark_pixels = max(max_dark_pixels, dark_px)
            max_dark_delta = max(max_dark_delta, float((-delta[dark]).max()))
            if dark_px >= min_px:
                dark_frames += 1
                frame_bad = True
        if frame_bad:
            bad_frames += 1

    if next(moved_iter, None) is not None:
        raise ValueError("moved matte length must match original matte")

    max_bad_frames = (
        max(3, min(14, int(0.12 * moved_frames))) if moved_frames > 0 else 0
    )
    vacated_ok = True if moved_frames == 0 else bool(bad_frames <= max_bad_frames)
    return {
        "vacated_glare_frames": glare_frames,
        "vacated_glare_max_delta": round(max_glare_delta, 3),
        "vacated_glare_max_pixels": max_glare_pixels,
        "vacated_dark_frames": dark_frames,
        "vacated_dark_max_delta": round(max_dark_delta, 3),
        "vacated_dark_max_pixels": max_dark_pixels,
        "vacated_moved_frames": moved_frames,
        "vacated_min_pixels": min_px,
        "vacated_max_bad_frames": max_bad_frames,
        "vacated_ok": vacated_ok,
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
    planned = _plan_motion(
        scene,
        lead,
        folder,
        rebound=rebound,
        path_mode=path_mode,
        contact=contact,
    )
    plan = planned["plan"]
    xy = planned["xy"]
    direction = planned["direction"]
    tick = planned["tick"]
    shadow_halo = 1
    redraw_strength = 0.65
    kwargs = {"vae": get_vae()}
    if steps > 0:
        kwargs["redraw"] = Redraw(
            prompt=prompt,
            strength=redraw_strength,
            steps=steps,
            shadow_halo=shadow_halo,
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
    redraw_meta = result.metrics.get("redraw")
    effective_halo = (
        redraw_meta["shadow_halo"]
        if isinstance(redraw_meta, dict) and "shadow_halo" in redraw_meta
        else (shadow_halo if steps > 0 else 0)
    )
    effective_halo_strength = (
        redraw_meta["halo_strength"]
        if isinstance(redraw_meta, dict) and "halo_strength" in redraw_meta
        else (
            min(float(redraw_strength), 0.65)
            if steps > 0 and effective_halo > 0
            else None
        )
    )
    report = {
        "checks_met": bool(evaluation["passed"] and integrity["passed"]),
        "preview_image": planned["preview_image"],
        "steps": steps,
        "shadow_halo": effective_halo,
        "halo_strength": effective_halo_strength,
        "guided_cells": result.metrics.get("guided_cells"),
        "integrity": integrity,
        "path_mode": "rebound" if rebound else path_mode,
        "audio_source": result.metrics.get("audio_source"),
        "streams": _probe_streams(media),
        "planned": measured["plan"],
        "measured": evaluation,
    }
    first, stop = planned["first"], planned["stop"]
    decoded_edit = None
    edited_window = None
    if Path(media).is_file():
        _, decoded_edit, _ = read_clip(media, size, frames=len(scene.frames))
        edited_window = decoded_edit[first:stop]
    else:
        raw_frames = getattr(result, "frames", None)
        if raw_frames is not None and len(raw_frames) >= stop:
            edited_window = raw_frames[first:stop]
    if edited_window is not None:
        target_xy = (
            np.asarray(measured["observed"], dtype=np.float64)
            if measured["complete"]
            else np.asarray([(x, y) for _, x, y in plan.path], dtype=np.float64)
        )
        moved_iter = (
            _shift_mask_2d(
                lead.matte[i] >= 0.5,
                round((target_xy[i, 1] - xy[i, 1]) * size[1]),
                round((target_xy[i, 0] - xy[i, 0]) * size[0]),
            )
            for i in range(stop - first)
        )
        anomalies = _check_vacated_anomalies(
            scene.frames[first:stop],
            edited_window,
            lead.matte,
            moved_iter,
        )
        del edited_window, decoded_edit
        report.update(anomalies)
        report["checks_met"] &= steps == 0 or anomalies["vacated_ok"]
    elif steps > 0:
        report["vacated_ok"] = False
        report["checks_met"] = False
    if measured["complete"]:
        actual = np.asarray(measured["observed"], dtype=np.float64)
        planned_xy = np.asarray([(x, y) for _, x, y in plan.path], dtype=np.float64)
        errors_px = np.linalg.norm((actual - planned_xy) * size, axis=1)
        report["max_target_error_px"] = float(errors_px.max())
        report["p95_target_error_px"] = float(np.percentile(errors_px, 95))
        report["mean_target_error_px"] = float(errors_px.mean())
        report["checks_met"] &= (
            report["max_target_error_px"] <= 42.0
            and report["p95_target_error_px"] <= 28.0
        )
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
            report["checks_met"] &= report[
                "max_original_separation_px"
            ] >= _min_along_track_sep_px(size)
    else:
        report["checks_met"] = False
    return report


def _appearance_check(scene, lead, folder: Path, vae) -> dict:
    if lead.track.leaked:
        lead.during_trusted()
    preview_path = folder / "review" / "preview.png"
    if not preview_path.is_file():
        _write_preview_grid(
            scene.frames[lead.first : lead.stop],
            preview_path,
            matte=lead.matte,
            original_path=lead.centers,
            frame_offset=lead.first,
        )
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
    clipped_before = 0
    clipped_after = 0
    ring_sum = 0.0
    ring_count = 0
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
            clipped_before += int((ref_f[mask].max(axis=1) >= 254.0).sum())
            clipped_after += int((new_f[mask].max(axis=1) >= 254.0).sum())
            dilated = (
                F.max_pool2d(
                    torch.from_numpy(mask.astype(np.float32))[None, None], 9, 1, 4
                )[0, 0]
                > 0.5
            ).numpy()
            ring = dilated & ~mask
            if ring.any():
                ring_sum += float(delta[ring].sum())
                ring_count += int(ring.sum())
    if not counts.all():
        raise ValueError("need both tracked and unselected pixels")
    inside, outside = (sums / counts).tolist()
    luma_delta = (luma_after - luma_before) / float(counts[0])
    clipped_255_before = float(clipped_before) / float(counts[0])
    clipped_255_after = float(clipped_after) / float(counts[0])
    clipped_255_delta = clipped_255_after - clipped_255_before
    boundary_ring_mae = (ring_sum / ring_count) if ring_count > 0 else outside
    integrity = _check_runtime_integrity(result, steps=0)
    return {
        "checks_met": bool(
            integrity["passed"]
            and inside > max(5, 2 * outside)
            and outside < 12
            and luma_delta > 5.0
            and clipped_255_delta <= 0.10
            and boundary_ring_mae <= max(12.0, 2.5 * outside)
        ),
        "preview_image": preview_path.relative_to(folder).as_posix(),
        "integrity": integrity,
        "inside_mae": inside,
        "outside_mae": outside,
        "inside_luma_delta": luma_delta,
        "clipped_255_before": clipped_255_before,
        "clipped_255_after": clipped_255_after,
        "clipped_255_delta": clipped_255_delta,
        "boundary_ring_mae": boundary_ring_mae,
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
        default=None,
        help="Denoising prompt when --steps > 0 (defaults to module-specific scene-preserving prompt)",
    )
    parser.add_argument("--contact-frame", type=int)
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Write separate side-by-side Original|Edited review MP4s under review/compare.mp4",
    )
    parser.add_argument(
        "--preview-only",
        action="store_true",
        help="Run Scene tracking, path planning, and review/preview.png only; skip all VAE/DiT loading",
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
            if (
                not args.preview_only
                and runtime is None
                and vae is None
                and not torch.cuda.is_available()
            ):
                raise RuntimeError("verification requires a CUDA GPU")
            subjects = (
                {}
                if name == "camera"
                else {"lead": matte if matte is not None else boxes["lead"]}
            )
            if name == "scene":
                subjects = boxes
            depth_arg = (
                False
                if args.preview_only
                else (
                    depth_estimator
                    if (name == "scene" and depth_estimator is not None)
                    else (name == "scene")
                )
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
            if args.preview_only:
                if name in ("object", "motion"):
                    planned = _plan_motion(
                        scene,
                        scene.find("lead"),
                        folder,
                        rebound=name == "motion",
                        path_mode=args.path_mode,
                        contact=args.contact_frame,
                    )
                    report.update(
                        status="preview",
                        preview_image=planned["preview_image"],
                        path_mode="rebound" if name == "motion" else args.path_mode,
                        frames_window=[planned["first"], planned["stop"]],
                    )
                elif name == "camera":
                    view = scene.camera.pan(dx=0.08 * scene.camera.time)
                    points = [(x, y) for y in (0.25, 0.75) for x in (1 / 6, 0.5, 5 / 6)]
                    projected = np.stack(
                        [view.project([p] * frame_count)[0].numpy() for p in points],
                        axis=1,
                    )
                    _save_json(
                        folder / "plan.json",
                        {"landmarks": points, "projected": projected.tolist()},
                    )
                    preview_path = _write_preview_grid(
                        scene.frames, folder / "review" / "preview.png"
                    )
                    report.update(
                        status="preview",
                        preview_image=preview_path.relative_to(folder).as_posix(),
                    )
                else:
                    lead = scene.find("lead")
                    if name != "scene" and lead.track.leaked:
                        lead.during_trusted()
                    preview_path = _write_preview_grid(
                        scene.frames[lead.first : lead.stop],
                        folder / "review" / "preview.png",
                        matte=lead.matte,
                        original_path=lead.centers,
                        frame_offset=lead.first,
                    )
                    report.update(
                        status="preview",
                        preview_image=preview_path.relative_to(folder).as_posix(),
                        frames_window=[lead.first, lead.stop],
                        visible=lead.track.visible,
                        lost=lead.track.lost,
                        leaked=lead.track.leaked,
                        trusted=lead.track.trusted,
                    )
            else:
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
                            prompt=args.prompt
                            if args.prompt is not None
                            else _DEFAULT_PROMPTS["camera"],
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
                            prompt=args.prompt
                            if args.prompt is not None
                            else _DEFAULT_PROMPTS[name],
                            tracker=tracker,
                            device=device,
                        )
                    )
                elif name == "appearance":
                    lead = scene.find("lead")
                    if lead.track.leaked:
                        lead.during_trusted()
                    _write_preview_grid(
                        scene.frames[lead.first : lead.stop],
                        folder / "review" / "preview.png",
                        matte=lead.matte,
                        original_path=lead.centers,
                        frame_offset=lead.first,
                    )
                    report.update(_appearance_check(scene, lead, folder, get_vae()))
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
                    eff_steps = (
                        args.steps if name in ("camera", "object", "motion") else 0
                    )
                    pinned_sources = (
                        {"repo": model.id, "revision": model.revision},
                        community.community_source(),
                    )
                    weights_source_verified = (
                        report.get("weights_source") in pinned_sources
                    )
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
