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
import hmac
import json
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
from lsp.audio import _ffmpeg, _input, _inspect, _local
from lsp.contracts import Inputs, h3_model, is_valid_h3_frames
from lsp.control import Redraw, Scene
from lsp.media import probe_media
from lsp.motion import plan_rebound
from lsp.observation import observe_motion
from lsp.runtime import Runtime, weights
from lsp.scene import decode, encode
from lsp.shot import read_clip

MODULES = ("scene", "camera", "object", "motion", "appearance", "repair", "memory")
MIN_ACCEPTANCE_STEPS = 16


def _is_sha256_hex(value) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(ch in "0123456789abcdef" for ch in value)
    )


def _save_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


def _probe_streams(media: Path) -> dict:
    """Inspect local media using bundled FFmpeg via lsp.media & lsp.audio; fail closed on error."""
    local_path = _local(media)
    probe = probe_media(local_path)
    video_packets, audio_track = _inspect(local_path)
    video_info = None
    if probe.video is not None:
        video_info = {
            "codec_name": probe.video.codec,
            "width": probe.video.width,
            "height": probe.video.height,
            "fps": float(probe.video.avg_fps),
            "nb_frames": len(video_packets),
            "duration": probe.video.duration,
        }
    audio_info = None
    if audio_track is not None:
        stream_meta = probe.audio_streams[0] if probe.audio_streams else None
        audio_info = {
            "codec_name": stream_meta.codec if stream_meta else "unknown",
            "channels": audio_track.channels,
            "sample_rate": audio_track.rate,
            "samples": audio_track.samples,
            "duration": audio_track.samples / audio_track.rate,
            "start": audio_track.start,
        }
    return {
        "probed": True,
        "has_audio": audio_track is not None,
        "audio": audio_info,
        "video": video_info,
    }


def _strobe_amplitude(series: np.ndarray) -> np.ndarray:
    """Return same-sign temporal impulse amplitude min(|x[t]-x[t-1]|, |x[t]-x[t+1]|).

    Isolates flashing strobes and single-frame spikes without false-triggering on
    smooth linear motion or step transitions / scene cuts.
    """
    dp = series[1:-1] - series[:-2]
    dn = series[1:-1] - series[2:]
    return np.where(dp * dn > 0, np.minimum(np.abs(dp), np.abs(dn)), 0.0)


def _media_quality_gate(
    media: Path,
    *,
    expected_frames: int,
    expected_size: tuple[int, int],
    expect_audio: bool,
    fps: int = 24,
) -> dict:
    """Verify exact frame/size contract, luma+chroma strobe, motion, dynamic range, and audio QA."""
    local_path = _local(media)
    streams = _probe_streams(local_path)
    reasons: list[str] = []
    video_info = streams["video"]
    if video_info is None:
        return {
            "passed": False,
            "reasons": ["missing video stream"],
            "streams": streams,
        }

    w, h = int(video_info["width"]), int(video_info["height"])
    exp_w, exp_h = int(expected_size[0]), int(expected_size[1])
    if (w, h) != (exp_w, exp_h):
        reasons.append(f"size mismatch: got {(w, h)}, expected {(exp_w, exp_h)}")

    gy, gx = min(8, h), min(8, w)
    h_crop, w_crop = (h // gy) * gy, (w // gx) * gx
    frame_bytes = w * h * 3

    cmd = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-xerror",
        "-protocol_whitelist",
        "file",
        "-f",
        "mov",
        "-enable_drefs",
        "0",
        "-i",
        str(local_path),
        "-map",
        "0:v:0",
        "-fps_mode",
        "passthrough",
        "-pix_fmt",
        "rgb24",
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    grids: list[np.ndarray] = []
    interframe_maes: list[float] = []
    luma_means: list[float] = []
    luma_stds: list[float] = []
    luma_spans: list[float] = []
    black_fracs: list[float] = []
    white_fracs: list[float] = []
    prev_frame: np.ndarray | None = None

    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
        assert proc.stdout is not None and proc.stderr is not None
        while True:
            raw = proc.stdout.read(frame_bytes)
            if not raw:
                break
            if len(raw) != frame_bytes:
                reasons.append("truncated raw video frame during decode")
                break
            frame = np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 3)
            grids.append(
                frame[:h_crop, :w_crop]
                .reshape(gy, h_crop // gy, gx, w_crop // gx, 3)
                .mean(axis=(1, 3), dtype=np.float32)
            )
            y_img = (
                0.2126 * frame[..., 0].astype(np.float32)
                + 0.7152 * frame[..., 1].astype(np.float32)
                + 0.0722 * frame[..., 2].astype(np.float32)
            )
            luma_means.append(float(y_img.mean()))
            luma_stds.append(float(y_img.std()))
            p05, p95 = np.percentile(y_img, [5, 95])
            luma_spans.append(float(p95 - p05))
            black_fracs.append(float((y_img <= 2.0).mean()))
            white_fracs.append(float((y_img >= 253.0).mean()))
            if prev_frame is not None:
                diff = np.abs(
                    frame.astype(np.int16) - prev_frame.astype(np.int16)
                ).mean()
                interframe_maes.append(float(diff))
            prev_frame = frame
        stderr_out = proc.stderr.read().decode(errors="replace").strip()
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(
                f"FFmpeg decode failed during quality gate: {stderr_out}"
            )

    n_frames = len(grids)
    if n_frames != expected_frames:
        reasons.append(
            f"frame count mismatch: got {n_frames}, expected {expected_frames}"
        )

    video_metrics: dict = {
        "frames": n_frames,
        "expected_frames": expected_frames,
        "size": [w, h],
        "expected_size": [exp_w, exp_h],
    }

    if n_frames < 3:
        reasons.append("insufficient frames for temporal quality verification")
    else:
        arr = np.stack(grids)  # (T, gy, gx, 3)
        opp = np.stack([arr[..., 0] - arr[..., 1], arr[..., 2] - arr[..., 1]], axis=-1)
        c_strobe = _strobe_amplitude(opp)
        c_peak = c_strobe.max(axis=(1, 2, 3))
        c_mean = c_strobe.mean(axis=(1, 2, 3))

        y_grid = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
        y_strobe = _strobe_amplitude(y_grid)
        y_peak = y_strobe.max(axis=(1, 2))
        y_mean = y_strobe.mean(axis=(1, 2))

        max_spikes = max(2, int(0.03 * len(c_peak)))
        chroma_peak_p50 = float(np.percentile(c_peak, 50))
        chroma_peak_p95 = float(np.percentile(c_peak, 95))
        chroma_peak_max = float(c_peak.max())
        chroma_mean_p95 = float(np.percentile(c_mean, 95))
        chroma_spike_count = int((c_peak >= 12.0).sum())

        luma_peak_p50 = float(np.percentile(y_peak, 50))
        luma_peak_p95 = float(np.percentile(y_peak, 95))
        luma_peak_max = float(y_peak.max())
        luma_mean_p95 = float(np.percentile(y_mean, 95))
        luma_spike_count = int((y_peak >= 18.0).sum())

        mae_mean = float(np.mean(interframe_maes))
        mae_p90 = float(np.percentile(interframe_maes, 90))
        clip_luma_mean = float(np.mean(luma_means))
        luma_std_p50 = float(np.median(luma_stds))
        luma_span_p50 = float(np.median(luma_spans))
        black_frac_mean = float(np.mean(black_fracs))
        white_frac_mean = float(np.mean(white_fracs))

        if (
            chroma_peak_p95 >= 8.0
            or chroma_mean_p95 >= 1.5
            or chroma_peak_max >= 24.0
            or chroma_spike_count > max_spikes
        ):
            reasons.append(
                f"chroma strobe detected (p95={chroma_peak_p95:.2f}, "
                f"max={chroma_peak_max:.2f}, mean_p95={chroma_mean_p95:.2f}, "
                f"spikes={chroma_spike_count})"
            )
        if (
            luma_peak_p95 >= 12.0
            or luma_mean_p95 >= 3.0
            or luma_peak_max >= 45.0
            or luma_spike_count > max_spikes
        ):
            reasons.append(
                f"luma strobe detected (p95={luma_peak_p95:.2f}, "
                f"max={luma_peak_max:.2f}, mean_p95={luma_mean_p95:.2f}, "
                f"spikes={luma_spike_count})"
            )
        if mae_mean < 0.2 or mae_p90 < 0.2:
            reasons.append(
                f"frozen or static video detected (interframe_mae_mean={mae_mean:.3f}, "
                f"p90={mae_p90:.3f})"
            )
        if (
            clip_luma_mean < 8.0
            or clip_luma_mean > 247.0
            or luma_std_p50 < 5.0
            or luma_span_p50 < 12.0
            or black_frac_mean >= 0.90
            or white_frac_mean >= 0.90
        ):
            reasons.append(
                f"black, clipped, or flat dynamic range (luma_mean={clip_luma_mean:.2f}, "
                f"std_p50={luma_std_p50:.2f}, span_p50={luma_span_p50:.2f})"
            )

        video_metrics.update(
            {
                "chroma_cell_peak_p50": round(chroma_peak_p50, 3),
                "chroma_cell_peak_p95": round(chroma_peak_p95, 3),
                "chroma_cell_peak_max": round(chroma_peak_max, 3),
                "chroma_mean_p95": round(chroma_mean_p95, 3),
                "chroma_spike_count": chroma_spike_count,
                "luma_cell_peak_p50": round(luma_peak_p50, 3),
                "luma_cell_peak_p95": round(luma_peak_p95, 3),
                "luma_cell_peak_max": round(luma_peak_max, 3),
                "luma_mean_p95": round(luma_mean_p95, 3),
                "luma_spike_count": luma_spike_count,
                "interframe_mae_mean": round(mae_mean, 3),
                "interframe_mae_p90": round(mae_p90, 3),
                "luma_mean": round(clip_luma_mean, 3),
                "luma_std_p50": round(luma_std_p50, 3),
                "luma_span_p50": round(luma_span_p50, 3),
                "clipped_black_frac": round(black_frac_mean, 4),
                "clipped_white_frac": round(white_frac_mean, 4),
            }
        )

    audio_metrics: dict = {
        "expected": bool(expect_audio),
        "has_audio": bool(streams["has_audio"]),
        "passed": True,
    }
    if expect_audio:
        if not streams["has_audio"] or streams["audio"] is None:
            audio_metrics["passed"] = False
            reasons.append("expected audio stream is missing")
        else:
            audio_info = streams["audio"]
            channels = int(audio_info["channels"])
            rate = int(audio_info["sample_rate"])
            raw_pcm = _ffmpeg(
                _input(local_path) + ["-map", "0:a:0", "-f", "f32le", "pipe:1"]
            )
            if not raw_pcm or len(raw_pcm) % (channels * 4) != 0:
                audio_metrics["passed"] = False
                reasons.append("decoded audio PCM is empty or misaligned")
            else:
                pcm = np.frombuffer(raw_pcm, dtype="<f4").reshape(-1, channels)
                finite = bool(np.isfinite(pcm).all())
                actual_dur = float(pcm.shape[0] / rate)
                expected_dur = float(expected_frames / fps)
                dur_diff = abs(actual_dur - expected_dur)
                rms = (
                    float(np.sqrt(np.mean(pcm.astype(np.float64) ** 2)))
                    if finite
                    else 0.0
                )
                clip_frac = float(np.mean(np.abs(pcm) >= 0.999)) if finite else 1.0
                audio_reasons: list[str] = []
                if not finite:
                    audio_reasons.append("non-finite audio PCM samples")
                if dur_diff > 0.100:
                    audio_reasons.append(
                        f"audio duration {actual_dur:.3f}s differs from video {expected_dur:.3f}s by {dur_diff:.3f}s"
                    )
                if rms <= 1e-4:
                    audio_reasons.append(f"audio RMS {rms:.6f} is below silence floor")
                if clip_frac >= 0.01:
                    audio_reasons.append(
                        f"audio clipping fraction {clip_frac:.4f} >= 0.01"
                    )
                audio_metrics.update(
                    {
                        "channels": channels,
                        "sample_rate": rate,
                        "samples": int(pcm.shape[0]),
                        "duration_s": round(actual_dur, 4),
                        "expected_duration_s": round(expected_dur, 4),
                        "duration_diff_s": round(dur_diff, 4),
                        "rms": round(rms, 6),
                        "clipping_fraction": round(clip_frac, 6),
                        "finite": finite,
                        "passed": not audio_reasons,
                    }
                )
                reasons.extend(audio_reasons)

    return {
        "passed": not reasons,
        "reasons": reasons,
        "streams": streams,
        "video": video_metrics,
        "audio": audio_metrics,
    }


def _check_runtime_integrity(result, *, steps: int) -> dict:
    """Verify frozen weight digests (top-level and encoder) and denoising step count."""
    metrics = getattr(result, "metrics", None)
    if not isinstance(metrics, dict):
        return {
            "passed": False,
            "weights_verified": False,
            "events_verified": False,
            "reasons": ["missing result metrics"],
        }
    reasons: list[str] = []
    pairs = []
    if "weights_before" in metrics or "weights_after" in metrics:
        pairs.append(
            ("model", metrics.get("weights_before"), metrics.get("weights_after"))
        )
    if "encoder" in metrics and metrics["encoder"] is not None:
        enc = metrics["encoder"]
        if not isinstance(enc, dict):
            reasons.append("invalid encoder metrics")
        elif "weights_before" in enc or "weights_after" in enc:
            pairs.append(
                ("encoder", enc.get("weights_before"), enc.get("weights_after"))
            )
    weights_ok = bool(pairs) and not reasons
    if not pairs:
        reasons.append("no frozen weight digests recorded")
    for label, before, after in pairs:
        if not (
            _is_sha256_hex(before)
            and _is_sha256_hex(after)
            and hmac.compare_digest(before, after)
        ):
            weights_ok = False
            reasons.append(f"{label} weights digest missing, invalid, or mismatched")

    events_ok = True
    event_count = 0
    if steps > 0:
        events = metrics.get("events")
        if not isinstance(events, list) or len(events) != steps:
            events_ok = False
            event_count = len(events) if isinstance(events, list) else -1
            reasons.append(f"expected {steps} denoising events, got {event_count}")
        else:
            event_count = len(events)
    return {
        "passed": bool(weights_ok and events_ok and not reasons),
        "weights_verified": weights_ok,
        "events_verified": events_ok,
        "event_count": event_count,
        "expected_steps": steps,
        "reasons": reasons,
    }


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
    input_flags = [
        "-protocol_whitelist",
        "file",
        "-f",
        "mov",
        "-enable_drefs",
        "0",
    ]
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
        "[0:v][1:v]hstack=inputs=2[v]",
        "-map",
        "[v]",
    ]
    if edited_info["has_audio"]:
        cmd += ["-map", "1:a:0", "-c:a", "aac", "-b:a", "192k"]
    elif source_info["has_audio"]:
        cmd += ["-map", "0:a:0", "-c:a", "aac", "-b:a", "192k"]
    else:
        cmd += ["-an"]
    cmd += [
        "-shortest",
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
            strength=0.75,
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
            border = output[:, :dx] if dx > 0 else output[:, size[0] + dx :]
            border_y = (
                0.2126 * border[..., 0].astype(np.float32)
                + 0.7152 * border[..., 1].astype(np.float32)
                + 0.0722 * border[..., 2].astype(np.float32)
            )
            border_mean = float(border_y.mean())
            border_std = float(border_y.std())
            seam_col = dx if dx > 0 else size[0] + dx
            seam_mae = float(
                np.abs(
                    output[:, seam_col - 1].astype(np.int16)
                    - output[:, seam_col].astype(np.int16)
                ).mean()
            )
            border_ok = (
                8.0 <= border_mean <= 247.0 and border_std >= 4.0 and seam_mae < 60.0
            )
            row.update(
                {
                    "border_luma_mean": round(border_mean, 3),
                    "border_luma_std": round(border_std, 3),
                    "border_seam_mae": round(seam_mae, 3),
                    "border_ok": bool(border_ok),
                }
            )
        checks.append(row)
    integrity = _check_runtime_integrity(result, steps=steps)
    return {
        "checks_met": bool(
            integrity["passed"]
            and all(
                row["within_8px"] >= 4
                and row["retained_mae"] < 25.5
                and row["border_ok"]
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
) -> dict:
    size = scene.size
    first, stop = max(lead.track.visible, key=lambda span: span[1] - span[0])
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
    measured = observe_motion(scene.frames, folder / "render", subject="lead")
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
    for ref, new, matte in zip(baseline, saved, lead.matte, strict=True):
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
    mask = lead.matte >= 0.5
    frame = int(mask.sum((1, 2)).argmax())
    mask[:frame] = False
    mask[frame + 1 :] = False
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
    view = SubjectView(selection, tuple(lead.track.visible))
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


def main(argv=None, *, runtime=None, vae=None) -> dict:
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
            if not torch.cuda.is_available():
                raise RuntimeError("verification requires a CUDA GPU")
            subjects = (
                {}
                if name == "camera"
                else {"lead": matte if matte is not None else boxes["lead"]}
            )
            if name == "scene":
                subjects = boxes
            # Pass the MP4 Path directly so Scene preserves source stereo audio!
            scene = Scene(args.source, subjects=subjects, depth=name == "scene")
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
