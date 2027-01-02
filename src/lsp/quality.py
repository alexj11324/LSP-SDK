"""Model-agnostic media, audio seam, runtime integrity, and quality-tier gates.

Shared across all backends, local renderers, multi-hop sequence continuations,
and verification harnesses so smoke runs can never be confused with acceptance.
"""

from __future__ import annotations

import hmac
import math
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import imageio_ffmpeg
import numpy as np

from .audio import _inspect, _local
from .media import probe_media

QualityTier = Literal["smoke", "acceptance"]
DEFAULT_MIN_ACCEPTANCE_STEPS = 16
MAX_DECODE_PIXELS = 4096 * 2160
SUBPROCESS_TIMEOUT_S = 120


def is_sha256_hex(value) -> bool:
    """Return True iff *value* is a lowercase 64-character SHA-256 hex digest."""
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(ch in "0123456789abcdef" for ch in value)
    )


def _check_positive_number(value, name: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"expected a finite positive {name}")
    return float(value)


def _check_size_pair(value, name: str) -> tuple[int, int]:
    if (
        not isinstance(value, (tuple, list))
        or len(value) != 2
        or any(type(v) is not int or v <= 0 for v in value)
    ):
        raise ValueError(f"{name} must be a 2-element sequence of positive integers")
    return int(value[0]), int(value[1])


def _validate_seam_times(seam_times_s: Sequence[float]) -> list[float]:
    if isinstance(seam_times_s, (str, bytes)):
        raise TypeError("seam_times_s must be a sequence of timestamps")
    raw_seams = list(seam_times_s)
    seams: list[float] = []
    for raw_t in raw_seams:
        if (
            isinstance(raw_t, (bool, np.bool_))
            or not isinstance(raw_t, (int, float, np.integer, np.floating))
            or not math.isfinite(float(raw_t))
            or float(raw_t) < 0
        ):
            raise ValueError(f"invalid seam timestamp {raw_t!r}")
        seams.append(float(raw_t))
    return seams


def probe_streams(media: Path) -> dict:
    """Inspect local media using bundled FFmpeg via lsp.media & lsp.audio; fail closed."""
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


def strobe_amplitude(series: np.ndarray) -> np.ndarray:
    """Return same-sign temporal impulse min(|x[t]-x[t-1]|, |x[t]-x[t+1]|).

    Isolates flashing strobes and single-frame spikes without false-triggering on
    smooth linear motion or step transitions / scene cuts.
    """
    arr = np.asarray(series, dtype=np.float32)
    dp = arr[1:-1] - arr[:-2]
    dn = arr[1:-1] - arr[2:]
    return np.where(dp * dn > 0, np.minimum(np.abs(dp), np.abs(dn)), 0.0)


def assess_audio_seams(
    pcm: np.ndarray,
    *,
    sample_rate: int,
    seam_times_s: Sequence[float] = (),
    window_s: float = 0.25,
    max_rms_jump_db: float = 12.0,
    max_spectral_jump: float = 0.95,
) -> dict:
    """Detect abrupt loudness or spectral cliffs at known splice timestamps."""
    if type(sample_rate) is not int or sample_rate <= 0:
        raise ValueError("expected a positive integer sample rate")
    window_s = _check_positive_number(window_s, "seam window")
    max_rms_jump_db = _check_positive_number(max_rms_jump_db, "max_rms_jump_db")
    max_spectral_jump = _check_positive_number(max_spectral_jump, "max_spectral_jump")

    arr = np.asarray(pcm, dtype=np.float32)
    if arr.ndim == 2:
        if arr.shape[1] == 0:
            raise ValueError("expected at least one audio channel")
    elif arr.ndim != 1:
        raise ValueError("expected 1D (N,) or 2D (N, C) audio PCM")

    seam_list = _validate_seam_times(seam_times_s)

    if not np.isfinite(arr).all():
        return {
            "passed": False,
            "seams": [],
            "reasons": ["non-finite audio PCM samples"],
        }

    mono = arr.mean(axis=1) if arr.ndim == 2 else arr
    if not seam_list:
        return {"passed": True, "seams": [], "reasons": []}

    win = max(32, round(window_s * sample_rate))
    seams: list[dict] = []
    reasons: list[str] = []
    rms_floor = (
        1e-3  # -60 dBFS floor avoids false cliffs between silence and -100 dBFS noise.
    )
    for t_seam in seam_list:
        idx = round(t_seam * sample_rate)
        before = mono[max(0, idx - win) : idx]
        after = mono[idx : min(len(mono), idx + win)]
        min_needed = max(16, win // 4)
        if len(before) < min_needed or len(after) < min_needed:
            seams.append(
                {
                    "time_s": round(t_seam, 4),
                    "passed": False,
                    "reason": "seam timestamp out of audio range",
                }
            )
            reasons.append(f"audio seam at {t_seam:.2f}s is out of audio range")
            continue
        rms_before = float(np.sqrt(np.mean(before.astype(np.float64) ** 2)))
        rms_after = float(np.sqrt(np.mean(after.astype(np.float64) ** 2)))
        db_before = 20.0 * math.log10(max(rms_before, rms_floor))
        db_after = 20.0 * math.log10(max(rms_after, rms_floor))
        rms_jump_db = abs(db_after - db_before)

        def _band_profile(seg: np.ndarray) -> np.ndarray:
            mag = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
            bands = np.array_split(mag, 8)
            vec = np.array([float(np.mean(b)) for b in bands], dtype=np.float64)
            return vec / (float(np.linalg.norm(vec)) + 1e-8)

        spec_jump = float(np.linalg.norm(_band_profile(after) - _band_profile(before)))
        seam_ok = not (
            rms_jump_db >= max_rms_jump_db
            or (rms_jump_db >= 8.0 and spec_jump >= 0.65)
            or (
                max(rms_before, rms_after) > rms_floor
                and spec_jump >= max_spectral_jump
            )
        )
        entry = {
            "time_s": round(t_seam, 4),
            "rms_before_db": round(db_before, 2),
            "rms_after_db": round(db_after, 2),
            "rms_jump_db": round(rms_jump_db, 2),
            "spectral_jump": round(spec_jump, 4),
            "passed": seam_ok,
        }
        seams.append(entry)
        if not seam_ok:
            reasons.append(
                f"audio seam discontinuity at {t_seam:.2f}s "
                f"(rms_jump={rms_jump_db:.1f} dB, spectral_jump={spec_jump:.3f})"
            )
    return {"passed": not reasons, "seams": seams, "reasons": reasons}


def assess_media(
    media: Path,
    *,
    expected_frames: int,
    expected_size: tuple[int, int],
    expect_audio: bool,
    fps: float = 24,
    seam_times_s: Sequence[float] = (),
) -> dict:
    """Verify exact frame/size/fps contract, luma+chroma strobe, motion, dynamic range, and audio QA."""
    if type(expected_frames) is not int or expected_frames <= 0:
        raise ValueError("expected_frames must be a positive integer")
    exp_w, exp_h = _check_size_pair(expected_size, "expected_size")
    if type(expect_audio) is not bool:
        raise ValueError("expect_audio must be a boolean")
    fps_val = _check_positive_number(fps, "fps")
    seam_list = _validate_seam_times(seam_times_s)
    if seam_list and not expect_audio:
        raise ValueError("seam_times_s requires expect_audio=True")

    local_path = _local(media)
    streams = probe_streams(local_path)
    reasons: list[str] = []
    video_info = streams["video"]
    if video_info is None:
        return {
            "passed": False,
            "reasons": ["missing video stream"],
            "streams": streams,
            "video": {
                "frames": 0,
                "expected_frames": expected_frames,
                "size": None,
                "expected_size": [exp_w, exp_h],
                "fps": None,
                "expected_fps": fps_val,
            },
            "audio": {
                "expected": expect_audio,
                "has_audio": bool(streams["has_audio"]),
                "passed": not expect_audio,
            },
        }

    w, h = int(video_info["width"]), int(video_info["height"])
    actual_fps = float(video_info["fps"])
    if w <= 0 or h <= 0:
        reasons.append(f"invalid video dimensions: {(w, h)}")
    if (w, h) != (exp_w, exp_h):
        reasons.append(f"size mismatch: got {(w, h)}, expected {(exp_w, exp_h)}")
    if w > 0 and h > 0 and w * h > MAX_DECODE_PIXELS:
        reasons.append(
            f"video resolution {(w, h)} exceeds maximum supported decode limit"
        )
    if not math.isfinite(actual_fps) or abs(actual_fps - fps_val) > 0.5:
        reasons.append(f"fps mismatch: got {actual_fps:.3f}, expected {fps_val:.3f}")

    skip_video_decode = (
        w <= 0 or h <= 0 or (w, h) != (exp_w, exp_h) or w * h > MAX_DECODE_PIXELS
    )

    if skip_video_decode:
        video_metrics: dict = {
            "frames": int(video_info.get("nb_frames", 0)),
            "expected_frames": expected_frames,
            "size": [w, h],
            "expected_size": [exp_w, exp_h],
            "fps": round(actual_fps, 4) if math.isfinite(actual_fps) else None,
            "expected_fps": fps_val,
            "decode_skipped": True,
        }
    else:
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
            "-frames:v",
            str(expected_frames + 1),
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

        with tempfile.TemporaryFile() as stderr_file:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=stderr_file)
            try:
                assert proc.stdout is not None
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
                proc.stdout.close()
                ret = proc.wait(timeout=SUBPROCESS_TIMEOUT_S)
                stderr_file.seek(0)
                stderr_out = stderr_file.read().decode(errors="replace").strip()
                if ret != 0:
                    raise RuntimeError(
                        f"FFmpeg decode failed during quality gate: {stderr_out}"
                    )
            finally:
                if proc.stdout is not None and not proc.stdout.closed:
                    proc.stdout.close()
                if proc.poll() is None:
                    proc.kill()
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        pass

        n_frames = len(grids)
        if n_frames != expected_frames:
            reasons.append(
                f"frame count mismatch: got {n_frames}, expected {expected_frames}"
            )

        video_metrics = {
            "frames": n_frames,
            "expected_frames": expected_frames,
            "size": [w, h],
            "expected_size": [exp_w, exp_h],
            "fps": round(actual_fps, 4) if math.isfinite(actual_fps) else None,
            "expected_fps": fps_val,
        }

        if n_frames < 3:
            reasons.append("insufficient frames for temporal quality verification")
        else:
            arr = np.stack(grids)  # (T, gy, gx, 3)
            opp = np.stack(
                [arr[..., 0] - arr[..., 1], arr[..., 2] - arr[..., 1]], axis=-1
            )
            c_strobe = strobe_amplitude(opp)
            c_peak = c_strobe.max(axis=(1, 2, 3))
            c_mean = c_strobe.mean(axis=(1, 2, 3))

            y_grid = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
            y_strobe = strobe_amplitude(y_grid)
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
        "expected": expect_audio,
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
            expected_dur = float(expected_frames / fps_val)
            if channels <= 0 or rate <= 0:
                audio_metrics["passed"] = False
                reasons.append(
                    f"invalid audio stream parameters (channels={channels}, sample_rate={rate})"
                )
            else:
                audio_limit = expected_dur + 2.0
                audio_cmd = [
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
                    "-t",
                    f"{audio_limit:.6f}",
                    "-i",
                    str(local_path),
                    "-map",
                    "0:a:0",
                    "-f",
                    "f32le",
                    "pipe:1",
                ]
                run = subprocess.run(
                    audio_cmd,
                    capture_output=True,
                    check=False,
                    timeout=SUBPROCESS_TIMEOUT_S,
                )
                if run.returncode != 0:
                    raise RuntimeError(
                        "FFmpeg audio decode failed during quality gate: "
                        f"{run.stderr.decode(errors='replace').strip()}"
                    )
                raw_pcm = run.stdout
                if not raw_pcm or len(raw_pcm) % (channels * 4) != 0:
                    audio_metrics["passed"] = False
                    reasons.append("decoded audio PCM is empty or misaligned")
                else:
                    pcm = np.frombuffer(raw_pcm, dtype="<f4").reshape(-1, channels)
                    finite = bool(np.isfinite(pcm).all())
                    actual_dur = float(pcm.shape[0] / rate)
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
                        audio_reasons.append(
                            f"audio RMS {rms:.6f} is below silence floor"
                        )
                    if clip_frac >= 0.01:
                        audio_reasons.append(
                            f"audio clipping fraction {clip_frac:.4f} >= 0.01"
                        )
                    seam_report = None
                    if seam_list and finite:
                        seam_report = assess_audio_seams(
                            pcm, sample_rate=rate, seam_times_s=seam_list
                        )
                        audio_reasons.extend(seam_report["reasons"])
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
                            "seams": seam_report["seams"] if seam_report else [],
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


def verify_runtime_integrity(result, *, steps: int) -> dict:
    """Verify frozen weight digests (top-level and encoder), output digests, and denoising step count."""
    if type(steps) is not int or steps < 0:
        raise ValueError("steps must be a non-negative integer")
    metrics = getattr(result, "metrics", None)
    if not isinstance(metrics, dict):
        return {
            "passed": False,
            "weights_verified": False,
            "events_verified": False,
            "event_count": 0,
            "expected_steps": steps,
            "reasons": ["missing result metrics"],
        }
    reasons: list[str] = []
    if metrics.get("sample_stage") or metrics.get("rgb_seam_width"):
        reasons.append("legacy RGB pixel-edit marker present in result metrics")

    verify_output = getattr(result, "_verify_output", None)
    if callable(verify_output):
        try:
            verify_output()
        except Exception as exc:  # noqa: BLE001 - fail closed on output integrity error.
            reasons.append(f"output integrity check failed: {exc}")

    pairs: list[tuple[str, object, object]] = []
    encoder_invalid = False
    if steps > 0 or "weights_before" in metrics or "weights_after" in metrics:
        pairs.append(
            ("model", metrics.get("weights_before"), metrics.get("weights_after"))
        )
    if "encoder" in metrics and metrics["encoder"] is not None:
        enc = metrics["encoder"]
        if not isinstance(enc, dict):
            encoder_invalid = True
            reasons.append("invalid encoder metrics")
        else:
            pairs.append(
                ("encoder", enc.get("weights_before"), enc.get("weights_after"))
            )

    weights_ok = bool(pairs) and not encoder_invalid
    if not pairs and not encoder_invalid:
        reasons.append("no frozen weight digests recorded")
    for label, before, after in pairs:
        if not (
            is_sha256_hex(before)
            and is_sha256_hex(after)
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
            if not all(
                isinstance(e, dict) and type(e.get("step")) is int and e["step"] >= 0
                for e in events
            ):
                events_ok = False
                reasons.append(
                    "denoising events must be dicts with non-negative integer step indices"
                )
    return {
        "passed": bool(weights_ok and events_ok and not reasons),
        "weights_verified": weights_ok,
        "events_verified": events_ok,
        "event_count": event_count,
        "expected_steps": steps,
        "reasons": reasons,
    }


def classify_quality_tier(
    *,
    steps: int,
    size: tuple[int, int],
    native_size: tuple[int, int] = (1344, 768),
    min_acceptance_steps: int = DEFAULT_MIN_ACCEPTANCE_STEPS,
    quality_passed: bool = False,
    integrity_passed: bool = False,
    checks_met: bool = False,
    weights_source_verified: bool = True,
) -> dict:
    """Structurally separate smoke checks from visual/auditory acceptance runs."""
    if type(steps) is not int or steps < 0:
        raise ValueError("steps must be a non-negative integer")
    if type(min_acceptance_steps) is not int or min_acceptance_steps < 1:
        raise ValueError("min_acceptance_steps must be a positive integer")
    size_pair = _check_size_pair(size, "size")
    native_pair = _check_size_pair(native_size, "native_size")
    for flag_name, flag_val in (
        ("quality_passed", quality_passed),
        ("integrity_passed", integrity_passed),
        ("checks_met", checks_met),
        ("weights_source_verified", weights_source_verified),
    ):
        if type(flag_val) is not bool:
            raise ValueError(f"{flag_name} must be a boolean")

    reasons: list[str] = []
    if steps == 0:
        reasons.append("0-step VAE isolation (no denoiser pass)")
    elif steps < min_acceptance_steps:
        reasons.append(
            f"under-sampled denoising ({steps} < {min_acceptance_steps} steps)"
        )
    if size_pair != native_pair:
        reasons.append(f"non-native resolution {size_pair} != {native_pair}")
    if not checks_met:
        reasons.append("module verification checks failed")
    if not integrity_passed:
        reasons.append("runtime integrity check failed")
    if not quality_passed:
        reasons.append("media quality gate failed")
    if not weights_source_verified:
        reasons.append("weights source is not pinned official or community H3")
    acceptance_ready = not reasons
    tier: QualityTier = "acceptance" if acceptance_ready else "smoke"
    return {
        "tier": tier,
        "acceptance_ready": acceptance_ready,
        "reasons": reasons,
    }


__all__ = [
    "DEFAULT_MIN_ACCEPTANCE_STEPS",
    "QualityTier",
    "assess_audio_seams",
    "assess_media",
    "classify_quality_tier",
    "is_sha256_hex",
    "probe_streams",
    "strobe_amplitude",
    "verify_runtime_integrity",
]
