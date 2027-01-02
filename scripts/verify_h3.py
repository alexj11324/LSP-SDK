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
import subprocess
from pathlib import Path
from types import SimpleNamespace

import imageio_ffmpeg
import numpy as np
import torch
from PIL import Image

import lsp
from lsp import community, vision
from lsp.analysis import _camera, _intervals
from lsp.contracts import h3_model, is_valid_h3_frames
from lsp.motion import plan_rebound
from lsp.observation import observe_motion
from lsp.runtime import Runtime, weights
from lsp.scene import decode, encode
from lsp.shot import read_clip

MODULES = ("scene", "camera", "object", "motion", "appearance", "repair", "memory")


def _save_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


def _probe_streams(media: Path) -> dict:
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    ffprobe = str(Path(ffmpeg).with_name("ffprobe"))
    cmd = [
        ffprobe if Path(ffprobe).exists() else "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "stream=codec_type,codec_name,width,height,channels,sample_rate,nb_frames",
        "-of",
        "json",
        str(media),
    ]
    try:
        out = subprocess.check_output(cmd, text=True, timeout=30)
        streams = json.loads(out).get("streams", [])
    except Exception:  # noqa: BLE001 - best-effort diagnostic if ffprobe absent.
        return {"probed": False, "has_audio": None}
    audio = [s for s in streams if s.get("codec_type") == "audio"]
    video = [s for s in streams if s.get("codec_type") == "video"]
    return {
        "probed": True,
        "has_audio": bool(audio),
        "audio": audio[0] if audio else None,
        "video": video[0] if video else None,
    }


def _make_comparison(source: Path, edited: Path, out: Path) -> Path:
    """Create a separate synchronized side-by-side review MP4 with one stereo audio track."""
    out.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    edited_info = _probe_streams(edited)
    source_info = _probe_streams(source)
    cmd = [
        ffmpeg,
        "-y",
        "-v",
        "error",
        "-nostdin",
        "-i",
        str(source),
        "-i",
        str(edited),
        "-filter_complex",
        "[0:v][1:v]hstack=inputs=2[v]",
        "-map",
        "[v]",
    ]
    if edited_info.get("has_audio"):
        cmd += ["-map", "1:a:0", "-c:a", "aac", "-b:a", "192k"]
    elif source_info.get("has_audio"):
        cmd += ["-map", "0:a:0", "-c:a", "aac", "-b:a", "192k"]
    else:
        cmd += ["-an"]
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
        kwargs["redraw"] = lsp.Redraw(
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
        checks.append(
            {
                "frame": frame,
                "expected_dx": float(expected[0, 0]),
                "shifts_px": shift.tolist(),
                "within_8px": int((errors <= 8).sum()),
                "retained_mae": float(retained),
            }
        )
    return {
        "checks_met": all(
            row["within_8px"] >= 4 and row["retained_mae"] < 25.5 for row in checks
        ),
        "steps": steps,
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
        span_x = abs(path[-1][1] - path[0][1])
        direction = "right" if path[-1][1] >= path[0][1] else "left"
        goal = lsp.MotionGoal(min_span_x=max(0.15, span_x * 0.75), direction=direction)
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
        kwargs["redraw"] = lsp.Redraw(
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
    report = {
        "checks_met": evaluation["passed"],
        "steps": steps,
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
    return {
        "checks_met": bool(
            inside > max(5, 2 * outside) and outside < 12 and luma_delta > 5.0
        ),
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
    return {
        "checks_met": bool(info["applied"] and mse < info["before_mse"]),
        "frame": frame,
        "decoded_mse": mse,
        "peak_mib": peak_mib,
        "audio_source": result.metrics.get("audio_source"),
        "streams": _probe_streams(media),
        "feedback": info,
        "encoder": result.metrics["encoder"],
    }


def _memory_check(scene, lead, folder: Path, vae) -> dict:
    from lsp.memory import Memory

    model = h3_model(frames=len(scene.frames))
    parts = SimpleNamespace(components={"vae": vae})
    before = weights(parts)
    frames = [Image.fromarray(f) for f in scene.frames]
    sample = encode(vae, model, frames)
    mem = Memory()
    entry = mem.store("lead", sample, lead.matte)
    match = mem.match(sample, lead.matte)
    if weights(parts) != before:
        raise RuntimeError("memory check changed frozen VAE weights")
    return {
        "checks_met": bool(match.name == "lead" and entry.cells > 0),
        "vae_sha256": before,
        "stored_cells": int(entry.cells),
        "matched_name": match.name,
        "matched_score": float(match.score),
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
        help="H3 DiT denoising steps for camera/object/motion (0 = VAE-only isolation)",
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
                vae = community.load_community_vae()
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
            # Pass the MP4 Path directly so lsp.Scene preserves source stereo audio!
            scene = lsp.Scene(args.source, subjects=subjects, depth=name == "scene")
            if subjects:
                matte = scene.find("lead").track.matte
            if name != "scene":
                report["weights_source"] = community.community_source()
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
            render_mp4 = folder / "render" / "video.mp4"
            if args.compare and render_mp4.is_file():
                cmp_mp4 = _make_comparison(
                    args.source, render_mp4, folder / "review" / "compare.mp4"
                )
                report["comparison_video"] = str(cmp_mp4)
            report["status"] = "measured" if report["checks_met"] else "failed"
        except Exception as exc:  # noqa: BLE001 - isolate each module check.
            report.update(
                status="failed", error=type(exc).__name__, detail=str(exc)[:800]
            )
        finally:
            del scene
            gc.collect()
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
