"""Replayable H3 shot edits on an explicit local source."""

import errno
import gc
import hashlib
import json
import os
import stat
import subprocess
import time
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

import imageio_ffmpeg
import numpy as np
import torch
from PIL import Image

from .audio import _local, join_audio, read_audio, read_regular_bytes
from .camera import background_taps, encoder_camera, reframe, subject_mask
from .contracts import (
    H3_MAX_FRAMES,
    MODELS,
    Program,
    h3_model,
    is_h3,
    is_valid_h3_frames,
)
from .offload import _module_device, _vae_device, ensure_vae_onloaded
from .ops import _align_release_to_patches, _expand_to_patches, center
from .runtime import Result, weights
from .scene import Sample, decode, encode
from .vision import DEPTH_REVISION, SAM2_REVISION, analyze, resolve_overlap, track_group


def _sha256(path):
    target = Path(path)
    if target.is_symlink():
        raise ValueError("expected an existing regular file")
    try:
        fd = os.open(target, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ValueError("expected an existing regular file") from exc
        raise
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("expected an existing regular file")
        with os.fdopen(fd, "rb") as stream:
            fd = -1
            return hashlib.file_digest(stream, "sha256").hexdigest()
    finally:
        if fd >= 0:
            os.close(fd)


def _read_source_audio(directory, *, frames, fps=24):
    if not frames or directory is None:
        return None, None
    path = Path(directory)
    media = path / "video.mp4" if path.is_dir() else path
    if not media.is_file():
        return None, None
    return read_audio(media, frames=frames, fps=fps)


def _record_repair_skipped(result, reason, selections):
    result.metrics["repair_skipped"] = reason
    result.metrics["attention_events"] = []
    result.metrics["attention_executed"] = False
    if selections:
        result.metrics["attention_skipped"] = {
            "reason": "repair_skipped",
            "selections": len(selections),
            "detail": "no editable repair cells; denoising and attention selections did not run",
        }


def source_digests(path):
    path = Path(path)
    if path.is_file():
        return {"source_sha256": _sha256(path), "source_sample_sha256": None}
    return {
        "source_sha256": _sha256(path / "video.mp4"),
        "source_sample_sha256": _sha256(path / "sample.safetensors"),
        "source_report_sha256": _sha256(path / "run.json"),
    }


def read_clip(directory, size=None, *, provenance=False, frames=None):
    """Read a valid native H3 shot (124..345 frames, 17*n+5). Refuse incompatible assets before GPU loading."""
    if frames is not None and not is_valid_h3_frames(frames):
        raise ValueError("expected a valid MiniMax H3 frame count (124..345, 17*n+5)")
    path = Path(directory)
    source = None
    expected_frames = frames
    if path.is_dir():
        raw = read_regular_bytes(path / "run.json")
        report = json.loads(raw)
        if provenance:
            report["source_report_sha256"] = hashlib.sha256(raw).hexdigest()
        if report.get("sample_stage") or report.get("rgb_seam_width"):
            raise ValueError(
                "legacy RGB-composited capture cannot be reused as a model-internal edit"
            )
        video_path = path / "video.mp4"
        if _sha256(video_path) != report.get("sha256"):
            raise ValueError("mismatched source video.mp4")
        sample_digest = report.get("sample_sha256")
        if not isinstance(sample_digest, str):
            raise ValueError("mismatched source sample.safetensors")
        try:
            source = Sample.load(
                path / "sample.safetensors", expected_digest=sample_digest
            )
        except ValueError as exc:
            if "digest" in str(exc):
                raise ValueError("mismatched source sample.safetensors") from exc
            raise
        if not is_h3(source.model):
            raise ValueError("expected a captured MiniMax H3 video")
        if frames is not None and source.model.frames != frames:
            raise ValueError(
                f"expected {frames} frames, source capture has {source.model.frames}"
            )
        expected_frames = source.model.frames
        path = video_path
    else:
        report = {"sha256": _sha256(path), "sample_sha256": None}
    local_path = _local(path)
    probe_limit = (
        expected_frames if expected_frames is not None else H3_MAX_FRAMES
    ) + 1
    # Inspect decoded timestamps, not packet order or the container's average
    # frame rate. One extra frame is enough to reject an oversized source.
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-nostdin",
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
        str(probe_limit),
        "-fps_mode",
        "passthrough",
    ]
    info = subprocess.check_output(
        command
        + [
            "-c:v",
            "wrapped_avframe",
            "-enc_time_base",
            "1:24000",
            "-f",
            "framecrc",
            "pipe:1",
        ],
        text=True,
    ).splitlines()
    dimensions = next(
        (line.split(": ")[1] for line in info if line.startswith("#dimensions 0: ")), ""
    )
    canvas = tuple(map(int, dimensions.split("x")))
    pts = [int(line.split(",")[2]) for line in info if not line.startswith("#")]
    valid_count = (
        len(pts) == expected_frames
        if expected_frames is not None
        else is_valid_h3_frames(len(pts))
    )
    if not valid_count or any(
        abs(t - pts[0] - i * 1000) > 24 for i, t in enumerate(pts)
    ):
        want = (
            f"{expected_frames}"
            if expected_frames is not None
            else "valid H3 (124..345, 17*n+5)"
        )
        raise ValueError(f"expected {want} frames at constant 24 fps")
    model = h3_model(frames=len(pts))
    model.grid_shape(canvas)
    if (source and source.size != canvas) or (size and size != canvas):
        raise ValueError("source resolution does not match the requested H3 canvas")
    rgb = command + ["-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"]
    with subprocess.Popen(rgb, stdout=subprocess.PIPE) as process:
        length = canvas[0] * canvas[1] * 3
        frames = [
            Image.frombytes("RGB", canvas, process.stdout.read(length)) for _ in pts
        ]
        if process.stdout.read(1) or process.wait():
            raise ValueError("inconsistent decoded frame count")
    return source, frames, report


def load_vae():
    """Load only the pinned, frozen H3 video autoencoder on CUDA."""
    from .community import community_only, load_community_vae

    if community_only():
        return load_community_vae()
    from diffusers import AutoencoderKLMiniMaxH3
    from huggingface_hub import snapshot_download

    model = MODELS["minimax-h3"]
    root = snapshot_download(
        model.id, revision=model.revision, allow_patterns=["vae/*"]
    )
    vae = (
        AutoencoderKLMiniMaxH3.from_pretrained(
            Path(root) / "vae", torch_dtype=torch.float32, use_safetensors=True
        )
        .eval()
        .requires_grad_(False)
        .to("cuda")
    )
    vae._lsp_weights_source = {"repo": model.id, "revision": model.revision}
    vae._lsp_int8_offload = False
    return vae


def _acquire_vae(runtime=None):
    """Reuse an already-loaded pipeline VAE on a warm runtime, or load a standalone VAE."""
    pipe = getattr(getattr(runtime, "adapter", None), "pipe", None)
    existing = getattr(pipe, "vae", None)
    if existing is not None:
        ensure_vae_onloaded(existing)
        return existing, True
    return load_vae(), False


def _setting(runtime, req, source, foreground):
    from .regions import release_map, time_ramp

    cap = req.capability
    locked = subject_mask(foreground)
    edge = torch.nn.functional.max_pool2d(locked.float(), 3, 1, 1)
    release = (1 - 0.45 * edge).masked_fill(locked, 0)
    if req.inputs.regions:
        _, h, w = foreground.shape
        labels = torch.zeros(foreground.shape, dtype=torch.uint8)
        names = {}
        rules = [{"region": "all", "noise": 0}]
        for i, area in enumerate(req.inputs.regions, 1):
            x, y, r, b = (np.asarray(area.box) * [w, h, w, h]).round().astype(int)
            labels[:, y:b, x:r] = i
            names[area.name] = i
            rules.append({"region": area.name, "noise": area.noise, "cover": 0.5})
        release = torch.minimum(release, release_map(labels, names, rules))
    if cap.program.change:
        release = time_ramp(release, cap.program.change.model_dump()).masked_fill(
            release == 0, 0
        )
    result = _guided(runtime, req, source, release)
    result.metrics["edit"] = "subject-locked denoising"
    return result


def _guided(runtime, req, source, release):
    cap = req.capability
    clean = bool(cap.program.clean or cap.program.op == "continue")
    release = torch.as_tensor(release)
    if clean:
        release = _align_release_to_patches(release)
    locked = release == 0
    if locked.all():
        raise ValueError("no editable latent cells after tracking")
    if (release == 1).all():
        raise ValueError("guided denoising leaves no reference context")
    # Reuse the normal sampler with the scene guide in place of declarative re-noising.
    loop = Program(op="renoise", start=0, stop=cap.steps, strength=1.0)
    inner = cap.model_copy(update={"program": loop})
    inputs = req.inputs.model_copy(
        update={
            "protect": (),
            "rigid_layers": (),
            "regions": (),
            "path": (),
            "angles": (),
            "scales": (),
            "camera_offsets": (),
            "goal": None,
            "framing": "strict",
        }
    )
    result = runtime.execute(
        req.model_copy(update={"capability": inner, "inputs": inputs}),
        hook=source.guide(
            release,
            seed=req.seed,
            clean=clean,
        ),
        capture=True,
    )
    reference = source.grid.to(result.sample.grid.dtype)
    if not torch.equal(result.sample.grid[:, :, locked], reference[:, :, locked]):
        raise RuntimeError("protected latent cells changed")
    if torch.equal(result.sample.grid, reference):
        raise RuntimeError("no editable latent cells changed")
    result.metrics["guided_cells"] = {
        "editable": int((~locked).sum()),
        "total": locked.numel(),
        "locked_unchanged": True,
        "stage": "after denoising, before optional latent refinement",
    }
    result.release = release
    return result


def _offsets(req):
    path = req.inputs.path
    t = torch.linspace(0, 1, req.capability.model.frames)
    if len(path) == 2:
        t = t.square() * (3 - 2 * t)
    offsets = torch.tensor([center(path, float(pos)) for pos in t])
    offsets = offsets - offsets[0]
    if not offsets.any():
        raise ValueError("camera path is stationary at all sampled frames")
    return offsets


def _camera(req, source, original, foreground, depth, vae, offsets, capture):
    model = req.capability.model
    release = None
    camera = {"offsets": offsets.tolist()}
    if req.capability.program.op == "reframe-fast":
        grid = reframe(source.grid.cuda(), foreground, depth, offsets)
        if torch.equal(grid.cpu(), source.grid):
            raise RuntimeError("camera path has no visible background to edit")
        edited = Sample(model, grid)
        method = "six-plane H3 latent camera"
    else:
        layers = []
        for layer in req.inputs.rigid_layers:
            parts = track_group(original, _boxes(layer.tracks, req.inputs.size))
            _check_tracked_mask_leaks(
                parts,
                label="rigid layer",
                starts=tuple(t[0] for t in layer.tracks),
                offset=0,
            )
            resolve_overlap(foreground, parts)
            layers.append((layer.disparity, torch.from_numpy(parts)))
        combined = torch.as_tensor(foreground)
        for _, matte in layers:
            combined = torch.maximum(combined, matte)
        exposure = None
        if req.capability.program.repair is not None or capture:
            exposure = torch.zeros((2, *foreground.shape), dtype=torch.bool)
        edited = encode(
            vae,
            model,
            original,
            edit_features=encoder_camera(
                foreground,
                depth,
                offsets,
                background=background_taps(original, combined, vae.encoder.conv_in),
                rigid_layers=layers,
                exposure=exposure,
            ),
            separate_time=True,
        )
        if exposure is not None:
            missing, fixed = exposure
            patch_locked = _expand_to_patches(
                subject_mask(fixed.float()) | subject_mask(foreground)
            )
            allowed = _expand_to_patches(subject_mask(missing.float())) & ~patch_locked
            camera["disocclusion"] = {
                "cells": int(allowed.sum()),
                "total": allowed.numel(),
            }
            if req.capability.program.repair is not None:
                release = allowed.float() * float(req.capability.program.repair)
        method = "H3 encoder.conv_in camera with temporal background recovery"
    return edited, {**camera, "edit": method}, release


def _check_tracked_mask_leaks(
    matte: np.ndarray, *, label: str, starts: tuple[int, ...] = (0,), offset: int = 0
) -> None:
    """Fail closed when SAM2/tracker masks explode inside the active edit window."""
    from .analysis import detect_mask_leaks
    from .motion import track_centroids

    total = len(matte)
    if total < 2:
        return
    centers = tuple(
        track_centroids([plane >= 0.5])[0] if plane.max() >= 0.5 else None
        for plane in matte
    )
    cuts = sorted({0, *(int(s) for s in starts if 0 < int(s) < total), total})
    bindings = tuple(
        {"start": a, "stop": b, "frame": a, "source": "box", "tracker": "sam2"}
        for a, b in pairwise(cuts)
    )
    diag = detect_mask_leaks(matte, centers, bindings=bindings)
    if diag["leak_detected"]:
        leaked = [(a + offset, b + offset) for a, b in diag["leaked_intervals"]]
        raise ValueError(
            f"tracked {label} mask leaked on frames {leaked} "
            f"(max area ratio {diag['max_area_ratio']:.2f}x); "
            "narrow the edit window to a stable interval or re-prompt the subject"
        )


def _boxes(tracks, size):
    return [(i, *(np.asarray(coords) * (*size, *size))) for i, *coords in tracks]


def _object_layer(
    inputs, matte, background, protected, mode, *, warp=None, destination_protected=None
):
    """Compile the same motion for a portable shot or a caller-supplied track."""
    from .object_motion import motion_support, object_transport

    def expand(values):
        if not values:
            return None
        if len(values) == 1:
            return values * len(matte)
        return values

    options = {
        "mode": mode,
        "angles": expand(inputs.angles),
        "scales": expand(inputs.scales),
        "framing": inputs.framing,
        "warp": warp,
    }
    taps, target, source = object_transport(
        inputs,
        matte,
        background,
        protected=protected,
        margin=2,
        destination_protected=destination_protected,
        **options,
    )
    support = motion_support(matte, target, protected, **options)
    path = () if mode == "remove" else inputs.path or source
    record = {
        "source": source,
        "target": [(t, *center(path, t)) for t, *_ in source] if path else [],
        "mode": mode,
        "framing": inputs.framing,
        "angles": inputs.angles,
        "scales": inputs.scales,
        "deformation": warp is not None,
    }
    if mode != "remove":
        # Only this first-frame box initializes tracking. Never feed the route to it.
        y, x = torch.where(target[0] >= 0.5)
        h, w = target.shape[-2:]
        record["output_seed"] = (
            [
                int(x.min()) / w,
                int(y.min()) / h,
                (int(x.max()) + 1) / w,
                (int(y.max()) + 1) / h,
            ]
            if len(x)
            else None
        )
    if inputs.goal and mode != "remove":
        record["goal"] = inputs.goal.model_dump(mode="json")
    return taps, target, support, record


def _move_object(runtime, request, frames):
    """Transform tracked subjects while preserving unselected regions."""
    from .object_motion import (
        clean_track,
        motion_release,
        within_window,
    )

    cap, inputs = request.capability, request.inputs
    start, stop = cap.program.motion_frames or (0, len(frames))
    active = frames[start:stop]
    box = (0, *inputs.target_region)
    matte = clean_track(track_group(active, _boxes([box], inputs.size)))
    _check_tracked_mask_leaks(matte, label="target", starts=(0,), offset=start)
    protected = None
    if inputs.protect:
        protected = track_group(frames[:stop], _boxes(inputs.protect, inputs.size))[
            start:
        ]
        p_starts = tuple(max(0, p[0] - start) for p in inputs.protect if p[0] < stop)
        _check_tracked_mask_leaks(
            protected,
            label="protect",
            starts=p_starts or (0,),
            offset=start,
        )
    vae, reused = _acquire_vae(runtime)
    vae_weights_source = getattr(vae, "_lsp_weights_source", None)
    components = SimpleNamespace(components={"vae": vae})
    try:
        before = weights(components)
        background = background_taps(
            active,
            matte if protected is None else np.maximum(matte, protected),
            vae.encoder.conv_in,
            offsets=inputs.camera_offsets or None,
        )
        mode = cap.program.mode or "move"
        taps, target, support, motion = _object_layer(
            inputs, matte, background, protected, mode
        )
        if not support.any():
            raise ValueError("object is already on the requested path")
        if mode == "copy":
            # Hold both instances during local resampling.
            keep = np.where(target.numpy() > 0, 0, matte)
            protected = keep if protected is None else np.maximum(protected, keep)
        shadow_halo = 1
        repair = cap.program.repair
        halo_strength = min(float(repair), 0.65) if repair is not None else None
        release = None
        if repair is not None:
            release = motion_release(
                support,
                target,
                protected,
                start,
                len(frames),
                repair,
                shadow_halo=shadow_halo,
                halo_strength=halo_strength,
            )
            if (release == 1).all():
                raise ValueError("object motion repair leaves no reference context")
        draft = encode(
            vae,
            cap.model,
            frames,
            edit_features=within_window(taps, start, stop),
            separate_time=True,
        )
        del taps, background
        guided = release is not None and bool(release.any())
        if not guided:
            if getattr(getattr(runtime, "adapter", None), "pictures", ()):
                raise ValueError("picture references require active denoising cells")
            result = Result(decode(vae, draft), {}, cap.model.revision, draft)
            if repair is not None:
                _record_repair_skipped(
                    result, "no unprotected motion cells", cap.selections
                )
        after = weights(components)
        if before != after:
            raise RuntimeError("VAE weights changed")
    finally:
        vae = None
        components = None
        if not reused:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    if guided:
        result = _guided(runtime, request, draft, release)
    elif vae_weights_source is not None:
        result.metrics.setdefault("weights_source", dict(vae_weights_source))
    if repair is not None:
        result.metrics["shadow_halo"] = shadow_halo
        result.metrics["halo_strength"] = halo_strength
    result.metrics.update(
        edit="H3 encoder.conv_in object transport",
        aligned_background=bool(inputs.camera_offsets),
        segmentation=SAM2_REVISION,
        encoder={"weights_before": before, "weights_after": after},
        motion={"frames": [start, stop], **motion},
    )
    return result


def _extend(runtime, request, source, frames, *, source_audio=(None, None)):
    """Condition the next shot on a complete causal window of the previous one."""
    program = request.capability.program
    end = program.after_frames or len(frames)
    start = end - program.overlap
    index = start // 17 * 5
    count = program.context_slices
    audit = {}
    if source is None or start % 17:
        # Re-encode only when the chosen cut and the original temporal grid disagree.
        vae, reused = _acquire_vae(runtime)
        components = SimpleNamespace(components={"vae": vae})
        try:
            before = weights(components)
            clip = frames[start:end] + [frames[end - 1]] * (
                len(frames) - program.overlap
            )
            source = encode(vae, request.capability.model, clip)
            if before != weights(components):
                raise RuntimeError("VAE weights changed")
            audit["encoder"] = {"weights_before": before, "weights_after": before}
        finally:
            vae = None
            components = None
            if not reused:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        index = 0
    grid = torch.zeros_like(source.grid)
    grid[:, :, :count] = source.grid[:, :, index : index + count]
    release = torch.ones(grid.shape[2:])
    release[:count] = 0
    result = _guided(runtime, request, Sample(source.model, grid), release)
    muted = getattr(getattr(runtime, "adapter", None), "audio", True) is False
    if muted:
        result._use_source_audio((None, None))
        result._join(frames[:end] + result.frames[program.overlap :])
    else:
        seq_audio, seq_rate = join_audio(
            source_audio,
            (result.audio, result.sample_rate),
            cut=end,
            overlap=program.overlap,
            fps=24,
        )
        result._join(
            frames[:end] + result.frames[program.overlap :],
            audio=seq_audio,
            sample_rate=seq_rate,
        )
        if result.audio is None:
            result.metrics["audio_source"] = "silent"
    result.metrics.update(
        edit="clean temporal continuation",
        context_frames=program.overlap,
        context_slices=count,
        source_cut=end,
        **audit,
    )
    return result


def edit(runtime, request, directory, *, capture):
    start = time.monotonic()
    cap, inputs = request.capability, request.inputs
    continuing = cap.program.op == "continue"
    setting = cap.program.op == "change-setting"
    moving = cap.program.op == "move-object"
    offsets = None if setting or continuing or moving else _offsets(request)
    source, frames, report = read_clip(
        directory, inputs.size, provenance=True, frames=cap.model.frames
    )
    muted = getattr(getattr(runtime, "adapter", None), "audio", True) is False
    source_audio = (
        (None, None)
        if muted
        else _read_source_audio(directory, frames=len(frames), fps=24)
    )
    if continuing:
        result = _extend(runtime, request, source, frames, source_audio=source_audio)
    elif moving:
        result = _move_object(runtime, request, frames)
    else:
        result = _tracked(runtime, request, source, frames, offsets, capture)
    if not continuing:
        if muted:
            result._use_source_audio((None, None))
        elif source_audio[0] is not None:
            result._use_source_audio(source_audio)
        elif result.audio is None:
            result.metrics["audio_source"] = "silent"
    result.metrics.update(
        request=request.model_dump(mode="json"),
        capability_digest=cap.digest,
        custom_hook=bool(result.metrics.get("external_attention")),
        source_sha256=report["sha256"],
        source_sample_sha256=report["sample_sha256"],
        fps=24,
        generator="MiniMax H3",
        seconds=time.monotonic() - start,
        device=torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
    )
    if report.get("source_report_sha256"):
        result.metrics["source_report_sha256"] = report["source_report_sha256"]
    if not capture:
        result.sample = None
        result.release = None
        result.audio_latents = None
    return result


def _tracked(runtime, request, source, frames, offsets, capture):
    cap, inputs = request.capability, request.inputs
    setting = cap.program.op == "change-setting"
    scale = (*inputs.size, *inputs.size)
    box = np.asarray(inputs.target_region) * scale
    protect = _boxes(inputs.protect, inputs.size)
    foreground, depth = analyze(frames, box, protect=protect)
    _check_tracked_mask_leaks(
        foreground,
        label="foreground",
        starts=(0, *(p[0] for p in protect)),
        offset=0,
    )
    audit = {}
    repair = False
    vae = None
    reused = False
    vae_weights_source = None
    try:
        if not setting or source is None:
            vae, reused = _acquire_vae(runtime)
            vae_weights_source = getattr(vae, "_lsp_weights_source", None)
            components = SimpleNamespace(components={"vae": vae})
            try:
                before = weights(components)
                if source is None and cap.program.op != "reframe":
                    source = encode(vae, cap.model, frames)
                if not setting:
                    source, camera, release = _camera(
                        request,
                        source,
                        frames,
                        foreground,
                        depth,
                        vae,
                        offsets,
                        capture,
                    )
                    repair = release is not None and bool(release.any())
                    if not repair:
                        if getattr(getattr(runtime, "adapter", None), "pictures", ()):
                            raise ValueError(
                                "picture references require active denoising cells"
                            )
                        result = Result([], camera, cap.model.revision, source)
                        if release is not None:
                            _record_repair_skipped(
                                result, "no exposed unprotected cells", cap.selections
                            )
                        if not cap.program.refine_return:
                            result._decoded(decode(vae, source))
                after = weights(components)
                if before != after:
                    raise RuntimeError("VAE weights changed")
                audit = {"weights_before": before, "weights_after": after}
            finally:
                components = None
                if setting or repair or not cap.program.refine_return:
                    vae = None
                    if not reused:
                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
        if setting:
            result = _setting(runtime, request, source, foreground)
        elif repair:
            result = _guided(runtime, request, source, release)
            result.metrics.update(camera)
        if setting or repair:
            if audit:
                result.metrics["encoder"] = audit
        else:
            result.metrics.update(audit)
            if vae_weights_source is not None:
                result.metrics.setdefault("weights_source", dict(vae_weights_source))
        if cap.program.refine_return:
            from .refine import refine_return

            moved_components = []
            if repair:
                pipe = runtime.adapter.load()
                ensure = getattr(pipe.vae, "_lsp_ensure_onloaded", None)
                manager = getattr(pipe, "_components_manager", None)
                managed = (
                    (
                        manager is not None
                        and getattr(manager, "_auto_offload_enabled", False)
                    )
                    or hasattr(pipe.vae, "_hf_hook")
                    or hasattr(getattr(pipe, "transformer", None), "_hf_hook")
                )
                if getattr(pipe, "_lsp_offload_plan", None) is not None or callable(
                    ensure
                ):
                    ensure_vae_onloaded(pipe.vae, backward=True)
                    vae = pipe.vae
                elif managed:
                    # ComponentsManager auto-offload owns device placement; never raw .to("cpu").
                    vae = pipe.vae
                else:
                    for attr in ("transformer", "text_encoder"):
                        comp = getattr(pipe, attr, None)
                        if isinstance(comp, torch.nn.Module):
                            prev = _module_device(comp)
                            if prev is not None and prev.type != "cpu":
                                moved_components.append((comp, prev))
                                comp.to("cpu")
                    if moved_components and torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    vae = pipe.vae
                    prev_vae = _vae_device(vae)
                    if prev_vae is not None and prev_vae.type != "cuda":
                        moved_components.append((vae, prev_vae))
                        vae.to("cuda")
                reused = True
            try:
                components = SimpleNamespace(components={"vae": vae})
                before = weights(components)
                result.sample, info = refine_return(vae, result.sample, frames)
                result._decoded(decode(vae, result.sample))
                if before != weights(components):
                    raise RuntimeError("VAE weights changed during return refinement")
                result.metrics["return_refinement"] = info
            finally:
                components = None
                for comp, prev in reversed(moved_components):
                    comp.to(prev)
                if moved_components and torch.cuda.is_available():
                    torch.cuda.empty_cache()
    finally:
        if vae is not None and not reused:
            vae = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    result.metrics.update(
        segmentation=SAM2_REVISION,
        depth=DEPTH_REVISION,
    )
    if capture:
        result.guides = tuple(
            (
                i,
                Image.fromarray((foreground[i] * 255).round().astype(np.uint8)),
                Image.fromarray((depth[i] * 255).round().astype(np.uint8)),
            )
            for i in (0, len(frames) // 2, len(frames) - 1)
        )
    return result
