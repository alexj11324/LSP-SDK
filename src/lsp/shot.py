"""Replayable H3 shot edits on an explicit local source."""

import hashlib
import json
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import imageio_ffmpeg
import numpy as np
import torch
from PIL import Image

from .camera import background_taps, encoder_camera, reframe, subject_mask
from .contracts import MODELS, Program
from .ops import center
from .runtime import Result, weights
from .scene import Sample, decode, encode
from .seams import heal_edges
from .vision import DEPTH_REVISION, SAM2_REVISION, analyze, resolve_overlap, track_group


def _sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def source_digests(path):
    path = Path(path)
    if path.is_file():
        return {"source_sha256": _sha256(path), "source_sample_sha256": None}
    return {
        "source_sha256": _sha256(path / "video.mp4"),
        "source_sample_sha256": _sha256(path / "sample.safetensors"),
    }


def read_clip(directory, size=None):
    """Read a single 124-frame shot. Refuse incompatible assets before GPU loading."""
    path = Path(directory)
    source = None
    model = MODELS["minimax-h3"]
    digests = source_digests(path)
    if path.is_dir():
        report = json.loads((path / "run.json").read_text())
        for name, field in (
            ("video.mp4", "sha256"),
            ("sample.safetensors", "sample_sha256"),
        ):
            if digests["source_" + field] != report.get(field):
                raise ValueError(f"mismatched source {name}")
        source = Sample.load(path / "sample.safetensors")
        if source.model != model:
            raise ValueError("expected a captured MiniMax H3 video")
        path = path / "video.mp4"
    else:
        report = {"sha256": digests["source_sha256"], "sample_sha256": None}
    # Inspect decoded timestamps, not packet order or the container's average
    # frame rate. One extra frame is enough to reject an oversized source.
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-nostdin",
        "-loglevel",
        "error",
        "-xerror",
        "-i",
        str(path.resolve()),
        "-map",
        "0:v:0",
        "-frames:v",
        str(model.frames + 1),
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
    model.grid_shape(canvas)
    if (source and source.size != canvas) or (size and size != canvas):
        raise ValueError("source resolution does not match the requested H3 canvas")
    pts = [int(line.split(",")[2]) for line in info if not line.startswith("#")]
    if len(pts) != model.frames or any(
        abs(t - pts[0] - i * 1000) > 24 for i, t in enumerate(pts)
    ):
        raise ValueError("expected 124 frames at constant 24 fps")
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
    from diffusers import AutoencoderKLMiniMaxH3
    from huggingface_hub import snapshot_download

    model = MODELS["minimax-h3"]
    root = snapshot_download(
        model.id, revision=model.revision, allow_patterns=["vae/*"]
    )
    return (
        AutoencoderKLMiniMaxH3.from_pretrained(
            Path(root) / "vae", torch_dtype=torch.float32, use_safetensors=True
        )
        .eval()
        .requires_grad_(False)
        .to("cuda")
    )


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
    locked = release == 0
    if locked.all():
        raise ValueError("no editable latent cells after tracking")
    # Reuse the normal sampler with the scene guide in place of declarative re-noising.
    loop = Program(op="renoise", start=0, stop=cap.steps, strength=1.0)
    inner = cap.model_copy(update={"program": loop})
    inputs = req.inputs.model_copy(
        update={"protect": (), "rigid_layers": (), "regions": (), "path": ()}
    )
    result = runtime.execute(
        req.model_copy(update={"capability": inner, "inputs": inputs}),
        hook=source.guide(
            release,
            seed=req.seed,
            clean=bool(cap.program.clean or cap.program.op == "continue"),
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
        "stage": "after denoising, before optional return refinement and seam correction",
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
            allowed = (
                subject_mask(missing.float())
                & ~subject_mask(fixed.float())
                & ~subject_mask(foreground)
            )
            camera["disocclusion"] = {
                "cells": int(allowed.sum()),
                "total": allowed.numel(),
            }
            if req.capability.program.repair is not None:
                release = allowed.float() * req.capability.program.repair
        method = "H3 encoder.conv_in camera with temporal background recovery"
    return edited, {**camera, "edit": method}, release


def _boxes(tracks, size):
    return [(i, *(np.asarray(coords) * (*size, *size))) for i, *coords in tracks]


def _move_object(runtime, request, frames):
    """Change a subject's position without applying a camera transform to the shot."""
    from .object_motion import (
        clean_track,
        keep_surroundings,
        motion_release,
        motion_support,
        object_transport,
        within_window,
    )

    cap, inputs = request.capability, request.inputs
    start, stop = cap.program.motion_frames or (0, len(frames))
    active = frames[start:stop]
    box = (0, *inputs.target_region)
    matte = clean_track(track_group(active, _boxes([box], inputs.size)))
    protected = None
    if inputs.protect:
        protected = track_group(frames[:stop], _boxes(inputs.protect, inputs.size))[
            start:
        ]
    vae = load_vae()
    components = SimpleNamespace(components={"vae": vae})
    before = weights(components)
    background = background_taps(
        active,
        matte if protected is None else np.maximum(matte, protected),
        vae.encoder.conv_in,
    )
    # One pixel for the H3 stem's 3x3 spatial filter, one for soft segmentation edges.
    taps, target, source_path = object_transport(
        inputs, matte, background, protected=protected, margin=2
    )
    support = motion_support(matte, target, protected)
    if not support.any():
        raise ValueError("object is already on the requested path")
    draft = encode(
        vae,
        cap.model,
        frames,
        edit_features=within_window(taps, start, stop),
        separate_time=True,
    )
    del taps, background
    repair = cap.program.repair
    release = None
    if repair is not None:
        release = motion_release(support, target, protected, start, len(frames), repair)
    guided = release is not None and bool(release.any())
    if not guided:
        result = Result(decode(vae, draft), {}, cap.model.revision, draft)
        if repair is not None:
            result.metrics["repair_skipped"] = "no unprotected motion cells"
    after = weights(components)
    if before != after:
        raise RuntimeError("VAE weights changed")
    del vae, components
    if guided:
        result = _guided(runtime, request, draft, release)
    result.frames = keep_surroundings(
        frames, result.frames, support, protected, start, radius=12 if guided else 4
    )
    result.metrics.update(
        edit="H3 encoder.conv_in object transport",
        segmentation=SAM2_REVISION,
        encoder={"weights_before": before, "weights_after": after},
        motion={
            "frames": [start, stop],
            "source": source_path,
            "target": [(t, *center(inputs.path, t)) for t, *_ in source_path],
        },
        sample_stage="before restoring unedited RGB surroundings",
    )
    return result


def _heal(frames, edited, foreground):
    for i in range(0, len(frames), 4):
        span = slice(i, i + 4)
        ref, work = (
            torch.from_numpy(np.asarray(batch)).permute(0, 3, 1, 2).cuda().float() / 255
            for batch in (frames[span], edited[span])
        )
        pixels = heal_edges(ref, work, torch.from_numpy(foreground[span]).cuda())
        pixels = (pixels.permute(0, 2, 3, 1) * 255).round().byte().cpu().numpy()
        edited[span] = [Image.fromarray(f) for f in pixels]


def _extend(runtime, request, source, frames):
    """Condition the next shot on a complete causal window of the previous one."""
    program = request.capability.program
    end = program.after_frames or len(frames)
    start = end - program.overlap
    index = start // 17 * 5
    count = program.context_slices
    audit = {}
    if source is None or start % 17:
        # Re-encode only when the chosen cut and the original temporal grid disagree.
        vae = load_vae()
        components = SimpleNamespace(components={"vae": vae})
        before = weights(components)
        clip = frames[start:end] + [frames[end - 1]] * (len(frames) - program.overlap)
        source = encode(vae, request.capability.model, clip)
        if before != weights(components):
            raise RuntimeError("VAE weights changed")
        audit["encoder"] = {"weights_before": before, "weights_after": before}
        del vae, components
        index = 0
    grid = torch.zeros_like(source.grid)
    grid[:, :, :count] = source.grid[:, :, index : index + count]
    release = torch.ones(grid.shape[2:])
    release[:count] = 0
    result = _guided(runtime, request, Sample(source.model, grid), release)
    result.sequence = frames[:end] + result.frames[program.overlap :]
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
    source, frames, report = read_clip(directory, inputs.size)
    if continuing:
        result = _extend(runtime, request, source, frames)
    elif moving:
        result = _move_object(runtime, request, frames)
    else:
        result = _tracked(runtime, request, source, frames, offsets, capture)
    result.metrics.update(
        request=request.model_dump(mode="json"),
        capability_digest=cap.digest,
        custom_hook=False,
        source_sha256=report["sha256"],
        source_sample_sha256=report["sample_sha256"],
        fps=24,
        generator="MiniMax H3",
        seconds=time.monotonic() - start,
        device=torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
    )
    if not capture:
        result.sample = None
        result.release = None
    return result


def _tracked(runtime, request, source, frames, offsets, capture):
    cap, inputs = request.capability, request.inputs
    setting = cap.program.op == "change-setting"
    scale = (*inputs.size, *inputs.size)
    box = np.asarray(inputs.target_region) * scale
    protect = _boxes(inputs.protect, inputs.size)
    foreground, depth = analyze(frames, box, protect=protect)
    audit = {}
    repair = False
    if not setting or source is None:
        vae = load_vae()
        components = SimpleNamespace(components={"vae": vae})
        before = weights(components)
        if source is None and cap.program.op != "reframe":
            source = encode(vae, cap.model, frames)
        if not setting:
            source, camera, release = _camera(
                request, source, frames, foreground, depth, vae, offsets, capture
            )
            repair = release is not None and bool(release.any())
            if not repair:
                result = Result([], camera, cap.model.revision, source)
                if release is not None:
                    result.metrics["repair_skipped"] = "no exposed unprotected cells"
                if not cap.program.refine_return:
                    result.frames = decode(vae, source)
        after = weights(components)
        if before != after:
            raise RuntimeError("VAE weights changed")
        audit = {"weights_before": before, "weights_after": after}
        del components
        if setting or repair:
            del vae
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
    if cap.program.refine_return:
        from .refine import refine_return

        if repair:
            pipe = runtime.adapter.load()
            pipe.transformer.to("cpu")
            pipe.text_encoder.to("cpu")
            vae = pipe.vae.to("cuda")
        components = SimpleNamespace(components={"vae": vae})
        before = weights(components)
        result.sample, info = refine_return(vae, result.sample, frames)
        result.frames = decode(vae, result.sample)
        if before != weights(components):
            raise RuntimeError("VAE weights changed during return refinement")
        result.metrics["return_refinement"] = info
    _heal(frames, result.frames, foreground)
    result.metrics.update(
        segmentation=SAM2_REVISION,
        depth=DEPTH_REVISION,
        rgb_seam_width=16,
        sample_stage="before RGB seam correction",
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
