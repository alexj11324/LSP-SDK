"""A shared screen, clock and set of tracks for trusted H3 edit programs."""

import gc
import hashlib
import time
from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial
from os import PathLike
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from . import appearance, shot
from .analysis import analyze
from .audio import read_audio
from .camera import background_taps, subject_mask
from .community import community_only, community_source
from .contracts import (
    MODELS,
    Capability,
    Inputs,
    Request,
    ShotProgram,
    h3_model,
    is_h3,
    is_valid_h3_frames,
)
from .object_motion import _poses, within_window
from .offload import ensure_vae_onloaded
from .ops import _align_release_to_patches, _expand_to_patches
from .optics import CameraPath
from .repair import repair_release
from .runtime import Result, Runtime, _sdk_digest, weights
from .scene import Sample, decode, encode
from .subject import Subject


def _check_subject_stability(subject, *, allow_leaked=False):
    if type(allow_leaked) is not bool:
        raise TypeError("allow_leaked_mask must be boolean")
    if allow_leaked or not isinstance(subject, Subject):
        return
    track = subject.track
    tracker_sourced_in = getattr(track, "tracker_sourced_in", None)
    if callable(tracker_sourced_in):
        if not tracker_sourced_in(subject.first, subject.stop):
            return
    elif not getattr(track, "tracker_sourced", False):
        return
    overlap = track.leaked_in(subject.first, subject.stop)
    if overlap:
        ratio = track.diagnostics.get("max_area_ratio", 0.0)
        raise ValueError(
            f"{subject.name} has leaked tracking masks on frames {list(overlap)} "
            f"(max area ratio {ratio:.2f}x); narrow the window with .during(start, stop), "
            "call .during_trusted(), rebind the track, or pass allow_leaked_mask=True"
        )


def _mask(mask, shape, *, allow_leaked=False):
    if isinstance(mask, Subject):
        _check_subject_stability(mask, allow_leaked=allow_leaked)
        region = torch.zeros(shape, dtype=torch.bool)
        region[mask.first : mask.stop] = torch.as_tensor(mask.matte >= 0.5)
        return region
    field = torch.as_tensor(mask, device="cpu")
    if field.shape != shape or field.dtype != torch.bool:
        raise ValueError("expected a subject or a matching boolean THW mask")
    return field


def _soft_mask(value, shape, *, allow_leaked=False):
    if isinstance(value, Subject):
        _check_subject_stability(value, allow_leaked=allow_leaked)
        matte = torch.as_tensor(value.matte, device="cpu", dtype=torch.float32)
        if not torch.isfinite(matte).all():
            raise ValueError("subject matte contains non-finite values")
        if (
            value.first < 0
            or value.stop > shape[0]
            or matte.shape != (value.stop - value.first, *shape[1:])
        ):
            raise ValueError("subject matte shape does not match scene frames")
        region = torch.zeros(shape, dtype=torch.float32)
        # Suppress SAM2 sigmoid background tails (< 0.5) strictly to 0.0 while
        # preserving a smooth continuous foreground boundary ramp on [0.5, 1.0].
        region[value.first : value.stop] = ((matte - 0.5) * 2.0).clamp(0.0, 1.0)
        return region
    field = torch.as_tensor(value, device="cpu").detach()
    if field.shape != shape or field.is_complex():
        raise ValueError("expected a subject or a matching THW mask in [0, 1]")
    if field.dtype == torch.bool:
        return field.to(dtype=torch.float32)
    if not (
        field.is_floating_point()
        or field.dtype
        in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)
    ):
        raise ValueError("expected a subject or a matching THW mask in [0, 1]")
    field = field.to(dtype=torch.float32)
    if not torch.isfinite(field).all() or field.amin() < 0.0 or field.amax() > 1.0:
        raise ValueError("expected a subject or a matching THW mask in [0, 1]")
    return field


def _digest(value):
    data = np.ascontiguousarray(value)
    digest = hashlib.sha256(f"{data.dtype}:{data.shape}".encode())
    digest.update(data)
    return digest.hexdigest()


def _source_track(audio):
    if audio is None or audio is False:
        return None, None
    if isinstance(audio, tuple) and len(audio) == 2:
        pcm, rate = audio
        if pcm is None and rate is None:
            return None, None
        if type(rate) is not int or rate <= 0:
            raise ValueError("source audio requires a positive integer sample rate")
        if not isinstance(pcm, torch.Tensor) or not pcm.is_floating_point():
            raise TypeError("source audio requires a floating torch.Tensor")
        if pcm.ndim == 3 and pcm.shape[0] == 1:
            pcm = pcm[0]
        if pcm.ndim == 1:
            pcm = pcm[None]
        if pcm.ndim != 2 or pcm.shape[0] not in (1, 2) or not pcm.shape[1]:
            raise ValueError(
                "expected nonempty mono or stereo channel-first source audio"
            )
        pcm = pcm.detach().to(device="cpu", dtype=torch.float32).clone().contiguous()
        if not torch.isfinite(pcm).all():
            raise ValueError("non-finite source audio samples")
        return pcm, rate
    raise ValueError("audio must be None, False, or a (pcm, sample_rate) tuple")


@dataclass
class _Draft:
    sample: Sample
    metadata: dict
    release: torch.Tensor | None = None
    regions: object | None = None
    feedback: tuple | None = None
    repair: tuple | None = None


class Scene:
    """Plan edits in source time. Render all object layers from one frozen source."""

    def __init__(self, source, *, audio=None, **options):
        self.source_sha256 = None
        source_audio = _source_track(audio) if audio is not None else (None, None)
        if isinstance(source, (str, PathLike)):
            if options.get("fps", 24) != 24:
                raise ValueError("H3 source clips use 24 fps")
            source_path = source
            _, source, info = shot.read_clip(source_path)
            self.source_sha256 = info["sha256"]
            if audio is None:
                source_audio = read_audio(source_path, frames=len(source), fps=24)
        self._source_audio = source_audio
        self._rgb_sha256 = hashlib.sha256(np.ascontiguousarray(source)).hexdigest()
        self.analysis = analyze(source, **options)
        self.frames = self.analysis.frames
        self.fps = self.analysis.fps
        self.size = self.frames.shape[2:0:-1]
        self.camera = CameraPath(len(self.frames))
        self._subjects = {}
        self._order = ()

    def find(self, name):
        if name not in self._subjects:
            self._subjects[name] = Subject(self.analysis.find(name), self.fps)
        else:
            self._subjects[name].track = self.analysis.find(name)
        return self._subjects[name]

    def stack(self, *names):
        """Declare the back-to-front order of overlapping target subjects."""
        if len(set(names)) != len(names) or any(
            name not in self._subjects for name in names
        ):
            raise ValueError("expected distinct subject names from this scene")
        self._order = names
        return self

    def world(self, cameras, depth, *, units):
        """Ground this scene's existing measurements using calibrated axial depths."""
        from .world import WorldScene

        return WorldScene(self.analysis, cameras, depth, units=units)

    def replace(self, original, donor):
        """Remove one track and place a copy of another on its path."""
        a, b = self.find(original), self.find(donor)
        if a is b or a.mode or b.mode or a.locked:
            raise ValueError(
                "select distinct unedited tracks and an unlocked destination"
            )
        path = a.path
        b.during(a.first, a.stop).copy(path)
        a.remove()
        return b

    def plan(self, camera=None, *, allow_leaked_mask=False):
        """Resolve the final screen coordinates and check every requirement before model loading."""
        if type(allow_leaked_mask) is not bool:
            raise TypeError("allow_leaked_mask must be boolean")
        if camera is not None and (
            not isinstance(camera, CameraPath) or camera.frames != len(self.frames)
        ):
            raise ValueError("camera and source must share a frame clock")
        if (
            hashlib.sha256(np.ascontiguousarray(self.frames)).hexdigest()
            != self._rgb_sha256
        ):
            raise ValueError("source RGB changed after analysis")
        plans = {}
        for obj in self._subjects.values():
            obj.track = self.analysis.find(obj.name)
            if obj.mode or obj.locked:
                _check_subject_stability(obj, allow_leaked=allow_leaked_mask)
            if not obj.mode:
                continue
            if any(obj.first < cut < obj.stop for cut in self.analysis.cuts):
                raise ValueError("split the object edit at the scene cut")
            if any(p is None for p in obj.centers):
                raise ValueError(
                    f"{obj.name} is missing in the selected source interval"
                )
            disparity = None
            if self.analysis.depth is not None and camera is not None:
                depth = self.analysis.depth[obj.first : obj.stop]
                disparity = [
                    float(np.median(d[m >= 0.5])) for d, m in zip(depth, obj.matte)
                ]
            plans[obj.name] = obj.plan(camera, disparity=disparity)
        return plans

    def compile(
        self,
        stem,
        *,
        camera=None,
        align=False,
        protect=None,
        grade=None,
        allow_leaked_mask=False,
    ):
        """Build chunked H3 editors without running the VAE or denoiser."""
        return _Layers(
            self,
            self.plan(camera, allow_leaked_mask=allow_leaked_mask),
            stem,
            camera,
            align,
            protect,
            grade,
            allow_leaked_mask=allow_leaked_mask,
        )

    def render(
        self,
        *,
        camera=None,
        align=False,
        protect=None,
        grade=None,
        redraw=None,
        appearance=None,
        feedback=None,
        auto_repair=False,
        vae=None,
        runtime=None,
        seed=42,
        max_steps=0,
        audio=None,
        allow_leaked_mask=False,
    ):
        """Execute the scene, optionally resampling selected cells and fitting references."""
        if type(allow_leaked_mask) is not bool:
            raise TypeError("allow_leaked_mask must be boolean")
        if not is_valid_h3_frames(len(self.frames)) or self.fps != 24:
            raise ValueError(
                "H3 rendering requires a valid H3 frame count (124..345, 17*n+5) at 24 fps"
            )
        model = h3_model(frames=len(self.frames))
        model.grid_shape(self.size)
        plans = self.plan(camera, allow_leaked_mask=allow_leaked_mask)
        if type(auto_repair) is not bool:
            raise TypeError("auto_repair must be boolean")
        if auto_repair and (camera is not None or feedback is not None):
            raise ValueError(
                "automatic repair requires a fixed view without explicit feedback"
            )
        if appearance is not None:
            from .semantic import Appearance

            if not isinstance(appearance, Appearance) or redraw is not None:
                raise ValueError("choose one Appearance or Redraw program")
            for region in appearance._regions:
                if isinstance(region.mask, Subject):
                    _check_subject_stability(
                        region.mask, allow_leaked=allow_leaked_mask
                    )
            for mask in appearance._protected:
                if isinstance(mask, Subject):
                    _check_subject_stability(mask, allow_leaked=allow_leaked_mask)
            redraw = Redraw(appearance.prompt, steps=appearance.steps, shadow_halo=0)
        if grade is not None:
            grade = dict(grade)
        if not (
            plans or camera or grade or redraw or feedback is not None or auto_repair
        ):
            raise ValueError("no edit requested")
        if feedback is not None:
            feedback = _mask(
                feedback, self.frames.shape[:3], allow_leaked=allow_leaked_mask
            )
            if not feedback.any() or camera is not None:
                raise ValueError(
                    "feedback needs visible reference pixels in the original view"
                )
        if protect is not None:
            protect = _mask(
                protect, self.frames.shape[:3], allow_leaked=allow_leaked_mask
            )
        if grade is not None and grade.get("mask") is not None:
            _soft_mask(
                grade["mask"], self.frames.shape[:3], allow_leaked=allow_leaked_mask
            )
        if redraw is not None and isinstance(redraw.mask, Subject):
            _check_subject_stability(redraw.mask, allow_leaked=allow_leaked_mask)
        if camera is not None:
            camera.editor(self.analysis.depth)

        def prepare(vae):
            layers = _Layers(
                self,
                plans,
                vae.encoder.conv_in,
                camera,
                align,
                protect,
                grade,
                allow_leaked_mask=allow_leaked_mask,
            )
            frames = layers.frames
            taps = layers.taps if layers.active else None
            release = regions = None
            if appearance is not None:
                regions = appearance.compile(
                    layers.support.shape,
                    protect=layers.protected | layers.identity,
                    resolve=layers.output_mask,
                )
                release = _align_release_to_patches(regions.release)
                if not release.any():
                    raise ValueError("appearance has no editable latent cells")
                if (release == 1).all():
                    raise ValueError("appearance leaves no reference context")
            draft = encode(
                vae, model, frames, edit_features=taps, separate_time=taps is not None
            )
            metadata = layers.report()
            metadata.update(
                source_sha256=self.source_sha256,
                source_rgb_sha256=self._rgb_sha256,
                encoder_features=layers.active,
            )
            prepared = _Draft(draft, metadata, release, regions)
            if redraw is not None and regions is None:
                prepared.release, selected = redraw.selection(layers)
                prepared.release = _align_release_to_patches(prepared.release)
                if not prepared.release.any():
                    raise ValueError("redraw has no editable latent cells")
                if (prepared.release == 1).all():
                    raise ValueError("redraw leaves no reference context")
                redraw_meta = {
                    "prompt": redraw.prompt,
                    "strength": redraw.strength,
                    "shadow_halo": redraw.shadow_halo,
                    "selection_sha256": _digest(selected),
                }
                if redraw.halo_strength is not None:
                    redraw_meta["halo_strength"] = redraw.halo_strength
                metadata["redraw"] = redraw_meta
            if feedback is not None:
                constrained = (
                    layers.protected
                    | layers.identity
                    | layers.occupied
                    | layers.vacated
                )
                editable = subject_mask(feedback.float()) & ~subject_mask(
                    constrained.float()
                )
                if not editable.any():
                    raise ValueError("feedback contains no writable latent cells")
                metadata["reference_mask_sha256"] = _digest(feedback)
                prepared.feedback = (frames, feedback, editable)
            if auto_repair:
                protected = layers.protected | layers.identity | layers.support
                if prepared.release is not None:
                    protected |= _release_to_pixel_mask(prepared.release, len(frames))
                prepared.repair = (frames, protected)
            return prepared

        return _render(
            self.size,
            prepare,
            redraw,
            vae,
            runtime,
            seed,
            max_steps,
            source_audio=self._source_audio,
            audio=audio,
            model=model,
        )


def _render(
    size,
    prepare,
    redraw,
    vae,
    runtime,
    seed,
    max_steps,
    *,
    source_audio=(None, None),
    audio=None,
    model=None,
):
    """Use the same budgets, model checks and decoder for all local scene programs."""
    if not (audio is None or audio is False or audio == "generated"):
        raise ValueError("audio must be None, False, or 'generated'")
    model = MODELS["minimax-h3"] if model is None else model
    if not is_h3(model):
        raise ValueError("expected a MiniMax H3 model")
    if runtime is not None and not is_h3(runtime.adapter.model):
        raise ValueError("expected a MiniMax H3 runtime")
    req = None if redraw is None else redraw.request(size, seed, max_steps, model=model)
    if audio == "generated":
        if req is None:
            raise ValueError(
                "generated audio requires a redraw or appearance denoising pass"
            )
        if runtime is not None and getattr(runtime.adapter, "audio", True) is False:
            raise ValueError("generated audio requires a runtime with audio enabled")
    owns_runtime = False
    if req is not None:
        if runtime is None:
            rt_options = {}
            if audio is False:
                rt_options["audio"] = False
            if model.frames != MODELS["minimax-h3"].frames:
                rt_options["frames"] = model.frames
            runtime = Runtime.local(model.id, model.revision, **rt_options)
            owns_runtime = True
        try:
            runtime.plan(req, source=True, capture=True)
        except BaseException:
            if owns_runtime:
                runtime.close()
            raise
    if type(seed) is not int or not 0 <= seed < 2**63 or type(max_steps) is not int:
        if owns_runtime:
            runtime.close()
        raise ValueError("expected an integer seed and step budget")
    if req is None and max_steps:
        if owns_runtime:
            runtime.close()
        raise ValueError("denoising requires a redraw instruction")
    if (
        req is None
        and runtime is not None
        and any(
            getattr(runtime.adapter, role, ())
            for role in ("pictures", "references", "keyframes")
        )
    ):
        raise ValueError("image conditioning requires a compatible denoising pass")
    implementation = _sdk_digest()
    begin = time.monotonic()
    try:
        lock_ctx = runtime._lock if runtime is not None else nullcontext()
        with lock_ctx:
            if runtime is not None and runtime._tainted:
                raise RuntimeError("model parameters changed")
            supplied = vae
            reused = False
            components = None
            try:
                if vae is None:
                    vae, reused = shot._acquire_vae(runtime)
                    if reused:
                        supplied = vae
                else:
                    ensure_vae_onloaded(vae)
                vae_weights_source = getattr(vae, "_lsp_weights_source", None)
                components = SimpleNamespace(components={"vae": vae})
                before = weights(components)
                prepared = prepare(vae)
                metadata = prepared.metadata
                refine = prepared.feedback is not None or prepared.repair is not None
                if weights(components) != before:
                    raise RuntimeError("encoder weights changed")
                if req is not None:
                    # Free the standalone encoder before loading the denoiser.
                    standalone = not reused and supplied is None
                    vae = None
                    components = None
                    if standalone:
                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    if prepared.regions is None:
                        result = shot._guided(
                            runtime, req, prepared.sample, prepared.release
                        )
                    else:
                        if runtime._tainted:
                            raise RuntimeError("model parameters changed")
                        with prepared.regions.attention(runtime.adapter.load()):
                            result = shot._guided(
                                runtime, req, prepared.sample, prepared.release
                            )
                        metadata["appearance"] = prepared.regions.report()
                    # The inner re-noising request alone cannot reproduce this scene.
                    for key in ("request", "capability_digest", "execution_plan"):
                        if key in result.metrics:
                            result.metrics["sampler_" + key] = result.metrics.pop(key)
                    if refine:
                        if supplied is not None:
                            vae = supplied
                            reused = True
                        else:
                            vae, reused = shot._acquire_vae(runtime)
                        ensure_vae_onloaded(vae, backward=True)
                        components = SimpleNamespace(components={"vae": vae})
                        if weights(components) != before:
                            raise RuntimeError(
                                "feedback requires the original frozen VAE"
                            )
                else:
                    result = Result([], {}, model.revision, prepared.sample)
                if prepared.feedback is not None:
                    from .refine import refine_region

                    frames, feedback, editable = prepared.feedback
                    result.sample, metadata["feedback"] = refine_region(
                        vae,
                        result.sample,
                        frames,
                        feedback,
                        editable=editable,
                    )
                if prepared.repair is not None:
                    from .repair import auto_repair

                    frames, protected = prepared.repair
                    result.sample, metadata["auto_repair"] = auto_repair(
                        vae, result.sample, frames, protect=protected
                    )
                if req is None or refine:
                    result._decoded(decode(vae, result.sample))
                    if weights(components) != before:
                        raise RuntimeError("decoder weights changed")
            finally:
                if vae is not None and not reused and supplied is None:
                    vae = None
                    components = None
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
            pipe = getattr(getattr(runtime, "adapter", None), "pipe", None)
            stamped_source = getattr(pipe, "_lsp_weights_source", None)
            if stamped_source is None:
                stamped_source = vae_weights_source
    finally:
        if owns_runtime:
            runtime.close()
    muted = audio is False or (
        runtime is not None and getattr(runtime.adapter, "audio", True) is False
    )
    if muted:
        result._use_source_audio((None, None))
    elif audio == "generated":
        result.metrics.setdefault(
            "audio_source", "generated" if result.audio is not None else "silent"
        )
    elif source_audio is not None and source_audio[0] is not None:
        result._use_source_audio(source_audio)
    elif req is None:
        result._use_source_audio((None, None))
    else:
        result.metrics.setdefault(
            "audio_source", "generated" if result.audio is not None else "silent"
        )
    if stamped_source is not None:
        metadata["weights_source"] = dict(stamped_source)
    elif community_only():
        metadata["weights_source"] = community_source()
    result.metrics.update(
        **metadata,
        sdk_source_sha256=implementation,
        model_revision=model.revision,
        seed=seed,
        generator="MiniMax H3",
        custom_hook=True,
        fps=24,
        steps=0 if req is None else req.capability.steps,
        encoder={"weights_before": before, "weights_after": before},
        seconds=time.monotonic() - begin,
    )
    return result


def _release_to_pixel_mask(release: torch.Tensor, frame_count: int) -> torch.Tensor:
    """Expand THW latent release > 0 back to pixel (T, H, W) along H3 causal windows."""
    from .regions import _windows

    _, h, w = release.shape
    mask = torch.zeros((frame_count, h * 16, w * 16), dtype=torch.bool)
    for span, cells in zip(_windows(frame_count), release > 0, strict=True):
        mask[span] = cells.repeat_interleave(16, 0).repeat_interleave(16, 1)
    return mask


_UNSET = object()


class Redraw:
    """Prompt-guided resampling inside an explicit mask or newly revealed areas."""

    def __init__(
        self,
        prompt,
        *,
        mask=None,
        strength=0.65,
        steps,
        shadow_halo=_UNSET,
        halo_strength=None,
    ):
        if type(strength) not in (int, float) or not 0 < strength <= 1:
            raise ValueError("expected strength in (0, 1]")
        if shadow_halo is _UNSET:
            shadow_halo = 0 if mask is not None else 1
        if type(shadow_halo) is not int or not 0 <= shadow_halo <= 4:
            raise ValueError("shadow_halo must be an integer in [0, 4]")
        if mask is not None and shadow_halo != 0:
            raise ValueError("shadow_halo is only supported when mask is None")
        if halo_strength is not None:
            if type(halo_strength) not in (int, float) or not 0 < halo_strength <= 1:
                raise ValueError("expected halo_strength in (0, 1]")
            if mask is not None:
                raise ValueError("halo_strength is only supported when mask is None")
            if shadow_halo == 0:
                raise ValueError("halo_strength requires shadow_halo > 0")
        self.prompt = prompt
        self.mask = mask
        self.strength = strength
        self.steps = steps
        self.shadow_halo = shadow_halo
        self.halo_strength = (
            None
            if shadow_halo == 0
            else (
                min(float(strength), 0.65)
                if halo_strength is None
                else float(halo_strength)
            )
        )

    def request(self, size, seed, max_steps, *, model=None):
        model = MODELS["minimax-h3"] if model is None else model
        if not is_h3(model):
            raise ValueError("expected a MiniMax H3 model")
        cap = Capability(
            schema_id="lsp.capability/v1",
            id="local-redraw",
            version="1.0.0",
            sdk="0.1.0",
            model=model,
            steps=self.steps,
            program=ShotProgram(op="change-setting", clean=True),
        )
        inputs = Inputs(
            prompt=self.prompt,
            target_region=(0, 0, 1, 1),
            resolution=f"{size[0]}x{size[1]}",
        )
        return Request(
            capability=cap, inputs=inputs, seed=seed, max_inference_steps=max_steps
        )

    def selection(self, layers):
        if self.mask is None:
            locked = layers.protected | layers.identity | layers.occupied
            patch_locked = _expand_to_patches(subject_mask(locked.float()))
            if self.shadow_halo > 0:
                radius = 2 * self.shadow_halo
                kernel = 2 * radius + 1
                if layers.vacated.any():
                    vacated_core = _expand_to_patches(
                        subject_mask(layers.vacated.float())
                    )
                    vacated_expanded = _expand_to_patches(
                        F.max_pool2d(vacated_core.float(), kernel, 1, radius).bool()
                    )
                else:
                    vacated_core = torch.zeros_like(patch_locked)
                    vacated_expanded = vacated_core
                active_occupied = layers.active_occupied
                if active_occupied.any():
                    occupied_patches = _expand_to_patches(
                        subject_mask(active_occupied.float())
                    )
                    occupied_halo = (
                        _expand_to_patches(
                            F.max_pool2d(
                                occupied_patches.float(), kernel, 1, radius
                            ).bool()
                        )
                        & ~patch_locked
                    )
                else:
                    occupied_halo = torch.zeros_like(patch_locked)
                vacated_core_patches = vacated_core & ~patch_locked
                env_patches = (vacated_expanded | occupied_halo) & ~patch_locked
                halo_only_patches = env_patches & ~vacated_core
            else:
                vacated_erase = _expand_to_patches(
                    subject_mask(F.max_pool2d(layers.vacated.float(), 5, 1, 2))
                )
                vacated_core_patches = vacated_erase & ~patch_locked
                halo_only_patches = torch.zeros_like(patch_locked)
            missing_patches = (
                _expand_to_patches(subject_mask(layers.missing.float())) & ~patch_locked
            )
            release = vacated_core_patches.float() * float(self.strength)
            if self.halo_strength is not None:
                release = torch.where(
                    halo_only_patches,
                    torch.full_like(release, self.halo_strength),
                    release,
                )
            release = torch.where(missing_patches, torch.ones_like(release), release)
            return release, _release_to_pixel_mask(release, len(layers.frames))
        selected = layers.output_mask(self.mask, layers.support.shape)
        locked = layers.protected | layers.identity
        release = _align_release_to_patches(
            repair_release(selected, protect=locked, strength=self.strength)
        )
        return release, _release_to_pixel_mask(release, len(layers.frames))


def _grade_background(bg, color, start):
    """Apply the scene color grade to background stem taps so paste halos stay aligned."""

    @torch.no_grad()
    def graded_bg(delay, offset, count):
        if callable(bg):
            reliable, tap = bg(delay, offset, count)
        else:
            valid, taps = bg
            reliable = valid[None].expand(count, -1, -1, -1)
            tap = taps[delay].expand(count, -1, -1, -1)
        chunk = tap.transpose(0, 1).unsqueeze(0)
        graded = color[delay](chunk, start + offset)
        return reliable, graded[0].transpose(0, 1)

    return graded_bg


class _Layers:
    """Erase first, move the viewpoint, then sample every donor from the original."""

    def __init__(
        self,
        scene,
        plans,
        stem,
        camera,
        align,
        protect,
        grade,
        *,
        allow_leaked_mask=False,
    ):
        shape = scene.frames.shape[:3]
        if type(align) is not bool:
            raise ValueError("align must be a boolean")
        self._allow_leaked_mask = allow_leaked_mask
        self.frames = [Image.fromarray(f) for f in scene.frames]
        self.protected = (
            torch.zeros(shape, dtype=torch.bool)
            if protect is None
            else _mask(protect, shape, allow_leaked=allow_leaked_mask)
        )
        source_protected = self.protected
        self.support = torch.full(shape, camera is not None, dtype=torch.bool)
        self.vacated = torch.zeros_like(self.support)
        self.occupied = torch.zeros_like(self.support)
        self.active_occupied = torch.zeros_like(self.support)
        self.identity = torch.zeros_like(self.support)
        self.missing = torch.zeros_like(self.support)
        self.layers, self.erase, self.records = [], [], {}
        self.scene, self.view, self.placements = scene, camera, {}
        self.details = {
            "camera": camera.describe() if camera is not None else None,
            "alignment": scene.analysis.camera_offsets.tolist() if align else None,
            "protect_sha256": _digest(self.protected) if protect is not None else None,
        }
        self.color = None
        if grade is not None:
            params = dict(grade)
            mask = params.pop("mask", None)
            soft_selection = (
                torch.ones(shape, dtype=torch.float32)
                if mask is None
                else _soft_mask(mask, shape, allow_leaked=allow_leaked_mask)
            )
            soft_selection = torch.where(source_protected, 0.0, soft_selection)
            if bool((soft_selection < 1.0).any()):
                params.setdefault("feather", 2.0)
            params.setdefault("highlight_rolloff", True)
            self.color = appearance.grade(
                self.frames, stem, mask=soft_selection, **params
            )
            self.details["grade"] = {
                key: _digest(value)
                if key == "reference"
                else np.asarray(value).tolist()
                for key, value in params.items()
                if value is not None
            }
            self.details["grade"]["stage"] = appearance.GRADE_STAGE
            if params.get("reference") is not None:
                self.details["grade"]["reference_role"] = "stem_feature_statistics"
            self.details["grade"]["mask_sha256"] = _digest(soft_selection)
            self.support |= soft_selection > 0
        active = [obj for obj in scene._subjects.values() if obj.mode]
        if scene._order:
            targets = {obj.name for obj in active if obj.mode != "remove"}
            if set(scene._order) != targets:
                raise ValueError(
                    "stack must list all pasted objects from back to front"
                )
            order = {name: i for i, name in enumerate(scene._order)}
            active.sort(key=lambda obj: order.get(obj.name, -1))
        hidden = self.protected.numpy().astype(np.float32) if active else None
        for obj in scene._subjects.values():
            if obj.mode:
                span = slice(obj.first, obj.stop)
                np.maximum(hidden[span], obj.matte, out=hidden[span])
            if obj.locked and obj.mode in (None, "copy"):
                self.identity |= _mask(obj, shape, allow_leaked=allow_leaked_mask)
        if camera is not None:
            if protect is not None:
                self.protected = camera.project_mask(
                    self.protected, scene.analysis.depth
                )
            if self.identity.any():
                self.identity = camera.project_mask(self.identity, scene.analysis.depth)
        plates = {}
        for obj in active:
            start, stop = obj.first, obj.stop
            span = slice(start, stop)
            inputs = plans[obj.name]
            if (start, stop) not in plates:
                offsets = None
                if align:
                    observed = scene.analysis.camera_offsets[span]
                    offsets = observed - observed[0]
                plates[start, stop] = background_taps(
                    self.frames[span], hidden[span], stem, offsets=offsets
                )
            bg = plates[start, stop]
            fixed = (
                source_protected[span].float().numpy() if protect is not None else None
            )
            erased = None
            if obj.mode != "copy":
                eraser, _, erased, record = shot._object_layer(
                    inputs, obj.matte, bg, fixed, "remove"
                )
                self.erase.append(within_window(eraser, start, stop))
                if obj.mode == "remove":
                    self.vacated[span] |= erased
                    self.support[span] |= erased
            if obj.mode != "remove":
                paste_bg = (
                    _grade_background(bg, self.color, start)
                    if self.color is not None
                    else bg
                )
                copier, alpha, changed_copy, record = shot._object_layer(
                    inputs,
                    obj.matte,
                    paste_bg,
                    fixed,
                    "copy",
                    warp=obj._warp,
                    destination_protected=self.protected[span].float()
                    if camera is not None and protect is not None
                    else None,
                )
                visible = torch.ones(shape[0], dtype=torch.bool)
                if obj._occluded is not None:
                    visible[span] = ~torch.as_tensor(obj._occluded, dtype=torch.bool)
                    record["occluded"] = obj._occluded.tolist()
                    if obj._occluded[0]:
                        record["output_seed"] = None
                self.layers.append((within_window(copier, start, stop), visible))
                placed = (alpha > 0) & visible[span, None, None] & ~self.protected[span]
                if not scene._order and (placed & self.occupied[span]).any():
                    raise ValueError(
                        "overlapping targets need scene.stack in back-to-front order"
                    )
                for mask in self.placements.values():
                    mask[span] &= ~placed
                destination = torch.zeros_like(self.support)
                destination[span] = placed
                self.placements[obj] = destination
                self.occupied[span] |= placed
                if obj.mode == "move":
                    count = stop - start
                    if camera is not None and obj._space == "scene":
                        user_angles = (
                            obj._angles * count
                            if len(obj._angles) == 1
                            else (obj._angles or None)
                        )
                        user_scales = (
                            obj._scales * count
                            if len(obj._scales) == 1
                            else (obj._scales or None)
                        )
                        _, _, posed = _poses(
                            count,
                            user_angles,
                            user_scales,
                            "move",
                            obj._warp,
                            inputs.framing,
                        )
                        src_xy = torch.tensor(
                            [(x, y) for _, x, y in record["source"]],
                            dtype=torch.float64,
                        )
                        dst_xy = torch.tensor(
                            [(x, y) for _, x, y in obj.path],
                            dtype=torch.float64,
                        )
                        shifted = (dst_xy - src_xy).abs().amax(1) > 1e-8
                        hidden_frames = ~visible[span] & erased.flatten(1).any(1)
                        moved_frames = shifted | posed | hidden_frames
                    else:
                        angles = (
                            inputs.angles * count
                            if len(inputs.angles) == 1
                            else (inputs.angles or None)
                        )
                        scales = (
                            inputs.scales * count
                            if len(inputs.scales) == 1
                            else (inputs.scales or None)
                        )
                        _, _, posed = _poses(
                            count,
                            angles,
                            scales,
                            "move",
                            obj._warp,
                            inputs.framing,
                        )
                        if camera is not None:
                            depth_span = (
                                None
                                if scene.analysis.depth is None
                                else scene.analysis.depth[span]
                            )
                            erased_view = camera.window(start, stop).project_mask(
                                erased, depth_span
                            )
                            in_view = visible[span, None, None] & ~self.protected[span]
                            placed_lo = (alpha >= 0.5 - 1e-3) & in_view
                            placed_hi = (alpha >= 0.5 + 1e-3) & in_view
                            mask_diff = (
                                (
                                    (erased_view & ~placed_lo)
                                    | (~erased_view & placed_hi)
                                )
                                .flatten(1)
                                .any(1)
                            )
                            moved_frames = mask_diff | posed
                        else:
                            moved_frames = (erased != placed).flatten(1).any(1) | posed
                    active_erased = erased & moved_frames[:, None, None]
                    active_placed = placed & moved_frames[:, None, None]
                    self.vacated[span] |= active_erased
                    self.active_occupied[span] |= active_placed
                    self.support[span] |= active_erased | (changed_copy & active_placed)
                else:
                    self.active_occupied[span] |= placed
                    self.support[span] |= changed_copy & placed
                if obj.locked:
                    self.identity[span] |= placed
            record["binding"] = obj.track.describe()
            record["mask_sha256"] = _digest(obj.matte)
            record["identity_locked"] = obj.locked
            record.update(
                mode=obj.mode, frames=[start, stop], target_region=inputs.target_region
            )
            self.records[obj.name] = record
        self.camera = None
        if camera is not None:
            if self.vacated.any():
                self.vacated = camera.project_mask(self.vacated, scene.analysis.depth)
            self.camera = camera.editor(scene.analysis.depth, missing=self.missing)
        self.active = bool(self.color or self.erase or self.layers or self.camera)

    def output_mask(self, value, shape):
        if not isinstance(value, Subject):
            return _mask(value, shape, allow_leaked=self._allow_leaked_mask)
        if self.scene._subjects.get(value.name) is not value or value.mode == "remove":
            raise ValueError("expected a visible subject in this scene")
        if value in self.placements:
            return self.placements[value]
        mask = _mask(value, shape, allow_leaked=self._allow_leaked_mask)
        return (
            mask
            if self.view is None
            else self.view.project_mask(mask, self.scene.analysis.depth)
        )

    @property
    def taps(self):
        return tuple(partial(self._apply, delay=d) for d in range(3))

    def _apply(self, features, offset, *, delay):
        if self.erase:
            # Erase in ungraded stem feature space first so vacated holes receive
            # consistent background taps, then grade the entire erased canvas.
            canvas = features
            for remove in self.erase:
                canvas = remove[delay](canvas, offset)
            if self.color:
                canvas = self.color[delay](canvas, offset)
            original = (
                self.color[delay](features, offset)
                if (self.color and self.layers)
                else features
            )
        else:
            original = self.color[delay](features, offset) if self.color else features
            canvas = original
        if self.camera is not None:
            canvas = self.camera(canvas, offset, delay=delay)
        span = slice(offset, offset + features.shape[2])
        for paste, visible in self.layers:
            changed = paste[delay](original, offset, canvas=canvas)
            keep = self.protected[span] | ~visible[span, None, None]
            canvas = torch.where(keep.to(features.device)[None, None], canvas, changed)
        return canvas

    def report(self):
        result = {
            **self.details,
            "objects": self.records,
            "layer_order": [
                name for name, info in self.records.items() if info["mode"] != "remove"
            ],
            "camera_edit": self.camera is not None,
            "missing_pixels": int(self.missing.sum()),
        }
        if self._allow_leaked_mask:
            result["allow_leaked_mask"] = True
        if len(self.records) == 1:
            result["motion"] = next(iter(self.records.values()))
        return result
