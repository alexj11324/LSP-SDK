import gc
import hashlib
import inspect
import json
import logging
import os
import sys
import time
from collections import Counter
from contextlib import nullcontext
from dataclasses import dataclass, field
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import RLock
from typing import TYPE_CHECKING, Protocol

from .contracts import (
    MODELS,
    Inputs,
    Model,
    Request,
    ShotProgram,
    is_h3,
)
from .specs import (
    StepClock,
    find_registration,
    get_codec,
    get_denoiser_adapter,
    get_registration,
    list_registered_models,
    model_with_frames,
)
from .support import adapter_plan, capabilities

if TYPE_CHECKING:
    from .scene import Sample


class ModelAdapter(Protocol):
    model: Model

    def load(self): ...
    def generate(self, request: Request, callback): ...


_LOGGER = logging.getLogger(__name__)


def _image_digest(image):
    return hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()


def _frame_digest(frames):
    digest = hashlib.sha256()
    for frame in frames:
        digest.update(f"{frame.mode} {frame.size}".encode())
        digest.update(frame.tobytes())
    return digest.hexdigest()


_ADAPTER_OPTION_DEFAULTS = {
    "first_frame": None,
    "last_frame": None,
    "pictures": None,
    "references": None,
    "int8_offload": False,
    "audio": None,
}


def _invoke_adapter_factory(factory, model, options):
    """Invoke a registered adapter factory, forwarding only supported keyword options."""
    try:
        sig = inspect.signature(factory)
    except (TypeError, ValueError):
        return factory(model, **options)
    params = sig.parameters
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    if has_var_kw:
        return factory(model, **options)
    accepted = {}
    for key, value in options.items():
        if key in params:
            accepted[key] = value
        elif value != _ADAPTER_OPTION_DEFAULTS.get(key):
            raise ValueError(
                f"adapter factory for {model.id!r} does not accept option {key!r}"
            )
    return factory(model, **accepted)


def _is_local_pipeline_adapter(adapter) -> bool:
    if isinstance(adapter, DiffusersAdapter):
        return True
    base_mod = sys.modules.get("lsp.adapters.base")
    if base_mod is not None:
        pipeline_cls = getattr(base_mod, "PipelineAdapter", None)
        if isinstance(pipeline_cls, type) and isinstance(adapter, pipeline_cls):
            return True
    return False


def _stamp_pipe_model(pipe, model):
    if pipe is not None and getattr(pipe, "_lsp_model", None) is None:
        try:
            pipe._lsp_model = model
        except (AttributeError, TypeError):
            pass
    return pipe


def _expected_external_attention_counts(pipe, reg) -> Counter:
    """Normalize 2-tuple ``(step, layer)`` and 3-tuple ``(target, step, layer)`` slots."""
    cfg_capable = reg.key in ("wan", "wan22-ti2v-5b")
    if not cfg_capable and (
        reg.attention is not None or reg.attention_factory is not None
    ):
        from .specs import get_attention_adapter

        attn = get_attention_adapter(reg.key)
        cfg_capable = bool(attn is not None and attn.capabilities.supports_cfg_passes)
    cfg = cfg_capable and bool(getattr(pipe, "do_classifier_free_guidance", False))
    cond_only_slots = getattr(pipe, "_lsp_attention_cond_only_slots", ()) or ()
    expected: Counter = Counter()
    for slot in pipe._lsp_attention_slots:
        if isinstance(slot, tuple) and len(slot) == 3 and isinstance(slot[0], str):
            target, step, layer = slot
            if target == "attn2":
                passes = 1
            elif target == "attn1":
                passes = 1 if slot in cond_only_slots else (2 if cfg else 1)
            else:
                raise RuntimeError(
                    f"unsupported external attention slot target: {target!r}"
                )
            expected[(step, layer)] += passes
        else:
            expected[slot] += 1 if slot in cond_only_slots else (2 if cfg else 1)
    return expected


class DiffusersAdapter:
    def __init__(
        self,
        model,
        *,
        first_frame=None,
        last_frame=None,
        pictures=None,
        references=None,
        int8_offload=False,
        audio=None,
    ):
        self.model = model
        self.pipe = None
        caps = capabilities(model, backend="local")
        has_audio = bool(caps["audio"])
        if type(int8_offload) is not bool or (
            int8_offload and not caps["int8_offload"]
        ):
            raise ValueError("INT8 offload requires MiniMax H3")
        self.int8_offload = int8_offload
        if audio is not None and type(audio) is not bool:
            raise TypeError("audio must be a boolean")
        if audio is not None and not has_audio:
            raise ValueError(
                "audio control is only supported on audio-capable models (e.g. MiniMax H3)"
            )
        self.audio = has_audio if audio is None else audio

        def rgb(image, *, allowed):
            from PIL import Image

            if not allowed or not isinstance(image, Image.Image):
                raise ValueError("image conditions require MiniMax H3 and PIL images")
            return image.convert("RGB")

        if pictures is not None and not isinstance(pictures, (list, tuple)):
            raise TypeError("pictures must be an ordered list or tuple of PIL images")
        max_refs = int(caps["native_reference_images"])
        if references is not None:
            if (
                not isinstance(references, (list, tuple))
                or not 1 <= len(references) <= max_refs
            ):
                raise ValueError(
                    f"Ref2VA requires 1 to {max_refs or 9} ordered PIL images"
                )
            if (
                pictures is not None
                or first_frame is not None
                or last_frame is not None
            ):
                raise ValueError(
                    "references cannot be combined with pictures or keyframes"
                )
        self.references = tuple(
            rgb(image, allowed=max_refs > 0) for image in references or ()
        )
        for image in self.references:
            if min(image.size) <= 0 or max(image.size) > 4 * min(image.size):
                raise ValueError(
                    "reference image aspect ratio must be between 1:4 and 4:1"
                )
        self.pictures = tuple(
            rgb(image, allowed=bool(caps["semantic_pictures"]))
            for image in pictures or ()
        )
        supported_keyframes = set(caps["keyframes"])
        self.keyframes = {
            name: rgb(image, allowed=name in supported_keyframes)
            for name, image in (
                ("first_frame", first_frame),
                ("last_frame", last_frame),
            )
            if image is not None
        }

    @property
    def picture_digests(self):
        return [_image_digest(image) for image in self.pictures]

    @property
    def reference_digests(self):
        return [_image_digest(image) for image in self.references]

    @property
    def keyframe_digests(self):
        return {name: _image_digest(image) for name, image in self.keyframes.items()}

    def load(self):
        import torch

        if self.pipe is None:
            if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
                raise RuntimeError("a CUDA GPU with BF16 support is required")
            if is_h3(self.model):
                from .adapters.h3 import load_pipeline
                from .community import community_only, community_source

                pipe = load_pipeline(
                    self.model,
                    keyframes=bool(self.keyframes),
                    pictures=bool(self.pictures),
                    references=bool(self.references),
                    int8_offload=self.int8_offload,
                    audio=self.audio,
                )
                if not hasattr(pipe, "_lsp_weights_source"):
                    pipe._lsp_weights_source = (
                        community_source()
                        if community_only()
                        else {
                            "repo": self.model.id,
                            "revision": self.model.revision,
                        }
                    )
                if not hasattr(pipe, "_lsp_int8_offload"):
                    pipe._lsp_int8_offload = bool(self.int8_offload or community_only())
                self.pipe = _stamp_pipe_model(pipe, self.model)
                return self.pipe
            if self.model.frames == 1:
                from .adapters.qwen_image import load_pipeline as load_qwen_pipeline

                self.pipe = _stamp_pipe_model(
                    load_qwen_pipeline(self.model), self.model
                )
                return self.pipe
            from diffusers import WanPipeline

            pipe = WanPipeline.from_pretrained(
                self.model.id,
                revision=self.model.revision,
                torch_dtype=torch.bfloat16,
                use_safetensors=True,
            )
            pipe.vae.to(dtype=torch.float32)
            pipe.to("cuda")
            self.pipe = _stamp_pipe_model(pipe, self.model)
        return _stamp_pipe_model(self.pipe, self.model)

    def generate(self, request, callback, *, audio_latents=False):
        import torch

        if type(audio_latents) is not bool:
            raise TypeError("audio_latents must be a boolean")
        if is_h3(self.model):
            from .adapters.h3 import generate

            return generate(
                self.pipe,
                request,
                callback,
                pictures=self.pictures,
                references=self.references,
                audio_latents=audio_latents,
                **self.keyframes,
            )
        if audio_latents and not capabilities(self.model, backend="local")["audio"]:
            raise ValueError(
                f"audio latent control is not supported on {get_codec(self.model).name}"
            )
        if self.model.frames == 1:
            from .adapters.qwen_image import generate as generate_qwen

            return generate_qwen(self.pipe, request, callback)
        width, height = request.inputs.size
        result = self.pipe(
            prompt=request.inputs.prompt,
            negative_prompt=" ",
            output_type="pil",
            height=height,
            width=width,
            num_inference_steps=request.capability.steps,
            generator=torch.Generator(device="cuda").manual_seed(request.seed),
            callback_on_step_end=callback,
            callback_on_step_end_tensor_inputs=["latents"],
            num_frames=request.capability.model.frames,
            guidance_scale=5.0,
        )
        return result.frames[0]


def weights(pipe):
    import torch

    from .offload import hash_parameter

    digest = hashlib.sha256()
    count = 0
    for key, module in sorted(pipe.components.items()):
        if isinstance(module, torch.nn.Module):
            module.eval().requires_grad_(False)
            for name, p in module.named_parameters():
                digest.update(f"{key}.{name}:{p.shape}:{p.dtype}".encode())
                hash_parameter(digest, p)
                count += 1
    if not count:
        raise RuntimeError("no parameters to verify")
    return digest.hexdigest()


def _sdk_digest():
    """Identify the Python implementation independently of a portable capability."""
    root = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        rel = path.relative_to(root).as_posix()
        digest.update(rel.encode() + b"\0" + hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


@dataclass
class Result:
    frames: list
    metrics: dict
    model_revision: str
    sample: "Sample | None" = None
    guides: tuple = ()
    release: object | None = None
    sequence: list | None = None
    audio: object | None = None
    sample_rate: int | None = None
    audio_latents: object | None = None
    sequence_audio: object | None = None
    sequence_sample_rate: int | None = None
    _raw_digest: str | None = field(default=None, init=False, repr=False)
    _sequence_digest: str | None = field(default=None, init=False, repr=False)

    def __post_init__(self):
        # Custom adapters may return measurements instead of decoded images.
        if (
            self.frames
            and hasattr(self.frames[0], "tobytes")
            and hasattr(self.frames[0], "mode")
        ):
            self._decoded(self.frames)
        if self.sequence is not None:
            self._join(
                self.sequence,
                audio=self.sequence_audio,
                sample_rate=self.sequence_sample_rate,
            )

    def _decoded(self, frames):
        self.frames = frames
        self._raw_digest = _frame_digest(frames)
        self.metrics["decoded_frames_sha256"] = self._raw_digest

    def _join(self, frames, *, audio=None, sample_rate=None):
        self.sequence = frames
        self.sequence_audio = audio
        self.sequence_sample_rate = sample_rate
        self._sequence_digest = _frame_digest(frames)

    def _use_source_audio(self, track):
        audio, self.sample_rate = track
        self.audio = audio.clone() if audio is not None else None
        self.audio_latents = None
        self.metrics["audio_source"] = "source" if audio is not None else "silent"

    def _verify_output(self):
        if (
            self._raw_digest is not None
            and _frame_digest(self.frames) != self._raw_digest
        ):
            raise ValueError("decoded frames changed, keep review annotations separate")
        if (self._sequence_digest is None) != (self.sequence is None) or (
            self.sequence is not None
            and _frame_digest(self.sequence) != self._sequence_digest
        ):
            raise ValueError("joined sequence changed after assembly")

    def _write_video(self, media, frames):
        import imageio_ffmpeg

        options = ["-crf", "15", "-preset", "slow", "-movflags", "+faststart"]
        if self.metrics.get("generator") == "MiniMax H3":
            options += ["-metadata", "comment=AI-generated with MiniMax H3"]
        writer = imageio_ffmpeg.write_frames(
            str(media),
            frames[0].size,
            fps=self.metrics.get("fps", 8),
            codec="libx264",
            macro_block_size=1,
            quality=None,
            output_params=options,
        )
        try:
            next(writer)
            for frame in frames:
                writer.send(frame.convert("RGB").tobytes())
        finally:
            writer.close()
        if imageio_ffmpeg.count_frames_and_secs(str(media))[0] != len(frames):
            raise RuntimeError("incomplete video output")

    def save(self, directory):
        from .audio import write_private_exclusive

        self._verify_output()
        dest = Path(directory)
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        audio_meta = None
        with TemporaryDirectory(dir=dest.parent) as tmp:
            stage = Path(tmp) / "stage"
            stage.mkdir(mode=0o700)
            os.chmod(stage, 0o700)
            if len(self.frames) == 1:
                media = stage / "image.png"
                self.frames[0].save(media)
            else:
                media = stage / "video.mp4"
                self._write_video(media, self.frames)
            if media.stat().st_size == 0:
                raise RuntimeError("empty media output")
            if self.audio is not None:
                from .audio import mux_audio

                audio_meta = mux_audio(
                    media,
                    self.audio,
                    frames=len(self.frames),
                    fps=self.metrics.get("fps", 8),
                    sample_rate=self.sample_rate,
                )
                audio_meta["source"] = self.metrics.get("audio_source", "generated")
            report = dict(
                self.metrics,
                sdk_source_sha256=self.metrics.get("sdk_source_sha256")
                or _sdk_digest(),
                media=media.name,
                sha256=hashlib.sha256(media.read_bytes()).hexdigest(),
            )
            if audio_meta is not None:
                report["audio"] = audio_meta
            if self.sequence is not None:
                sequence = stage / "sequence.mp4"
                self._write_video(sequence, self.sequence)
                if self.sequence_audio is not None:
                    from .audio import mux_audio

                    report["sequence_audio"] = mux_audio(
                        sequence,
                        self.sequence_audio,
                        frames=len(self.sequence),
                        fps=self.metrics.get("fps", 8),
                        sample_rate=self.sequence_sample_rate,
                    )
                    report["sequence_audio"]["source"] = "sequence"
                report.update(
                    sequence=sequence.name,
                    sequence_frames=len(self.sequence),
                    sequence_sha256=hashlib.sha256(sequence.read_bytes()).hexdigest(),
                )
            if self.sample is not None:
                path = stage / "sample.safetensors"
                sample_sha = self.sample.save(path)
                report.update(
                    sample=path.name,
                    sample_sha256=sample_sha,
                )
            if self.audio_latents is not None:
                from .audio import save_audio_latents

                path = stage / "audio_latents.safetensors"
                model = None
                codec = None
                if self.sample is not None:
                    model = self.sample.model
                    codec = get_codec(model)
                    if codec.audio is None:
                        raise ValueError(
                            f"audio latents are not supported for video-only model {codec.name!r}"
                        )
                else:
                    req_model = (
                        self.metrics.get("request", {})
                        .get("capability", {})
                        .get("model", {})
                    )
                    if isinstance(req_model, dict) and req_model:
                        req_id = req_model.get("id")
                        req_rev = req_model.get("revision") or self.model_revision
                        reg = (
                            find_registration(req_id, str(req_rev))
                            if isinstance(req_id, str)
                            else None
                        )
                        if reg is None:
                            raise ValueError(
                                f"cannot save audio latents for unregistered model {req_id!r}"
                            )
                        if reg.codec.audio is None:
                            raise ValueError(
                                f"audio latents are not supported for video-only model {reg.codec.name!r}"
                            )
                        codec = reg.codec
                        req_frames = req_model.get("frames")
                        if codec.is_valid_frames(req_frames):
                            model = model_with_frames(
                                reg.key, frames=req_frames, exact=True
                            )
                        elif codec.is_valid_frames(len(self.frames)):
                            model = model_with_frames(
                                reg.key, frames=len(self.frames), exact=True
                            )
                        else:
                            model = reg.model
                    else:
                        reg = None
                        for key in list_registered_models():
                            cand = get_registration(key)
                            if cand.model.revision == self.model_revision:
                                reg = cand
                                break
                        if reg is None:
                            if self.model_revision:
                                raise ValueError(
                                    f"cannot save audio latents for unregistered model revision {self.model_revision!r}"
                                )
                        else:
                            if reg.codec.audio is None:
                                raise ValueError(
                                    f"audio latents are not supported for video-only model {reg.codec.name!r}"
                                )
                            codec = reg.codec
                            if codec.is_valid_frames(len(self.frames)):
                                model = model_with_frames(
                                    reg.key, frames=len(self.frames), exact=True
                                )
                            else:
                                model = reg.model
                default_fps = codec.fps if codec is not None else 24
                default_sr = (
                    codec.audio.sample_rate
                    if codec is not None and codec.audio is not None
                    else 32000
                )
                default_lr = (
                    codec.audio.latent_rate
                    if codec is not None and codec.audio is not None
                    else 40
                )
                digest = save_audio_latents(
                    self.audio_latents,
                    path,
                    model=model,
                    fps=self.metrics.get("fps", default_fps),
                    sample_rate=self.sample_rate or default_sr,
                    latent_rate=default_lr,
                )
                report.update(
                    audio_latents=path.name,
                    audio_latents_sha256=digest,
                )
            for i, foreground, depth in self.guides:
                for name, guide in (("foreground", foreground), ("depth", depth)):
                    guide.save(stage / f"{name}-{i:03}.png")
            if self.release is not None:
                from safetensors.torch import save

                path = stage / "release.safetensors"
                data = save({"release": self.release.detach().cpu().contiguous()})
                report.update(
                    release=path.name,
                    release_sha256=write_private_exclusive(path, data),
                )
            write_private_exclusive(
                stage / "run.json",
                json.dumps(report, indent=2, allow_nan=False).encode("utf-8"),
            )
            if dest.exists() or dest.is_symlink():
                raise FileExistsError(dest)
            os.rename(stage, dest)
        if audio_meta is not None:
            self.metrics["audio"] = audio_meta
        return dest / media.name


class _WeightMutationError(RuntimeError):
    """Raised when frozen model parameters change during execution."""


class Runtime:
    def __init__(self, adapter: ModelAdapter):
        self.adapter = adapter
        self._lock = RLock()
        self._weight_digest = None
        self._tainted = False

    def close(self):
        """Detach offload hooks, drop the loaded pipeline, and release CUDA memory."""
        import torch

        from .offload import detach_offload

        with self._lock:
            pipe = getattr(self.adapter, "pipe", None)
            if pipe is not None:
                try:
                    detach_offload(pipe)
                finally:
                    if hasattr(self.adapter, "pipe"):
                        self.adapter.pipe = None
                if not self._tainted:
                    self._weight_digest = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def _verify_weights(self, pipe):
        digest = weights(pipe)
        if self._weight_digest is None:
            self._weight_digest = digest
        elif digest != self._weight_digest:
            self._tainted = True
            raise _WeightMutationError("model parameters changed")
        return digest

    @classmethod
    def local(
        cls,
        model,
        revision,
        *,
        frames=None,
        seconds=None,
        first_frame=None,
        last_frame=None,
        pictures=None,
        references=None,
        int8_offload=False,
        audio=None,
    ):
        reg = find_registration(model, revision)
        if reg is None:
            raise ValueError("unsupported model revision")
        spec = reg.model
        if frames is not None or seconds is not None:
            if not reg.codec.variable_duration:
                raise ValueError(
                    f"variable duration is not supported for {reg.codec.name} "
                    "(requires a variable-duration model such as MiniMax H3)"
                )
            spec = model_with_frames(reg.key, frames=frames, seconds=seconds)
        options = {
            "first_frame": first_frame,
            "last_frame": last_frame,
            "pictures": pictures,
            "references": references,
            "int8_offload": int8_offload,
            "audio": audio,
        }
        return cls(_invoke_adapter_factory(reg.adapter_factory, spec, options))

    def run(
        self,
        capability,
        *,
        inputs,
        seed,
        budget,
        hook=None,
        audio_hook=None,
        capture=False,
        source=None,
    ):
        if not isinstance(budget, dict) or budget.keys() != {"max_inference_steps"}:
            raise ValueError("provide max_inference_steps only")
        if isinstance(inputs, Inputs):
            inputs = inputs.model_dump(mode="json")
        request = Request.model_validate_json(
            json.dumps(
                dict(
                    capability=capability.model_dump(mode="json"),
                    inputs=inputs,
                    seed=seed,
                    **budget,
                )
            )
        )
        return self.execute(
            request, hook=hook, audio_hook=audio_hook, capture=capture, source=source
        )

    def plan(self, request, *, hook=None, audio_hook=None, capture=False, source=None):
        """Resolve the effective workflow without loading model weights."""
        if audio_hook is not None and not _is_local_pipeline_adapter(self.adapter):
            raise TypeError("audio hooks require a local Diffusers adapter")
        return adapter_plan(
            self.adapter,
            request,
            source=source,
            hook=hook,
            audio_hook=audio_hook,
            capture=capture,
        )

    def execute(
        self, request, *, hook=None, audio_hook=None, capture=False, source=None
    ):
        # A guided shot re-enters this runtime to sample on the same thread.
        with self._lock:
            if self._tainted:
                raise RuntimeError("model parameters changed; create a fresh runtime")
            plan = self.plan(
                request,
                hook=hook,
                audio_hook=audio_hook,
                capture=capture,
                source=source,
            )
            implementation = _sdk_digest()
            result = self._execute(
                request, hook, capture, source, audio_hook=audio_hook
            )
            result.metrics.update(execution_plan=plan, sdk_source_sha256=implementation)
            cap = request.capability
            if is_h3(cap.model):
                from .community import community_only, community_source

                pipe = getattr(self.adapter, "pipe", None)
                stamped_source = getattr(pipe, "_lsp_weights_source", None)
                if stamped_source is None:
                    stamped_source = result.metrics.get("weights_source")
                stamped_int8 = getattr(pipe, "_lsp_int8_offload", None)
                if stamped_source is not None:
                    result.metrics["weights_source"] = dict(stamped_source)
                else:
                    community = community_only()
                    result.metrics["weights_source"] = (
                        community_source()
                        if community
                        else {"repo": cap.model.id, "revision": cap.model.revision}
                    )
                denoised = bool(result.metrics.get("events"))
                if not denoised:
                    result.metrics["int8_offload"] = False
                elif isinstance(stamped_int8, bool):
                    result.metrics["int8_offload"] = stamped_int8
                else:
                    result.metrics["int8_offload"] = bool(
                        getattr(self.adapter, "int8_offload", False) or community_only()
                    )
            elif getattr(self.adapter, "int8_offload", False) and result.metrics.get(
                "events"
            ):
                result.metrics["int8_offload"] = True
            return result

    def _execute(
        self, request, hook, capture, source, *, checkpoint=None, audio_hook=None
    ):
        import torch

        from .ops import checked, intervene

        cap = request.capability
        if isinstance(cap.program, ShotProgram):
            pictures = getattr(self.adapter, "pictures", ())
            from .shot import edit

            result = edit(self, request, source, capture=capture)
            if (
                pictures
                and result.metrics.get("pictures") != self.adapter.picture_digests
            ):
                raise ValueError("shot skipped picture conditioning")
            result.metrics.setdefault("external_attention", False)
            return result
        spec = cap.attention
        reg = get_registration(cap.model)
        codec = reg.codec
        denoiser = get_denoiser_adapter(cap.model)
        caps = capabilities(cap.model, backend="local")
        has_audio = bool(caps["audio"])
        start = time.monotonic()
        pipe = _stamp_pipe_model(self.adapter.load(), cap.model)
        scheduler = pipe.scheduler
        if denoiser is not None:
            denoiser.validate_scheduler(pipe, cap.model)
        elif type(scheduler).__name__ != cap.model.scheduler or (
            cap.model == MODELS.get("wan") and not scheduler.config.use_flow_sigmas
        ):
            raise ValueError("unsupported scheduler")
        external = (
            pipe._lsp_attention_events
            if getattr(pipe, "_lsp_attention_slots", None)
            else None
        )
        context = nullcontext(external)
        if cap.selections:
            from .h3_attention import steer_request

            context = steer_request(pipe, request)
        anchor_context = nullcontext()
        anchor_info = {}
        if hook is not None:
            from .scene import _clean_anchor

            if (anchor := _clean_anchor(hook)) is not None:
                plan = getattr(anchor, "_schedule_plan", None)
                if plan is not None:
                    from .adapters.base import _run_scheduled_context

                    anchor_context = _run_scheduled_context(
                        pipe,
                        request,
                        plan,
                        anchor_info,
                        denoiser=denoiser,
                        anchor=anchor,
                    )
                elif denoiser is not None and callable(
                    getattr(denoiser, "clean_context", None)
                ):
                    anchor_context = denoiser.clean_context(
                        pipe, request, anchor, anchor_info
                    )
                elif is_h3(cap.model):
                    from .adapters.h3 import clean_context

                    anchor_context = clean_context(pipe, request, anchor, anchor_info)
        before = self._verify_weights(pipe)
        events, rng = (
            checkpoint.prepare(pipe, before) if checkpoint is not None else ([], None)
        )
        sample = audio_sample = None
        audio_events = []
        blocks = getattr(pipe, "blocks", None)
        pipe_has_audio_decode = (
            "decode.audio" in getattr(blocks, "sub_blocks", ())
            if blocks is not None
            else getattr(pipe, "audio_vae", None) is not None
        )
        capture_audio = (
            capture
            and _is_local_pipeline_adapter(self.adapter)
            and has_audio
            and getattr(self.adapter, "audio", has_audio)
            and pipe_has_audio_decode
        )

        def remember(grid, i):
            nonlocal sample
            if capture and i == cap.steps - 1:
                from .scene import Sample

                sample = Sample(cap.model, grid)

        def callback(p, i, t, values):
            nonlocal rng, audio_sample
            live_pipe = p if p is not None else pipe
            if capture_audio and i == cap.steps - 1 and "audio_latents" in values:
                audio_sample = values["audio_latents"].detach().to("cpu", copy=True)
            x = values["latents"]
            if denoiser is not None:
                grid = denoiser.unpack_latents(x, request)
            else:
                image = cap.model.frames == 1
                if (
                    image
                    and x.ndim == 3
                    and tuple(x.shape[:2])
                    == (1, request.latent_shape[3] * request.latent_shape[4])
                ):
                    grid = x.transpose(1, 2).reshape(
                        1,
                        -1,
                        request.latent_shape[2],
                        request.latent_shape[3],
                        request.latent_shape[4],
                    )
                elif (
                    not image
                    and x.ndim == 5
                    and x.shape[0] == 1
                    and x.shape[2:] == request.latent_shape[2:]
                ):
                    grid = x
                else:
                    raise ValueError(f"unsupported latent layout {x.shape}")
            checked(grid, grid)
            if not cap.program.start <= i < cap.program.stop:
                remember(grid, i)
                return {}
            clock = None
            if denoiser is not None:
                clock = denoiser.step_clock(live_pipe, i, t, values)
                if not isinstance(clock, StepClock) or clock.step != i:
                    raise RuntimeError("unexpected scheduler step clock")
                sigma = float(clock.sigma)
            else:
                if scheduler.step_index != i + 1:
                    raise RuntimeError("unexpected scheduler step index")
                sigma = float(scheduler.sigmas[i + 1])
            if rng is None:
                rng = torch.Generator(device=x.device).manual_seed(
                    request.seed ^ 0x4C5350
                )
            snapshot = grid.clone()
            audio_only = hook is None and audio_hook is not None
            if hook is not None:
                updated = hook(snapshot, i, sigma, request.inputs)
            elif audio_only:
                # Audio-only hook runs must never silently apply declarative video edits.
                updated = snapshot
            else:
                updated = intervene(
                    snapshot, request.inputs, cap.program, sigma, rng, codec=codec
                )
            checked(grid, updated)
            remember(updated, i)
            delta = float((updated.float() - grid.float()).abs().mean())
            events.append(
                {
                    "step": i,
                    "sigma": sigma,
                    "delta": delta,
                }
            )
            if denoiser is not None:
                denoiser.on_latent_replaced(live_pipe, i, delta)
            elif cap.model == MODELS.get("wan") and delta > 0:
                # UniPC would otherwise correct the replacement toward the pre-edit trajectory.
                scheduler.last_sample = None
                scheduler.lower_order_nums = 0
            if audio_only:
                updates = {}
            elif denoiser is not None:
                updates = {"latents": denoiser.pack_latents(updated, request)}
            else:
                updates = {
                    "latents": updated.flatten(2).transpose(1, 2).contiguous()
                    if cap.model.frames == 1
                    else updated
                }
            if audio_hook is not None:
                stereo = values["audio_latents"]
                audio_sigma = (
                    float(clock.audio_sigma)
                    if clock is not None and clock.audio_sigma is not None
                    else float(live_pipe.audio_scheduler.sigmas[i + 1])
                )
                edited = checked(
                    stereo, audio_hook(stereo.clone(), i, audio_sigma, request.inputs)
                )
                audio_events.append(
                    {
                        "step": i,
                        "sigma": audio_sigma,
                        "delta": float((edited - stereo).abs().mean()),
                    }
                )
                updates["audio_latents"] = edited
                if capture_audio and i == cap.steps - 1:
                    audio_sample = edited.detach().to("cpu", copy=True)
            return updates

        in_flight = None
        after = None
        try:
            # Keep inference_mode disabled under no_grad so offloaded VAEs and
            # autograd hooks (e.g. decoder_refine / stage feedback) work on any model.
            with (
                torch.inference_mode(False),
                torch.no_grad(),
                context as attention,
                anchor_context,
            ):
                first = len(attention or ())
                if checkpoint is not None:
                    frames = checkpoint.generate(
                        pipe, request, callback, audio_latents=capture_audio
                    )
                elif audio_hook is not None or capture_audio:
                    frames = self.adapter.generate(
                        request, callback, audio_latents=True
                    )
                else:
                    frames = self.adapter.generate(request, callback)
                current = attention[first:] if attention is not None else []
                # External contexts exit only after the caller receives the result.
                if external is not None and Counter(
                    current
                ) != _expected_external_attention_counts(pipe, reg):
                    raise RuntimeError("missing or repeated external attention calls")
        except BaseException as exc:
            in_flight = exc
            raise
        finally:
            if in_flight is not None:
                from .offload import offload_stranded

                try:
                    offload_stranded(pipe)
                except Exception:
                    _LOGGER.debug(
                        "failed to offload stranded pipeline state after execution error",
                        exc_info=True,
                    )
                try:
                    after = self._verify_weights(pipe)
                except _WeightMutationError:
                    raise
                except Exception:
                    self._tainted = True
                    _LOGGER.debug(
                        "weight verification failed after execution error; runtime tainted",
                        exc_info=True,
                    )
            else:
                after = self._verify_weights(pipe)
        if checkpoint is not None and checkpoint.paused:
            return checkpoint.save(events, rng)
        audio = sample_rate = None
        if has_audio and isinstance(frames, tuple) and len(frames) == 3:
            frames, audio, sample_rate = frames
        if audio_hook is not None and (
            audio is None or len(audio_events) != len(events)
        ):
            raise RuntimeError("missing audio hook or decoded audio")
        if [e["step"] for e in events] != list(
            range(cap.program.start, cap.program.stop)
        ) or not (
            current
            or anchor_info.get("delta", 0) > 0
            or any(e["delta"] > 0 for e in events + audio_events)
        ):
            raise RuntimeError("missing or ineffective intervention")
        if len(frames) != cap.model.frames:
            raise RuntimeError("unexpected frame count")
        if capture and (sample is None or (capture_audio and audio_sample is None)):
            raise RuntimeError("missing final latent sample")
        metrics = {
            "request": request.model_dump(mode="json"),
            "capability_digest": cap.digest,
            "custom_hook": hook is not None
            or audio_hook is not None
            or external is not None,
            "external_attention": external is not None,
            "attention_events": current,
            "events": events,
            "weights_before": before,
            "weights_after": after,
            "seconds": time.monotonic() - start,
            "environment": {
                k: version(k) for k in ("torch", "diffusers", "transformers")
            },
            "device": torch.cuda.get_device_name()
            if torch.cuda.is_available()
            else "cpu",
        }
        if cap.model.frames > 1:
            metrics["fps"] = codec.fps
        if reg.generator_name:
            metrics["generator"] = reg.generator_name
        if has_audio:
            metrics.update(
                audio_events=audio_events,
                audio_source="generated" if audio is not None else "silent",
            )
        if is_h3(cap.model) or any(
            getattr(self.adapter, attr, None)
            for attr in ("keyframe_digests", "picture_digests", "reference_digests")
        ):
            metrics.update(
                keyframes=getattr(self.adapter, "keyframe_digests", {}),
                pictures=getattr(self.adapter, "picture_digests", []),
                references=getattr(self.adapter, "reference_digests", []),
            )
        if anchor_info:
            metrics["anchor_start"] = anchor_info
        if spec is not None:
            metrics["attention"] = spec.model_dump(mode="json")
        return Result(
            frames,
            metrics,
            cap.model.revision,
            sample,
            audio=audio,
            sample_rate=sample_rate,
            audio_latents=audio_sample,
        )
