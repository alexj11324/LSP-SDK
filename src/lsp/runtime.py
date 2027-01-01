import hashlib
import json
import time
from collections import Counter
from contextlib import nullcontext
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from threading import RLock
from typing import TYPE_CHECKING, Protocol

from .contracts import MODELS, Model, Request, ShotProgram

if TYPE_CHECKING:
    from .scene import Sample


class ModelAdapter(Protocol):
    model: Model

    def load(self): ...
    def generate(self, request: Request, callback): ...


def _image_digest(image):
    return hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()


class DiffusersAdapter:
    def __init__(
        self,
        model,
        *,
        first_frame=None,
        last_frame=None,
        pictures=None,
        references=None,
    ):
        self.model = model
        self.pipe = None

        def rgb(image):
            from PIL import Image

            if model != MODELS["minimax-h3"] or not isinstance(image, Image.Image):
                raise ValueError("image conditions require MiniMax H3 and PIL images")
            return image.convert("RGB")

        if pictures is not None and not isinstance(pictures, (list, tuple)):
            raise TypeError("pictures must be an ordered list or tuple of PIL images")
        if references is not None:
            if (
                not isinstance(references, (list, tuple))
                or not 1 <= len(references) <= 9
            ):
                raise ValueError("Ref2VA requires 1 to 9 ordered PIL images")
            if (
                pictures is not None
                or first_frame is not None
                or last_frame is not None
            ):
                raise ValueError(
                    "references cannot be combined with pictures or keyframes"
                )
        self.references = tuple(rgb(image) for image in references or ())
        for image in self.references:
            if min(image.size) <= 0 or max(image.size) > 4 * min(image.size):
                raise ValueError(
                    "reference image aspect ratio must be between 1:4 and 4:1"
                )
        self.pictures = tuple(rgb(image) for image in pictures or ())
        self.keyframes = {
            name: rgb(image)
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
        from diffusers import QwenImagePipeline, WanPipeline

        if self.pipe is None:
            if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
                raise RuntimeError("a CUDA GPU with BF16 support is required")
            if self.model == MODELS["minimax-h3"]:
                from .h3 import load_pipeline

                self.pipe = load_pipeline(
                    self.model,
                    keyframes=bool(self.keyframes),
                    pictures=bool(self.pictures),
                    references=bool(self.references),
                )
                return self.pipe
            cls = QwenImagePipeline if self.model.frames == 1 else WanPipeline
            pipe = cls.from_pretrained(
                self.model.id,
                revision=self.model.revision,
                torch_dtype=torch.bfloat16,
                use_safetensors=True,
            )
            if self.model.frames > 1:
                pipe.vae.to(dtype=torch.float32)
            vram = torch.cuda.get_device_properties(0).total_memory / 2**30
            if self.model.frames == 1 and vram < 64:
                pipe.enable_model_cpu_offload()
            else:
                pipe.to("cuda")
            self.pipe = pipe
        return self.pipe

    def generate(self, request, callback):
        import torch

        if self.model == MODELS["minimax-h3"]:
            from .h3 import generate

            return generate(
                self.pipe,
                request,
                callback,
                pictures=self.pictures,
                references=self.references,
                **self.keyframes,
            )
        video = self.model.frames > 1
        options = (
            {"num_frames": self.model.frames, "guidance_scale": 5.0}
            if video
            else {"true_cfg_scale": 4.0}
        )
        result = self.pipe(
            prompt=request.inputs.prompt,
            negative_prompt=" ",
            output_type="pil",
            height=256,
            width=384,
            num_inference_steps=request.capability.steps,
            generator=torch.Generator(device="cuda").manual_seed(request.seed),
            callback_on_step_end=callback,
            callback_on_step_end_tensor_inputs=["latents"],
            **options,
        )
        return result.frames[0] if video else result.images


def weights(pipe):
    import torch

    digest = hashlib.sha256()
    count = 0
    for key, module in sorted(pipe.components.items()):
        if isinstance(module, torch.nn.Module):
            module.eval().requires_grad_(False)
            for name, p in module.named_parameters():
                digest.update(f"{key}.{name}:{p.shape}:{p.dtype}".encode())
                for chunk in p.detach().reshape(-1).split(16 * 1024**2):
                    digest.update(chunk.view(torch.uint8).cpu().contiguous().numpy())
                count += 1
    if not count:
        raise RuntimeError("no parameters to verify")
    return digest.hexdigest()


def _sdk_digest():
    """Identify the Python implementation independently of a portable capability."""
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(
            path.name.encode() + b"\0" + hashlib.sha256(path.read_bytes()).digest()
        )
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
        dest = Path(directory)
        dest.mkdir(parents=True, exist_ok=False)
        if len(self.frames) == 1:
            media = dest / "image.png"
            self.frames[0].save(media)
        else:
            media = dest / "video.mp4"
            self._write_video(media, self.frames)
        if media.stat().st_size == 0:
            raise RuntimeError("empty media output")
        report = dict(
            self.metrics,
            sdk_source_sha256=_sdk_digest(),
            media=media.name,
            sha256=hashlib.sha256(media.read_bytes()).hexdigest(),
        )
        if self.sequence is not None:
            sequence = dest / "sequence.mp4"
            self._write_video(sequence, self.sequence)
            report.update(
                sequence=sequence.name,
                sequence_frames=len(self.sequence),
                sequence_sha256=hashlib.sha256(sequence.read_bytes()).hexdigest(),
            )
        if self.sample is not None:
            path = dest / "sample.safetensors"
            self.sample.save(path)
            report.update(
                sample=path.name,
                sample_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            )
        for i, foreground, depth in self.guides:
            for name, guide in (("foreground", foreground), ("depth", depth)):
                guide.save(dest / f"{name}-{i:03}.png")
        if self.release is not None:
            from safetensors.torch import save_file

            path = dest / "release.safetensors"
            save_file({"release": self.release.contiguous()}, path)
            report.update(
                release=path.name,
                release_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            )
        (dest / "run.json").write_text(json.dumps(report, indent=2))
        return media


class Runtime:
    def __init__(self, adapter: ModelAdapter):
        self.adapter = adapter
        self._lock = RLock()
        self._weight_digest = None
        self._tainted = False

    def _verify_weights(self, pipe):
        digest = weights(pipe)
        if self._weight_digest is None:
            self._weight_digest = digest
        elif digest != self._weight_digest:
            self._tainted = True
            raise RuntimeError("model parameters changed")
        return digest

    @classmethod
    def local(
        cls,
        model,
        revision,
        *,
        first_frame=None,
        last_frame=None,
        pictures=None,
        references=None,
    ):
        for spec in MODELS.values():
            if (spec.id, spec.revision) == (model, revision):
                return cls(
                    DiffusersAdapter(
                        spec,
                        first_frame=first_frame,
                        last_frame=last_frame,
                        pictures=pictures,
                        references=references,
                    )
                )
        raise ValueError("unsupported model revision")

    def run(
        self, capability, *, inputs, seed, budget, hook=None, capture=False, source=None
    ):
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
        return self.execute(request, hook=hook, capture=capture, source=source)

    def execute(self, request, *, hook=None, capture=False, source=None):
        # A guided shot re-enters this runtime to sample on the same thread.
        with self._lock:
            if self._tainted:
                raise RuntimeError("model parameters changed; create a fresh runtime")
            return self._execute(request, hook, capture, source)

    def _execute(self, request, hook, capture, source):
        import torch

        from .ops import checked, intervene

        cap = request.capability
        if cap.model != self.adapter.model:
            raise ValueError("adapter mismatch")
        if getattr(self.adapter, "references", ()):
            from .scene import _clean_anchor

            if (
                isinstance(cap.program, ShotProgram)
                or cap.selections
                or _clean_anchor(hook) is not None
            ):
                raise ValueError(
                    "Ref2VA does not support shot programs, attention selections or clean anchors"
                )
        if isinstance(cap.program, ShotProgram):
            pictures = getattr(self.adapter, "pictures", ())
            if pictures and not cap.steps:
                raise ValueError("pictures require a denoising pass")
            if (
                source is None
                or hook is not None
                or getattr(self.adapter, "keyframes", {})
            ):
                raise ValueError(
                    "provide a source clip without custom hooks or keyframes"
                )
            from .shot import edit

            result = edit(self, request, source, capture=capture)
            if (
                pictures
                and result.metrics.get("pictures") != self.adapter.picture_digests
            ):
                raise ValueError("shot skipped picture conditioning")
            result.metrics.setdefault("external_attention", False)
            return result
        if source is not None:
            raise ValueError("only shot programs accept a source clip")
        spec = cap.attention
        if spec is not None:
            keyframes = getattr(self.adapter, "keyframes", {})
            if keyframes and (spec.history or 1) > 1:
                raise ValueError(
                    "multi-frame history requires video context without stills"
                )
            if (
                spec.require_first_frame or "last_frame" in keyframes
            ) and "first_frame" not in keyframes:
                raise ValueError("attention requires a first frame for this run")
        start = time.monotonic()
        pipe = self.adapter.load()
        scheduler = pipe.scheduler
        if type(scheduler).__name__ != cap.model.scheduler or (
            cap.model == MODELS["wan"] and not scheduler.config.use_flow_sigmas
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
        if cap.model == MODELS["minimax-h3"] and hook is not None:
            from .scene import _clean_anchor

            if (anchor := _clean_anchor(hook)) is not None:
                from .h3 import clean_context

                anchor_context = clean_context(pipe, request, anchor, anchor_info)
        before = self._verify_weights(pipe)
        events = []
        rng = None
        sample = None

        def remember(grid, i):
            nonlocal sample
            if capture and i == cap.steps - 1:
                from .scene import Sample

                sample = Sample(cap.model, grid)

        def callback(p, i, t, values):
            nonlocal rng
            x = values["latents"]
            image = cap.model.frames == 1
            if image and x.ndim == 3 and tuple(x.shape[:2]) == (1, 16 * 24):
                grid = x.transpose(1, 2).reshape(1, -1, 1, 16, 24)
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
            if scheduler.step_index != i + 1:
                raise RuntimeError("unexpected scheduler step index")
            sigma = float(scheduler.sigmas[i + 1])
            if rng is None:
                rng = torch.Generator(device=x.device).manual_seed(
                    request.seed ^ 0x4C5350
                )
            snapshot = grid.clone()
            updated = (
                hook(snapshot, i, sigma, request.inputs)
                if hook
                else intervene(snapshot, request.inputs, cap.program, sigma, rng)
            )
            checked(grid, updated)
            remember(updated, i)
            events.append(
                {
                    "step": i,
                    "sigma": sigma,
                    "delta": float((updated.float() - grid.float()).abs().mean()),
                }
            )
            if cap.model == MODELS["wan"] and events[-1]["delta"] > 0:
                # UniPC would otherwise correct the replacement toward the pre-edit trajectory.
                scheduler.last_sample = None
                scheduler.lower_order_nums = 0
            return {
                "latents": updated.flatten(2).transpose(1, 2).contiguous()
                if image
                else updated
            }

        try:
            # H3 can move the VAE mid-call. Its new weights must support decoder feedback.
            with (
                torch.inference_mode(cap.model != MODELS["minimax-h3"]),
                torch.no_grad(),
                context as attention,
                anchor_context,
            ):
                first = len(attention or ())
                frames = self.adapter.generate(request, callback)
                current = attention[first:] if attention is not None else []
                if external is not None:
                    # External contexts exit only after the caller receives the result.
                    cfg = (
                        cap.model == MODELS["wan"] and pipe.do_classifier_free_guidance
                    )
                    passes = 2 if cfg else 1
                    if Counter(current) != {
                        slot: passes for slot in pipe._lsp_attention_slots
                    }:
                        raise RuntimeError(
                            "missing or repeated external attention calls"
                        )
        finally:
            after = self._verify_weights(pipe)
        if [e["step"] for e in events] != list(
            range(cap.program.start, cap.program.stop)
        ) or not (
            current
            or anchor_info.get("delta", 0) > 0
            or any(e["delta"] > 0 for e in events)
        ):
            raise RuntimeError("missing or ineffective intervention")
        if len(frames) != cap.model.frames:
            raise RuntimeError("unexpected frame count")
        if capture and sample is None:
            raise RuntimeError("missing final latent sample")
        metrics = {
            "request": request.model_dump(mode="json"),
            "capability_digest": cap.digest,
            "custom_hook": hook is not None or external is not None,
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
        if cap.model == MODELS["minimax-h3"]:
            metrics.update(
                fps=24,
                generator="MiniMax H3",
                keyframes=getattr(self.adapter, "keyframe_digests", {}),
                pictures=getattr(self.adapter, "picture_digests", []),
                references=getattr(self.adapter, "reference_digests", []),
            )
        if anchor_info:
            metrics["anchor_start"] = anchor_info
        if spec is not None:
            metrics["attention"] = spec.model_dump(mode="json")
        return Result(frames, metrics, cap.model.revision, sample)
