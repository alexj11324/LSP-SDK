import hashlib
import json
import time
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Protocol

from .contracts import MODELS, Model, Request


class ModelAdapter(Protocol):
    model: Model

    def load(self): ...
    def generate(self, request: Request, callback): ...


class DiffusersAdapter:
    def __init__(self, model):
        self.model = model
        self.pipe = None

    def load(self):
        import torch
        from diffusers import QwenImagePipeline, WanPipeline

        if self.pipe is None:
            if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
                raise RuntimeError("a CUDA GPU with BF16 support is required")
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


@dataclass
class Result:
    frames: list
    metrics: dict
    model_revision: str

    def save(self, directory):
        dest = Path(directory)
        dest.mkdir(parents=True, exist_ok=False)
        if len(self.frames) == 1:
            media = dest / "image.png"
            self.frames[0].save(media)
        else:
            import imageio_ffmpeg

            media = dest / "video.mp4"
            writer = imageio_ffmpeg.write_frames(
                str(media), self.frames[0].size, fps=8, codec="libx264"
            )
            try:
                next(writer)
                for frame in self.frames:
                    writer.send(frame.convert("RGB").tobytes())
            finally:
                writer.close()
        if media.stat().st_size == 0:
            raise RuntimeError("empty media output")
        report = dict(
            self.metrics,
            media=media.name,
            sha256=hashlib.sha256(media.read_bytes()).hexdigest(),
        )
        (dest / "run.json").write_text(json.dumps(report, indent=2))
        return media


class Runtime:
    def __init__(self, adapter: ModelAdapter):
        self.adapter = adapter

    @classmethod
    def local(cls, model, revision):
        for spec in MODELS.values():
            if (spec.id, spec.revision) == (model, revision):
                return cls(DiffusersAdapter(spec))
        raise ValueError("unsupported model revision")

    def run(self, capability, *, inputs, seed, budget, hook=None):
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
        return self.execute(request, hook=hook)

    def execute(self, request, *, hook=None):
        import torch

        from .ops import checked, intervene

        cap = request.capability
        if cap.model != self.adapter.model:
            raise ValueError("adapter mismatch")
        start = time.monotonic()
        pipe = self.adapter.load()
        scheduler = pipe.scheduler
        if type(scheduler).__name__ != cap.model.scheduler or (
            cap.model.frames > 1 and not scheduler.config.use_flow_sigmas
        ):
            raise ValueError("unsupported scheduler")
        before = weights(pipe)
        events = []
        rng = None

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
                and x.shape[2:] == (5, 32, 48)
            ):
                grid = x
            else:
                raise ValueError(f"unsupported latent layout {x.shape}")
            checked(grid, grid)
            if not cap.program.start <= i < cap.program.stop:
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
            events.append(
                {
                    "step": i,
                    "sigma": sigma,
                    "delta": float((updated.float() - grid.float()).abs().mean()),
                }
            )
            if not image and events[-1]["delta"] > 0:
                # UniPC would otherwise correct the replacement toward the pre-edit trajectory.
                scheduler.last_sample = None
                scheduler.lower_order_nums = 0
            return {
                "latents": updated.flatten(2).transpose(1, 2).contiguous()
                if image
                else updated
            }

        try:
            with torch.inference_mode():
                frames = self.adapter.generate(request, callback)
        finally:
            after = weights(pipe)
            if before != after:
                raise RuntimeError("model parameters changed")
        if [e["step"] for e in events] != list(
            range(cap.program.start, cap.program.stop)
        ) or not any(e["delta"] > 0 for e in events):
            raise RuntimeError("missing or ineffective intervention")
        if len(frames) != cap.model.frames:
            raise RuntimeError("unexpected frame count")
        attention = getattr(pipe, "_lsp_attention_events", None)
        metrics = {
            "request": request.model_dump(mode="json"),
            "capability_digest": cap.digest,
            "custom_hook": hook is not None or attention is not None,
            "attention_events": list(attention or ()),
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
        return Result(frames, metrics, cap.model.revision)
