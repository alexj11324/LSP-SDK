"""Qwen-Image adapter plugin: pipeline loading and denoiser hook layout adapter."""

from __future__ import annotations

from typing import Any

import torch

from ..runtime import DiffusersAdapter
from .base import BaseDenoiserAdapter


class QwenImageDenoiserAdapter(BaseDenoiserAdapter):
    """``DenoiserHookAdapter`` mapping Qwen-Image's ``B(H/16 W/16)C`` tokens to BCTHW."""

    def unpack_latents(self, latents: torch.Tensor, request: Any) -> torch.Tensor:
        _, _, frames, h, w = request.latent_shape
        if (
            isinstance(latents, torch.Tensor)
            and latents.ndim == 3
            and tuple(latents.shape[:2]) == (1, h * w)
        ):
            return latents.transpose(1, 2).reshape(1, -1, frames, h, w)
        raise ValueError(f"unsupported latent layout {getattr(latents, 'shape', None)}")

    def pack_latents(self, grid: torch.Tensor, request: Any) -> torch.Tensor:
        if (
            isinstance(grid, torch.Tensor)
            and grid.ndim == 5
            and grid.shape[0] == 1
            and grid.shape[2:] == request.latent_shape[2:]
        ):
            return grid.flatten(2).transpose(1, 2).contiguous()
        raise ValueError(f"unsupported latent layout {getattr(grid, 'shape', None)}")


def load_pipeline(model):
    """Load the pinned Qwen-Image Diffusers pipeline with CUDA BF16 and memory guard."""
    from diffusers import QwenImagePipeline

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("a CUDA GPU with BF16 support is required")
    pipe = QwenImagePipeline.from_pretrained(
        model.id,
        revision=model.revision,
        torch_dtype=torch.bfloat16,
        use_safetensors=True,
    )
    vram = torch.cuda.get_device_properties(0).total_memory / 2**30
    if vram < 64:
        pipe.enable_model_cpu_offload()
    else:
        pipe.to("cuda")
    pipe._lsp_model = model
    return pipe


def generate(pipe, request, callback):
    """Execute Qwen-Image denoising with step-end latent callback."""
    width, height = request.inputs.size
    result = pipe(
        prompt=request.inputs.prompt,
        negative_prompt=" ",
        output_type="pil",
        height=height,
        width=width,
        num_inference_steps=request.capability.steps,
        generator=torch.Generator(device="cuda").manual_seed(request.seed),
        callback_on_step_end=callback,
        callback_on_step_end_tensor_inputs=["latents"],
        true_cfg_scale=4.0,
    )
    return result.images


class QwenImageAdapter(DiffusersAdapter):
    """Local Qwen-Image pipeline adapter registered via ``lsp.specs``."""

    def load(self):
        if self.pipe is None:
            self.pipe = load_pipeline(self.model)
        if getattr(self.pipe, "_lsp_model", None) is None:
            try:
                self.pipe._lsp_model = self.model
            except (AttributeError, TypeError):
                pass
        return self.pipe

    def generate(self, request, callback, *, audio_latents=False):
        if audio_latents:
            raise ValueError("audio latent control is not supported on Qwen-Image")
        return generate(self.pipe, request, callback)


__all__ = [
    "QwenImageAdapter",
    "QwenImageDenoiserAdapter",
    "generate",
    "load_pipeline",
]
