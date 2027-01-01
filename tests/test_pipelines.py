"""Exercise Diffusers denoising, callback replacement and PIL output offline on CPU."""

import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from diffusers import (
    FlowMatchEulerDiscreteScheduler,
    QwenImagePipeline,
    UniPCMultistepScheduler,
    WanPipeline,
)

from lsp import Capability, Runtime


class Denoiser(torch.nn.Module):
    device = torch.device("cpu")
    dtype = torch.float32
    cache_context = staticmethod(lambda *args, **kwargs: nullcontext())

    def __init__(self, channels):
        super().__init__()
        self.config = SimpleNamespace(
            in_channels=channels, guidance_embeds=False, patch_size=(1, 2, 2)
        )
        self.bias = torch.nn.Parameter(torch.tensor([0.01]))

    def forward(self, hidden_states, **kwargs):
        return (self.bias.expand_as(hidden_states),)


class Decoder(torch.nn.Module):
    device = torch.device("cpu")
    dtype = torch.float32
    temperal_downsample = (False, True, True)
    config = SimpleNamespace(
        scale_factor_temporal=4,
        scale_factor_spatial=8,
        z_dim=3,
        latents_mean=[0.0] * 3,
        latents_std=[1.0] * 3,
    )

    def decode(self, x, return_dict):
        size = (4 * (x.shape[2] - 1) + 1, 256, 384)
        return (torch.nn.functional.interpolate(x, size=size),)


class PipelineTests(unittest.TestCase):
    def test_transport_reaches_pixels(self):
        generator = torch.Generator
        for name in ("qwen-image", "wan"):
            with self.subTest(model=name):
                root = Path(__file__).resolve().parents[1] / "examples" / name
                cap = Capability.load(root).model_dump()
                cap["steps"] = 12
                cap["program"].update(start=10, stop=12, strength=1.0)
                cap = Capability.model_validate(cap)
                runtime = Runtime.local(cap.model.id, cap.model.revision)
                image = name == "qwen-image"
                pipeline = QwenImagePipeline if image else WanPipeline
                runtime.adapter.pipe = pipe = pipeline(
                    tokenizer=None,
                    text_encoder=None,
                    transformer=Denoiser(12 if image else 3),
                    vae=Decoder(),
                    scheduler=FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True)
                    if image
                    else UniPCMultistepScheduler(
                        use_flow_sigmas=True, prediction_type="flow_prediction"
                    ),
                )
                pipe.set_progress_bar_config(disable=True)
                pipe.encode_prompt = lambda **kwargs: (
                    torch.zeros(1, 1, 1),
                    torch.ones(1, 1),
                )
                with patch("torch.Generator", lambda device: generator()):
                    result = runtime.run(
                        cap,
                        inputs={"prompt": "test", "target_region": [0, 0, 0.25, 0.25]},
                        seed=42,
                        budget={"max_inference_steps": 12},
                    )
                events = result.metrics["events"]
                self.assertEqual([e["step"] for e in events], [10, 11])
                self.assertGreater(events[0]["sigma"], 0)
                self.assertEqual(events[1]["sigma"], 0)
                self.assertEqual(len(result.frames), cap.model.frames)
                for frame in result.frames:
                    self.assertEqual(frame.size, (384, 256))
                    # Final transport copies the centered 96x64 region to the corner.
                    corner = frame.crop((0, 0, 96, 64))
                    self.assertEqual(corner, frame.crop((144, 96, 240, 160)))
                    self.assertNotEqual(corner, frame.crop((288, 192, 384, 256)))
