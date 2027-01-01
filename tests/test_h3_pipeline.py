"""Run the MiniMax-H3 video workflow offline with a tiny random joint denoiser."""

import hashlib
import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from lsp import Capability, Runtime

HAS_H3 = all(find_spec(name) for name in ("torch", "diffusers", "transformers")) and (
    find_spec("diffusers.models.transformers.transformer_minimax_h3") is not None
)

if HAS_H3:
    import torch
    from diffusers import (
        MiniMaxH3ModularPipeline,
        MiniMaxH3Scheduler,
        MiniMaxH3Transformer3DModel,
    )
    from diffusers.modular_pipelines import insert_step_callback
    from diffusers.modular_pipelines.minimax_h3 import encoders
    from diffusers.modular_pipelines.minimax_h3.before_denoise import (
        patchify_video_latents,
    )
    from diffusers.modular_pipelines.minimax_h3.modular_blocks_minimax_h3 import (
        MiniMaxH3Blocks,
    )


class Decoder:
    spatial_compression_ratio = 16
    tokens_chunk_size = 5
    config = SimpleNamespace(
        clip_length=17,
        latent_channels=24,
        latents_mean=[0.0] * 24,
        latents_std=[1.0] * 24,
    )

    def decode(self, latents, return_dict):
        self.latents = latents
        return (torch.nn.functional.interpolate(latents[:, :3], size=(124, 256, 384)),)


@unittest.skipUnless(HAS_H3, "requires Diffusers with MiniMax-H3")
class H3PipelineTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(7)
        cap = Capability.load(
            Path(__file__).resolve().parents[1] / "examples/minimax-h3"
        ).model_dump()
        cap["steps"] = 2
        cap.pop("attention", None)
        cap["program"].update(start=0, stop=2)
        self.cap = Capability.model_validate(cap)
        self.runtime = Runtime.local(self.cap.model.id, self.cap.model.revision)
        blocks = MiniMaxH3Blocks().get_workflow("t2va")
        blocks.sub_blocks.pop("decode.audio")
        self.runtime.adapter.pipe = pipe = MiniMaxH3ModularPipeline(blocks=blocks)
        insert_step_callback(pipe)
        pipe.transformer = MiniMaxH3Transformer3DModel(
            num_attention_heads=1,
            attention_head_dim=8,
            hidden_size=8,
            num_layers=1,
            num_refiner_layers=1,
            ffn_dim=16,
            text_dim=4,
            freq_dim=8,
            time_embed_hidden_dim=8,
            time_embed_dim=8,
            rope_freq_dim=1,
        )
        pipe.scheduler = MiniMaxH3Scheduler()
        pipe.audio_scheduler = MiniMaxH3Scheduler(shift=3)
        pipe.vae = Decoder()
        pipe.tokenizer = lambda prompt, **kwargs: {"input_ids": [1]}
        pipe.text_encoder = SimpleNamespace(dtype=torch.float32)
        pipe.processor = None
        self.enterContext(
            patch.object(
                encoders, "get_qwen3vl_prompt_embeds", return_value=torch.ones(1, 1, 4)
            )
        )

    def sample(self, hook, capture=False):
        return self.runtime.run(
            self.cap,
            inputs={"prompt": "test", "target_region": [0, 0, 0.25, 0.25]},
            seed=42,
            budget={"max_inference_steps": 2},
            hook=hook,
            capture=capture,
        )

    def test_video_rows_round_trip_through_hook_and_decoder(self):
        pipe = self.runtime.adapter.pipe
        step = pipe.scheduler.step
        rows = []
        edited = []

        def record(prediction, t, sample, **kwargs):
            if edited:
                torch.testing.assert_close(
                    sample, patchify_video_latents(edited[-1], pipe.patch_size)
                )
            result = step(prediction, t, sample, **kwargs)
            rows.append(result[0].clone())
            return result

        def edit(grid, i, sigma, inputs):
            self.assertEqual(grid.shape, (1, 24, 37, 16, 24))
            self.assertEqual(pipe.audio_scheduler.step_index, i + 1)
            self.assertEqual(sigma, float(pipe.scheduler.sigmas[i + 1]))
            torch.testing.assert_close(
                patchify_video_latents(grid, pipe.patch_size), rows[i]
            )
            edited.append(grid + 1)
            return edited[-1]

        with patch.object(pipe.scheduler, "step", record):
            result = self.sample(edit)
        self.assertEqual(len(rows), 2)
        torch.testing.assert_close(pipe.vae.latents, edited[-1])
        self.assertEqual(len(result.frames), 124)
        self.assertTrue(all(frame.size == (384, 256) for frame in result.frames))
        self.assertEqual(result.metrics["fps"], 24)
        self.assertEqual(result.metrics["generator"], "MiniMax H3")
        self.assertEqual([e["step"] for e in result.metrics["events"]], [0, 1])
        self.assertEqual(result.metrics["events"][-1]["sigma"], 0)

    def test_rejects_invalid_hook_before_decode(self):
        with (
            self.assertLogs("diffusers.modular_pipelines.modular_pipeline", "ERROR"),
            self.assertRaisesRegex(ValueError, "latent shape"),
        ):
            self.sample(lambda grid, *args: grid[:, :1])
        self.assertFalse(hasattr(self.runtime.adapter.pipe.vae, "latents"))

    def test_component_moves_during_generation_preserve_decoder_gradients(self):
        layer = torch.nn.Linear(2, 2).requires_grad_(False)

        def edit(grid, *args):
            self.assertFalse(torch.is_grad_enabled())
            layer.double().float()  # Force new parameter storage as with device offload.
            with torch.inference_mode(False), torch.enable_grad():
                leaf = torch.ones(1, 2, requires_grad=True)
                (grad,) = torch.autograd.grad(layer(leaf).sum(), leaf)
                self.assertTrue(grad.isfinite().all())
            return grid + 1

        self.sample(edit)

    def test_rejects_unexpected_video_row_count(self):
        self.runtime.adapter.pipe.vae.spatial_compression_ratio = 32
        with (
            self.assertLogs("diffusers.modular_pipelines.modular_pipeline", "ERROR"),
            self.assertRaisesRegex(ValueError, "unsupported H3 video row layout"),
        ):
            self.sample(None)

    def test_saved_clip_reopens_after_intervention_window(self):
        from lsp.shot import read_clip

        data = self.cap.model_dump()
        data["program"]["stop"] = 1
        self.cap = Capability.model_validate(data)
        result = self.sample(lambda grid, *_: grid + 1, capture=True)
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "shot"
            media = result.save(directory)
            saved, frames, report = read_clip(directory)
            self.assertEqual(len(frames), 124)
            self.assertEqual(saved.size, frames[0].size)
            self.assertEqual(
                hashlib.sha256(media.read_bytes()).hexdigest(), report["sha256"]
            )
            torch.testing.assert_close(
                self.runtime.adapter.pipe.vae.latents, saved.grid
            )
            self.assertEqual(report, json.loads((directory / "run.json").read_text()))
            with media.open("ab") as f:
                f.write(b"changed")
            with self.assertRaisesRegex(ValueError, "mismatched source"):
                read_clip(directory)
