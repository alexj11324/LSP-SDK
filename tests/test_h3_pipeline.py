"""Run the MiniMax-H3 joint workflow offline with a tiny random joint denoiser."""

import hashlib
import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from lsp import Capability, Inputs, Request, Runtime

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
    from diffusers.modular_pipelines.step_callback import StepCallbackBlock

    from lsp.h3 import generate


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


class AudioDecoder:
    config = SimpleNamespace(
        sampling_rate=32000,
        latent_channels=32,
        latents_mean=[0.0] * 32,
        latents_std=[1.0] * 32,
    )

    def decode(self, latents, return_dict):
        self.latents = latents.clone()
        return (latents[:, :1].tanh().repeat_interleave(800, dim=-1),)


def with_audio(pipe):
    joint = MiniMaxH3ModularPipeline(blocks=MiniMaxH3Blocks().get_workflow("t2va"))
    insert_step_callback(joint)
    joint.set_progress_bar_config(disable=True)
    for name in (
        "scheduler",
        "audio_scheduler",
        "text_encoder",
        "processor",
        "tokenizer",
        "transformer",
        "vae",
    ):
        setattr(joint, name, getattr(pipe, name))
    joint.audio_vae = AudioDecoder()
    return joint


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
        self.request = Request(
            capability=self.cap,
            inputs=Inputs(prompt="test", target_region=(0, 0, 0.25, 0.25)),
            seed=42,
            max_inference_steps=2,
        )
        self.runtime = Runtime.local(
            self.cap.model.id, self.cap.model.revision, audio=False
        )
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

    def test_joint_audio_edits_reach_the_next_step_and_native_stereo_decode(self):
        pipe = with_audio(self.runtime.adapter.pipe)
        edits = []

        def observe(_model, _args, kwargs):
            if edits:
                expected = edits[-1].transpose(1, 2).reshape(-1, 32)
                self.assertTrue(torch.equal(kwargs["audio_hidden_states"][0], expected))

        def edit(p, i, t, values):
            self.assertEqual(p.scheduler.step_index, i + 1)
            self.assertEqual(p.audio_scheduler.step_index, i + 1)
            self.assertEqual(values["audio_latents"].shape, (2, 32, 207))
            edits.append(values["audio_latents"].flip(0) + 0.25)
            return {"audio_latents": edits[-1]}

        callback = StepCallbackBlock.__call__

        def with_prefix(block, components, state, i, t):
            # Exercise reference protection at the callback boundary of this text-only fixture.
            prefix = state.audio_latents.new_full((3, 32), 17.0)
            state.num_condition_audio_rows = len(prefix)
            state.audio_latents = torch.cat((prefix, state.audio_latents))
            components, state = callback(block, components, state, i, t)
            self.assertTrue(torch.equal(state.audio_latents[:3], prefix))
            state.audio_latents = state.audio_latents[3:]
            state.num_condition_audio_rows = 0
            return components, state

        with (
            pipe.transformer.register_forward_pre_hook(observe, with_kwargs=True),
            patch.object(StepCallbackBlock, "__call__", with_prefix),
        ):
            frames, audio, rate = generate(pipe, self.request, edit, audio_latents=True)
        self.assertEqual(len(frames), 124)
        self.assertEqual(len(edits), 2)
        self.assertTrue(torch.equal(pipe.audio_vae.latents, edits[-1]))
        self.assertEqual(
            (audio.shape, audio.dtype, audio.device.type, rate),
            ((2, 165600), torch.float32, "cpu", 32000),
        )
        self.assertTrue(torch.equal(audio[:, ::800], edits[-1][:, 0].tanh()))

    def test_audio_hook_requires_output_and_preserves_tensor_contract(self):
        silent = self.runtime.adapter.pipe
        with self.assertRaisesRegex(ValueError, "audio decoding"):
            generate(silent, self.request, None, audio_latents=True)
        pipe = with_audio(silent)
        for bad in (
            lambda x: x[:1],
            lambda x: x.double(),
            lambda x: x.to("meta"),
            lambda x: x.fill_(float("nan")),
        ):
            with (
                self.assertLogs(
                    "diffusers.modular_pipelines.modular_pipeline", "ERROR"
                ),
                self.assertRaisesRegex(ValueError, "latent shape|non-finite"),
            ):
                generate(
                    pipe,
                    self.request,
                    lambda p, i, t, values, bad=bad: {
                        "audio_latents": bad(values["audio_latents"])
                    },
                    audio_latents=True,
                )
        self.assertFalse(hasattr(pipe.audio_vae, "latents"))
        self.assertFalse(hasattr(pipe.vae, "latents"))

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

    def test_generate_rejects_non_h3_frame_count(self):
        bad_model = self.cap.model.model_copy(update={"frames": 125})
        bad_cap = self.cap.model_copy(update={"model": bad_model})
        bad_req = self.request.model_copy(update={"capability": bad_cap})
        with self.assertRaisesRegex(ValueError, "unsupported MiniMax-H3 frame count"):
            generate(self.runtime.adapter.pipe, bad_req, lambda *args: {})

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
            raw = (directory / "run.json").read_bytes()
            _, _, next_report = read_clip(directory, provenance=True)
            self.assertEqual(
                next_report["source_report_sha256"], hashlib.sha256(raw).hexdigest()
            )
            report["sample_stage"] = "before RGB seam correction"
            (directory / "run.json").write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "legacy RGB"):
                read_clip(directory)
            (directory / "run.json").write_bytes(raw)
            with media.open("ab") as f:
                f.write(b"changed")
            with self.assertRaisesRegex(ValueError, "mismatched source"):
                read_clip(directory)

    def test_registered_views_enter_the_vae_unchanged_and_project_only_latents(self):
        import numpy as np
        from diffusers import AutoencoderKLMiniMaxH3

        from lsp import from_views
        from lsp.control import Redraw
        from lsp.spatial import Camera
        from lsp.viewguide import View

        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        vae = AutoencoderKLMiniMaxH3(
            block_out_channels=(2,) * 4,
            layers_per_block=1,
            spatial_downsample_factors=(2,) * 4,
            temporal_downsample_factors=(1, 2, 2, 1),
            norm_num_groups=1,
            decoder_num_layers=1,
            decoder_num_attention_heads=1,
            decoder_attention_head_dim=8,
            decoder_ffn_mult=1,
            latents_mean=(0.0,) * 24,
            latents_std=(1.0,) * 24,
        )
        vae.disable_tiling()
        self.runtime.adapter.pipe.vae = vae
        view = Camera.from_fov((384, 256), 90)
        x = np.indices((256, 384))[1]
        rgb = np.zeros((256, 384, 3), dtype=np.uint8)
        rgb[..., 1] = 200
        left = View(rgb, view, mask=x < 192)
        right = View(255 - rgb, view, mask=(x >= 192) & (x < 352))
        scene = from_views([left, right], [view] * 124, min_coverage=0.9)
        redraw = Redraw("extend the background", steps=2)
        with patch("lsp.shot.load_vae") as load:
            with self.assertRaisesRegex(ValueError, "budget"):
                scene.render(redraw=redraw, max_steps=1)
            with self.assertRaisesRegex(ValueError, "unseen"):
                scene.render()
            with self.assertRaisesRegex(ValueError, "unseen"):
                scene.render(
                    redraw=Redraw("fill", mask=~scene.missing, steps=2), max_steps=2
                )
            load.assert_not_called()
        decoded = []
        run = self.runtime.adapter.generate

        def capture(*args):
            outputs = run(*args)
            decoded.extend(frame.tobytes() for frame in outputs)
            return outputs

        with (
            patch.object(vae, "encode", wraps=vae.encode) as encode,
            patch.object(self.runtime.adapter, "generate", side_effect=capture),
        ):
            result = scene.render(
                vae=vae, runtime=self.runtime, redraw=redraw, max_steps=2
            )
        self.assertEqual(encode.call_count, 2)
        for call, original in zip(
            encode.call_args_list, (left.image, right.image), strict=True
        ):
            raw = (
                torch.from_numpy(original.copy())
                .permute(2, 0, 1)[None, :, None]
                .float()
                / 255
            )
            mean = raw.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1, 1)
            std = raw.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1, 1)
            torch.testing.assert_close(call.args[0], (raw - mean) / std)
        self.assertEqual(len(result.frames), 124)
        self.assertTrue(result.metrics["guided_cells"]["locked_unchanged"])
        self.assertTrue((result.release[:, :, -2:] == 1).all())
        self.assertFalse(result.release[:, :, :16].any())
        self.assertEqual(result.metrics["views"]["missing_pixels"], 32 * 256 * 124)
        self.assertEqual(result.metrics["steps"], 2)
        self.assertEqual([f.tobytes() for f in result.frames], decoded)
        self.assertEqual(result.metrics["views"]["stage"], "vae.normalized_latents")
        self.assertTrue(all(v["assigned_cells"] > 0 for v in scene.references))
        json.dumps(result.metrics, allow_nan=False)

    def test_captured_h3_audio_latents_persist_and_record_weights_source(self):
        from lsp.audio import load_audio_latents

        pipe = with_audio(self.runtime.adapter.pipe)
        rt = Runtime.local(self.cap.model.id, self.cap.model.revision, audio=True)
        rt.adapter.pipe = pipe
        result = rt.run(
            self.cap,
            inputs={"prompt": "test", "target_region": [0, 0, 0.25, 0.25]},
            seed=42,
            budget={"max_inference_steps": 2},
            capture=True,
        )
        self.assertEqual(
            result.metrics["weights_source"],
            {"repo": self.cap.model.id, "revision": self.cap.model.revision},
        )
        self.assertIs(result.metrics["int8_offload"], False)
        self.assertEqual(result.metrics["audio_source"], "generated")
        self.assertIsNotNone(result.audio_latents)
        self.assertTrue(torch.equal(result.audio_latents, pipe.audio_vae.latents))
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "out"
            result.save(dest)
            report = json.loads((dest / "run.json").read_text())
            self.assertEqual(report["audio_latents"], "audio_latents.safetensors")
            audio_file = dest / "audio_latents.safetensors"
            self.assertEqual(audio_file.stat().st_mode & 0o777, 0o600)
            loaded, meta = load_audio_latents(
                audio_file,
                expected_digest=report["audio_latents_sha256"],
                model=self.cap.model,
            )
            self.assertTrue(torch.equal(loaded, pipe.audio_vae.latents))
            self.assertEqual(meta["schema_id"], "lsp.h3-audio/v1")

        # Muted H3 run skips audio latents and records silent audio_source + audio=False.
        silent_result = self.sample(lambda grid, *_: grid + 1, capture=True)
        self.assertIsNone(silent_result.audio_latents)
        self.assertEqual(silent_result.metrics["audio_source"], "silent")
        self.assertIs(silent_result.metrics["execution_plan"]["audio"], False)
        self.assertIs(silent_result.metrics["int8_offload"], False)
        self.assertEqual(
            silent_result.metrics["weights_source"],
            {"repo": self.cap.model.id, "revision": self.cap.model.revision},
        )
