"""Exercise the native H3 joint loop with random CPU Qwen3-VL and DiT weights."""

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

if __package__:
    from . import test_h3_anchor as anchor
else:
    import test_h3_anchor as anchor

if anchor.pipeline.HAS_H3:
    import torch
    from diffusers import MiniMaxH3Scheduler
    from PIL import Image
    from safetensors.torch import load, save

    from lsp import MODELS, Capability, Inputs, Request, Runtime
    from lsp.checkpoint import pause, resume


@unittest.skipUnless(anchor.pipeline.HAS_H3, "requires Diffusers with MiniMax-H3")
class H3CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        self.path = (
            Path(self.enterContext(tempfile.TemporaryDirectory())) / "step.safetensors"
        )
        self.cap = Capability(
            schema_id="lsp.capability/v1",
            id="resume",
            version="0.1.0",
            sdk="0.1.0",
            model=MODELS["minimax-h3"],
            steps=4,
            program={"op": "renoise", "start": 0, "stop": 4, "strength": 0.5},
        )
        self.request = Request(
            capability=self.cap,
            inputs=Inputs(prompt="A red ball.", target_region=(0, 0, 0.25, 0.25)),
            seed=42,
            max_inference_steps=4,
        )

    def fresh_runtime(self, seed=7, *, audio=True):
        torch.manual_seed(seed)
        anchor.H3AnchorTests.setup_pipe(self)
        if audio:
            self.runtime.adapter.pipe = self.pipe = anchor.pipeline.with_audio(
                self.pipe
            )
        else:
            self.runtime = Runtime.local(
                self.cap.model.id, self.cap.model.revision, audio=False
            )
            self.runtime.adapter.pipe = self.pipe
        self.audio = []
        step = self.pipe.audio_scheduler.step

        def observe(*args, **kwargs):
            result = step(*args, **kwargs)
            self.audio.append(result[0].clone())
            return result

        self.enterContext(patch.object(self.pipe.audio_scheduler, "step", observe))

    def test_full_and_split_joint_trajectory_match_on_fresh_runtime(self):
        self.fresh_runtime()
        full = self.runtime.execute(self.request, capture=True)
        original, audio = self.inputs, self.audio
        self.assertEqual(len(original), 4)

        self.fresh_runtime()
        digest = pause(self.runtime, self.request, self.path, after_step=1)
        self.assertEqual(self.path.stat().st_mode & 0o077, 0)
        self.assertFalse(hasattr(self.pipe.vae, "latents"))
        self.assertFalse(hasattr(self.pipe.audio_vae, "latents"))
        self.assertEqual(len(self.inputs), 2)
        self.assertTrue(torch.equal(self.audio[-1], audio[1]))
        with self.assertRaises(FileExistsError):
            pause(self.runtime, self.request, self.path, after_step=1)

        self.fresh_runtime()
        with patch.object(
            self.pipe.text_encoder, "forward", side_effect=AssertionError
        ):
            result = resume(
                self.runtime,
                self.request,
                self.path,
                expected_digest=digest,
                capture=True,
            )
        self.assertEqual(len(self.inputs), 2)
        for actual, expected in zip(self.inputs, original[2:], strict=True):
            for a, b in zip(actual, expected, strict=True):
                self.assertTrue(torch.equal(a, b))
        self.assertTrue(torch.equal(self.audio[-1], audio[-1]))
        self.assertTrue(torch.equal(result.audio, full.audio))
        self.assertEqual(result.sample_rate, 32000)
        self.assertTrue(result.metrics["checkpoint_audio"])
        self.assertTrue(torch.equal(result.sample.grid, full.sample.grid))
        self.assertTrue(torch.equal(self.pipe.vae.latents, full.sample.grid))
        self.assertEqual(result.metrics["events"], full.metrics["events"])
        self.assertEqual(result.metrics["checkpoint_sha256"], digest)
        self.assertEqual(result.metrics["resumed_from_step"], 2)
        self.assertEqual(result.metrics["denoising_steps_run"], 2)
        self.assertEqual(
            result.metrics["weights_before"], full.metrics["weights_after"]
        )
        self.assertEqual(
            result.metrics["weights_before"], result.metrics["weights_after"]
        )
        self.assertEqual(
            result.metrics["decoded_frames_sha256"],
            full.metrics["decoded_frames_sha256"],
        )

    def test_audio_mode_cannot_change_at_resume(self):
        self.fresh_runtime()
        digest = pause(self.runtime, self.request, self.path, after_step=0)
        self.fresh_runtime(audio=False)
        with self.assertRaisesRegex(ValueError, "audio mode"):
            resume(self.runtime, self.request, self.path, expected_digest=digest)
        self.assertEqual(self.inputs, [])

    def test_before_first_intervention_and_after_last(self):
        self.fresh_runtime(audio=False)
        data = self.cap.model_dump()
        data["program"].update(op="transport", start=1, stop=2)
        request = self.request.model_copy(
            update={"capability": Capability.model_validate(data)}
        )
        full = self.runtime.execute(request, capture=True)
        for i in (0, 2):
            with self.subTest(step=i):
                path = self.path.with_name(f"step-{i}")
                digest = pause(self.runtime, request, path, after_step=i)
                self.inputs.clear()
                split = resume(
                    self.runtime, request, path, expected_digest=digest, capture=True
                )
                self.assertEqual(len(self.inputs), 3 - i)
                self.assertIsNone(split.audio)
                self.assertFalse(split.metrics["checkpoint_audio"])
                self.assertTrue(torch.equal(split.sample.grid, full.sample.grid))
                self.assertEqual(split.metrics["events"], full.metrics["events"])

    def test_contract_and_tensor_rejections_precede_inference(self):
        self.fresh_runtime()
        digest = pause(self.runtime, self.request, self.path, after_step=0)
        data = self.path.read_bytes()
        with patch.object(self.runtime.adapter, "load", side_effect=AssertionError):
            with (
                patch("lsp.checkpoint.load", side_effect=AssertionError),
                self.assertRaisesRegex(ValueError, "untrusted"),
            ):
                resume(self.runtime, self.request, self.path, expected_digest="wrong")
            with self.assertRaisesRegex(ValueError, "another request"):
                resume(
                    self.runtime,
                    self.request.model_copy(update={"seed": 99}),
                    self.path,
                    expected_digest=digest,
                )
            for key in ("audio_latents", "latents", "edit_rng"):
                tensors = load(data)
                tensors[key] = tensors[key].double()
                changed = save(tensors)
                self.path.write_bytes(changed)
                with (
                    self.subTest(key=key),
                    self.assertRaisesRegex(ValueError, "invalid H3"),
                ):
                    resume(
                        self.runtime,
                        self.request,
                        self.path,
                        expected_digest=hashlib.sha256(changed).hexdigest(),
                    )
        self.path.write_bytes(data)
        self.fresh_runtime(seed=11)
        with self.assertRaisesRegex(ValueError, "weights"):
            resume(self.runtime, self.request, self.path, expected_digest=digest)
        self.assertEqual(self.inputs, [])

    def test_rejects_other_workflows_and_invalid_boundaries_before_loading(self):
        model = self.cap.model
        image = Image.new("RGB", (32, 32))
        for options in (
            {"first_frame": image},
            {"pictures": [image]},
            {"references": [image]},
        ):
            runtime = Runtime.local(model.id, model.revision, **options)
            with (
                patch.object(runtime.adapter, "load", side_effect=AssertionError),
                self.assertRaisesRegex(ValueError, "t2va"),
            ):
                pause(runtime, self.request, self.path, after_step=0)
        runtime = Runtime.local(model.id, model.revision)
        with patch.object(runtime.adapter, "load", side_effect=AssertionError):
            for i in (-1, True, 3, 4):
                with self.assertRaisesRegex(ValueError, "at least one"):
                    pause(runtime, self.request, self.path, after_step=i)
            attention = Capability.model_validate(
                self.cap.model_dump()
                | {
                    "attention": {
                        "layers": (0,),
                        "start": 0,
                        "stop": 1,
                        "mask_xyxy": (1, 1, 2, 2),
                        "bias": 1.5,
                    }
                }
            )
            with self.assertRaisesRegex(ValueError, "attention"):
                pause(
                    runtime,
                    self.request.model_copy(update={"capability": attention}),
                    self.path,
                    after_step=0,
                )
            qwen = MODELS["qwen-image"]
            other = self.cap.model_copy(update={"model": qwen})
            with self.assertRaisesRegex(ValueError, "t2va"):
                pause(
                    Runtime.local(qwen.id, qwen.revision),
                    self.request.model_copy(update={"capability": other}),
                    self.path,
                    after_step=0,
                )

    def test_rejects_unknown_joint_scheduler_and_recovers_after_failed_step(self):
        self.fresh_runtime()
        with (
            patch.object(
                self.pipe,
                "audio_scheduler",
                MiniMaxH3Scheduler(shift=3, stochastic_sampling=True),
            ),
            self.assertRaisesRegex(ValueError, "deterministic"),
        ):
            pause(self.runtime, self.request, self.path, after_step=1)
        self.assertEqual(self.inputs, [])
        with (
            patch.object(
                self.pipe.audio_scheduler,
                "step",
                side_effect=RuntimeError("failed step"),
            ),
            self.assertLogs("diffusers.modular_pipelines.modular_pipeline", "ERROR"),
            self.assertRaisesRegex(RuntimeError, "failed step"),
        ):
            pause(self.runtime, self.request, self.path, after_step=1)
        self.assertFalse(self.path.exists())
        self.inputs.clear()
        result = self.runtime.execute(self.request)
        self.assertEqual(len(self.inputs), 4)
        self.assertEqual(len(result.frames), 124)

    def test_resume_uses_stamped_pipe_weights_source_and_int8_over_env(self):
        import os

        from lsp.community import community_source

        self.fresh_runtime()
        digest = pause(self.runtime, self.request, self.path, after_step=1)
        self.fresh_runtime()
        self.pipe._lsp_weights_source = community_source()
        self.pipe._lsp_int8_offload = True
        with patch.dict(os.environ, {"LSP_H3_COMMUNITY_ONLY": "0"}):
            result = resume(
                self.runtime,
                self.request,
                self.path,
                expected_digest=digest,
            )
        self.assertEqual(result.metrics["weights_source"], community_source())
        self.assertIs(result.metrics["int8_offload"], True)
