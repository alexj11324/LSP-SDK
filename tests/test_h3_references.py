"""Offline native Ref2VA with small random Qwen3-VL and H3 weights."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from lsp import MODELS, Capability, Runtime
from lsp.cli import main

if __package__:
    from . import test_h3_keyframes as frames
    from . import test_h3_text as text
else:
    import test_h3_keyframes as frames
    import test_h3_text as text

if frames.HAS_H3:
    import torch
    from diffusers import MiniMaxH3ModularPipeline
    from diffusers.modular_pipelines.minimax_h3.before_denoise import (
        patchify_video_latents,
    )
    from diffusers.modular_pipelines.modular_pipeline import SequentialPipelineBlocks
    from PIL import Image

    from lsp.h3 import load_pipeline
    from lsp.scene import Sample, compose

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@unittest.skipUnless(frames.HAS_H3, "requires Diffusers with MiniMax-H3")
class ReferenceTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.model = MODELS["minimax-h3"]
        self.refs = [
            Image.new("RGB", (64, 64), "red"),
            Image.new("RGB", (96, 64), "blue"),
        ]
        self.cap = Capability(
            schema_id="lsp.capability/v1",
            id="reference-test",
            version="0.1.0",
            sdk="0.1.0",
            model=self.model,
            steps=2,
            program={"op": "renoise", "start": 0, "stop": 2, "strength": 0.25},
        )
        self.options = {
            "inputs": {
                "prompt": "<Picture 1> and <Picture 2>",
                "target_region": [0, 0, 1, 1],
            },
            "seed": 42,
            "budget": {"max_inference_steps": 2},
        }

    def runtime(self, **opts):
        return Runtime.local(
            self.model.id,
            self.model.revision,
            references=self.refs,
            audio=False,
            **opts,
        )

    def test_ref2va_joint_steps_preserve_image_prefix_and_audio(self):
        tiny = text.H3TextTests()
        self.addCleanup(tiny.doCleanups)
        tiny.setUp()
        components = tiny.pipeline()
        frame = frames.H3KeyframeTests()
        frame.setUp()
        frame.doCleanups()  # Drop the FL2VA fixture's text mock before running real Qwen3-VL.

        def init(blocks, *args, **kwargs):
            return MiniMaxH3ModularPipeline(blocks=blocks)

        with (
            patch("lsp.h3.snapshot_download", return_value="unused") as download,
            patch("lsp.h3.ComponentsManager"),
            patch.object(SequentialPipelineBlocks, "init_pipeline", init),
            patch.object(MiniMaxH3ModularPipeline, "load_components") as load,
        ):
            pipe = load_pipeline(self.model, references=True, audio=False)
        self.assertEqual(download.call_args.kwargs["revision"], self.model.revision)
        parts = load.call_args.kwargs["names"]
        self.assertIn("transformer_ref", parts)
        self.assertNotIn("transformer", parts)
        self.assertIn("audio_vae", parts)
        self.assertIn("transformer_ref/*", download.call_args.kwargs["allow_patterns"])
        pipe.register_to_config(reference_image_short_edge=64)
        pipe.set_progress_bar_config(disable=True)
        pipe.transformer_ref = components.transformer
        for name in (
            "tokenizer",
            "processor",
            "text_encoder",
            "scheduler",
            "audio_scheduler",
        ):
            setattr(pipe, name, getattr(components, name))
        pipe.vae = frame.pipe.vae
        pipe.vae.encode = Mock(wraps=pipe.vae.encode)
        pipe.audio_vae = SimpleNamespace(
            config=SimpleNamespace(
                latents_mean=[0] * 32,
                latents_std=[1] * 32,
                latent_channels=32,
                sampling_rate=32000,
            )
        )
        runtime = self.runtime()
        runtime.adapter.pipe = pipe
        visual, prefixes, audio, edits = [], [], [], []

        def inspect_text(module, args, kwargs):
            visual.append(len(kwargs["image_grid_thw"]))

        def inspect_video(module, args, kwargs):
            rows = kwargs["hidden_states"][0]
            self.assertEqual(rows.shape, (10 + 37 * 8 * 12, 96))
            prefixes.append(rows[:10].clone())
            if edits:
                self.assertTrue(
                    torch.equal(
                        rows[10:], patchify_video_latents(edits[-1], pipe.patch_size)
                    )
                )
                self.assertTrue(
                    torch.equal(kwargs["audio_hidden_states"][0], audio[-1])
                )

        audio_step = pipe.audio_scheduler.step

        def record_audio(*args, **kwargs):
            result = audio_step(*args, **kwargs)
            audio.append(result[0].clone())
            return result

        def move(grid, step, sigma, inputs):
            self.assertEqual(grid.shape, (1, 24, 37, 16, 24))
            self.assertEqual(step, len(edits))
            edits.append(grid + 1)
            return edits[-1]

        with (
            pipe.text_encoder.register_forward_pre_hook(inspect_text, with_kwargs=True),
            pipe.transformer_ref.register_forward_pre_hook(
                inspect_video, with_kwargs=True
            ),
            patch.object(pipe.audio_scheduler, "step", side_effect=record_audio),
        ):
            result = runtime.run(self.cap, **self.options, hook=move, capture=True)
        self.assertEqual(visual, [2])
        self.assertEqual(pipe.vae.encode.call_count, 2)
        self.assertEqual(len(edits), 2)
        self.assertEqual(len(audio), 2)
        self.assertTrue(torch.equal(prefixes[0], prefixes[1]))
        self.assertTrue(torch.equal(result.sample.grid, edits[-1]))
        self.assertTrue(torch.equal(pipe.vae.decode.call_args.args[0], edits[-1]))
        self.assertEqual(
            result.metrics["references"], runtime.adapter.reference_digests
        )
        self.assertEqual(result.metrics["pictures"], [])

    def test_reject_unsupported_combinations_before_loading(self):
        for refs in (
            [],
            self.refs * 5,
            ["not a PIL image"],
            [Image.new("RGB", (5, 1))],
        ):
            with self.assertRaises(ValueError):
                Runtime.local(self.model.id, self.model.revision, references=refs)
        for opts in (
            {"pictures": self.refs},
            {"first_frame": self.refs[0]},
            {"last_frame": self.refs[1]},
        ):
            with self.assertRaises(ValueError):
                self.runtime(**opts)
        runtime = self.runtime()
        grid = torch.zeros(self.model.grid_shape((384, 256)))
        anchor = Sample(self.model, grid).guide(
            torch.zeros(grid.shape[2:]), seed=42, clean=True
        )
        with patch.object(runtime.adapter, "load") as load:
            with self.assertRaisesRegex(ValueError, "Ref2VA"):
                runtime.run(self.cap, **self.options, hook=compose(anchor))
            for name in ("minimax-h3", "reframe"):
                folder = EXAMPLES / name
                with self.assertRaisesRegex(ValueError, "Ref2VA"):
                    runtime.run(
                        Capability.load(folder),
                        inputs=json.loads((folder / "inputs.json").read_text()),
                        seed=42,
                        budget={"max_inference_steps": 30},
                    )
            load.assert_not_called()

    def test_local_run_and_replay_require_identical_reference_order(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cap, inputs, report = (
                root / "cap.json",
                root / "inputs.json",
                root / "run.json",
            )
            cap.write_text(self.cap.model_dump_json())
            inputs.write_text(json.dumps(self.options["inputs"]))
            files = [root / "a.png", root / "b.png"]
            for image, file in zip(self.refs, files, strict=True):
                image.save(file)
            options = ["--max-steps", "2", "--output", str(root / "out")]
            refs = ["--reference", str(files[0]), "--reference", str(files[1])]
            argv = ["lsp", "run", str(cap), "--inputs", str(inputs), *options, *refs]
            with (
                patch.object(Runtime, "execute", autospec=True) as run,
                patch("sys.stderr"),
                patch("builtins.print"),
            ):
                with patch("sys.argv", argv):
                    main()
                runtime, request = run.call_args.args
                digests = runtime.adapter.reference_digests
                self.assertEqual(digests, self.runtime().adapter.reference_digests)
                report.write_text(
                    json.dumps(
                        {
                            "request": request.model_dump(mode="json"),
                            "references": digests,
                            "custom_hook": False,
                            "capability_digest": self.cap.digest,
                        }
                    )
                )
                run.reset_mock()
                replay = ["lsp", "replay", str(report), *options]
                for wrong in ([], refs[:2], refs[2:] + refs[:2], refs[:2] * 2):
                    with (
                        patch("sys.argv", replay + wrong),
                        self.assertRaises(SystemExit),
                    ):
                        main()
                run.assert_not_called()
                with patch("sys.argv", replay + refs):
                    main()
                run.assert_called_once()

                # Replaying a muted / INT8 run requires matching --no-audio and --int8-offload.
                report.write_text(
                    json.dumps(
                        {
                            "request": request.model_dump(mode="json"),
                            "references": digests,
                            "custom_hook": False,
                            "capability_digest": self.cap.digest,
                            "int8_offload": True,
                            "execution_plan": {"audio": False, "int8_offload": True},
                            "audio_source": "silent",
                        }
                    )
                )
                run.reset_mock()
                for missing in (refs, refs + ["--no-audio"], refs + ["--int8-offload"]):
                    with (
                        patch("sys.argv", replay + missing),
                        self.assertRaises(SystemExit),
                    ):
                        main()
                run.assert_not_called()
                with patch(
                    "sys.argv", replay + refs + ["--no-audio", "--int8-offload"]
                ):
                    main()
                run.assert_called_once()
                replayed_rt = run.call_args.args[0]
                self.assertFalse(replayed_rt.adapter.audio)
                self.assertTrue(replayed_rt.adapter.int8_offload)
