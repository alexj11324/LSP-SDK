"""CPU-only picture conditioning with random miniature Qwen3-VL and H3 weights."""

import json
import tempfile
import unittest
from pathlib import Path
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
    from PIL import Image

    from lsp.h3 import MiniMaxH3Blocks, _workflow

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@unittest.skipUnless(frames.HAS_H3, "requires Diffusers with MiniMax-H3")
class PictureTests(unittest.TestCase):
    def setUp(self):
        self.model = MODELS["minimax-h3"]
        self.pictures = [Image.new("RGB", (64, 64), c) for c in ("red", "blue")]
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_qwen_uses_pixels_without_temporal_rows_and_text_cues_stay_aligned(self):
        tiny = text.H3TextTests()
        self.addCleanup(tiny.doCleanups)
        tiny.setUp()
        blocks = _workflow(keyframes=False, pictures=True)
        with patch.object(MiniMaxH3Blocks, "get_workflow", return_value=blocks):
            pipe = tiny.pipeline()
        vision = []

        def capture(module, args, kwargs):
            vision.append(kwargs["image_grid_thw"].shape[0])

        with pipe.text_encoder.register_forward_pre_hook(capture, with_kwargs=True):
            a = tiny.sample(pipe, pictures=self.pictures)
            b = tiny.sample(pipe, pictures=self.pictures[::-1])
        self.assertEqual(vision, [2, 2])
        self.assertFalse(torch.equal(a, b))
        tiny.check_selected(pipe, pictures=self.pictures)

    def test_only_keyframes_reach_vae_and_pictures_reach_runtime_report(self):
        blocks = _workflow(keyframes=True, pictures=True)
        with patch.object(MiniMaxH3Blocks, "get_workflow", return_value=blocks):
            frames.H3KeyframeTests.setUp(self)
        self.pipe.set_progress_bar_config(disable=True)
        self.pipe.vae.encode = Mock(wraps=self.pipe.vae.encode)
        first, last = [Image.new("RGB", (384, 256), c) for c in ("white", "black")]
        runtime = Runtime.local(
            self.model.id,
            self.model.revision,
            first_frame=first,
            last_frame=last,
            pictures=self.pictures,
        )
        runtime.adapter.pipe = self.pipe
        data = Capability.load(EXAMPLES / "night-mail").model_dump()
        data["program"].update(start=0, stop=1)
        data["attention"].update(layers=(0,), start=1, stop=2, mask_xyxy=(1, 2, 3, 4))
        result = runtime.run(
            Capability.model_validate(data | {"steps": 2}),
            inputs={"prompt": "test", "target_region": [0, 0, 1, 1]},
            seed=42,
            budget={"max_inference_steps": 2},
        )
        self.assertEqual(result.metrics["attention_events"], [(1, 0)])
        self.assertEqual(result.metrics["pictures"], runtime.adapter.picture_digests)
        self.assertEqual(
            self.pipe.processor.image_processor.call_args.kwargs["images"],
            [*self.pictures, first, last],
        )
        self.assertEqual(self.pipe.vae.encode.call_count, 2)
        for call, value in zip(
            self.pipe.vae.encode.call_args_list, (1, 0), strict=True
        ):
            pixels = call.args[0]
            rgb = pixels[0, :, 0, 0, 0] * torch.tensor(
                self.pipe.pixel_std
            ) + torch.tensor(self.pipe.pixel_mean)
            torch.testing.assert_close(rgb, torch.full_like(rgb, value))

    def test_replay_matches_order_and_pixels_before_loading(self):
        runtime = Runtime.local(
            self.model.id, self.model.revision, pictures=self.pictures
        )
        expected = runtime.adapter.picture_digests
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            red, blue = [root / name for name in ("red.png", "blue.png")]
            self.pictures[0].save(red)
            self.pictures[1].save(blue)
            self.pictures[0].putpixel((0, 0), (0, 0, 0))
            self.assertEqual(runtime.adapter.picture_digests, expected)
            report = root / "run.json"
            model = EXAMPLES / "minimax-h3"
            options = ["--output", str(root / "out"), "--max-steps", "30"]
            pictures = ["--picture", str(red), "--picture", str(blue)]
            generate = [
                "lsp",
                "run",
                str(model),
                "--inputs",
                str(model / "inputs.json"),
                *options,
                *pictures,
            ]
            base = ["lsp", "replay", str(report), *options]
            with (
                patch.object(Runtime, "execute", autospec=True) as run,
                patch("sys.stderr"),
                patch("builtins.print"),
            ):
                with patch("sys.argv", generate):
                    main()
                original, request = run.call_args.args
                self.assertEqual(original.adapter.picture_digests, expected)
                run.reset_mock()
                report.write_text(
                    json.dumps(
                        {
                            "custom_hook": False,
                            "pictures": expected,
                            "capability_digest": request.capability.digest,
                            "request": request.model_dump(mode="json"),
                        }
                    )
                )
                for paths in ([], [red], [blue, red], [red, red]):
                    argv = base + [
                        arg for path in paths for arg in ("--picture", str(path))
                    ]
                    with patch("sys.argv", argv), self.assertRaises(SystemExit):
                        main()
                run.assert_not_called()
                with patch("sys.argv", base + pictures):
                    main()
                run.assert_called_once()
                self.assertEqual(
                    run.call_args.args[0].adapter.picture_digests, expected
                )

    def test_no_unconditioned_fallback(self):
        wan = MODELS["wan"]
        with self.assertRaises(ValueError):
            Runtime.local(wan.id, wan.revision, pictures=self.pictures)
        with self.assertRaises(ValueError):
            Runtime.local(self.model.id, self.model.revision, pictures=["path.png"])
        runtime = Runtime.local(
            self.model.id, self.model.revision, pictures=self.pictures
        )
        cap = Capability.load(EXAMPLES / "reframe")
        with (
            patch.object(runtime.adapter, "load") as load,
            self.assertRaisesRegex(ValueError, "denoising"),
        ):
            runtime.run(
                cap,
                inputs=json.loads((EXAMPLES / "reframe/inputs.json").read_text()),
                seed=42,
                budget={"max_inference_steps": 0},
                source="unused.mp4",
            )
        load.assert_not_called()

        model = EXAMPLES / "change-setting"
        with (
            patch("lsp.shot.edit", return_value=Mock(metrics={})),
            self.assertRaisesRegex(ValueError, "skipped picture"),
        ):
            runtime.run(
                Capability.load(model),
                inputs=json.loads((model / "inputs.json").read_text()),
                seed=42,
                budget={"max_inference_steps": 30},
                source="unused.mp4",
            )
