import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from lsp import MODELS, Capability, Runtime
from lsp.cli import main

if __package__:
    from . import test_h3_keyframes as fixture
else:
    import test_h3_keyframes as fixture

ROOT = Path(__file__).resolve().parents[1] / "examples"


class PortableAttentionTests(unittest.TestCase):
    def test_legacy_package_digest(self):
        manifest = Capability.load(ROOT / "minimax-h3").model_dump(mode="json")
        manifest.pop("attention")
        digest = "08404e5897417ae9a5e118105793b25bf26b1d6f1799d5c30f613ef37bc679f0"
        with tempfile.TemporaryDirectory() as tmp:
            package = Path(tmp) / "legacy.lsp"
            package.write_text(json.dumps({"capability": manifest, "sha256": digest}))
            self.assertIsNone(
                Capability.load(package, expected_digest=digest).attention
            )

    def test_invalid_attention(self):
        data = Capability.load(ROOT / "night-mail").model_dump()
        for changes in (
            {"layers": ()},
            {"layers": (1, 1)},
            {"layers": (-1,)},
            {"layers": (50,)},
            {"layers": (True,)},
            {"start": 17},
            {"stop": 31},
            {"bias": 0},
            {"bias": 1e39},
            {"bias": float("nan")},
            {"mask_xyxy": (3, 2, 3, 4)},
            {"mask_xyxy": (0, 0, 43, 24)},
            {"require_first_frame": 1},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                Capability.model_validate(
                    data | {"attention": data["attention"] | changes}
                )
        with self.assertRaisesRegex(ValueError, "requires MiniMax H3"):
            Capability.model_validate(data | {"model": MODELS["wan"]})

    @unittest.skipUnless(fixture.HAS_H3, "requires Diffusers with MiniMax-H3")
    def test_reject_before_loading_weights(self):
        cap = Capability.load(ROOT / "night-mail")
        runtime = Runtime.local(cap.model.id, cap.model.revision)
        inputs = json.loads((ROOT / "night-mail/inputs.json").read_text())
        with patch.object(runtime.adapter, "load") as load:
            for resolution, error in (
                ("1344x768", "first frame"),
                ("384x256", "resolution"),
            ):
                with self.assertRaisesRegex(ValueError, error):
                    runtime.run(
                        cap,
                        inputs=inputs | {"resolution": resolution},
                        seed=42,
                        budget={"max_inference_steps": 30},
                    )
            load.assert_not_called()

    @unittest.skipUnless(fixture.HAS_H3, "requires Diffusers with MiniMax-H3")
    def test_import_and_replay(self):
        import torch
        from PIL import Image

        from lsp.h3_attention import temporal_attention

        fixture.H3KeyframeTests.setUp(self)
        data = Capability.load(ROOT / "night-mail").model_dump()
        data["program"].update(start=0, stop=1)
        data["attention"].update(layers=(0,), start=1, stop=2, mask_xyxy=(1, 2, 3, 4))
        cap = Capability.model_validate(data | {"steps": 2})
        first = Image.new("RGB", (384, 256))
        runtime = Runtime.local(cap.model.id, cap.model.revision, first_frame=first)
        runtime.adapter.pipe = self.pipe
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            package = root / "night.lsp"
            cap.export(package)
            imported = Capability.load(package, expected_digest=cap.digest)
            self.assertEqual(cap, imported)
            options = {
                "inputs": {"prompt": "test", "target_region": [0, 0, 1, 1]},
                "seed": 42,
                "budget": {"max_inference_steps": 2},
            }
            result = runtime.run(imported, **options)
            self.assertFalse(result.metrics["custom_hook"])
            self.assertEqual(result.metrics["attention_events"], [(1, 0)])
            self.assertFalse(hasattr(self.pipe, "_lsp_attention_events"))
            original = self.pipe.vae.decode.call_args.args[0].clone()
            mask = torch.zeros(37, 8, 12, dtype=torch.bool)
            mask[:, 2:4, 1:3] = True
            with temporal_attention(
                self.pipe, layers=(0,), start=1, stop=2, mask=mask, bias=1.25
            ):
                manual = runtime.run(
                    cap.model_copy(update={"attention": None}), **options
                )
            self.assertTrue(manual.metrics["custom_hook"])
            torch.testing.assert_close(
                self.pipe.vae.decode.call_args.args[0], original, rtol=0, atol=0
            )
            first.save(root / "first.png")
            report = root / "run.json"
            report.write_text(json.dumps(result.metrics))
            args = [
                "lsp",
                "replay",
                str(report),
                "--first-frame",
                str(root / "first.png"),
                "--output",
                str(root / "out"),
                "--max-steps",
                "2",
            ]
            with (
                patch("sys.argv", args),
                patch.object(Runtime, "local", return_value=runtime),
                patch("builtins.print"),
            ):
                main()
            replay = json.loads((root / "out/run.json").read_text())
            self.assertEqual(replay["attention_events"], [[1, 0]])
            self.assertEqual(replay["attention"], result.metrics["attention"])
            torch.testing.assert_close(
                self.pipe.vae.decode.call_args.args[0], original, rtol=0, atol=0
            )
            custom = runtime.run(imported, **options, hook=lambda grid, *_: grid + 1)
            self.assertTrue(custom.metrics["custom_hook"])
