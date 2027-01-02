"""Check community snapshot selection and failure handling without fetching weights."""

import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from pickle import UnpicklingError
from unittest.mock import patch

from lsp import MODELS, community


class CommunitySourceTests(unittest.TestCase):
    def test_only_the_selected_partition_is_downloaded(self):
        expected = {
            "repo": "abhishekchohan/minimax-h3-int8",
            "revision": "b06d1d16e2c113035df3d21b05a619a9a9d194bb",
        }
        self.assertEqual(community.community_source(), expected)
        with patch(
            "huggingface_hub.snapshot_download", return_value="/snapshot"
        ) as fetch:
            for name in (None, "transformer", "transformer_ref"):
                with self.subTest(name=name):
                    community._snapshot(name)
                    self.assertEqual(fetch.call_args.args, (expected["repo"],))
                    self.assertEqual(
                        fetch.call_args.kwargs["revision"], expected["revision"]
                    )
                    self.assertIs(fetch.call_args.kwargs["token"], False)
                    files = fetch.call_args.kwargs["allow_patterns"]
                    self.assertTrue(
                        all(
                            path.endswith((".json", ".txt", ".bin", ".safetensors"))
                            for path in files
                        )
                    )
                    if name is None:
                        self.assertTrue(all(path.startswith("vae/") for path in files))
                        continue
                    self.assertEqual(
                        [path for path in files if path.endswith(".bin")],
                        [f"{name}/diffusion_pytorch_model.bin"],
                    )
                    self.assertIn("text_encoder/model.safetensors", files)
                    self.assertIn("audio_scheduler/scheduler_config.json", files)
                    self.assertIn("audio_vae/config.json", files)
                    self.assertIn(
                        "audio_vae/diffusion_pytorch_model.safetensors", files
                    )

    def test_silent_ref2va_still_needs_audio_normalization(self):
        with patch(
            "huggingface_hub.snapshot_download", return_value="/snapshot"
        ) as fetch:
            for name in ("transformer", "transformer_ref"):
                community._snapshot(name, audio=False)
                files = fetch.call_args.kwargs["allow_patterns"]
                self.assertIn("audio_scheduler/scheduler_config.json", files)
                self.assertEqual(
                    "audio_vae/config.json" in files, name == "transformer_ref"
                )

    def test_missing_community_audio_never_falls_back_to_upstream(self):
        from lsp import h3

        with (
            patch.object(h3, "community_only", return_value=True),
            patch.object(h3, "snapshot_download") as upstream,
            patch.object(
                community,
                "load_community_pipeline",
                side_effect=FileNotFoundError("audio_vae"),
            ) as load,
            self.assertRaisesRegex(FileNotFoundError, "audio_vae"),
        ):
            h3.load_pipeline(MODELS["minimax-h3"])
        self.assertIs(load.call_args.kwargs["audio"], True)
        upstream.assert_not_called()

    def test_wrong_architecture_fails_before_download(self):
        with patch.object(community, "_snapshot") as fetch:
            with self.assertRaisesRegex(ValueError, "MiniMax H3"):
                community.load_community_pipeline(MODELS["wan"])
            fetch.assert_not_called()

    def test_missing_or_old_quantization_is_rejected(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for quant in (
            {},
            {
                "quant_method": "torchao",
                "quant_type": {
                    "default": {"_type": "Int8WeightOnlyConfig", "_version": 1}
                },
            },
        ):
            (root / "config.json").write_text(
                json.dumps({"quantization_config": quant})
            )
            with self.assertRaisesRegex(ValueError, "INT8 v2"):
                community._int8_config(root)

    @unittest.skipUnless(find_spec("torchao"), "requires torchao")
    def test_restricted_load_failure_never_retries(self):
        directory = Path("/snapshot/transformer")
        with (
            patch.object(community, "_int8_config", return_value={}),
            patch(
                "torch.load", side_effect=UnpicklingError("unsupported global")
            ) as load,
            self.assertRaisesRegex(UnpicklingError, "unsupported global"),
        ):
            community._transformer(directory)
        load.assert_called_once_with(
            directory / "diffusion_pytorch_model.bin",
            weights_only=True,
            map_location="cpu",
            mmap=True,
        )
