"""Opt-in acceptance on pretrained weights. These tests incur GPU and download costs."""

import base64
import hashlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path

import imageio_ffmpeg
from PIL import Image

from lsp import Capability
from lsp.worker import handler


@unittest.skipUnless(os.getenv("LSP_GPU_TESTS") == "1", "requires a CUDA worker")
class GpuTests(unittest.TestCase):
    def check_worker(self, name):
        root = Path(__file__).resolve().parents[1] / "examples" / name
        cap = Capability.load(root)
        output = handler(
            {
                "input": {
                    "capability": cap.model_dump(mode="json"),
                    "inputs": json.loads((root / "inputs.json").read_text()),
                    "seed": 42,
                    "max_inference_steps": cap.steps,
                }
            }
        )
        raw = base64.b64decode(output["media"], validate=True)
        report = output["report"]
        self.assertEqual(report["sha256"], hashlib.sha256(raw).hexdigest())
        self.assertEqual(report["capability_digest"], cap.digest)
        self.assertEqual(report["weights_before"], report["weights_after"])
        self.assertTrue(all(event["delta"] > 0 for event in report["events"]))
        return raw

    def test_qwen(self):
        with Image.open(io.BytesIO(self.check_worker("qwen-image"))) as image:
            self.assertEqual(image.size, (384, 256))
            image.load()

    def test_wan(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "video.mp4"
            path.write_bytes(self.check_worker("wan"))
            self.assertEqual(imageio_ffmpeg.count_frames_and_secs(str(path))[0], 17)
