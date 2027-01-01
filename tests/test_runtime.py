"""Offline CPU fixtures exercise both actual schedulers without model downloads."""

import base64
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import imageio_ffmpeg
import torch
from diffusers import FlowMatchEulerDiscreteScheduler, UniPCMultistepScheduler
from PIL import Image

from lsp import MODELS, Capability, Request, Runtime
from lsp.ops import checked, intervene
from lsp.worker import handler


def payload(name):
    root = Path(__file__).resolve().parents[1] / "examples" / name
    return {
        "capability": json.loads((root / "capability.json").read_text()),
        "inputs": json.loads((root / "inputs.json").read_text()),
        "seed": 42,
        "max_inference_steps": 30,
    }


class Fixture:
    def __init__(self, name):
        self.model = MODELS[name]
        self.layer = torch.nn.Linear(2, 2)
        self.scheduler = (
            FlowMatchEulerDiscreteScheduler()
            if name == "qwen-image"
            else UniPCMultistepScheduler(
                use_flow_sigmas=True, prediction_type="flow_prediction"
            )
        )

    def load(self):
        return SimpleNamespace(
            components={"layer": self.layer}, scheduler=self.scheduler
        )

    def generate(self, request, callback):
        self.scheduler.set_timesteps(request.capability.steps)
        shape = (1, 384, 2) if self.model.frames == 1 else (1, 2, 5, 32, 48)
        x = torch.randn(shape, generator=torch.Generator().manual_seed(request.seed))
        for i, t in enumerate(self.scheduler.timesteps):
            x = self.scheduler.step(torch.zeros_like(x), t, x).prev_sample
            x = callback(None, i, t, {"latents": x}).get("latents", x)
            if x.shape != shape:
                raise AssertionError("wrong layout restored")
        return [Image.new("RGB", (32, 32), "red") for _ in range(self.model.frames)]


class Tests(unittest.TestCase):
    def test_worker_media(self):
        for name in ("qwen-image", "wan"):
            adapter = Fixture(name)
            with patch.object(Runtime, "local", return_value=Runtime(adapter)):
                result = handler({"input": payload(name)})
            report = result["report"]
            self.assertRegex(report["sdk_source_sha256"], r"^[0-9a-f]{64}$")
            self.assertFalse(adapter.layer.weight.requires_grad)
            self.assertEqual(report["weights_before"], report["weights_after"])
            self.assertEqual(
                [e["step"] for e in report["events"]],
                [4, 5, 6, 7] if name == "qwen-image" else [13, 14, 15, 16],
            )
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / report["media"]
                path.write_bytes(base64.b64decode(result["media"], validate=True))
                if name == "wan":
                    count, _ = imageio_ffmpeg.count_frames_and_secs(str(path))
                    self.assertEqual(count, 17)
                else:
                    with Image.open(path) as image:
                        image.verify()

    def test_package(self):
        cap = Capability.model_validate(payload("wan")["capability"])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "export.lsp"
            cap.export(path)
            self.assertEqual(cap, Capability.load(path, expected_digest=cap.digest))
            with self.assertRaises(ValueError):
                Capability.load(path, expected_digest="untrusted")
            path.write_text(path.read_text().replace("motion-path", "another"))
            with self.assertRaises(ValueError):
                Capability.load(path)

    def test_invalid_before_load(self):
        for key, value in (
            ("max_inference_steps", 11),
            ("seed", True),
            ("inputs", {"prompt": "x", "target_region": [0, 1, 1, 0]}),
            ("code", "bad"),
        ):
            with self.assertRaises(ValueError):
                handler({"input": {**payload("wan"), key: value}})
        data = payload("wan")
        data["capability"]["model"]["revision"] = "main"
        with self.assertRaises(ValueError):
            handler({"input": data})

    def test_weight_mutation(self):
        adapter = Fixture("qwen-image")

        def mutate(x, *args):
            adapter.layer.weight.add_(1)
            return x + 1

        with self.assertRaisesRegex(RuntimeError, "parameters changed"):
            Runtime(adapter).execute(
                Request.model_validate_json(json.dumps(payload("qwen-image"))),
                hook=mutate,
            )

    def test_mask_path_and_noise(self):
        data = payload("wan")
        request = Request.model_validate_json(json.dumps(data))
        x = torch.arange(5 * 8 * 8, dtype=torch.float32).reshape(1, 1, 5, 8, 8)
        changed = (
            intervene(x, request.inputs, request.capability.program, 0.5, None) != x
        )
        self.assertTrue(changed[0, 0, 0, 3, 1])
        self.assertFalse(changed[0, 0, 0, 3, 6])
        self.assertTrue(changed[0, 0, -1, 3, 6])
        data["capability"]["program"]["op"] = "renoise"
        req = Request.model_validate_json(json.dumps(data))

        def noise(s):
            return intervene(
                x,
                req.inputs,
                req.capability.program,
                s,
                torch.Generator().manual_seed(6),
            )

        self.assertTrue(torch.equal(noise(0), x))
        self.assertTrue(torch.equal(noise(0.5), noise(0.5)))
        self.assertFalse(torch.equal(noise(0.5), x))
        for invalid in (x.double(), x[..., 1:], x * float("nan")):
            with self.assertRaises(ValueError):
                checked(x, invalid)

    def test_unipc_does_not_restore_replaced_latents(self):
        request = Request.model_validate_json(json.dumps(payload("wan")))
        observed = []

        def replace(grid, step, sigma, inputs):
            observed.append(grid.clone())
            return torch.zeros_like(grid)

        Runtime(Fixture("wan")).execute(request, hook=replace)
        self.assertTrue(observed[0].any())
        self.assertFalse(observed[1].any())
