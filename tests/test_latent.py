import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase

import torch
from diffusers import FlowMatchEulerDiscreteScheduler

from lsp import MODELS, Capability, Inputs, Request, Runtime
from lsp.latent import Capture, reinject, schedule
from lsp.scene import Sample, _clean_anchor, compose


def request(name="qwen-image"):
    return Request(
        capability=Capability(
            schema_id="lsp.capability/v1",
            id="latent",
            version="0.1.0",
            sdk="0.1.0",
            model=MODELS[name],
            steps=4,
            program={"op": "renoise", "start": 1, "stop": 4, "strength": 1.0},
        ),
        inputs=Inputs(prompt="test", target_region=(0, 0, 1, 1)),
        seed=7,
        max_inference_steps=4,
    )


def add(grid, *args):
    return grid + 1


class LatentTests(TestCase):
    def setUp(self):
        self.request = request()
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.file = Path(folder.name) / "state.safetensors"

    def test_runtime_reinjects_at_one_step_and_replays_every_step(self):
        scheduler = FlowMatchEulerDiscreteScheduler()
        pipe = SimpleNamespace(
            scheduler=scheduler, components={"layer": torch.nn.Linear(1, 1)}
        )
        seen = []

        def generate(req, callback):
            scheduler.set_timesteps(req.capability.steps)
            x = torch.zeros(1, 384, 64)
            for i, t in enumerate(scheduler.timesteps):
                x = scheduler.step(torch.zeros_like(x), t, x).prev_sample
                x = callback(None, i, t, {"latents": x}).get("latents", x)
                seen.append(float(x.mean()))
            return [None]

        req = self.request
        runtime = Runtime(
            SimpleNamespace(
                model=req.capability.model, load=lambda: pipe, generate=generate
            )
        )
        capture = Capture(req, step=2)
        runtime.execute(req, hook=compose(add, capture))
        self.assertEqual(seen, [0, 1, 2, 3])
        digest = capture.save(self.file)
        restore = reinject(self.file, request=req, expected_digest=digest)
        seen.clear()
        runtime.execute(req, hook=restore)
        self.assertEqual(seen, [0, 0, 2, 2])

    def test_bound_to_digest_request_sigma_and_grid(self):
        req = self.request
        capture = Capture(req, step=1)
        grid = torch.ones(req.latent_shape, dtype=torch.bfloat16)
        with self.assertRaises(RuntimeError):
            capture.save(self.file)
        with self.assertRaises(ValueError):
            capture(grid, 1, float("nan"), req.inputs)
        with self.assertRaises(ValueError):
            capture(grid[..., :1], 1, 0.5, req.inputs)
        self.assertIs(capture(grid, 1, 0.5, req.inputs), grid)
        with self.assertRaises(RuntimeError):
            capture(grid, 1, 0.5, req.inputs)
        grid.zero_()
        digest = capture.save(self.file)
        self.assertEqual(self.file.stat().st_mode & 0o077, 0)
        with self.assertRaises(FileExistsError):
            capture.save(self.file)
        with self.assertRaises(ValueError):
            reinject(
                self.file,
                request=req.model_copy(update={"seed": 99}),
                expected_digest=digest,
            )
        restore = reinject(self.file, request=req, expected_digest=digest)
        for x, sigma, inputs in [
            (grid.float(), 0.5, req.inputs),
            (grid, 0.4, req.inputs),
            (grid, 0.5, req.inputs.model_copy(update={"prompt": "other"})),
            (grid[..., :1], 0.5, req.inputs),
        ]:
            with self.assertRaises(ValueError):
                restore(x, 1, sigma, inputs)
        restore(grid, 1, 0.5, req.inputs).zero_()
        self.assertTrue(
            torch.equal(restore(grid, 1, 0.5, req.inputs), torch.ones_like(grid))
        )
        self.file.write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "untrusted"):
            reinject(self.file, request=req, expected_digest=digest)

    def test_windows_compose_in_order_and_preserve_anchor(self):
        req = self.request
        hook = schedule(req, (1, 3, add), (2, 4, lambda x, *args: x * 2))
        grid = torch.ones(req.latent_shape)
        self.assertEqual(
            [hook(grid, i, 0.5, req.inputs).mean().item() for i in (1, 2, 3)], [2, 4, 2]
        )
        invalid = schedule(req, (1, 2, lambda x, *args: x[..., :1]))
        with self.assertRaises(ValueError):
            invalid(grid, 1, 0.5, req.inputs)
        with self.assertRaises(ValueError):
            schedule(req, (0, 3, add))
        with self.assertRaises(ValueError):
            Capture(req, step=4)
        h3 = request("minimax-h3")
        sample = Sample(h3.capability.model, torch.zeros(h3.latent_shape))
        anchor = sample.guide(
            torch.zeros(h3.latent_shape[2:]), seed=h3.seed, clean=True
        )
        self.assertIs(_clean_anchor(schedule(h3, (1, 3, add), (1, 4, anchor))), anchor)
        with self.assertRaises(ValueError):
            schedule(h3, (1, 3, compose(add, anchor)))
        with self.assertRaises(ValueError):
            schedule(h3, (1, 4, anchor), (1, 4, anchor))
