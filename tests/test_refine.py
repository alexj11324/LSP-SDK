"""Offline autograd checks, including reduced, randomly initialized Diffusers VAEs."""

import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from diffusers import (
    AutoencoderKLQwenImage,
    AutoencoderKLWan,
    FlowMatchEulerDiscreteScheduler,
    QwenImagePipeline,
    UniPCMultistepScheduler,
)

from lsp import MODELS, Capability, Inputs, Runtime
from lsp.ops import region_mask
from lsp.refine import decoder_refine, red_loss

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class Probe(torch.nn.Module):
    def __init__(self, dtype):
        super().__init__()
        self.dtype = dtype
        self.scale = torch.nn.Parameter(torch.tensor(0.25, dtype=dtype))
        self.config = SimpleNamespace(
            z_dim=3, latents_mean=[0.5, 0.25, -0.5], latents_std=[2.5, 1.75, 0.5]
        )
        self.seen = []

    def decode(self, z, return_dict):
        self.seen.append(z.detach())
        output = (z * self.scale).tanh()
        if z.shape[2] == 5:
            output = torch.nn.functional.interpolate(output.float(), (17, *z.shape[3:]))
        return (output,)


def runtime_with(name, vae):
    model = MODELS[name]
    runtime = Runtime.local(model.id, model.revision)
    runtime.adapter.pipe = SimpleNamespace(vae=vae, components={"vae": vae})
    return runtime


class RefineTests(unittest.TestCase):
    def test_real_decoders_reduce_masked_loss(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        for name, cls, shape in (
            ("qwen-image", AutoencoderKLQwenImage, (1, 64, 1, 2, 3)),
            ("wan", AutoencoderKLWan, (1, 16, 5, 4, 6)),
        ):
            with self.subTest(name=name), torch.random.fork_rng(devices=[]):
                torch.manual_seed(42)
                vae = cls(base_dim=4, dim_mult=[1, 2, 4, 4], num_res_blocks=1)
                runtime = runtime_with(name, vae.eval().requires_grad_(False))
                inputs = Inputs.model_validate_json(
                    (EXAMPLES / name / "inputs.json").read_bytes()
                )
                scores = []

                def loss(rgb, mask, scores=scores):
                    value = red_loss(rgb, mask)
                    scores.append(value.item())
                    return value

                hook = decoder_refine(runtime, loss, iterations=3, max_delta=0.025)
                with torch.inference_mode():
                    x = torch.randn(shape)
                    before = x.clone()
                    y = hook(x, 11, 0, inputs)
                    self.assertTrue(torch.is_inference_mode_enabled())
                    self.assertFalse(y.requires_grad)
                    self.assertTrue(torch.equal(x, before))
                    self.assertFalse(((y != x) & ~region_mask(x, inputs)).any())
                    self.assertLessEqual((x - y).abs().max(), 0.025)
                self.assertEqual(len(scores), 3)
                self.assertLess(scores[-1], scores[0])
                self.assertTrue(all(p.grad is None for p in vae.parameters()))

    def test_runtime_restores_layout_and_bounds_even_with_global_loss(self):
        for name in ("qwen-image", "wan"):
            with self.subTest(name=name):
                self._check_runtime(name)

    def _check_runtime(self, name):
        image = name == "qwen-image"
        vae = Probe(torch.bfloat16 if image else torch.float32)
        runtime = runtime_with(name, vae)
        scheduler = (
            FlowMatchEulerDiscreteScheduler()
            if image
            else UniPCMultistepScheduler(
                use_flow_sigmas=True, prediction_type="flow_prediction"
            )
        )
        runtime.adapter.pipe.scheduler = scheduler
        cap = Capability.load(EXAMPLES / name).model_dump()
        cap["program"].update(start=1, stop=2)
        cap = Capability.model_validate(dict(cap, steps=2))
        inputs = Inputs.model_validate_json(
            (EXAMPLES / name / "inputs.json").read_bytes()
        )

        def generate(request, callback):
            shape = (1, 384, 12) if image else (1, 3, 5, 32, 48)
            x = torch.randn(
                shape,
                dtype=torch.bfloat16,
                generator=torch.Generator().manual_seed(request.seed),
            )
            scheduler.set_timesteps(2)
            for i, t in enumerate(scheduler.timesteps):
                x = scheduler.step(torch.zeros_like(x), t, x).prev_sample
                change = callback(None, i, t, {"latents": x})
            y = change["latents"]
            self.assertEqual((x.shape, x.dtype), (y.shape, y.dtype))
            self.assertFalse(y.requires_grad)
            native = QwenImagePipeline._unpack_latents(x, 256, 384, 8) if image else x
            std = native.new_tensor(vae.config.latents_std, dtype=vae.dtype).view(
                1, 3, 1, 1, 1
            )
            mean = std.new_tensor(vae.config.latents_mean).view_as(std)
            expected = native.to(vae.dtype) / std.reciprocal() + mean
            torch.testing.assert_close(vae.seen[0], expected, rtol=0, atol=0)
            delta = y.float() - x.float()
            if image:
                delta = delta.transpose(1, 2).reshape(1, 12, 1, 16, 24)
            mask = region_mask(delta, inputs)
            self.assertFalse((delta.masked_select(~mask) != 0).any())
            self.assertTrue((delta.masked_select(mask) < 0).any())
            self.assertLessEqual(delta.abs().max(), 0.05)
            return [None] * cap.model.frames

        runtime.adapter.generate = generate
        result = runtime.run(
            cap,
            inputs=inputs.model_dump(mode="json"),
            seed=42,
            budget={"max_inference_steps": 2},
            hook=decoder_refine(runtime, lambda rgb, mask: rgb.mean(), iterations=2),
        )
        self.assertEqual(len(vae.seen), 2)
        self.assertFalse(vae.scale.requires_grad)
        self.assertIsNone(vae.scale.grad)
        self.assertEqual(
            result.metrics["weights_before"], result.metrics["weights_after"]
        )
        self.assertTrue(result.metrics["custom_hook"])

    def test_rejects_invalid_updates(self):
        vae = Probe(torch.float32)
        runtime = runtime_with("qwen-image", vae)
        inputs = Inputs(prompt="test", target_region=(0, 0, 1, 1))
        x = torch.zeros(1, 12, 1, 2, 3)
        for options in (
            {"max_delta": float("nan")},
            {"iterations": 9},
            {"iterations": True},
        ):
            with self.assertRaises(ValueError):
                decoder_refine(runtime, red_loss, **options)
        hook = decoder_refine(runtime, red_loss)
        with self.assertRaisesRegex(ValueError, "frozen"):
            hook(x, 0, 0, inputs)
        vae.eval().requires_grad_(False)
        with self.assertRaisesRegex(ValueError, "layout"):
            hook(x[:, :3], 0, 0, inputs)
        for loss in (
            lambda rgb, mask: rgb,
            lambda rgb, mask: rgb.mean().detach(),
            lambda rgb, mask: rgb.mean() * float("nan"),
            lambda rgb, mask: torch.tensor(1.0, requires_grad=True),
            lambda rgb, mask: (rgb - rgb.detach()).sqrt().mean(),
        ):
            with self.assertRaisesRegex(ValueError, "loss|gradient"):
                decoder_refine(runtime, loss)(x, 0, 0, inputs)
        vae.config.latents_std[0] = 0
        with self.assertRaisesRegex(ValueError, "normalization"):
            hook(x, 0, 0, inputs)
        runtime.adapter.pipe.vae = None
        with self.assertRaisesRegex(TypeError, "VAE"):
            hook(x, 0, 0, inputs)

    def test_decoder_refine_rejects_nonzero_sigma_and_infers_variable_h3_frames(self):
        # 1. Non-zero sigma (noisy latent) MUST fail closed before touching VAE.
        vae = Probe(torch.float32).eval().requires_grad_(False)
        runtime = runtime_with("qwen-image", vae)
        inputs = Inputs(prompt="test", target_region=(0, 0, 1, 1))
        x = torch.zeros(1, 12, 1, 2, 3)
        hook = decoder_refine(runtime, red_loss)
        for bad_sigma in (0.01, 0.5, 1.0):
            with self.assertRaisesRegex(ValueError, "sigma == 0"):
                hook(x, 0, bad_sigma, inputs)
        self.assertEqual(vae.seen, [])

        # 2. Default 124f H3 runtime dynamically infers 243f from a 72-token latent grid!
        class _VarH3VAE(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.dtype = torch.float32
                self.scale = torch.nn.Parameter(torch.tensor(0.5), requires_grad=False)
                self.config = SimpleNamespace(
                    latent_channels=24,
                    latents_mean=[0.0] * 24,
                    latents_std=[1.0] * 24,
                )
                self.decoder = torch.nn.Module()
                self.seen_t = []

            def _decode_clip(self, z):
                return z

            def decode(self, z, return_dict=False):
                self.seen_t.append(z.shape[2])
                frames = ((z.shape[2] - 2) // 5) * 17 + 5
                y = (z[:, :3] * self.scale).tanh()
                out = torch.nn.functional.interpolate(
                    y, size=(frames, 256, 384), mode="trilinear", align_corners=False
                )
                return (out,)

        h3_vae = _VarH3VAE().eval().requires_grad_(False)
        h3_rt = runtime_with("minimax-h3", h3_vae)
        self.assertEqual(h3_rt.adapter.model.frames, 124)
        h3_hook = decoder_refine(h3_rt, red_loss, iterations=1, max_delta=0.04)
        grid_243 = torch.randn(1, 24, 72, 16, 24)
        y = h3_hook(grid_243, 15, 0.0, inputs)
        self.assertEqual(y.shape, grid_243.shape)
        self.assertEqual(h3_vae.seen_t, [72])
        self.assertFalse(torch.equal(y, grid_243))
        # Invalid latent token length (not 5n+2 in [37, 102]) fails closed.
        with self.assertRaisesRegex(ValueError, "layout"):
            h3_hook(torch.zeros(1, 24, 40, 16, 24), 15, 0.0, inputs)
