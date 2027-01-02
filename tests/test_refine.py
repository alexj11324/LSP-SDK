"""Offline autograd checks, including reduced, randomly initialized Diffusers VAEs."""

import json
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from diffusers import (
    AutoencoderKL,
    AutoencoderKLCogVideoX,
    AutoencoderKLQwenImage,
    AutoencoderKLWan,
    FlowMatchEulerDiscreteScheduler,
    QwenImagePipeline,
    UniPCMultistepScheduler,
)
from diffusers.models.autoencoders.vae import DecoderOutput

from lsp import MODELS, Capability, Inputs, Runtime
from lsp.ops import region_mask
from lsp.refine import (
    RefineStage,
    _checkpoint_vae,
    _decode_causal_sequence,
    _decode_latents,
    _unpatchify_5d,
    decoder_refine,
    red_loss,
    refine_stages,
)
from lsp.scene import Sample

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
        # Path 4 external checkpoint runs forward + backward recompute per iteration (2 * 2 = 4).
        self.assertEqual(len(vae.seen), 4)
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


class _CausalRecurrentDecoder(torch.nn.Module):
    """Multi-slot causal-cache decoder with genuine temporal recurrence across k=0..T-1."""

    def __init__(self, z_dim: int, out_channels: int, spatial_upsample: int):
        super().__init__()
        self.spatial_upsample = spatial_upsample
        self.conv1 = torch.nn.Conv3d(z_dim, 8, kernel_size=1)
        self.conv2 = torch.nn.Conv3d(8, out_channels, kernel_size=1)
        self.cache_mix1 = torch.nn.Conv3d(z_dim, 8, kernel_size=1, bias=False)
        self.cache_mix2 = torch.nn.Conv3d(8, out_channels, kernel_size=1, bias=False)

    def _run(self, x, feat_cache, feat_idx, *, first_chunk: bool):
        h = self.conv1(x)
        if feat_cache is not None:
            idx0 = feat_idx[0]
            if feat_cache[idx0] is not None:
                h = h + 0.35 * self.cache_mix1(feat_cache[idx0])
            feat_cache[idx0] = x.clone()
            feat_idx[0] += 1
        h = torch.tanh(h)

        y = self.conv2(h)
        if feat_cache is not None:
            idx1 = feat_idx[0]
            if feat_cache[idx1] is not None:
                y = y + 0.25 * self.cache_mix2(feat_cache[idx1])
            feat_cache[idx1] = h.clone()
            feat_idx[0] += 1

        t_out = 1 if first_chunk else 4
        h_out = y.shape[3] * self.spatial_upsample
        w_out = y.shape[4] * self.spatial_upsample
        return torch.nn.functional.interpolate(
            y, size=(t_out, h_out, w_out), mode="trilinear", align_corners=False
        )

    def forward(self, x, feat_cache=None, feat_idx=None, first_chunk=False):
        if feat_idx is None:
            feat_idx = [0]
        return self._run(x, feat_cache, feat_idx, first_chunk=first_chunk)


class _NoFirstChunkCausalDecoder(_CausalRecurrentDecoder):
    """Variant omitting first_chunk (matching QwenImageDecoder3d's forward signature)."""

    def forward(self, x, feat_cache=None, feat_idx=None):
        if feat_idx is None:
            feat_idx = [0]
        # Infer first frame from empty slot 0 cache, matching Qwen-style decoders.
        first_chunk = feat_cache is None or feat_cache[feat_idx[0]] is None
        return self._run(x, feat_cache, feat_idx, first_chunk=first_chunk)


class _SyntheticCausalTiledVAE(torch.nn.Module):
    """Pure-PyTorch causal-cache tiled VAE matching Diffusers AutoencoderKLWan's math."""

    _supports_gradient_checkpointing = False

    def __init__(
        self,
        *,
        z_dim: int = 16,
        patch_size: int | None = None,
        spatial_upsample: int = 2,
        tile_sample_min: int = 8,
        tile_sample_stride: int = 6,
        use_tiling: bool = True,
        accept_first_chunk: bool = True,
    ):
        super().__init__()
        self.dtype = torch.float32
        self.device = torch.device("cpu")
        self.use_tiling = use_tiling
        self.spatial_compression_ratio = spatial_upsample * (
            patch_size if patch_size is not None else 1
        )
        self.tile_sample_min_height = tile_sample_min
        self.tile_sample_min_width = tile_sample_min
        self.tile_sample_stride_height = tile_sample_stride
        self.tile_sample_stride_width = tile_sample_stride
        self._cached_conv_counts = {"decoder": 2, "encoder": 1}
        self.config = SimpleNamespace(
            z_dim=z_dim,
            latents_mean=[0.0] * z_dim,
            latents_std=[1.0] * z_dim,
            patch_size=patch_size,
        )
        out_ch = 3 * (patch_size * patch_size if patch_size is not None else 1)
        self.post_quant_conv = torch.nn.Conv3d(z_dim, z_dim, kernel_size=1)
        dec_cls = (
            _CausalRecurrentDecoder
            if accept_first_chunk
            else _NoFirstChunkCausalDecoder
        )
        self.decoder = dec_cls(z_dim, out_ch, spatial_upsample)
        self._accept_first_chunk = accept_first_chunk
        self._conv_num = 2
        self._conv_idx = [0]
        self._feat_map = [None, None]

    def clear_cache(self):
        self._conv_num = self._cached_conv_counts["decoder"]
        self._conv_idx = [0]
        self._feat_map = [None] * self._conv_num

    def blend_v(self, a: torch.Tensor, b: torch.Tensor, blend_extent: int):
        blend_extent = min(a.shape[-2], b.shape[-2], blend_extent)
        for y in range(blend_extent):
            b[:, :, :, y, :] = a[:, :, :, -blend_extent + y, :] * (
                1 - y / blend_extent
            ) + b[:, :, :, y, :] * (y / blend_extent)
        return b

    def blend_h(self, a: torch.Tensor, b: torch.Tensor, blend_extent: int):
        blend_extent = min(a.shape[-1], b.shape[-1], blend_extent)
        for x in range(blend_extent):
            b[:, :, :, :, x] = a[:, :, :, :, -blend_extent + x] * (
                1 - x / blend_extent
            ) + b[:, :, :, :, x] * (x / blend_extent)
        return b

    def _call_dec(self, tile, first_chunk):
        if self._accept_first_chunk:
            return self.decoder(
                tile,
                feat_cache=self._feat_map,
                feat_idx=self._conv_idx,
                first_chunk=first_chunk,
            )
        return self.decoder(tile, feat_cache=self._feat_map, feat_idx=self._conv_idx)

    def tiled_decode(self, z: torch.Tensor, return_dict: bool = True):
        _, _, num_frames, height, width = z.shape
        sr = self.spatial_compression_ratio
        sample_height = height * sr
        sample_width = width * sr
        tile_latent_min_h = self.tile_sample_min_height // sr
        tile_latent_min_w = self.tile_sample_min_width // sr
        tile_latent_stride_h = self.tile_sample_stride_height // sr
        tile_latent_stride_w = self.tile_sample_stride_width // sr
        tile_sample_stride_h = self.tile_sample_stride_height
        tile_sample_stride_w = self.tile_sample_stride_width
        ps = self.config.patch_size
        if ps is not None:
            sample_height //= ps
            sample_width //= ps
            tile_sample_stride_h //= ps
            tile_sample_stride_w //= ps
            blend_h = self.tile_sample_min_height // ps - tile_sample_stride_h
            blend_w = self.tile_sample_min_width // ps - tile_sample_stride_w
        else:
            blend_h = self.tile_sample_min_height - tile_sample_stride_h
            blend_w = self.tile_sample_min_width - tile_sample_stride_w

        rows = []
        for i in range(0, height, tile_latent_stride_h):
            row = []
            for j in range(0, width, tile_latent_stride_w):
                self.clear_cache()
                chunks = []
                for k in range(num_frames):
                    self._conv_idx = [0]
                    tile = z[
                        :,
                        :,
                        k : k + 1,
                        i : i + tile_latent_min_h,
                        j : j + tile_latent_min_w,
                    ]
                    tile = self.post_quant_conv(tile)
                    chunks.append(self._call_dec(tile, first_chunk=(k == 0)))
                row.append(torch.cat(chunks, dim=2))
            rows.append(row)
        self.clear_cache()

        result_rows = []
        for i, row in enumerate(rows):
            result_row = []
            for j, tile in enumerate(row):
                if i > 0:
                    tile = self.blend_v(rows[i - 1][j], tile, blend_h)
                if j > 0:
                    tile = self.blend_h(row[j - 1], tile, blend_w)
                result_row.append(
                    tile[:, :, :, :tile_sample_stride_h, :tile_sample_stride_w]
                )
            result_rows.append(torch.cat(result_row, dim=-1))
        dec = torch.cat(result_rows, dim=3)[:, :, :, :sample_height, :sample_width]
        if ps is not None:
            dec = _unpatchify_5d(dec, patch_size=ps)
        dec = torch.clamp(dec, min=-1.0, max=1.0)
        if not return_dict:
            return (dec,)
        return SimpleNamespace(sample=dec)

    def _decode(self, z: torch.Tensor, return_dict: bool = True):
        _, _, num_frames, height, width = z.shape
        sr = self.spatial_compression_ratio
        if self.use_tiling and (
            width > self.tile_sample_min_width // sr
            or height > self.tile_sample_min_height // sr
        ):
            return self.tiled_decode(z, return_dict=return_dict)
        self.clear_cache()
        x = self.post_quant_conv(z)
        chunks = []
        for k in range(num_frames):
            self._conv_idx = [0]
            chunks.append(
                self._call_dec(x[:, :, k : k + 1, :, :], first_chunk=(k == 0))
            )
        out = torch.cat(chunks, dim=2)
        if self.config.patch_size is not None:
            out = _unpatchify_5d(out, patch_size=self.config.patch_size)
        out = torch.clamp(out, min=-1.0, max=1.0)
        self.clear_cache()
        if not return_dict:
            return (out,)
        return SimpleNamespace(sample=out)

    def decode(self, z: torch.Tensor, return_dict: bool = True):
        dec = self._decode(z).sample
        if not return_dict:
            return (dec,)
        return SimpleNamespace(sample=dec)


class _StandardCheckpointingDecoder(torch.nn.Module):
    def __init__(self, z_dim: int, spatial_upsample: int = 1):
        super().__init__()
        self.spatial_upsample = spatial_upsample
        self.gradient_checkpointing = False
        self._gradient_checkpointing_func = None
        self.conv_in = torch.nn.Conv3d(z_dim, 8, kernel_size=1)
        self.blocks = torch.nn.ModuleList(
            [
                torch.nn.Sequential(
                    torch.nn.Conv3d(8, 8, kernel_size=1),
                    torch.nn.Tanh(),
                )
                for _ in range(3)
            ]
        )
        self.conv_out = torch.nn.Conv3d(8, 3, kernel_size=1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.conv_in(z)
        for block in self.blocks:
            if torch.is_grad_enabled() and self.gradient_checkpointing:
                h = self._gradient_checkpointing_func(block, h)
            else:
                h = block(h)
        y = self.conv_out(h)
        t_out = 1 + (z.shape[2] - 1) * 4
        return torch.tanh(
            torch.nn.functional.interpolate(
                y,
                size=(
                    t_out,
                    z.shape[3] * self.spatial_upsample,
                    z.shape[4] * self.spatial_upsample,
                ),
                mode="trilinear",
                align_corners=False,
            )
        )


class _StandardCheckpointingVAE(torch.nn.Module):
    _supports_gradient_checkpointing = True

    def __init__(self, z_dim: int = 16, spatial_upsample: int = 1):
        super().__init__()
        self.dtype = torch.float32
        self.device = torch.device("cpu")
        self.config = SimpleNamespace(
            z_dim=z_dim,
            latents_mean=[0.0] * z_dim,
            latents_std=[1.0] * z_dim,
        )
        self.decoder = _StandardCheckpointingDecoder(z_dim, spatial_upsample)

    def decode(self, z: torch.Tensor, return_dict: bool = True):
        dec = self.decoder(z)
        if not return_dict:
            return (dec,)
        return SimpleNamespace(sample=dec)


class GenericVAECheckpointingTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_causal_tiled_checkpoint_parity_per_tile_calls_and_no_mutation(self):
        cases = [
            # 2x2 tile grid (4 tiles): tile_latent_min=4, stride=3 over 6x6 latents -> [0, 3] x [0, 3]
            ("patch_none_2x2", None, 2, 8, 6, (1, 16, 4, 6, 6), True, 4),
            ("patch_2_2x2", 2, 2, 16, 12, (1, 16, 4, 6, 6), True, 4),
            ("patch_none_no_first_chunk", None, 2, 8, 6, (1, 16, 4, 6, 6), False, 4),
            # Trailing remainder tile smaller than blend extent: 7x7 -> [0, 3, 6] x [0, 3, 6] = 9 tiles
            ("patch_2_remainder_3x3", 2, 2, 16, 12, (1, 16, 3, 7, 7), True, 9),
            # Small latent <= tile_latent_min (4 <= 4): untiled _decode per-step checkpoint path
            ("patch_2_untiled_small", 2, 2, 16, 12, (1, 16, 3, 4, 4), True, 1),
            # Single-frame tiled (T=1): outer per-tile checkpoint only (zero inner step checkpoints!)
            ("patch_2_2x2_single_frame", 2, 2, 16, 12, (1, 16, 1, 6, 6), True, 4),
        ]
        for (
            label,
            patch_size,
            spatial_up,
            tile_min,
            tile_stride,
            shape,
            accept_first_chunk,
            expected_tiles,
        ) in cases:
            with self.subTest(case=label), torch.random.fork_rng(devices=[]):
                torch.manual_seed(101)
                vae = (
                    _SyntheticCausalTiledVAE(
                        patch_size=patch_size,
                        spatial_upsample=spatial_up,
                        tile_sample_min=tile_min,
                        tile_sample_stride=tile_stride,
                        use_tiling=True,
                        accept_first_chunk=accept_first_chunk,
                    )
                    .eval()
                    .requires_grad_(False)
                )
                sentinel_cache = ["sentinel-0", "sentinel-1"]
                vae._feat_map = sentinel_cache

                local, use_ext = _checkpoint_vae(vae, h3=False)
                self.assertFalse(use_ext)
                self.assertIsNot(local, vae)

                z0 = torch.randn(*shape) * 0.4
                z_ck = z0.clone().requires_grad_(True)
                ckpt_records = []
                real_ckpt = torch.utils.checkpoint.checkpoint

                def spy_ckpt(fn, *args, _orig=real_ckpt, _rec=ckpt_records, **kwargs):
                    _rec.append((tuple(args[0].shape), kwargs.get("use_reentrant")))
                    return _orig(fn, *args, **kwargs)

                dec_calls = []
                with (
                    patch("lsp.refine.checkpoint", side_effect=spy_ckpt),
                    vae.decoder.register_forward_pre_hook(
                        lambda _m, _a, _log=dec_calls: _log.append(None)
                    ),
                ):
                    out_ck = local.decode(z_ck, return_dict=False)[0]
                    # Non-uniform spatially varying loss to catch any tile/unpatchify permute bugs.
                    weights_grid = torch.linspace(
                        0.2, 1.8, out_ck.numel(), dtype=out_ck.dtype
                    ).view_as(out_ck)
                    (out_ck * weights_grid).square().mean().backward()

                num_frames = shape[2]
                self.assertTrue(all(reent is False for _, reent in ckpt_records))
                if expected_tiles > 1:
                    # Two-level checkpointing: outer per-tile (T > 1 or T == 1) + inner per-step (when T > 1).
                    self.assertTrue(
                        all(
                            s[3] < shape[3] and s[4] < shape[4] for s, _ in ckpt_records
                        ),
                        ckpt_records,
                    )
                    if num_frames > 1:
                        outer_calls = [s for s, _ in ckpt_records if s[2] == num_frames]
                        inner_calls = [s for s, _ in ckpt_records if s[2] == 1]
                        self.assertEqual(len(outer_calls), expected_tiles)
                        # Inner per-step checkpoints run during outer forward AND outer recompute.
                        self.assertEqual(
                            len(inner_calls), 2 * expected_tiles * num_frames
                        )
                        # Decoder runs T (outer fwd) + T (outer bwd inner fwd) + (T - 1) (inner bwd recompute) = 3*T - 1.
                        self.assertEqual(
                            len(dec_calls), expected_tiles * (3 * num_frames - 1)
                        )
                    else:
                        self.assertEqual(len(ckpt_records), expected_tiles)
                        self.assertEqual(len(dec_calls), 2 * expected_tiles)
                else:
                    # Untiled path: per-step checkpointing directly when T > 1 (no redundant outer wrapper).
                    self.assertEqual(len(ckpt_records), num_frames)
                    self.assertTrue(all(s[2] == 1 for s, _ in ckpt_records))
                    self.assertEqual(len(dec_calls), 2 * num_frames)

                # Caller's original VAE must remain completely unmutated.
                self.assertIs(vae._feat_map, sentinel_cache)
                self.assertEqual(sentinel_cache, ["sentinel-0", "sentinel-1"])
                self.assertNotIn("tiled_decode", vae.__dict__)
                self.assertNotIn("_decode", vae.__dict__)
                self.assertTrue(all(p.grad is None for p in vae.parameters()))

                # Compare bit-exact forward and backward gradients against native un-checkpointed decode.
                z_ref = z0.clone().requires_grad_(True)
                out_ref = vae.decode(z_ref, return_dict=False)[0]
                (out_ref * weights_grid).square().mean().backward()

                torch.testing.assert_close(out_ck, out_ref, rtol=0, atol=1e-6)
                torch.testing.assert_close(z_ck.grad, z_ref.grad, rtol=0, atol=1e-6)

                # return_dict=True returns an object exposing .sample; no-grad skips checkpoint.
                with torch.no_grad():
                    out_dict = local.tiled_decode(z0, return_dict=True)
                    self.assertTrue(hasattr(out_dict, "sample"))
                    if expected_tiles > 1:
                        torch.testing.assert_close(
                            out_dict.sample, out_ref, rtol=0, atol=1e-6
                        )

    def test_real_diffusers_wan_tiled_checkpoint_parity_both_patch_sizes(self):
        for patch_size, sr, tmin, tstride in (
            (None, 8, 32, 24),
            (2, 16, 64, 48),
        ):
            with self.subTest(patch_size=patch_size), torch.random.fork_rng(devices=[]):
                torch.manual_seed(202)
                ch = 3 * (patch_size * patch_size if patch_size is not None else 1)
                vae = (
                    AutoencoderKLWan(
                        base_dim=4,
                        dim_mult=[1, 2, 4, 4],
                        num_res_blocks=1,
                        in_channels=ch,
                        out_channels=ch,
                        patch_size=patch_size,
                        scale_factor_spatial=sr,
                    )
                    .eval()
                    .requires_grad_(False)
                )
                vae.enable_tiling(tmin, tmin, tstride, tstride)
                sentinel = ["untouched"]
                vae._feat_map = sentinel

                local, use_ext = _checkpoint_vae(vae, h3=False)
                self.assertFalse(use_ext)

                z0 = torch.randn(1, 16, 2, 6, 6) * 0.5
                z_ck = z0.clone().requires_grad_(True)
                ckpt_shapes = []
                real_ckpt = torch.utils.checkpoint.checkpoint

                def spy_ckpt(fn, *args, _orig=real_ckpt, _s=ckpt_shapes, **kwargs):
                    _s.append(tuple(args[0].shape))
                    return _orig(fn, *args, **kwargs)

                with patch("lsp.refine.checkpoint", side_effect=spy_ckpt):
                    out_ck = local.decode(z_ck, return_dict=False)[0]
                    out_ck.square().mean().backward()

                outer_shapes = [s for s in ckpt_shapes if s[2] == 2]
                inner_shapes = [s for s in ckpt_shapes if s[2] == 1]
                self.assertEqual(len(outer_shapes), 4)
                self.assertEqual(len(inner_shapes), 2 * 4 * 2)
                self.assertIs(vae._feat_map, sentinel)
                self.assertEqual(sentinel, ["untouched"])
                self.assertNotIn("tiled_decode", vae.__dict__)

                z_ref = z0.clone().requires_grad_(True)
                out_ref = vae.decode(z_ref, return_dict=False)[0]
                out_ref.square().mean().backward()
                torch.testing.assert_close(out_ck, out_ref, rtol=0, atol=1e-6)
                torch.testing.assert_close(z_ck.grad, z_ref.grad, rtol=0, atol=1e-6)

    def test_two_level_nested_checkpointing_saved_tensors_order_and_parity(self):
        """Verify two-level (tile + step k) nested checkpointing on real Diffusers causal VAEs."""
        vae_specs = [
            (
                "wan22_residual_p2",
                lambda: AutoencoderKLWan(
                    base_dim=4,
                    dim_mult=[1, 2, 4, 4],
                    num_res_blocks=1,
                    is_residual=True,
                    in_channels=12,
                    out_channels=12,
                    patch_size=2,
                    scale_factor_spatial=16,
                ),
                (64, 64, 48, 48),
            ),
            (
                "wan21_nonresidual_pnone",
                lambda: AutoencoderKLWan(
                    base_dim=4,
                    dim_mult=[1, 2, 4, 4],
                    num_res_blocks=1,
                    is_residual=False,
                ),
                (32, 32, 24, 24),
            ),
            (
                "qwen_image_rep_sentinel",
                lambda: AutoencoderKLQwenImage(
                    base_dim=4,
                    dim_mult=[1, 2, 4, 4],
                    num_res_blocks=1,
                ),
                (32, 32, 24, 24),
            ),
        ]
        for label, build_vae, tile_args in vae_specs:
            with self.subTest(vae=label), torch.random.fork_rng(devices=[]):
                torch.manual_seed(250)
                vae = build_vae().eval().requires_grad_(False)
                vae.enable_tiling(*tile_args)
                sentinel = ["rep-sentinel-guard"]
                vae._feat_map = sentinel

                local, use_ext = _checkpoint_vae(vae, h3=False)
                self.assertFalse(use_ext)

                # 2x2 tile grid x T=4 temporal steps (contains None, "Rep" sentinel, and Tensor in feat_cache!).
                z0 = torch.randn(1, 16, 4, 6, 6) * 0.4
                z_ck = z0.clone().requires_grad_(True)

                fwd_saved_shapes: list[tuple[int, ...]] = []
                ckpt_records: list[tuple[tuple[int, ...], bool | None]] = []
                bwd_tile_hw_seq: list[tuple[int, int]] = []
                phase = ["fwd"]
                real_ckpt = torch.utils.checkpoint.checkpoint

                def spy_ckpt(fn, *args, _orig=real_ckpt, _rec=ckpt_records, **kwargs):
                    _rec.append((tuple(args[0].shape), kwargs.get("use_reentrant")))
                    return _orig(fn, *args, **kwargs)

                def on_dec_pre(_mod, args, _phase=phase, _seq=bwd_tile_hw_seq):
                    if _phase[0] == "bwd":
                        x = args[0]
                        _seq.append((int(x.shape[3]), int(x.shape[4])))

                def pack_hook(tensor, _phase=phase, _saved=fwd_saved_shapes):
                    if _phase[0] == "fwd":
                        _saved.append(tuple(tensor.shape))
                    return tensor

                with (
                    torch.autograd.detect_anomaly(),
                    patch("lsp.refine.checkpoint", side_effect=spy_ckpt),
                    vae.decoder.register_forward_pre_hook(on_dec_pre),
                ):
                    with torch.autograd.graph.saved_tensors_hooks(
                        pack_hook, lambda x: x
                    ):
                        out_ck = local.decode(z_ck, return_dict=False)[0]
                    # Linear loss saves no output tensor of its own; only tiled_decode's saved tensors appear!
                    loss = (
                        out_ck
                        * torch.linspace(
                            0.25, 1.75, out_ck.numel(), dtype=out_ck.dtype
                        ).view_as(out_ck)
                    ).mean()
                    phase[0] = "bwd"
                    loss.backward()

                # 1. Forward across all 4 tiles saves ONLY the 4 tiny z_tile views (plus clamp mask if clamped) —
                #    ZERO intermediate decoder activations and ZERO inter-step feat_cache tensors!
                tile_saved = [s for s in fwd_saved_shapes if len(s) == 5 and s[1] == 16]
                self.assertEqual(
                    tile_saved,
                    [
                        (1, 16, 4, 4, 4),
                        (1, 16, 4, 4, 3),
                        (1, 16, 4, 3, 4),
                        (1, 16, 4, 3, 3),
                    ],
                )
                # No decoder-channel (base_dim=4..16) intermediate activations saved during forward.
                non_input_saved = [s for s in fwd_saved_shapes if s != out_ck.shape]
                self.assertEqual(non_input_saved, tile_saved)

                # 2. Exact two-level checkpoint calls: 4 outer (T=4) + 2*4*4=32 inner (T=1), all use_reentrant=False.
                self.assertTrue(all(r is False for _, r in ckpt_records))
                outer_calls = [s for s, _ in ckpt_records if s[2] == 4]
                inner_calls = [s for s, _ in ckpt_records if s[2] == 1]
                self.assertEqual(len(outer_calls), 4)
                self.assertEqual(len(inner_calls), 2 * 4 * 4)

                # 3. Backward recomputes strictly 1 tile at a time (4 contiguous blocks of 2*T-1=7 calls, never interleaved).
                self.assertEqual(len(bwd_tile_hw_seq), 4 * (2 * 4 - 1))
                chunks_by_tile = [
                    bwd_tile_hw_seq[i : i + 7]
                    for i in range(0, len(bwd_tile_hw_seq), 7)
                ]
                for chunk in chunks_by_tile:
                    self.assertEqual(len(set(chunk)), 1, chunks_by_tile)
                self.assertEqual(
                    {c[0] for c in chunks_by_tile}, {(4, 4), (4, 3), (3, 4), (3, 3)}
                )

                # 4. Caller's original VAE untouched.
                self.assertIs(vae._feat_map, sentinel)
                self.assertEqual(sentinel, ["rep-sentinel-guard"])

                # 5. Bit-exact forward and backward gradient parity vs un-checkpointed decode.
                z_ref = z0.clone().requires_grad_(True)
                out_ref = vae.decode(z_ref, return_dict=False)[0]
                (
                    out_ref
                    * torch.linspace(
                        0.25, 1.75, out_ref.numel(), dtype=out_ref.dtype
                    ).view_as(out_ref)
                ).mean().backward()
                torch.testing.assert_close(out_ck, out_ref, rtol=0, atol=1e-6)
                torch.testing.assert_close(z_ck.grad, z_ref.grad, rtol=0, atol=1e-6)

        # Single-frame (T=1) untiled & tiled have zero inner step checkpoint overhead.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(251)
            vae_t1 = (
                AutoencoderKLWan(base_dim=4, dim_mult=[1, 2, 4, 4], num_res_blocks=1)
                .eval()
                .requires_grad_(False)
            )
            local_t1, _ = _checkpoint_vae(vae_t1, h3=False)
            t1_calls = []
            real_ckpt = torch.utils.checkpoint.checkpoint

            def spy_t1(fn, *args, **kwargs):
                t1_calls.append(tuple(args[0].shape))
                return real_ckpt(fn, *args, **kwargs)

            with patch("lsp.refine.checkpoint", side_effect=spy_t1):
                z_t1 = torch.randn(1, 16, 1, 4, 4, requires_grad=True)
                out_t1 = local_t1.decode(z_t1, return_dict=False)[0]
                out_t1.square().mean().backward()
            self.assertEqual(t1_calls, [(1, 16, 1, 4, 4)])

    def test_two_level_step_checkpoint_reduces_backward_peak_memory_and_guards_errors(
        self,
    ):
        import gc
        import weakref

        from torch.utils._python_dispatch import TorchDispatchMode

        class _PeakAllocMode(TorchDispatchMode):
            def __init__(self):
                super().__init__()
                self.live: dict[int, weakref.ref] = {}
                self.cur_bytes = 0
                self.peak_bytes = 0

            def _track(self, obj):
                if isinstance(obj, torch.Tensor):
                    st = obj.untyped_storage()
                    key = st.data_ptr()
                    if key not in self.live:
                        nbytes = st.nbytes()
                        self.cur_bytes += nbytes
                        self.peak_bytes = max(self.peak_bytes, self.cur_bytes)

                        def _on_free(_ref, _k=key, _n=nbytes):
                            if _k in self.live:
                                del self.live[_k]
                                self.cur_bytes -= _n

                        self.live[key] = weakref.ref(st, _on_free)
                elif isinstance(obj, (tuple, list)):
                    for item in obj:
                        self._track(item)

            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                out = func(*args, **(kwargs or {}))
                self._track(out)
                return out

        # 1. Measure live backward peak allocation on T=8 real Wan 2.2 VAE:
        #    two-level checkpointing must cut backward peak strictly below 55% of 1-level (tile-only).
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(252)
            vae = (
                AutoencoderKLWan(
                    base_dim=8,
                    dim_mult=[1, 2, 4, 4],
                    num_res_blocks=1,
                    is_residual=True,
                    in_channels=12,
                    out_channels=12,
                    patch_size=2,
                    scale_factor_spatial=16,
                )
                .eval()
                .requires_grad_(False)
            )
            vae.enable_tiling(64, 64, 48, 48)
            z0 = torch.randn(1, 16, 8, 6, 6) * 0.4
            n_conv = vae._cached_conv_counts["decoder"]

            # 1-level baseline (outer tile checkpoint only, no inner step checkpoint).
            z_1lvl = z0.clone().requires_grad_(True)
            tiles_1lvl = [
                torch.utils.checkpoint.checkpoint(
                    lambda tz: _decode_causal_sequence(
                        vae,
                        tz,
                        dec_conv_count=n_conv,
                        accepts_first_chunk=True,
                        checkpoint_steps=False,
                        post_quant_per_step=True,
                    ),
                    z_1lvl[:, :, :, sh, sw],
                    use_reentrant=False,
                )
                for sh in (slice(0, 4), slice(3, 6))
                for sw in (slice(0, 4), slice(3, 6))
            ]
            loss_1lvl = sum(t.square().mean() for t in tiles_1lvl)
            del tiles_1lvl
            gc.collect()
            pm_1lvl = _PeakAllocMode()
            with pm_1lvl:
                loss_1lvl.backward()

            # 2-level (_checkpoint_vae: outer tile + inner step k).
            local, _ = _checkpoint_vae(vae, h3=False)
            z_2lvl = z0.clone().requires_grad_(True)
            out_2lvl = local.decode(z_2lvl, return_dict=False)[0]
            loss_2lvl = out_2lvl.square().mean()
            del out_2lvl
            gc.collect()
            pm_2lvl = _PeakAllocMode()
            with pm_2lvl:
                loss_2lvl.backward()

            self.assertLess(
                pm_2lvl.peak_bytes,
                0.55 * pm_1lvl.peak_bytes,
                f"2-level peak ({pm_2lvl.peak_bytes}) must be << 1-level peak ({pm_1lvl.peak_bytes})",
            )

        # 2. Mid-step exception during step k=2 (forward AND backward recompute) leaves vae._feat_map untouched.
        vae_err = _SyntheticCausalTiledVAE(use_tiling=True).eval().requires_grad_(False)
        sentinel = ["untouched-step-err"]
        vae_err._feat_map = sentinel
        local_err, _ = _checkpoint_vae(vae_err, h3=False)

        step_counter = [0]

        def _boom_on_step2(_m, _a):
            step_counter[0] += 1
            if step_counter[0] == 3:
                raise RuntimeError("boom-step-2-fwd")

        with (
            vae_err.decoder.register_forward_pre_hook(_boom_on_step2),
            self.assertRaisesRegex(RuntimeError, "boom-step-2-fwd"),
        ):
            local_err.decode(
                torch.randn(1, 16, 4, 6, 6, requires_grad=True), return_dict=False
            )
        self.assertIs(vae_err._feat_map, sentinel)
        self.assertEqual(sentinel, ["untouched-step-err"])

        # Fail during backward recompute specifically (after all 4*4=16 outer-forward steps succeed).
        step_counter[0] = 0

        def _boom_on_bwd_step(_m, _a):
            step_counter[0] += 1
            if step_counter[0] == 19:
                raise RuntimeError("boom-step-bwd-recompute")

        with (
            vae_err.decoder.register_forward_pre_hook(_boom_on_bwd_step),
            self.assertRaisesRegex(RuntimeError, "boom-step-bwd-recompute"),
        ):
            out = local_err.decode(
                torch.randn(1, 16, 4, 6, 6, requires_grad=True), return_dict=False
            )[0]
            out.square().mean().backward()
        self.assertIs(vae_err._feat_map, sentinel)
        self.assertEqual(sentinel, ["untouched-step-err"])

        # 3. Real 2-level checkpoint fail-closed guards (P1-1 layout mismatch on outer recompute,
        #    P1-2 in-place _version mutation on grad/no-grad cache & input, P1-3 length & entry types).
        class _GuardedTestDecoder(torch.nn.Module):
            def __init__(self, behavior):
                super().__init__()
                self.behavior = behavior
                self.calls = 0
                self.proj = torch.nn.Conv3d(16, 3, kernel_size=1)

            def forward(self, x, feat_cache=None, feat_idx=None, first_chunk=False):
                self.calls += 1
                self.behavior(self.calls, x, feat_cache, first_chunk)
                y = self.proj(x)
                return torch.nn.functional.interpolate(
                    y,
                    size=(1 if first_chunk else 4, y.shape[3] * 2, y.shape[4] * 2),
                    mode="trilinear",
                    align_corners=False,
                )

        def _make_guarded_vae(behavior):
            vae_g = _SyntheticCausalTiledVAE(
                patch_size=None,
                spatial_upsample=2,
                tile_sample_min=8,
                tile_sample_stride=6,
                use_tiling=True,
            )
            vae_g.decoder = _GuardedTestDecoder(behavior)
            return vae_g.eval().requires_grad_(False)

        # P1-1: Outer forward vs outer recompute layout changes under REAL 2-level checkpointing.
        # 2x2 tiles x T=2 frames => outer forward runs 8 decoder calls; outer recompute starts at call 9.
        def _rep_to_tensor(call_n, x, fc, first_chunk):
            if first_chunk:
                fc[0] = "Rep" if call_n <= 8 else x.clone()
                fc[1] = x.clone()
            else:
                fc[0] = x.clone()
                fc[1] = x.clone()

        def _slot_swap(call_n, x, fc, first_chunk):
            if first_chunk:
                if call_n <= 8:
                    fc[0], fc[1] = x.clone(), None
                else:
                    fc[0], fc[1] = None, x.clone()
            else:
                fc[0], fc[1] = x.clone(), x.clone()

        def _sentinel_flip(call_n, x, fc, first_chunk):
            if first_chunk:
                fc[0] = "Rep" if call_n <= 8 else "Alt"
                fc[1] = x.clone()
            else:
                fc[0], fc[1] = x.clone(), x.clone()

        def _bool_vs_int(call_n, x, fc, first_chunk):
            if first_chunk:
                fc[0] = True if call_n <= 8 else 1
                fc[1] = x.clone()
            else:
                fc[0], fc[1] = x.clone(), x.clone()

        for label, behavior in (
            ("rep_to_tensor", _rep_to_tensor),
            ("slot_swap", _slot_swap),
            ("sentinel_flip", _sentinel_flip),
            ("bool_vs_int_sentinel", _bool_vs_int),
        ):
            with self.subTest(p1_1=label):
                vae_g = _make_guarded_vae(behavior)
                local_g, _ = _checkpoint_vae(vae_g, h3=False)
                z_g = torch.randn(1, 16, 2, 6, 6, requires_grad=True)
                with self.assertRaisesRegex(
                    RuntimeError, "non-deterministic causal cache layout"
                ):
                    out_g = local_g.decode(z_g, return_dict=False)[0]
                    out_g.square().mean().backward()

        # P1-2: In-place _version mutation of grad cache, no-grad cache (even on last step), and input.
        def _mutate_grad_cache(_call_n, x, fc, first_chunk):
            if first_chunk:
                fc[0] = x.clone()
            else:
                with torch.no_grad():
                    fc[0].add_(0.25)

        def _mutate_nograd_cache_last_step(_call_n, x, fc, first_chunk):
            if first_chunk:
                fc[0] = x.detach().clone()
            else:
                fc[0].add_(1.0)

        def _mutate_step_input_last_step(_call_n, x, fc, first_chunk):
            if not first_chunk:
                with torch.no_grad():
                    x.add_(0.1)
            fc[0] = x.clone()

        for label, behavior in (
            ("inplace_grad_cache", _mutate_grad_cache),
            ("inplace_nograd_cache_last_step", _mutate_nograd_cache_last_step),
            ("inplace_step_input_last_step", _mutate_step_input_last_step),
        ):
            with self.subTest(p1_2=label):
                vae_g = _make_guarded_vae(behavior)
                local_g, _ = _checkpoint_vae(vae_g, h3=False)
                z_g = torch.randn(1, 16, 2, 6, 6, requires_grad=True)
                with self.assertRaisesRegex(RuntimeError, "in-place mutation"):
                    out_g = local_g.decode(z_g, return_dict=False)[0]
                    out_g.square().mean().backward()

        with self.subTest(p1_2="inplace_post_quant_conv_step_x"):
            vae_g = _make_guarded_vae(
                lambda _n, x, fc, _f: fc.__setitem__(0, x.clone())
            )

            def _mutate_pq_in(_m, args):
                with torch.no_grad():
                    args[0].add_(0.1)

            local_g, _ = _checkpoint_vae(vae_g, h3=False)
            z_g = torch.randn(1, 16, 2, 6, 6, requires_grad=True)
            with (
                vae_g.post_quant_conv.register_forward_pre_hook(_mutate_pq_in),
                self.assertRaisesRegex(RuntimeError, "in-place mutation"),
            ):
                out_g = local_g.decode(z_g, return_dict=False)[0]
                out_g.square().mean().backward()

        # P1-3: Cache length mutation & unsupported mutable / nested-tensor entries (including last step).
        p1_3_cases = [
            (
                "cache_append",
                lambda _n, x, fc, _first: fc.append(None),
                "causal cache length mutated",
            ),
            (
                "cache_pop",
                lambda _n, x, fc, _first: fc.pop(),
                "causal cache length mutated",
            ),
            (
                "mutable_list_entry",
                lambda _n, x, fc, _first: fc.__setitem__(0, [1, 2]),
                "unsupported causal cache entry type",
            ),
            (
                "nested_tensor_dict",
                lambda _n, x, fc, _first: fc.__setitem__(0, {"t": x.clone()}),
                "unsupported causal cache entry type",
            ),
            (
                "nested_tensor_tuple",
                lambda _n, x, fc, _first: fc.__setitem__(0, (x.clone(),)),
                "unsupported causal cache entry type",
            ),
            (
                "invalid_entry_on_last_step",
                lambda _n, x, fc, first: fc.__setitem__(
                    0, x.clone() if first else [x.clone()]
                ),
                "unsupported causal cache entry type",
            ),
        ]
        for label, behavior, regex in p1_3_cases:
            with self.subTest(p1_3=label):
                vae_g = _make_guarded_vae(behavior)
                local_g, _ = _checkpoint_vae(vae_g, h3=False)
                z_g = torch.randn(1, 16, 2, 6, 6, requires_grad=True)
                with self.assertRaisesRegex(RuntimeError, regex):
                    out_g = local_g.decode(z_g, return_dict=False)[0]
                    out_g.square().mean().backward()

    def test_invalid_causal_tile_config_fails_closed(self):
        # Untiled causal VAE -> Path 2 cache-isolated _decode (NO Path 4 leak).
        untiled = (
            _SyntheticCausalTiledVAE(use_tiling=False).eval().requires_grad_(False)
        )
        local_untiled, use_ext = _checkpoint_vae(untiled, h3=False)
        self.assertIsNot(local_untiled, untiled)
        self.assertFalse(use_ext)
        self.assertNotIn("tiled_decode", local_untiled.__dict__)
        self.assertIn("_decode", local_untiled.__dict__)

        # Invalid tile geometries, types, or conv counts -> fail closed to Path 4 fallback.
        bad_mutations = [
            ("stride_h_zero", lambda v: setattr(v, "tile_sample_stride_height", 0)),
            ("stride_w_too_small", lambda v: setattr(v, "tile_sample_stride_width", 1)),
            ("stride_h_gt_min", lambda v: setattr(v, "tile_sample_stride_height", 10)),
            ("stride_w_gt_min", lambda v: setattr(v, "tile_sample_stride_width", 10)),
            ("min_h_not_div_sr", lambda v: setattr(v, "tile_sample_min_height", 9)),
            ("min_w_not_div_sr", lambda v: setattr(v, "tile_sample_min_width", 9)),
            (
                "stride_h_not_div_sr",
                lambda v: setattr(v, "tile_sample_stride_height", 7),
            ),
            (
                "stride_w_not_div_sr",
                lambda v: setattr(v, "tile_sample_stride_width", 7),
            ),
            (
                "patch_not_div_sr",
                lambda v: setattr(v.config, "patch_size", 3),
            ),
            (
                "bool_stride",
                lambda v: setattr(v, "tile_sample_stride_height", True),
            ),
            (
                "float_stride",
                lambda v: setattr(v, "tile_sample_stride_height", 6.0),
            ),
            (
                "bool_conv_count",
                lambda v: setattr(v, "_cached_conv_counts", {"decoder": True}),
            ),
            (
                "zero_conv_count",
                lambda v: setattr(v, "_cached_conv_counts", {"decoder": 0}),
            ),
            (
                "neg_conv_count",
                lambda v: setattr(v, "_cached_conv_counts", {"decoder": -3}),
            ),
            ("none_conv_count", lambda v: setattr(v, "_cached_conv_counts", None)),
        ]
        for label, mutate in bad_mutations:
            with self.subTest(bad=label):
                vae = (
                    _SyntheticCausalTiledVAE(use_tiling=True)
                    .eval()
                    .requires_grad_(False)
                )
                mutate(vae)
                out_vae, use_ext = _checkpoint_vae(vae, h3=False)
                self.assertIs(out_vae, vae)
                self.assertTrue(use_ext)

        # Post-wrapping stride corruption and zero-dim latents raise ValueError.
        vae = _SyntheticCausalTiledVAE(use_tiling=True).eval().requires_grad_(False)
        local, use_ext = _checkpoint_vae(vae, h3=False)
        self.assertFalse(use_ext)
        for bad_shape in ((1, 16, 0, 6, 6), (1, 16, 2, 0, 6), (1, 16, 2, 6, 0)):
            with self.subTest(zero_shape=bad_shape):
                z_empty = torch.zeros(bad_shape)
                with self.assertRaisesRegex(ValueError, "non-empty 5D"):
                    local.tiled_decode(z_empty, return_dict=False)
                with self.assertRaisesRegex(ValueError, "non-empty 5D"):
                    local._decode(z_empty, return_dict=False)

        local.tile_sample_stride_height = 0
        with self.assertRaisesRegex(ValueError, "tiling"):
            local.tiled_decode(torch.zeros(1, 16, 2, 6, 6), return_dict=False)

    def test_untiled_real_wan_and_qwen_no_feat_map_leak_and_path4_clear_cache(self):
        for name, cls in (
            ("wan", AutoencoderKLWan),
            ("qwen", AutoencoderKLQwenImage),
        ):
            with self.subTest(vae=name), torch.random.fork_rng(devices=[]):
                torch.manual_seed(210)
                vae = (
                    cls(base_dim=4, dim_mult=[1, 2, 4, 4], num_res_blocks=1)
                    .eval()
                    .requires_grad_(False)
                )
                self.assertFalse(vae.use_tiling)
                sentinel = ["untouched"]
                vae._feat_map = sentinel

                ckpt_calls = []
                real_ckpt = torch.utils.checkpoint.checkpoint

                def spy_ckpt(fn, *args, _orig=real_ckpt, _c=ckpt_calls, **kwargs):
                    _c.append(kwargs.get("use_reentrant"))
                    return _orig(fn, *args, **kwargs)

                local, use_ext = _checkpoint_vae(vae, h3=False)
                self.assertFalse(use_ext)
                self.assertIsNot(local, vae)

                z0 = torch.randn(1, 16, 2, 4, 4) * 0.4
                z_ck = z0.clone().requires_grad_(True)
                with patch("lsp.refine.checkpoint", side_effect=spy_ckpt):
                    out_ck = local.decode(z_ck, return_dict=False)[0]
                    out_ck.square().mean().backward()

                # Untiled T=2 checkpoints each temporal step k=0, 1 independently.
                self.assertEqual(ckpt_calls, [False, False])
                # Zero live autograd tensors leaked into caller's vae._feat_map!
                self.assertIs(vae._feat_map, sentinel)
                self.assertEqual(sentinel, ["untouched"])

                z_ref = z0.clone().requires_grad_(True)
                out_ref = vae.decode(z_ref, return_dict=False)[0]
                out_ref.square().mean().backward()
                torch.testing.assert_close(out_ck, out_ref, rtol=0, atol=1e-6)
                torch.testing.assert_close(z_ck.grad, z_ref.grad, rtol=0, atol=1e-6)

        # Defense-in-depth on Path 4: external checkpoint clears cache in finally even on _StopRecomputationError.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(211)
            fallback_vae = (
                AutoencoderKLWan(base_dim=4, dim_mult=[1, 2, 4, 4], num_res_blocks=1)
                .eval()
                .requires_grad_(False)
            )
            z = torch.randn(1, 16, 2, 4, 4, requires_grad=True)
            out = _decode_latents(fallback_vae, z, use_external_checkpoint=True)
            out.square().mean().backward()
            self.assertTrue(
                all(slot is None for slot in fallback_vae._feat_map),
                "Path 4 finally block must clear live autograd tensors from _feat_map",
            )

    def test_tiled_qwen_image_preserves_unclamped_values_and_gradients(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(212)
            vae = (
                AutoencoderKLQwenImage(
                    base_dim=4, dim_mult=[1, 2, 4, 4], num_res_blocks=1
                )
                .eval()
                .requires_grad_(False)
            )
            with torch.no_grad():
                vae.decoder.conv_out.weight.mul_(5.0)
                vae.decoder.conv_out.bias.fill_(2.0)
            vae.enable_tiling(32, 32, 24, 24)
            sentinel = ["qwen-sentinel"]
            vae._feat_map = sentinel

            local, use_ext = _checkpoint_vae(vae, h3=False)
            self.assertFalse(use_ext)

            z0 = torch.randn(1, 16, 2, 6, 6) * 0.5
            z_ck = z0.clone().requires_grad_(True)
            ckpt_calls = []
            real_ckpt = torch.utils.checkpoint.checkpoint

            def spy_ckpt(fn, *args, _orig=real_ckpt, _c=ckpt_calls, **kwargs):
                _c.append(tuple(args[0].shape))
                return _orig(fn, *args, **kwargs)

            with patch("lsp.refine.checkpoint", side_effect=spy_ckpt):
                out_ck = local.decode(z_ck, return_dict=False)[0]
                out_ck.square().mean().backward()

            outer_calls = [s for s in ckpt_calls if s[2] == 2]
            inner_calls = [s for s in ckpt_calls if s[2] == 1]
            self.assertEqual(len(outer_calls), 4)
            self.assertEqual(len(inner_calls), 2 * 4 * 2)
            self.assertGreater(out_ck.abs().max().item(), 1.5)
            self.assertIs(vae._feat_map, sentinel)
            self.assertEqual(sentinel, ["qwen-sentinel"])

            z_ref = z0.clone().requires_grad_(True)
            out_ref = vae.decode(z_ref, return_dict=False)[0]
            out_ref.square().mean().backward()
            torch.testing.assert_close(out_ck, out_ref, rtol=0, atol=1e-6)
            torch.testing.assert_close(z_ck.grad, z_ref.grad, rtol=0, atol=1e-6)

    def test_wan_is_residual_subclass_mro_nonsquare_and_batch_slicing(self):
        class _CustomWanSubclass(AutoencoderKLWan):
            pass

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(213)
            # Wan 2.2 is_residual=True + patch_size=2 + custom subclass (tests MRO resolution).
            vae = (
                _CustomWanSubclass(
                    base_dim=4,
                    dim_mult=[1, 2, 4, 4],
                    num_res_blocks=1,
                    is_residual=True,
                    in_channels=12,
                    out_channels=12,
                    patch_size=2,
                    scale_factor_spatial=16,
                )
                .eval()
                .requires_grad_(False)
            )
            # Non-square tiling: min_h=32 (2 lat), min_w=64 (4 lat), stride_h=16 (1 lat), stride_w=48 (3 lat).
            vae.enable_tiling(32, 64, 16, 48)
            vae.use_slicing = True

            local, use_ext = _checkpoint_vae(vae, h3=False)
            self.assertFalse(use_ext)

            for label, shape in (
                ("batch2_nonsquare", (2, 16, 2, 4, 6)),
                ("one_row_multi_col", (1, 16, 2, 2, 6)),
                ("multi_row_one_col", (1, 16, 2, 4, 4)),
            ):
                with self.subTest(case=label):
                    z0 = torch.randn(*shape) * 0.4
                    z_ck = z0.clone().requires_grad_(True)
                    out_ck = local.decode(z_ck, return_dict=False)[0]
                    out_ck.square().mean().backward()

                    z_ref = z0.clone().requires_grad_(True)
                    out_ref = vae.decode(z_ref, return_dict=False)[0]
                    out_ref.square().mean().backward()
                    torch.testing.assert_close(out_ck, out_ref, rtol=0, atol=1e-6)
                    torch.testing.assert_close(z_ck.grad, z_ref.grad, rtol=0, atol=1e-6)

            with torch.no_grad():
                out_dict = local.tiled_decode(
                    torch.randn(1, 16, 1, 4, 6), return_dict=True
                )
                self.assertIsInstance(out_dict, DecoderOutput)

    def test_standard_gradient_checkpointing_vae_is_non_mutating_and_exact(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(303)
            vae = _StandardCheckpointingVAE().eval().requires_grad_(False)
            orig_decoder = vae.decoder
            self.assertFalse(vae.decoder.gradient_checkpointing)
            self.assertIsNone(vae.decoder._gradient_checkpointing_func)

            ckpt_calls = []
            real_ckpt = torch.utils.checkpoint.checkpoint

            def spy_ckpt(fn, *args, **kwargs):
                ckpt_calls.append(kwargs.get("use_reentrant"))
                return real_ckpt(fn, *args, **kwargs)

            # Patch BEFORE _checkpoint_vae and do NOT overwrite _gradient_checkpointing_func!
            with patch("lsp.refine.checkpoint", side_effect=spy_ckpt):
                local, use_ext = _checkpoint_vae(vae, h3=False)
                self.assertFalse(use_ext)
                self.assertIsNot(local, vae)
                self.assertIsNot(local.decoder, orig_decoder)
                self.assertTrue(local.decoder.gradient_checkpointing)
                self.assertFalse(vae.decoder.gradient_checkpointing)
                self.assertIsNone(vae.decoder._gradient_checkpointing_func)

                z0 = torch.randn(1, 16, 5, 4, 6) * 0.4
                z_ck = z0.clone().requires_grad_(True)
                out_ck = local.decode(z_ck, return_dict=False)[0]
                out_ck.square().mean().backward()

            self.assertEqual(ckpt_calls, [False, False, False])

            z_ref = z0.clone().requires_grad_(True)
            out_ref = vae.decode(z_ref, return_dict=False)[0]
            out_ref.square().mean().backward()
            torch.testing.assert_close(out_ck, out_ref, rtol=0, atol=1e-6)
            torch.testing.assert_close(z_ck.grad, z_ref.grad, rtol=0, atol=1e-6)
            self.assertIs(vae.decoder, orig_decoder)
            self.assertFalse(vae.decoder.gradient_checkpointing)
            self.assertIsNone(vae.decoder._gradient_checkpointing_func)

    def test_real_diffusers_path3_nested_submodules_and_non_modules_decoder(self):
        # 1. Real Diffusers VAEs with nested mid_block / up_blocks[*] gradient_checkpointing.
        real_cases = [
            (
                "AutoencoderKL",
                lambda: AutoencoderKL(
                    block_out_channels=(8,),
                    down_block_types=("DownEncoderBlock2D",),
                    up_block_types=("UpDecoderBlock2D",),
                    layers_per_block=1,
                    norm_num_groups=2,
                ),
                (1, 4, 8, 8),
                4,  # decoder mid+up (2) + mid_block inner resnets (2)
            ),
            (
                "AutoencoderKLCogVideoX",
                lambda: AutoencoderKLCogVideoX(
                    in_channels=3,
                    out_channels=3,
                    down_block_types=("CogVideoXDownBlock3D",),
                    up_block_types=("CogVideoXUpBlock3D",),
                    block_out_channels=(8,),
                    latent_channels=4,
                    layers_per_block=1,
                    norm_num_groups=2,
                ),
                (1, 4, 2, 4, 4),
                10,  # decoder + nested mid_block + nested up_blocks.0
            ),
        ]
        for label, build, z_shape, expected_calls in real_cases:
            with self.subTest(vae=label), torch.random.fork_rng(devices=[]):
                torch.manual_seed(304)
                vae = build().eval().requires_grad_(False)
                ckpt_calls = []
                real_ckpt = torch.utils.checkpoint.checkpoint

                def spy_ckpt(fn, *args, _orig=real_ckpt, _c=ckpt_calls, **kwargs):
                    _c.append(kwargs.get("use_reentrant"))
                    return _orig(fn, *args, **kwargs)

                with patch("lsp.refine.checkpoint", side_effect=spy_ckpt):
                    local, use_ext = _checkpoint_vae(vae, h3=False)
                    self.assertFalse(use_ext)
                    z0 = torch.randn(*z_shape) * 0.4
                    z_ck = z0.clone().requires_grad_(True)
                    out_ck = local.decode(z_ck, return_dict=False)[0]
                    out_ck.square().mean().backward()

                self.assertEqual(len(ckpt_calls), expected_calls)
                self.assertTrue(all(r is False for r in ckpt_calls))
                self.assertFalse(
                    any(
                        getattr(m, "gradient_checkpointing", False)
                        for m in vae.modules()
                    )
                )

                z_ref = z0.clone().requires_grad_(True)
                out_ref = vae.decode(z_ref, return_dict=False)[0]
                out_ref.square().mean().backward()
                torch.testing.assert_close(out_ck, out_ref, rtol=0, atol=1e-6)
                torch.testing.assert_close(z_ck.grad, z_ref.grad, rtol=0, atol=1e-6)

        # 2. Nested-only gradient_checkpointing (decoder itself has NO attribute) + non-_modules decoder.
        class _NestedOnlyBlock(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.gradient_checkpointing = False
                self._gradient_checkpointing_func = None
                self.conv = torch.nn.Conv3d(4, 4, kernel_size=1)

            def forward(self, x):
                if torch.is_grad_enabled() and self.gradient_checkpointing:
                    return self._gradient_checkpointing_func(self.conv, x)
                return self.conv(x)

        class _NestedOnlyDecoder(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.stages = torch.nn.ModuleList(
                    [_NestedOnlyBlock(), _NestedOnlyBlock()]
                )

            def forward(self, x):
                for stage in self.stages:
                    x = stage(x)
                return x

        class _NonModulesDecoderVAE(torch.nn.Module):
            _supports_gradient_checkpointing = True

            def __init__(self):
                super().__init__()
                # Attach decoder outside self._modules intentionally!
                object.__setattr__(self, "decoder", _NestedOnlyDecoder())

            def decode(self, z, return_dict=False):
                return (self.decoder(z),)

        vae = _NonModulesDecoderVAE().eval().requires_grad_(False)
        vae.decoder.eval().requires_grad_(False)
        orig_modules_keys = list(vae._modules.keys())
        self.assertNotIn("decoder", orig_modules_keys)

        ckpt_calls = []
        real_ckpt = torch.utils.checkpoint.checkpoint

        def spy_ckpt(fn, *args, **kwargs):
            ckpt_calls.append(kwargs.get("use_reentrant"))
            return real_ckpt(fn, *args, **kwargs)

        with patch("lsp.refine.checkpoint", side_effect=spy_ckpt):
            local, use_ext = _checkpoint_vae(vae, h3=False)
            self.assertFalse(use_ext)
            z = torch.randn(1, 4, 2, 2, 2, requires_grad=True)
            out = local.decode(z, return_dict=False)[0]
            out.square().mean().backward()

        self.assertEqual(ckpt_calls, [False, False])
        self.assertEqual(list(vae._modules.keys()), orig_modules_keys)
        self.assertFalse(
            any(
                getattr(m, "gradient_checkpointing", False)
                for m in vae.decoder.modules()
            )
        )

    def test_mid_decode_exception_leaves_original_vae_unmutated(self):
        # Path 2 (causal-cache tiled) exception mid-decode.
        causal_vae = (
            _SyntheticCausalTiledVAE(use_tiling=True).eval().requires_grad_(False)
        )
        sentinel = ["untouched"]
        causal_vae._feat_map = sentinel
        local_c, use_ext_c = _checkpoint_vae(causal_vae, h3=False)
        self.assertFalse(use_ext_c)

        def _boom(_m, _a):
            raise RuntimeError("boom-causal")

        with (
            causal_vae.decoder.register_forward_pre_hook(_boom),
            self.assertRaisesRegex(RuntimeError, "boom-causal"),
        ):
            local_c.decode(
                torch.randn(1, 16, 2, 6, 6, requires_grad=True), return_dict=False
            )
        self.assertIs(causal_vae._feat_map, sentinel)
        self.assertEqual(sentinel, ["untouched"])
        self.assertNotIn("tiled_decode", causal_vae.__dict__)
        self.assertNotIn("_decode", causal_vae.__dict__)

        # Path 3 (standard gradient_checkpointing) exception mid-decode.
        std_vae = _StandardCheckpointingVAE().eval().requires_grad_(False)
        local_s, use_ext_s = _checkpoint_vae(std_vae, h3=False)
        self.assertFalse(use_ext_s)

        def _boom_std(_m, _a):
            raise RuntimeError("boom-std")

        with (
            std_vae.decoder.blocks[1].register_forward_pre_hook(_boom_std),
            self.assertRaisesRegex(RuntimeError, "boom-std"),
        ):
            local_s.decode(
                torch.randn(1, 16, 2, 4, 4, requires_grad=True), return_dict=False
            )
        self.assertFalse(std_vae.decoder.gradient_checkpointing)
        self.assertIsNone(std_vae.decoder._gradient_checkpointing_func)

    def test_refine_stages_and_decoder_refine_end_to_end_on_causal_tiled_and_standard_vaes(
        self,
    ):
        wan = MODELS["wan"]
        grid_shape = wan.grid_shape((384, 256))  # (1, 16, 5, 32, 48)
        vae_builders = [
            (
                "causal_tiled_patch_none",
                lambda: _SyntheticCausalTiledVAE(
                    patch_size=None,
                    spatial_upsample=1,
                    tile_sample_min=32,
                    tile_sample_stride=24,
                    use_tiling=True,
                ),
                (1, 3, 17, 32, 48),
                # 4 outer tile checkpoints + 2 * 4 * 5 inner step checkpoints (fwd + outer recompute).
                4 + 2 * 4 * 5,
            ),
            (
                "causal_tiled_patch_2",
                lambda: _SyntheticCausalTiledVAE(
                    patch_size=2,
                    spatial_upsample=1,
                    tile_sample_min=64,
                    tile_sample_stride=48,
                    use_tiling=True,
                ),
                (1, 3, 17, 64, 96),
                4 + 2 * 4 * 5,
            ),
            (
                "standard_gradient_checkpointing",
                lambda: _StandardCheckpointingVAE(spatial_upsample=1),
                (1, 3, 17, 32, 48),
                3,
            ),
        ]

        for label, build_vae, ref_shape, expected_ckpt_per_step in vae_builders:
            with self.subTest(vae=label), torch.random.fork_rng(devices=[]):
                torch.manual_seed(404)
                vae = build_vae().eval().requires_grad_(False)
                sentinel_feat = ["sentinel-feat"] if hasattr(vae, "_feat_map") else None
                if sentinel_feat is not None:
                    vae._feat_map = sentinel_feat
                orig_gc = getattr(vae.decoder, "gradient_checkpointing", None)
                sample = Sample(wan, torch.randn(*grid_shape) * 0.25)
                ref = torch.full(ref_shape, 0.8)
                protect = torch.zeros(grid_shape[2:], dtype=torch.bool)
                protect[:, :16, :24] = True
                editable = torch.ones(grid_shape[2:], dtype=torch.bool)

                stage = RefineStage(
                    name=f"refine-{label}",
                    steps=3,
                    lr=0.06,
                    max_delta=0.15,
                    editable=editable,
                    weights={"detail": 1.0, "color": 0.25},
                )
                ckpt_count = []
                real_ckpt = torch.utils.checkpoint.checkpoint

                def spy_ckpt(fn, *args, _orig=real_ckpt, _c=ckpt_count, **kwargs):
                    _c.append(None)
                    return _orig(fn, *args, **kwargs)

                with patch("lsp.refine.checkpoint", side_effect=spy_ckpt):
                    refined, report = refine_stages(
                        vae, sample, ref, [stage], protect=protect
                    )

                self.assertTrue(report["applied"], report)
                self.assertLess(
                    report["stages"][0]["after_loss"],
                    report["stages"][0]["before_loss"],
                )
                # 3 training steps * per-tile (or per-block) checkpoint calls.
                self.assertEqual(len(ckpt_count), 3 * expected_ckpt_per_step)
                # Protected cells are bit-for-bit untouched.
                self.assertTrue(
                    torch.equal(refined.grid[:, :, protect], sample.grid[:, :, protect])
                )
                self.assertFalse(
                    torch.equal(
                        refined.grid[:, :, ~protect], sample.grid[:, :, ~protect]
                    )
                )
                # Caller's VAE remains frozen and unmutated.
                self.assertTrue(all(p.grad is None for p in vae.parameters()))
                if sentinel_feat is not None:
                    self.assertIs(vae._feat_map, sentinel_feat)
                    self.assertEqual(sentinel_feat, ["sentinel-feat"])
                self.assertEqual(
                    getattr(vae.decoder, "gradient_checkpointing", None), orig_gc
                )

                # Also exercise decoder_refine end-to-end through the same VAE.
                runtime = runtime_with("wan", vae)
                inputs = Inputs(prompt="test", target_region=(0.25, 0.25, 0.75, 0.75))
                scores = []

                def loss(rgb, mask, _scores=scores):
                    val = red_loss(rgb, mask)
                    _scores.append(val.item())
                    return val

                hook = decoder_refine(runtime, loss, iterations=2, max_delta=0.05)
                ckpt_count.clear()
                with (
                    patch("lsp.refine.checkpoint", side_effect=spy_ckpt),
                    torch.inference_mode(),
                ):
                    x = sample.grid.clone()
                    y = hook(x, 0, 0.0, inputs)
                    self.assertTrue(torch.is_inference_mode_enabled())
                    self.assertFalse(y.requires_grad)
                    self.assertFalse(((y != x) & ~region_mask(x, inputs)).any())
                    self.assertLessEqual((y - x).abs().max().item(), 0.05 + 1e-6)
                self.assertEqual(len(scores), 2)
                self.assertLess(scores[-1], scores[0])
                self.assertEqual(len(ckpt_count), 2 * expected_ckpt_per_step)
                self.assertTrue(all(p.grad is None for p in vae.parameters()))
                if sentinel_feat is not None:
                    self.assertIs(vae._feat_map, sentinel_feat)
                    self.assertEqual(sentinel_feat, ["sentinel-feat"])
                self.assertEqual(
                    getattr(vae.decoder, "gradient_checkpointing", None), orig_gc
                )

    def test_refine_import_purity_pulls_zero_diffusers_or_transformers(self):
        src_dir = str(Path(__file__).resolve().parents[1] / "src")
        blocked = ("diffusers", "transformers")
        code = (
            "import json, sys\n"
            f"blocked = set({blocked!r})\n"
            "class _Blocker:\n"
            "    def find_spec(self, name, path=None, target=None):\n"
            "        if name.split('.')[0] in blocked:\n"
            "            raise ImportError(f'blocked optional dep: {name}')\n"
            "sys.meta_path.insert(0, _Blocker())\n"
            f"sys.path.insert(0, {src_dir!r})\n"
            "import lsp\n"
            "import lsp.refine\n"
            "loaded = [m for m in blocked if m in sys.modules]\n"
            "print(json.dumps(loaded))\n"
        )
        out = subprocess.check_output([sys.executable, "-c", code], text=True).strip()
        self.assertEqual(json.loads(out), [])
