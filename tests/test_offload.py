"""Exercise the INT8 path, hybrid VRAM residency planner, and VAE offloading."""

import hashlib
import os
import sys
import tempfile
import types
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

from lsp.offload import (
    DEFAULT_VAE_BACKWARD_EXTRA_GIB,
    DEFAULT_VRAM_HEADROOM_GIB,
    VRAM_HEADROOM_ENV,
    VRAM_HEADROOM_ENV_GENERIC,
    _apply_transformer_offload,
    _park_vae_during_dit,
    attach_h3_int8,
    hash_parameter,
    load_h3_int8,
    module_bytes,
    plan_resident_blocks,
    resolve_vram_reserve_bytes,
)

_GIB = 1024**3


def _digest(*models):
    digest = hashlib.sha256()
    for model in models:
        for p in model.parameters():
            hash_parameter(digest, p)
    return digest.hexdigest()


class _FakeInt8Tensor(torch.Tensor):
    """Minimal torchao-compatible wrapper subclass for deterministic offline tests."""

    @staticmethod
    def __new__(cls, qdata, scale, zero_point=None, dtype=torch.bfloat16):
        return torch.Tensor._make_wrapper_subclass(
            cls,
            qdata.shape,
            dtype=dtype,
            device=qdata.device,
            requires_grad=False,
        )

    def __init__(self, qdata, scale, zero_point=None, dtype=torch.bfloat16):
        self.qdata = qdata
        self.scale = scale
        self.zero_point = zero_point

    def __tensor_flatten__(self):
        names = ["qdata", "scale"]
        if self.zero_point is not None:
            names.append("zero_point")
        return names, {"dtype": self.dtype}

    @classmethod
    def __tensor_unflatten__(cls, inner, ctx, outer_size, outer_stride):
        return cls(
            inner["qdata"],
            inner["scale"],
            inner.get("zero_point"),
            dtype=ctx["dtype"],
        )

    def _dequant(self):
        out = self.qdata.to(self.dtype)
        if self.zero_point is not None:
            out = out - self.zero_point.to(self.dtype)
        return out * self.scale.to(self.dtype)

    @classmethod
    def __torch_dispatch__(cls, func, types_, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is torch.ops.aten.detach.default:
            t = args[0]
            return cls(
                t.qdata.detach(),
                t.scale.detach(),
                t.zero_point.detach() if t.zero_point is not None else None,
                dtype=t.dtype,
            )
        if func is torch.ops.aten._to_copy.default:
            t = args[0]
            dev = kwargs.get("device", t.device)
            return cls(
                t.qdata.to(device=dev),
                t.scale.to(device=dev),
                t.zero_point.to(device=dev) if t.zero_point is not None else None,
                dtype=kwargs.get("dtype", t.dtype),
            )
        if func is torch.ops.aten.t.default:
            return args[0]._dequant().t()
        if func is torch.ops.aten.mm.default:
            a = args[0]._dequant() if isinstance(args[0], cls) else args[0]
            b = args[1]._dequant() if isinstance(args[1], cls) else args[1]
            return torch.mm(a, b)
        if func is torch.ops.aten.addmm.default:
            bias = args[0]
            a = args[1]._dequant() if isinstance(args[1], cls) else args[1]
            b = args[2]._dequant() if isinstance(args[2], cls) else args[2]
            return torch.addmm(bias, a, b)
        if func is torch.ops.aten.linear.default:
            x = args[0]
            w = args[1]._dequant() if isinstance(args[1], cls) else args[1]
            bias = args[2] if len(args) > 2 else None
            return F.linear(x, w, bias)
        dequant_args = [a._dequant() if isinstance(a, cls) else a for a in args]
        return func(*dequant_args, **kwargs)


class _NestedWrapperTensor(torch.Tensor):
    """Two-level wrapper subclass to verify recursive __tensor_flatten__ measurement."""

    @staticmethod
    def __new__(cls, inner):
        return torch.Tensor._make_wrapper_subclass(
            cls,
            inner.shape,
            dtype=inner.dtype,
            device=inner.device,
            requires_grad=False,
        )

    def __init__(self, inner):
        self.inner = inner

    def __tensor_flatten__(self):
        return ["inner"], {}

    @classmethod
    def __tensor_unflatten__(cls, inner, ctx, outer_size, outer_stride):
        return cls(inner["inner"])

    @classmethod
    def __torch_dispatch__(cls, func, types_, args=(), kwargs=None):
        if func is torch.ops.aten.detach.default:
            return cls(args[0].inner.detach())
        raise NotImplementedError(func)


def _quantize_linear_fake(linear: torch.nn.Linear, *, with_zero_point=False):
    w = linear.weight.detach()
    scale = (w.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-6).to(w.dtype)
    qdata = (w / scale).round().clamp(-128, 127).to(torch.int8)
    zp = torch.zeros_like(scale, dtype=torch.int8) if with_zero_point else None
    linear.weight = torch.nn.Parameter(
        _FakeInt8Tensor(qdata, scale, zp, dtype=w.dtype),
        requires_grad=False,
    )


def _make_meta_h3_skeleton(
    *,
    num_blocks: int,
    non_block_bytes: int,
    block_int8_bytes: int,
    block_scale_bytes: int = 0,
):
    """Build a zero-RAM meta transformer with exact byte sizes per non-block and block."""
    assert non_block_bytes % 4 == 0
    assert block_scale_bytes % 2 == 0

    class _Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            q = torch.empty((block_int8_bytes,), dtype=torch.int8, device="meta")
            s = torch.empty(
                (max(1, block_scale_bytes // 2),), dtype=torch.bfloat16, device="meta"
            )
            if block_scale_bytes == 0:
                q = torch.empty(
                    (block_int8_bytes - 2,), dtype=torch.int8, device="meta"
                )
                s = torch.empty((1,), dtype=torch.bfloat16, device="meta")
            self.weight = torch.nn.Parameter(
                _FakeInt8Tensor(q, s, dtype=torch.bfloat16), requires_grad=False
            )

    class _Transformer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj_in = torch.nn.Parameter(
                torch.empty(
                    (non_block_bytes // 4,), dtype=torch.float32, device="meta"
                ),
                requires_grad=False,
            )
            self.transformer_blocks = torch.nn.ModuleList(
                [_Block() for _ in range(num_blocks)]
            )

    return _Transformer()


def _make_tiny_h3_transformer(num_layers=4):
    from diffusers import MiniMaxH3Transformer3DModel

    model = MiniMaxH3Transformer3DModel(
        num_attention_heads=4,
        attention_head_dim=8,
        hidden_size=32,
        num_layers=num_layers,
        num_refiner_layers=1,
        ffn_dim=64,
        text_dim=32,
        freq_dim=8,
        time_embed_hidden_dim=32,
        time_embed_dim=16,
        rope_freq_dim=1,
    ).bfloat16()
    for block in model.transformer_blocks:
        for mod in block.modules():
            if isinstance(mod, torch.nn.Linear):
                _quantize_linear_fake(mod)
    return model.eval().requires_grad_(False)


def _make_tiny_h3_vae():
    from diffusers import AutoencoderKLMiniMaxH3

    return (
        AutoencoderKLMiniMaxH3(
            block_out_channels=(2,) * 4,
            spatial_downsample_factors=(2,) * 4,
            temporal_downsample_factors=(1, 2, 2, 1),
            norm_num_groups=1,
            layers_per_block=1,
            decoder_num_layers=1,
            decoder_num_attention_heads=1,
            decoder_attention_head_dim=8,
            decoder_ffn_mult=1,
        )
        .float()
        .eval()
        .requires_grad_(False)
    )


def _fake_torchao_modules():
    torchao_mod = types.ModuleType("torchao")
    quant_mod = types.ModuleType("torchao.quantization")
    quant_mod.Int8Tensor = _FakeInt8Tensor
    torchao_mod.quantization = quant_mod
    return {"torchao": torchao_mod, "torchao.quantization": quant_mod}


class FingerprintTests(unittest.TestCase):
    def test_plain_weights_keep_the_original_byte_order(self):
        layer = torch.nn.Linear(5, 8, bias=False, dtype=torch.bfloat16)
        data = layer.weight.detach().view(torch.uint8).numpy()
        self.assertEqual(_digest(layer), hashlib.sha256(data).hexdigest())

    @unittest.skipUnless(find_spec("torchao"), "requires torchao")
    def test_int8_fingerprint_checks_storage_and_quantization_parameters(self):
        from torchao.quantization import Int8WeightOnlyConfig, quantize_

        layer = torch.nn.Linear(32, 16, dtype=torch.bfloat16)
        quantize_(layer, Int8WeightOnlyConfig(version=2))
        weight = layer.weight
        for tensor in (weight.qdata, weight.scale, weight.zero_point):
            before = _digest(layer)
            tensor.flatten()[0].add_(1)
            self.assertNotEqual(_digest(layer), before)


class ModuleBytesTests(unittest.TestCase):
    def test_plain_parameters_buffers_and_shared_weights(self):
        class _Mod(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.a = torch.nn.Linear(10, 20, bias=True, dtype=torch.float32)
                self.b = torch.nn.Linear(4, 8, bias=False, dtype=torch.bfloat16)
                self.shared = self.a.weight  # alias; must not double-count
                self.register_buffer("buf_p", torch.zeros(7, dtype=torch.float16))
                self.register_buffer(
                    "buf_np", torch.zeros(3, dtype=torch.int64), persistent=False
                )

        mod = _Mod()
        expected = (
            10 * 20 * 4  # a.weight
            + 20 * 4  # a.bias
            + 4 * 8 * 2  # b.weight
            + 7 * 2  # buf_p
            + 3 * 8  # buf_np
        )
        self.assertEqual(module_bytes(mod), expected)
        self.assertEqual(module_bytes(torch.nn.Module()), 0)
        with self.assertRaises(TypeError):
            module_bytes(torch.zeros(4))

    def test_wrapper_subclass_counts_flattened_storage_not_logical_dtype(self):
        layer = torch.nn.Linear(64, 32, bias=True, dtype=torch.bfloat16)
        _quantize_linear_fake(layer, with_zero_point=True)
        w = layer.weight
        # Naive logical size would be 32*64*2 = 4096 bytes; real INT8 + scale + zp is much smaller.
        expected = (
            w.qdata.numel() * 1
            + w.scale.numel() * 2
            + w.zero_point.numel() * 1
            + layer.bias.numel() * 2
        )
        self.assertEqual(module_bytes(layer), expected)
        self.assertLess(expected, w.numel() * w.element_size())

    def test_nested_wrapper_subclass_recurses(self):
        mod = torch.nn.Module()
        q = torch.zeros((16, 8), dtype=torch.int8)
        s = torch.ones((16, 1), dtype=torch.float32)
        mod.w = torch.nn.Parameter(
            _NestedWrapperTensor(_FakeInt8Tensor(q, s, dtype=torch.float32)),
            requires_grad=False,
        )
        self.assertEqual(module_bytes(mod), 16 * 8 * 1 + 16 * 4)

    @unittest.skipUnless(find_spec("torchao"), "requires torchao")
    def test_real_torchao_int8_tensor_bytes(self):
        from torchao.quantization import Int8WeightOnlyConfig, quantize_

        layer = torch.nn.Linear(64, 32, bias=True, dtype=torch.bfloat16)
        quantize_(layer, Int8WeightOnlyConfig(version=2))
        w = layer.weight
        names, _ = w.__tensor_flatten__()
        expected = (
            sum(getattr(w, n).numel() * getattr(w, n).element_size() for n in names)
            + layer.bias.numel() * layer.bias.element_size()
        )
        self.assertEqual(module_bytes(layer), expected)


class VRAMResidencyPlannerTests(unittest.TestCase):
    def setUp(self):
        # 1.7 GiB non-block + 40 * 0.75 GiB INT8 blocks = 31.7 GiB total (matches H3 INT8 profile).
        self.non_block = round(1.7 * _GIB)
        self.non_block -= self.non_block % 4
        self.block_size = round(0.75 * _GIB)
        self.block_size -= self.block_size % 2
        self.transformer = _make_meta_h3_skeleton(
            num_blocks=40,
            non_block_bytes=self.non_block,
            block_int8_bytes=self.block_size,
        )
        self.total_model_bytes = self.non_block + 40 * self.block_size
        self.assertEqual(module_bytes(self.transformer), self.total_model_bytes)

    def test_a100_40gb_selects_hybrid_35_of_40_blocks(self):
        plan = plan_resident_blocks(
            self.transformer,
            total_bytes=40 * _GIB,
            reserve_bytes=12 * _GIB,
        )
        self.assertEqual(plan["mode"], "hybrid")
        self.assertEqual(plan["total_blocks"], 40)
        self.assertEqual(plan["resident_blocks"], 35)
        self.assertEqual(plan["offloaded_blocks"], 5)
        self.assertEqual(plan["budget_bytes"], 28 * _GIB)
        self.assertEqual(plan["reserve_bytes"], 12 * _GIB)
        self.assertEqual(plan["resident_bytes"], self.non_block + 35 * self.block_size)
        self.assertEqual(plan["offloaded_bytes"], 5 * self.block_size)
        self.assertLessEqual(plan["resident_bytes"], plan["budget_bytes"])
        self.assertGreater(
            plan["resident_bytes"] + self.block_size, plan["budget_bytes"]
        )
        self.assertEqual(
            plan["resident_bytes"] + plan["offloaded_bytes"], self.total_model_bytes
        )

    def test_h100_80gb_keeps_full_model_resident_on_gpu(self):
        plan = plan_resident_blocks(
            self.transformer,
            total_bytes=80 * _GIB,
            reserve_bytes=12 * _GIB,
        )
        self.assertEqual(plan["mode"], "full_gpu")
        self.assertEqual(plan["resident_blocks"], 40)
        self.assertEqual(plan["offloaded_blocks"], 0)
        self.assertEqual(plan["resident_bytes"], self.total_model_bytes)
        self.assertEqual(plan["offloaded_bytes"], 0)

    def test_l4_24gb_hybrid_and_tight_block_offload_fallback(self):
        # Default 12 GiB reserve -> 12 GiB budget -> 1.7 + 13 * 0.75 = 11.45 GiB (13 blocks).
        plan_l4 = plan_resident_blocks(
            self.transformer,
            total_bytes=24 * _GIB,
            reserve_bytes=12 * _GIB,
        )
        self.assertEqual(plan_l4["mode"], "hybrid")
        self.assertEqual(plan_l4["resident_blocks"], 13)
        self.assertEqual(plan_l4["offloaded_blocks"], 27)
        self.assertLessEqual(plan_l4["resident_bytes"], 12 * _GIB)

        # Very tight budget (2 GiB < 1.7 + 0.75) -> full block_offload fallback.
        plan_tight = plan_resident_blocks(
            self.transformer,
            total_bytes=24 * _GIB,
            reserve_bytes=22 * _GIB,
        )
        self.assertEqual(plan_tight["mode"], "block_offload")
        self.assertEqual(plan_tight["resident_blocks"], 0)
        self.assertEqual(plan_tight["offloaded_blocks"], 40)
        self.assertEqual(plan_tight["resident_bytes"], 0)
        self.assertEqual(plan_tight["offloaded_bytes"], self.total_model_bytes)

        # Zero GPU VRAM (CPU fallback) -> block_offload.
        plan_cpu = plan_resident_blocks(
            self.transformer, total_bytes=0, reserve_bytes=12 * _GIB
        )
        self.assertEqual(plan_cpu["mode"], "block_offload")
        self.assertEqual(plan_cpu["resident_blocks"], 0)
        self.assertEqual(plan_cpu["offloaded_blocks"], 40)

    def test_env_headroom_override_and_invalid_value_rejection(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop(VRAM_HEADROOM_ENV, None)
            os.environ.pop(VRAM_HEADROOM_ENV_GENERIC, None)
            self.assertEqual(
                resolve_vram_reserve_bytes(),
                round(DEFAULT_VRAM_HEADROOM_GIB * _GIB),
            )

        with patch.dict(os.environ, {VRAM_HEADROOM_ENV: "8.0"}):
            self.assertEqual(resolve_vram_reserve_bytes(), 8 * _GIB)
            plan = plan_resident_blocks(self.transformer, total_bytes=40 * _GIB)
            self.assertEqual(plan["mode"], "full_gpu")
            self.assertEqual(plan["reserve_bytes"], 8 * _GIB)
            # Explicit argument overrides env.
            self.assertEqual(resolve_vram_reserve_bytes(14.5), round(14.5 * _GIB))

        with patch.dict(os.environ, {VRAM_HEADROOM_ENV: "0"}):
            self.assertEqual(resolve_vram_reserve_bytes(), 0)

        for bad in ("", "   ", "abc", "-1", "-0.1", "nan", "inf", "-inf"):
            with (
                patch.dict(os.environ, {VRAM_HEADROOM_ENV: bad}),
                self.assertRaises(ValueError),
            ):
                resolve_vram_reserve_bytes()

        for bad_arg in (True, False, -1, -0.5, float("nan"), float("inf"), "12"):
            with self.assertRaises(ValueError):
                resolve_vram_reserve_bytes(bad_arg)

        for bad_total in (-1, True, 12.5, "40"):
            with self.assertRaises(ValueError):
                plan_resident_blocks(
                    self.transformer, total_bytes=bad_total, reserve_bytes=0
                )
        for bad_reserve in (-1, False, 1.5, "12"):
            with self.assertRaises(ValueError):
                plan_resident_blocks(
                    self.transformer, total_bytes=40 * _GIB, reserve_bytes=bad_reserve
                )


class VaeParkingTests(unittest.TestCase):
    def _make_tracked_vae(self):
        vae = _make_tiny_h3_vae()
        state = {"device": torch.device("cuda:0"), "moves": []}
        orig_cls = type(vae)

        class _TrackedH3VAE(orig_cls):
            @property
            def device(self):
                return state["device"]

            def to(self, *args, **kwargs):
                target = kwargs.get("device")
                if target is None and args:
                    first = args[0]
                    if isinstance(first, (str, torch.device)):
                        target = first
                if target is not None:
                    dev = torch.device(target)
                    if dev.type == "cuda" and dev.index is None:
                        dev = torch.device("cuda:0")
                    state["moves"].append(dev)
                    state["device"] = dev
                return self

        vae.__class__ = _TrackedH3VAE
        return vae, state

    def test_vae_parks_on_transformer_and_reloads_on_encode_decode_and_copy(self):
        from lsp.refine import _checkpoint_h3

        vae, state = self._make_tracked_vae()
        transformer = torch.nn.Linear(4, 4).eval().requires_grad_(False)
        pipe = SimpleNamespace(vae=vae)
        before_digest = _digest(vae)
        empty_cache_calls = []

        with patch(
            "lsp.offload._empty_cuda_cache",
            side_effect=lambda dev: empty_cache_calls.append(dev),
        ):
            handles = _park_vae_during_dit(pipe, transformer, device="cuda:0")
            self.assertGreaterEqual(len(handles), 5)

            # Right after attach, VAE remains on CUDA for preflight checks.
            self.assertEqual(vae.device, torch.device("cuda:0"))
            self.assertEqual(state["moves"], [])

            # Step 0 of DiT parks VAE on CPU and empties CUDA cache once.
            with torch.no_grad():
                transformer(torch.zeros(1, 4))
            self.assertEqual(vae.device, torch.device("cpu"))
            self.assertEqual(state["moves"], [torch.device("cpu")])
            self.assertEqual(len(empty_cache_calls), 1)

            # Subsequent DiT steps are O(1) no-ops (no extra .to or empty_cache calls).
            with torch.no_grad():
                transformer(torch.zeros(1, 4))
                transformer(torch.zeros(1, 4))
            self.assertEqual(state["moves"], [torch.device("cpu")])
            self.assertEqual(len(empty_cache_calls), 1)

            # vae.encode automatically reloads VAE to CUDA.
            with torch.no_grad():
                enc = vae.encode(torch.zeros(1, 3, 1, 32, 32), return_dict=False)[0]
            self.assertEqual(enc.mean.shape, (1, 24, 1, 2, 2))
            self.assertEqual(vae.device, torch.device("cuda:0"))
            self.assertEqual(
                state["moves"], [torch.device("cpu"), torch.device("cuda:0")]
            )

            # Next DiT pass parks VAE again; vae.decode reloads it back to CUDA.
            with torch.no_grad():
                transformer(torch.zeros(1, 4))
            self.assertEqual(vae.device, torch.device("cpu"))
            with torch.no_grad():
                dec = vae.decode(torch.zeros(1, 24, 7, 2, 2), return_dict=False)[0]
            self.assertEqual(dec.shape[:2], (1, 3))
            self.assertEqual(vae.device, torch.device("cuda:0"))

            # Park again, then verify refine._checkpoint_h3(copy(vae)) triggers reload
            # and preserves differentiable gradient checkpointing.
            with torch.no_grad():
                transformer(torch.zeros(1, 4))
            self.assertEqual(vae.device, torch.device("cpu"))
            local = _checkpoint_h3(vae)
            self.assertIsNot(local, vae)
            self.assertTrue(local.decoder.gradient_checkpointing)
            z = torch.zeros(1, 24, 7, 2, 2, requires_grad=True)
            out = local.decode(z, return_dict=False)[0]
            (grad,) = torch.autograd.grad(out.sum(), z)
            self.assertTrue(torch.isfinite(grad).all().item())
            self.assertEqual(vae.device, torch.device("cuda:0"))

        # Verify eval, frozen params, tiling, and hash_parameter invariance.
        self.assertFalse(vae.training)
        self.assertFalse(any(p.requires_grad for p in vae.parameters()))
        self.assertTrue(vae.use_tiling)
        self.assertEqual(_digest(vae), before_digest)

    def test_stager_coordinates_evictable_blocks_before_vae_reload(self):
        vae, state = self._make_tracked_vae()
        transformer = torch.nn.Linear(4, 4).eval().requires_grad_(False)
        pipe = SimpleNamespace(vae=vae)
        events = []

        class _FakeStager:
            def __init__(self):
                self.on_gpu = False

            def onload(self):
                if not self.on_gpu:
                    self.on_gpu = True
                    events.append("stager.onload")
                    return True
                return False

            def offload(self, *, backward=False):
                if self.on_gpu:
                    self.on_gpu = False
                    events.append("stager.offload")
                    return True
                return False

        orig_to = vae.to

        def tracked_to(*args, **kwargs):
            res = orig_to(*args, **kwargs)
            events.append(f"vae.to({state['device'].type})")
            return res

        vae.to = tracked_to
        stager = _FakeStager()

        with patch(
            "lsp.offload._empty_cuda_cache",
            side_effect=lambda _dev: events.append("empty_cache"),
        ):
            _park_vae_during_dit(pipe, transformer, device="cuda:0", stager=stager)

            # DiT step 0: park VAE + empty_cache BEFORE stager.onload.
            with torch.no_grad():
                transformer(torch.zeros(1, 4))
            self.assertEqual(events, ["vae.to(cpu)", "empty_cache", "stager.onload"])

            # DiT step 1: already parked and staged -> zero events.
            events.clear()
            with torch.no_grad():
                transformer(torch.zeros(1, 4))
            self.assertEqual(events, [])

            # VAE decode: stager.offload + empty_cache BEFORE vae.to(cuda).
            with torch.no_grad():
                vae.decode(torch.zeros(1, 24, 7, 2, 2), return_dict=False)
            self.assertEqual(events, ["stager.offload", "empty_cache", "vae.to(cuda)"])

    def test_ensure_onloaded_runs_before_vae_device_in_refine_paths(self):
        import numpy as np

        from lsp import MODELS
        from lsp.refine import (
            RefineStage,
            _checkpoint_h3,
            refine_region,
            refine_return,
            refine_stages,
        )
        from lsp.scene import Sample

        vae = _make_tiny_h3_vae()
        # Give decoder non-zero residual scales so autograd produces finite gradients.
        with torch.no_grad():
            block = vae.decoder.transformer_blocks[0]
            block.scale1.fill_(0.2)
            block.scale2.fill_(0.1)

        state = {
            "device": torch.device("cuda:0"),
            "in_offload": False,
            "external_reads": [],
            "events": [],
        }
        orig_cls = type(vae)

        class _StrictTrackedVAE(orig_cls):
            @property
            def device(self):
                if state["in_offload"]:
                    return state["device"]
                # Record logical device observed by refine_* callers, while returning
                # CPU so real tensor ops + autograd execute 100% offline.
                state["external_reads"].append(state["device"])
                return torch.device("cpu")

            def to(self, *args, **kwargs):
                target = kwargs.get("device")
                if target is None and args and isinstance(args[0], (str, torch.device)):
                    target = args[0]
                if target is not None:
                    dev = torch.device(target)
                    if dev.type == "cuda" and dev.index is None:
                        dev = torch.device("cuda:0")
                    state["device"] = dev
                    state["events"].append(f"vae.to({dev.type})")
                return self

        vae.__class__ = _StrictTrackedVAE

        class _FakeStager:
            def __init__(self):
                self.on_gpu = False

            def onload(self):
                if not self.on_gpu:
                    self.on_gpu = True
                    state["events"].append("stager.onload")
                    return True
                return False

            def offload(self, *, backward=False):
                if self.on_gpu:
                    self.on_gpu = False
                    state["events"].append(
                        "stager.offload(backward)" if backward else "stager.offload"
                    )
                    return True
                return False

        stager = _FakeStager()
        transformer = torch.nn.Linear(4, 4).eval().requires_grad_(False)
        pipe = SimpleNamespace(vae=vae)

        def _wrap_offload_reader(fn):
            def _wrapped(*args, **kwargs):
                prev = state["in_offload"]
                state["in_offload"] = True
                try:
                    return fn(*args, **kwargs)
                finally:
                    state["in_offload"] = prev

            return _wrapped

        with (
            patch(
                "lsp.offload._vae_device",
                side_effect=_wrap_offload_reader(
                    lambda m: m.device if isinstance(m.device, torch.device) else None
                ),
            ),
            patch(
                "lsp.offload._empty_cuda_cache",
                side_effect=lambda _d: state["events"].append("empty_cache"),
            ),
        ):
            _park_vae_during_dit(pipe, transformer, device="cuda:0", stager=stager)
            self.assertTrue(callable(getattr(vae, "_lsp_ensure_onloaded", None)))

            def park():
                with torch.no_grad():
                    transformer(torch.zeros(1, 4))
                self.assertEqual(state["device"], torch.device("cpu"))
                self.assertTrue(stager.on_gpu)
                state["external_reads"].clear()
                state["events"].clear()

            # 1. _checkpoint_h3(vae) onloads VAE + evicts backward stager BEFORE copy(vae) returns.
            park()
            local = _checkpoint_h3(vae)
            self.assertIsNot(local, vae)
            self.assertEqual(state["device"], torch.device("cuda:0"))
            self.assertFalse(stager.on_gpu)
            self.assertEqual(
                state["events"],
                ["stager.offload(backward)", "empty_cache", "vae.to(cuda)"],
            )

            # Calling _lsp_ensure_onloaded again while already on CUDA is an O(1) no-op.
            state["events"].clear()
            vae._lsp_ensure_onloaded(backward=True)
            self.assertEqual(state["events"], [])

            model = MODELS["minimax-h3"]
            sample = Sample(model, torch.zeros(model.grid_shape((384, 256))))
            ref_rgb8 = np.zeros((124, 256, 384, 3), dtype=np.uint8)

            # 2. refine_return must onload with backward=True BEFORE reading vae.device.
            park()
            refine_return(vae, sample, ref_rgb8[-4:], frames=4, iterations=1)
            self.assertGreater(len(state["external_reads"]), 0)
            self.assertTrue(
                all(d == torch.device("cuda:0") for d in state["external_reads"]),
                state["external_reads"],
            )
            self.assertEqual(
                state["events"],
                ["stager.offload(backward)", "empty_cache", "vae.to(cuda)"],
            )

            # 3. refine_region must onload with backward=True BEFORE reading vae.device.
            park()
            mask = torch.zeros((124, 256, 384), dtype=torch.bool)
            mask[0, :16, :16] = True
            refine_region(vae, sample, ref_rgb8, mask, iterations=1)
            self.assertGreater(len(state["external_reads"]), 0)
            self.assertTrue(
                all(d == torch.device("cuda:0") for d in state["external_reads"]),
                state["external_reads"],
            )
            self.assertEqual(
                state["events"],
                ["stager.offload(backward)", "empty_cache", "vae.to(cuda)"],
            )

            # 4. refine_stages must onload with backward=True BEFORE reading vae.device.
            park()
            editable = torch.zeros((37, 16, 24), dtype=torch.bool)
            editable[0, 0, 0] = True
            stage = RefineStage(
                name="onloaded-check",
                steps=1,
                lr=0.01,
                max_delta=0.02,
                editable=editable,
            )
            refine_stages(vae, sample, ref_rgb8, [stage])
            self.assertGreater(len(state["external_reads"]), 0)
            self.assertTrue(
                all(d == torch.device("cuda:0") for d in state["external_reads"]),
                state["external_reads"],
            )
            self.assertEqual(
                state["events"],
                ["stager.offload(backward)", "empty_cache", "vae.to(cuda)"],
            )

    def test_audio_vae_ensure_onloaded_parks_video_vae_and_yields_stager_on_backward(
        self,
    ):
        vae, state = self._make_tracked_vae()
        audio_vae = torch.nn.Conv1d(32, 1, 1).eval().requires_grad_(False)
        transformer = torch.nn.Linear(4, 4).eval().requires_grad_(False)
        pipe = SimpleNamespace(vae=vae, audio_vae=audio_vae)
        events = []

        class _FakeStager:
            def __init__(self):
                self.backward_offloaded = False

            def onload(self):
                self.backward_offloaded = False
                events.append("stager.onload")
                return True

            def offload(self, *, backward=False):
                events.append(f"stager.offload(backward={backward})")
                self.backward_offloaded = backward
                return True

        orig_vid_to = vae.to

        def tracked_vid_to(dev, *args, **kwargs):
            res = orig_vid_to(dev, *args, **kwargs)
            events.append(f"video_vae.to({torch.device(dev).type})")
            return res

        vae.to = tracked_vid_to
        audio_state = {"device": torch.device("cuda:0")}

        def tracked_aud_to(dev, *args, **kwargs):
            audio_state["device"] = torch.device(dev)
            events.append(f"audio_vae.to({torch.device(dev).type})")
            return audio_vae

        audio_vae.to = tracked_aud_to
        audio_vae.device = property(lambda _self: audio_state["device"])

        with (
            patch(
                "lsp.offload._empty_cuda_cache",
                side_effect=lambda _dev: events.append("empty_cache"),
            ),
            patch(
                "lsp.offload._vae_device",
                side_effect=lambda m: (
                    state["device"] if m is vae else audio_state["device"]
                ),
            ),
        ):
            _park_vae_during_dit(
                pipe, transformer, device="cuda:0", stager=_FakeStager()
            )
            self.assertTrue(callable(getattr(audio_vae, "_lsp_ensure_onloaded", None)))
            events.clear()
            audio_vae._lsp_ensure_onloaded(backward=True)
            self.assertEqual(
                events,
                [
                    "video_vae.to(cpu)",
                    "stager.offload(backward=True)",
                    "empty_cache",
                ],
            )
            self.assertEqual(state["device"], torch.device("cpu"))

    def test_backward_ensure_onloaded_yields_extra_a100_blocks_and_restores_on_dit(
        self,
    ):
        # Simulate real A100-40GB (39.49 GiB) with 50-block H3 INT8 (~1.7 GiB non-block +
        # 50 * 0.60 GiB blocks = 31.7 GiB -> 42/50 resident blocks) and ~4.0 GiB FP32 VAE.
        non_block = round(1.7 * _GIB)
        non_block -= non_block % 4
        block_size = round(0.60 * _GIB)
        block_size -= block_size % 2
        total_vram = round(39.49 * _GIB)
        vae_bytes = round(4.0 * _GIB)

        tr = _make_meta_h3_skeleton(
            num_blocks=50,
            non_block_bytes=non_block,
            block_int8_bytes=block_size,
        )
        plan = plan_resident_blocks(
            tr, total_bytes=total_vram, reserve_bytes=round(12.0 * _GIB)
        )
        self.assertEqual(plan["mode"], "hybrid")
        self.assertEqual(plan["resident_blocks"], 42)
        self.assertEqual(plan["offloaded_blocks"], 8)

        # Verify two-tier stager splits forward vs backward yield prefixes accurately.
        class _FakeStream:
            def synchronize(self):
                pass

        class _FakeBackend:
            def __init__(self, _dev):
                pass

            def Stream(self):
                return _FakeStream()

            def current_stream(self):
                return _FakeStream()

        # Track logical device per block in a real tiny 50-block transformer (no meta tensors)
        # while feeding A100 byte sizes through _measure_transformer_blocks.
        tiny_blocks = torch.nn.ModuleList(
            [torch.nn.Linear(4, 4, bias=False) for _ in range(50)]
        )

        class _TrackedTransformer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.proj_in = torch.nn.Linear(4, 4, bias=False)
                self.transformer_blocks = tiny_blocks

            def forward(self, x):
                return x

        real_tr = _TrackedTransformer().eval().requires_grad_(False)
        block_on_gpu = {id(b): False for b in real_tr.transformer_blocks}

        def fake_module_device(mod):
            if id(mod) in block_on_gpu:
                return (
                    torch.device("cuda:0")
                    if block_on_gpu[id(mod)]
                    else torch.device("cpu")
                )
            return torch.device("cpu")

        def fake_move(mod, dev, *, recurse=True):
            target = torch.device(dev)
            if id(mod) in block_on_gpu:
                block_on_gpu[id(mod)] = target.type == "cuda"
            return mod

        def fake_onload_blocks(self_stager, targets):
            moved = False
            for b in targets:
                if not block_on_gpu[id(b)]:
                    block_on_gpu[id(b)] = True
                    moved = True
            return moved

        def fake_offload(self_stager, *, backward=False):
            targets = (
                self_stager.blocks
                if backward
                else self_stager.blocks[self_stager.forward_offset :]
            )
            moved = False
            for b in targets:
                if block_on_gpu[id(b)]:
                    block_on_gpu[id(b)] = False
                    moved = True
            return moved

        vae, _ = self._make_tracked_vae()
        pipe = SimpleNamespace(vae=vae)
        empty_cache_calls = []

        with (
            patch("torch.cuda.is_available", return_value=True),
            patch(
                "lsp.offload._measure_transformer_blocks",
                return_value=(
                    list(real_tr.transformer_blocks),
                    [block_size] * 50,
                    non_block,
                ),
            ),
            patch("lsp.offload._move_module_to_device", side_effect=fake_move),
            patch("lsp.offload._module_device", side_effect=fake_module_device),
            patch(
                "lsp.offload._ResidentBlockStager._onload_blocks", fake_onload_blocks
            ),
            patch("lsp.offload._ResidentBlockStager.offload", fake_offload),
            patch(
                "lsp.offload._empty_cuda_cache",
                side_effect=lambda dev: empty_cache_calls.append(dev),
            ),
            patch("diffusers.utils.torch_utils.TorchDeviceBackend", _FakeBackend),
            patch("diffusers.hooks.group_offloading.TorchDeviceBackend", _FakeBackend),
        ):
            stager = _apply_transformer_offload(
                real_tr, plan, onload_device=torch.device("cuda:0"), vae_bytes=vae_bytes
            )
            self.assertIsNotNone(stager)
            # Forward tier leaves forward_safe_prefix on GPU (~36 blocks);
            # backward tier yields additional blocks (~13+ more blocks -> >= 8 GiB extra free!).
            self.assertGreater(len(stager.backward_only_blocks), 0)
            self.assertGreater(len(stager.forward_blocks), 0)
            self.assertGreaterEqual(
                len(stager.backward_only_blocks) * block_size,
                round((DEFAULT_VAE_BACKWARD_EXTRA_GIB - 0.6) * _GIB),
            )

            _park_vae_during_dit(pipe, real_tr, device="cuda:0", stager=stager)

            # DiT step 0: VAE parks on CPU and ALL 42/50 resident blocks are on GPU!
            with torch.no_grad():
                real_tr(torch.zeros(1, 4))
            self.assertEqual(vae.device, torch.device("cpu"))
            on_gpu_dit = sum(block_on_gpu.values())
            self.assertEqual(on_gpu_dit, 42)

            # VAE forward (backward=False): 4-phase coordinator yields ALL staged blocks
            # via zero-copy stager.offload(backward=True) so 345f HD forward decode never OOMs.
            vae._lsp_ensure_onloaded(backward=False)
            self.assertEqual(vae.device, torch.device("cuda:0"))
            on_gpu_forward = sum(block_on_gpu.values())
            self.assertEqual(on_gpu_forward, 0)
            free_forward = total_vram - (
                non_block + on_gpu_forward * block_size + vae_bytes
            )
            self.assertGreaterEqual(
                free_forward,
                round(
                    (DEFAULT_VRAM_HEADROOM_GIB + DEFAULT_VAE_BACKWARD_EXTRA_GIB) * _GIB
                ),
            )

            # VAE backward (backward=True) when already yielded & on CUDA is an O(1) no-op
            # that preserves 0 resident blocks and full >= 20 GiB VRAM headroom.
            caches_before = len(empty_cache_calls)
            vae._lsp_ensure_onloaded(backward=True)
            self.assertEqual(vae.device, torch.device("cuda:0"))
            self.assertEqual(len(empty_cache_calls), caches_before)
            on_gpu_backward = sum(block_on_gpu.values())
            self.assertEqual(on_gpu_backward, 0)
            free_backward = total_vram - (
                non_block + on_gpu_backward * block_size + vae_bytes
            )
            self.assertGreaterEqual(
                free_backward,
                round(
                    (DEFAULT_VRAM_HEADROOM_GIB + DEFAULT_VAE_BACKWARD_EXTRA_GIB) * _GIB
                ),
            )

            # Next DiT step automatically restores ALL 42/50 resident blocks to GPU!
            with torch.no_grad():
                real_tr(torch.zeros(1, 4))
            self.assertEqual(vae.device, torch.device("cpu"))
            self.assertEqual(sum(block_on_gpu.values()), 42)

    def test_four_phase_coordinator_hooks_all_entry_points_and_is_mutually_exclusive(
        self,
    ):
        vae, vae_state = self._make_tracked_vae()
        events = []

        class _TrackedAudioVAE(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self._dev = torch.device("cuda:0")
                self.encoder = torch.nn.Conv1d(1, 2, 1)
                self.dec_in_proj = torch.nn.Conv1d(2, 2, 1)
                self.decoder = torch.nn.Conv1d(2, 1, 1)

            @property
            def device(self):
                return self._dev

            def to(self, *args, **kwargs):
                target = kwargs.get("device") or (
                    args[0]
                    if args and isinstance(args[0], (str, torch.device))
                    else None
                )
                if target is not None:
                    dev = torch.device(target)
                    if dev.type == "cuda" and dev.index is None:
                        dev = torch.device("cuda:0")
                    self._dev = dev
                    events.append(f"audio_vae.to({dev.type})")
                return self

            def forward(self, x):
                return self.decoder(self.dec_in_proj(self.encoder(x)))

        audio_vae = _TrackedAudioVAE().eval().requires_grad_(False)
        text_encoder = torch.nn.Linear(4, 4).eval().requires_grad_(False)
        transformer = torch.nn.Linear(4, 4).eval().requires_grad_(False)

        orig_vae_to = vae.to

        def tracked_vae_to(*args, **kwargs):
            res = orig_vae_to(*args, **kwargs)
            events.append(f"video_vae.to({vae_state['device'].type})")
            return res

        vae.to = tracked_vae_to

        class _FakeStager:
            def __init__(self):
                self.on_gpu = True

            def onload(self):
                if not self.on_gpu:
                    self.on_gpu = True
                    events.append("stager.onload")
                    return True
                return False

            def offload(self, *, backward=False):
                if self.on_gpu:
                    self.on_gpu = False
                    events.append(f"stager.offload(backward={backward})")
                    return True
                return False

        stager = _FakeStager()
        pipe = SimpleNamespace(
            vae=vae,
            audio_vae=audio_vae,
            text_encoder=text_encoder,
            transformer=transformer,
        )

        with patch(
            "lsp.offload._empty_cuda_cache",
            side_effect=lambda _d: events.append("empty_cache"),
        ):
            _park_vae_during_dit(pipe, transformer, device="cuda:0", stager=stager)

            # Invalid phase fails closed.
            with self.assertRaises(ValueError):
                pipe._lsp_enter_phase("bogus")

            # 1. text_encoder forward parks BOTH video_vae and audio_vae and yields ALL staged blocks.
            with torch.no_grad():
                text_encoder(torch.zeros(1, 4))
            self.assertEqual(
                events,
                [
                    "video_vae.to(cpu)",
                    "audio_vae.to(cpu)",
                    "stager.offload(backward=True)",
                    "empty_cache",
                ],
            )
            self.assertEqual(vae.device, torch.device("cpu"))
            self.assertEqual(audio_vae.device, torch.device("cpu"))
            self.assertFalse(stager.on_gpu)

            # 2. DiT forward onloads staged blocks while keeping VAEs parked.
            events.clear()
            with torch.no_grad():
                transformer(torch.zeros(1, 4))
            self.assertEqual(events, ["stager.onload"])
            self.assertTrue(stager.on_gpu)

            # 3. audio_vae.dec_in_proj triggers audio_vae phase (yields stager, onloads audio_vae).
            events.clear()
            with torch.no_grad():
                audio_vae.dec_in_proj(torch.zeros(1, 2, 4))
            self.assertEqual(
                events,
                [
                    "stager.offload(backward=True)",
                    "empty_cache",
                    "audio_vae.to(cuda)",
                ],
            )
            self.assertEqual(audio_vae.device, torch.device("cuda:0"))
            self.assertEqual(vae.device, torch.device("cpu"))
            self.assertFalse(stager.on_gpu)

            # 4. video_vae decode parks audio_vae before onloading video_vae.
            events.clear()
            with torch.no_grad():
                vae.decode(torch.zeros(1, 24, 7, 2, 2), return_dict=False)
            self.assertEqual(
                events,
                [
                    "audio_vae.to(cpu)",
                    "empty_cache",
                    "video_vae.to(cuda)",
                ],
            )
            self.assertEqual(vae.device, torch.device("cuda:0"))
            self.assertEqual(audio_vae.device, torch.device("cpu"))

            # 5. audio_vae.encoder parks video_vae before onloading audio_vae.
            events.clear()
            with torch.no_grad():
                audio_vae.encoder(torch.zeros(1, 1, 4))
            self.assertEqual(
                events,
                [
                    "video_vae.to(cpu)",
                    "empty_cache",
                    "audio_vae.to(cuda)",
                ],
            )
            self.assertEqual(audio_vae.device, torch.device("cuda:0"))
            self.assertEqual(vae.device, torch.device("cpu"))

            # 6. DiT forward parks audio_vae and reloads stager.
            events.clear()
            with torch.no_grad():
                transformer(torch.zeros(1, 4))
            self.assertEqual(
                events,
                ["audio_vae.to(cpu)", "empty_cache", "stager.onload"],
            )

    def test_idempotent_attach_and_detach_h3_offload_clears_hooks_and_cycles(self):
        import gc
        import weakref

        from lsp.offload import _ResidentBlockStager, detach_h3_offload

        vae, _ = self._make_tracked_vae()
        audio_vae = torch.nn.Conv1d(2, 2, 1).eval().requires_grad_(False)
        text_encoder = torch.nn.Linear(4, 4).eval().requires_grad_(False)
        transformer = torch.nn.Linear(4, 4).eval().requires_grad_(False)
        block = torch.nn.Linear(4, 4).eval().requires_grad_(False)
        stager = _ResidentBlockStager([block], onload_device="cuda:0")
        pipe = SimpleNamespace(
            vae=vae,
            audio_vae=audio_vae,
            text_encoder=text_encoder,
            transformer=transformer,
        )

        # Idempotent attach: calling twice must NEVER duplicate hooks.
        handles_1 = _park_vae_during_dit(
            pipe, transformer, device="cuda:0", stager=stager
        )
        hook_counts_1 = (
            len(transformer._forward_pre_hooks),
            len(text_encoder._forward_pre_hooks),
            len(vae._forward_pre_hooks),
            len(audio_vae._forward_pre_hooks),
        )
        handles_2 = _park_vae_during_dit(
            pipe, transformer, device="cuda:0", stager=stager
        )
        hook_counts_2 = (
            len(transformer._forward_pre_hooks),
            len(text_encoder._forward_pre_hooks),
            len(vae._forward_pre_hooks),
            len(audio_vae._forward_pre_hooks),
        )
        self.assertEqual(len(handles_1), len(handles_2))
        self.assertEqual(hook_counts_1, hook_counts_2)
        self.assertEqual(pipe._lsp_offload_handles, handles_2)

        # Detach removes ALL hooks, clears coordinator attrs, and breaks reference cycles.
        stager_ref = weakref.ref(stager)
        detach_h3_offload(pipe)
        self.assertEqual(len(transformer._forward_pre_hooks), 0)
        self.assertEqual(len(text_encoder._forward_pre_hooks), 0)
        self.assertEqual(len(vae._forward_pre_hooks), 0)
        self.assertEqual(len(audio_vae._forward_pre_hooks), 0)
        self.assertFalse(hasattr(pipe, "_lsp_enter_phase"))
        self.assertFalse(hasattr(pipe, "_lsp_stager"))
        self.assertFalse(hasattr(pipe, "_lsp_offload_handles"))
        self.assertFalse(hasattr(vae, "_lsp_ensure_onloaded"))
        self.assertFalse(hasattr(audio_vae, "_lsp_ensure_onloaded"))
        del stager
        gc.collect()
        self.assertIsNone(stager_ref())

    def test_resident_block_stager_atomic_rollback_and_all_tensor_checks(self):
        from lsp.offload import _ResidentBlockStager

        class _MultiTensorBlock(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.w1 = torch.nn.Parameter(torch.ones(4, 4), requires_grad=False)
                self.w2 = torch.nn.Parameter(
                    torch.full((4, 4), 2.0), requires_grad=False
                )
                self.register_buffer("buf", torch.full((4,), 3.0))

        block = _MultiTensorBlock()
        stager = _ResidentBlockStager(
            [block], onload_device="meta", offload_device="cpu"
        )
        self.assertFalse(stager.is_on_device())

        # Fail on w2.to("meta") mid-block: w1 MUST roll back cleanly to CPU (atomic per block).
        real_to = torch.Tensor.to
        calls = {"n": 0}

        def fail_on_second(tensor, *args, **kwargs):
            target = args[0] if args else kwargs.get("device")
            if target is not None and torch.device(target).type == "meta":
                calls["n"] += 1
                if calls["n"] == 2:
                    raise RuntimeError("simulated OOM mid-block")
            return real_to(tensor, *args, **kwargs)

        with (
            patch.object(torch.Tensor, "to", fail_on_second),
            self.assertRaisesRegex(RuntimeError, "simulated OOM"),
        ):
            stager.onload()

        # Every parameter and buffer is cleanly back on CPU with intact values.
        self.assertEqual(block.w1.device.type, "cpu")
        self.assertEqual(block.w2.device.type, "cpu")
        self.assertEqual(block.buf.device.type, "cpu")
        self.assertTrue(torch.equal(block.w1, torch.ones(4, 4)))
        self.assertFalse(stager.is_on_device())

        # Half-moved block (param 0 on CPU, param 1 on meta) is still detected by offload()!
        torch.utils.swap_tensors(
            block.w2,
            torch.nn.Parameter(torch.empty((4, 4), device="meta"), requires_grad=False),
        )
        self.assertFalse(stager.is_on_device())
        self.assertTrue(stager.offload(backward=True))
        self.assertEqual(block.w2.device.type, "cpu")
        self.assertTrue(torch.equal(block.w2, torch.full((4, 4), 2.0)))

        # Clean retry onloads ALL parameters and buffers atomically.
        self.assertTrue(stager.onload())
        self.assertTrue(stager.is_on_device())
        self.assertEqual(block.w1.device.type, "meta")
        self.assertEqual(block.w2.device.type, "meta")
        self.assertEqual(block.buf.device.type, "meta")
        self.assertTrue(stager.offload(backward=True))
        self.assertEqual(block.w1.device.type, "cpu")
        self.assertEqual(block.w2.device.type, "cpu")
        self.assertEqual(block.buf.device.type, "cpu")

    def test_runtime_lifecycle_error_recovery_audio_only_and_atomic_save(self):
        import json
        import stat

        from PIL import Image

        from lsp import MODELS, Capability, Inputs, Request, Runtime
        from lsp.community import community_source
        from lsp.runtime import Result

        # 1. Runtime.close() & context manager detach offload, clear pipe, and empty CUDA cache.
        model = MODELS["minimax-h3"]
        rt = Runtime.local(model.id, model.revision)
        vae, _ = self._make_tracked_vae()
        tr = torch.nn.Linear(4, 4).eval().requires_grad_(False)
        pipe = SimpleNamespace(
            vae=vae, transformer=tr, components={"vae": vae, "tr": tr}
        )
        _park_vae_during_dit(pipe, tr, device="cuda:0")
        rt.adapter.pipe = pipe
        emptied = []
        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.empty_cache", side_effect=lambda: emptied.append(True)),
            rt,
        ):
            self.assertIs(rt.adapter.pipe, pipe)
        self.assertIsNone(rt.adapter.pipe)
        self.assertEqual(len(tr._forward_pre_hooks), 0)
        self.assertGreaterEqual(len(emptied), 1)

        # 2. Runtime._execute on exception offloads stranded state BEFORE verify and preserves original exc.
        from diffusers import FlowMatchEulerDiscreteScheduler

        qwen = MODELS["qwen-image"]
        layer = torch.nn.Linear(2, 2).eval().requires_grad_(False)
        sched = FlowMatchEulerDiscreteScheduler()
        order = []
        fake_pipe = SimpleNamespace(
            components={"layer": layer},
            scheduler=sched,
            _lsp_enter_phase=lambda phase, **kw: order.append(f"phase:{phase}"),
        )

        class _ErrAdapter:
            model = qwen

            def load(self):
                return fake_pipe

            def generate(self, req, cb):
                raise RuntimeError("original CUDA OOM")

        rt_err = Runtime(_ErrAdapter())
        cap = Capability(
            schema_id="lsp.capability/v1",
            id="err-test",
            version="0.1.0",
            sdk="0.1.0",
            model=qwen,
            steps=2,
            program={"op": "renoise", "start": 0, "stop": 2, "strength": 0.5},
        )
        req = Request(
            capability=cap,
            inputs=Inputs(prompt="test", target_region=(0, 0, 1, 1)),
            seed=1,
            max_inference_steps=2,
        )
        orig_verify = rt_err._verify_weights
        verify_calls = {"n": 0}

        def failing_second_verify(p):
            verify_calls["n"] += 1
            if verify_calls["n"] == 1:
                return orig_verify(p)
            order.append("verify_fail")
            raise RuntimeError("secondary verification crash")

        with (
            patch.object(rt_err, "_verify_weights", side_effect=failing_second_verify),
            self.assertRaisesRegex(RuntimeError, "original CUDA OOM"),
        ):
            rt_err.execute(req)
        self.assertEqual(order, ["phase:text_encoder", "verify_fail"])
        self.assertTrue(rt_err._tainted)
        with self.assertRaisesRegex(RuntimeError, "fresh runtime"):
            rt_err.execute(req)

        # 3. Audio-only hook (hook=None, audio_hook!=None) skips declarative video intervene!
        from diffusers import MiniMaxH3Scheduler

        h3 = MODELS["minimax-h3"]
        h3_cap = Capability(
            schema_id="lsp.capability/v1",
            id="audio-only",
            version="0.1.0",
            sdk="0.1.0",
            model=h3,
            steps=2,
            program={"op": "renoise", "start": 0, "stop": 2, "strength": 1.0},
        )
        h3_req = Request(
            capability=h3_cap,
            inputs=Inputs(prompt="test", target_region=(0, 0, 1, 1)),
            seed=7,
            max_inference_steps=2,
        )
        rt_audio = Runtime.local(h3.id, h3.revision, audio=True)
        h3_sched = MiniMaxH3Scheduler()
        h3_aud_sched = MiniMaxH3Scheduler(shift=3)
        h3_pipe = SimpleNamespace(
            components={"layer": layer},
            scheduler=h3_sched,
            audio_scheduler=h3_aud_sched,
            blocks=SimpleNamespace(sub_blocks={"decode.audio": object()}),
            _lsp_weights_source=community_source(),
            _lsp_int8_offload=True,
        )
        rt_audio.adapter.pipe = h3_pipe
        callback_updates = []

        def fake_generate(request, callback, *, audio_latents=False):
            h3_sched.set_timesteps(3)
            h3_aud_sched.set_timesteps(3)
            v = torch.zeros(request.latent_shape)
            a = torch.zeros(2, 32, 207)
            for i in range(2):
                h3_sched._step_index = i + 1
                h3_aud_sched._step_index = i + 1
                upd = callback(
                    h3_pipe,
                    i,
                    h3_sched.timesteps[i],
                    {"latents": v, "audio_latents": a},
                )
                callback_updates.append(upd)
            return (
                [Image.new("RGB", (384, 256), "black") for _ in range(124)],
                torch.zeros(2, 165600),
                32000,
            )

        with (
            patch.dict(os.environ, {"LSP_H3_COMMUNITY_ONLY": "0"}),
            patch.object(rt_audio.adapter, "generate", side_effect=fake_generate),
            patch(
                "lsp.ops.intervene",
                side_effect=AssertionError("must not renoise video"),
            ),
        ):
            res = rt_audio.execute(
                h3_req, audio_hook=lambda stereo, step, sigma, inputs: stereo + 0.25
            )
        self.assertTrue(all("latents" not in u for u in callback_updates))
        self.assertTrue(all(e["delta"] == 0.0 for e in res.metrics["events"]))
        self.assertTrue(all(e["delta"] > 0.0 for e in res.metrics["audio_events"]))
        # Stamped pipe provenance takes precedence over mutated env!
        self.assertEqual(res.metrics["weights_source"], community_source())
        self.assertIs(res.metrics["int8_offload"], True)

        # 4. Atomic Result.save: 0o600 run.json, allow_nan=False, and zero partial directory on error.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bad = Result(
                [Image.new("RGB", (16, 16))], {"bad": float("nan")}, h3.revision
            )
            bad_dir = root / "nan-run"
            with self.assertRaises(ValueError):
                bad.save(bad_dir)
            self.assertFalse(bad_dir.exists())

            good = Result([Image.new("RGB", (16, 16))], {"ok": 1}, h3.revision)
            good_dir = root / "good-run"
            media = good.save(good_dir)
            self.assertEqual(media, good_dir / "image.png")
            self.assertTrue(media.is_file())
            self.assertEqual(
                stat.S_IMODE((good_dir / "run.json").stat().st_mode), 0o600
            )
            self.assertEqual(json.loads((good_dir / "run.json").read_text())["ok"], 1)
            with self.assertRaises(FileExistsError):
                good.save(good_dir)


class HybridOffloadIntegrationTests(unittest.TestCase):
    def _make_fake_text_encoder(self):
        class _TextEncoder(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = torch.nn.Linear(8, 32, bias=False, dtype=torch.bfloat16)
                _quantize_linear_fake(self.proj)
                self.config = SimpleNamespace(
                    text_config=SimpleNamespace(num_hidden_layers=51)
                )

            @property
            def dtype(self):
                return torch.bfloat16

            def forward(self, input_ids, **kwargs):
                bsz, seq = input_ids.shape
                h = torch.zeros(bsz, seq, 32, dtype=torch.bfloat16)
                return SimpleNamespace(hidden_states=[h] * 52)

        return _TextEncoder().eval().requires_grad_(False)

    def _make_h3_pipe(self):
        from diffusers import MiniMaxH3ModularPipeline, MiniMaxH3Scheduler
        from diffusers.modular_pipelines import insert_step_callback

        from lsp.h3 import _workflow

        blocks = _workflow(keyframes=False, pictures=False, audio=False)
        pipe = MiniMaxH3ModularPipeline(blocks=blocks)
        insert_step_callback(pipe)
        pipe.scheduler = MiniMaxH3Scheduler()
        pipe.audio_scheduler = MiniMaxH3Scheduler(shift=3)
        pipe.tokenizer = lambda prompt, **kw: {"input_ids": [1, 2, 3]}
        pipe.processor = SimpleNamespace(create_mm_token_type_ids=lambda ids: [[0] * 3])
        pipe.update_components(vae=_make_tiny_h3_vae())
        return pipe

    def _sample_transformer_inputs(self, seed=0):
        gen = torch.Generator().manual_seed(seed)
        seq_text, seq_audio, seq_video = 3, 4, 8
        seq_len = seq_text + seq_audio + seq_video
        return {
            "hidden_states": torch.randn(1, seq_video, 96, generator=gen),
            "audio_hidden_states": torch.randn(1, seq_audio, 32, generator=gen),
            "encoder_hidden_states": torch.randn(
                1, seq_text, 32, generator=gen, dtype=torch.bfloat16
            ),
            "timestep": torch.tensor([0.5, 1.0]),
            "timestep_indices": torch.zeros(seq_len, dtype=torch.long),
            "token_tags": torch.cat(
                (
                    torch.ones(seq_text, dtype=torch.long),
                    torch.full((seq_audio,), 2, dtype=torch.long),
                    torch.zeros(seq_video, dtype=torch.long),
                )
            ),
            "position_ids": torch.arange(seq_len * 3, dtype=torch.float64).view(
                seq_len, 3
            ),
            "text_indices": torch.arange(0, seq_text),
            "audio_indices": torch.arange(seq_text, seq_text + seq_audio),
            "video_indices": torch.arange(seq_text + seq_audio, seq_len),
            "return_dict": False,
        }

    def test_hybrid_attach_hooks_parity_attention_and_hash_invariance(self):
        from diffusers.hooks.group_offloading import (
            _GROUP_OFFLOADING,
            _is_group_offload_enabled,
        )

        from lsp.h3_attention import temporal_attention

        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(11)
        transformer = _make_tiny_h3_transformer(num_layers=4)
        text_encoder = self._make_fake_text_encoder()
        pipe = self._make_h3_pipe()

        # Baseline forward before attaching hybrid offload.
        inputs = self._sample_transformer_inputs()
        with torch.no_grad():
            ref_v, ref_a = transformer(**inputs)
        before_digest = _digest(transformer, text_encoder, pipe.vae)

        # Size budget to keep exactly 2 of 4 blocks resident (hybrid mode).
        block0_bytes = module_bytes(transformer.transformer_blocks[0])
        block1_bytes = module_bytes(transformer.transformer_blocks[1])
        total_tr_bytes = module_bytes(transformer)
        non_block_bytes = total_tr_bytes - sum(
            module_bytes(b) for b in transformer.transformer_blocks
        )
        fake_total = non_block_bytes + block0_bytes + block1_bytes + 1

        with (
            patch.dict(sys.modules, _fake_torchao_modules()),
            patch("lsp.offload._device_total_bytes", return_value=fake_total),
        ):
            attach_h3_int8(
                pipe,
                "transformer",
                transformer,
                text_encoder,
                device="cpu",
                reserve_gib=0.0,
            )

        plan = pipe._lsp_offload_plan
        self.assertEqual(plan, transformer._lsp_offload_plan)
        self.assertEqual(plan["mode"], "hybrid")
        self.assertEqual(plan["resident_blocks"], 2)
        self.assertEqual(plan["offloaded_blocks"], 2)
        self.assertEqual(plan["total_blocks"], 4)

        # Verify Diffusers hooks exist ONLY on blocks[2:] and NOT on transformer or blocks[:2].
        self.assertFalse(hasattr(transformer, "_diffusers_hook"))
        for idx in (0, 1):
            reg = getattr(transformer.transformer_blocks[idx], "_diffusers_hook", None)
            self.assertIsNone(reg.get_hook(_GROUP_OFFLOADING) if reg else None)
        for idx in (2, 3):
            reg = transformer.transformer_blocks[idx]._diffusers_hook
            self.assertIsNotNone(reg.get_hook(_GROUP_OFFLOADING))
        self.assertTrue(_is_group_offload_enabled(text_encoder))

        # Exact numerical parity on transformer forward.
        with torch.no_grad():
            out_v, out_a = transformer(**inputs)
        self.assertTrue(torch.equal(out_v, ref_v))
        self.assertTrue(torch.equal(out_a, ref_a))

        # Verify compatibility with transformer.register_forward_pre_hook(prepend=True)
        # AND attn.register_forward_hook(prepend=True) on BOTH resident (0) and offloaded (3) blocks.
        pre_hook_steps = []

        def _pre_hook(_mod, _args, kwargs):
            pre_hook_steps.append(pipe.scheduler.step_index or 0)

        with (
            transformer.register_forward_pre_hook(
                _pre_hook, with_kwargs=True, prepend=True
            ),
            temporal_attention(
                pipe,
                layers=[0, 3],
                start=0,
                stop=2,
                mask=torch.ones(37, 2, 2, dtype=torch.bool),
                bias=1.0,
            ) as events,
        ):
            videos = pipe(
                prompt="test",
                height=64,
                width=64,
                num_frames=124,
                generator=torch.Generator().manual_seed(7),
                num_inference_steps=3,
                output_type="pil",
                output="videos",
            )
        self.assertEqual(pre_hook_steps, [0, 1])
        self.assertEqual(events, [(0, 0), (0, 3), (1, 0), (1, 3)])
        self.assertEqual(len(videos[0]), 124)
        self.assertEqual(_digest(transformer, text_encoder, pipe.vae), before_digest)

    def test_full_gpu_and_cpu_block_offload_fallback_modes(self):
        from diffusers.hooks.group_offloading import _is_group_offload_enabled

        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(19)

        # Full GPU mode: zero block offloading hooks on transformer.
        tr_full = _make_tiny_h3_transformer(num_layers=3)
        te_full = self._make_fake_text_encoder()
        pipe_full = self._make_h3_pipe()
        before_full = _digest(tr_full, te_full, pipe_full.vae)
        with (
            patch.dict(sys.modules, _fake_torchao_modules()),
            patch("lsp.offload._device_total_bytes", return_value=80 * _GIB),
        ):
            attach_h3_int8(
                pipe_full,
                "transformer",
                tr_full,
                te_full,
                device="cpu",
                reserve_gib=12.0,
            )
        self.assertEqual(pipe_full._lsp_offload_plan["mode"], "full_gpu")
        self.assertEqual(pipe_full._lsp_offload_plan["offloaded_blocks"], 0)
        self.assertFalse(_is_group_offload_enabled(tr_full))
        with torch.no_grad():
            tr_full(**self._sample_transformer_inputs())
        self.assertEqual(_digest(tr_full, te_full, pipe_full.vae), before_full)

        # CPU default fallback: does not crash on torch.cuda.get_device_properties.
        tr_cpu = _make_tiny_h3_transformer(num_layers=2)
        te_cpu = self._make_fake_text_encoder()
        pipe_cpu = self._make_h3_pipe()
        with patch.dict(sys.modules, _fake_torchao_modules()):
            attach_h3_int8(pipe_cpu, "transformer", tr_cpu, te_cpu, device="cpu")
        self.assertEqual(pipe_cpu._lsp_offload_plan["mode"], "block_offload")
        self.assertEqual(pipe_cpu._lsp_offload_plan["resident_blocks"], 0)
        self.assertEqual(pipe_cpu._lsp_offload_plan["offloaded_blocks"], 2)
        self.assertTrue(_is_group_offload_enabled(tr_cpu))

    def test_hybrid_stream_prefetch_chain_for_multi_and_single_offloaded_block(self):
        from diffusers.hooks.group_offloading import _GROUP_OFFLOADING

        class _FakeStream:
            def synchronize(self):
                pass

        class _FakeBackend:
            def __init__(self, _dev):
                pass

            def Stream(self):
                return _FakeStream()

            def current_stream(self):
                return _FakeStream()

        # Case 1: 2 resident, 2 offloaded -> block 1 prefetches block 2 -> block 2 prefetches block 3.
        tr = _make_tiny_h3_transformer(num_layers=4)
        plan = {
            "mode": "hybrid",
            "resident_blocks": 2,
            "offloaded_blocks": 2,
            "total_blocks": 4,
            "resident_bytes": 100,
            "offloaded_bytes": 100,
            "non_block_bytes": 20,
            "budget_bytes": 200,
            "reserve_bytes": 0,
            "total_bytes": 200,
        }
        with (
            patch("torch.cuda.is_available", return_value=True),
            patch(
                "lsp.offload._move_module_to_device", side_effect=lambda m, *a, **kw: m
            ),
            patch("diffusers.utils.torch_utils.TorchDeviceBackend", _FakeBackend),
            patch("diffusers.hooks.group_offloading.TorchDeviceBackend", _FakeBackend),
        ):
            stager_none = _apply_transformer_offload(
                tr, plan, onload_device=torch.device("cuda:0"), vae_bytes=0
            )
        self.assertIsNone(stager_none)
        h2 = tr.transformer_blocks[2]._diffusers_hook.get_hook(_GROUP_OFFLOADING)
        h3 = tr.transformer_blocks[3]._diffusers_hook.get_hook(_GROUP_OFFLOADING)
        self.assertIs(h2.next_group, h3.group)
        self.assertIsNone(h3.next_group)
        self.assertFalse(h2.group.onload_self)
        self.assertFalse(h3.group.onload_self)
        self.assertGreater(len(tr.transformer_blocks[1]._forward_pre_hooks), 0)
        self.assertEqual(len(tr.transformer_blocks[0]._forward_pre_hooks), 0)

        # Case 2: 3 resident, 1 offloaded -> block 2 prefetches block 3; block 3 has onload_self=False
        # so GroupOffloadingHook.should_synchronize waits on stream before block 3 computes.
        tr_one = _make_tiny_h3_transformer(num_layers=4)
        plan_one = dict(plan, resident_blocks=3, offloaded_blocks=1)
        with (
            patch("torch.cuda.is_available", return_value=True),
            patch(
                "lsp.offload._move_module_to_device", side_effect=lambda m, *a, **kw: m
            ),
            patch("diffusers.utils.torch_utils.TorchDeviceBackend", _FakeBackend),
            patch("diffusers.hooks.group_offloading.TorchDeviceBackend", _FakeBackend),
        ):
            _apply_transformer_offload(
                tr_one, plan_one, onload_device=torch.device("cuda:0"), vae_bytes=0
            )
        h_last = tr_one.transformer_blocks[3]._diffusers_hook.get_hook(
            _GROUP_OFFLOADING
        )
        self.assertIsNone(h_last.next_group)
        self.assertFalse(h_last.group.onload_self)
        self.assertGreater(len(tr_one.transformer_blocks[2]._forward_pre_hooks), 0)

        # Case 3: Tight GPU (resident_bytes + vae_bytes > budget_bytes) creates a stager
        # for the tail of resident blocks so VAE decode never OOMs.
        tr_tight = _make_tiny_h3_transformer(num_layers=4)
        before_tight = _digest(tr_tight)
        b_size = module_bytes(tr_tight.transformer_blocks[0])
        total_tr = module_bytes(tr_tight)
        non_block = total_tr - sum(module_bytes(b) for b in tr_tight.transformer_blocks)
        tight_budget = non_block + 3 * b_size
        tight_plan = plan_resident_blocks(
            tr_tight, total_bytes=tight_budget, reserve_bytes=0
        )
        self.assertEqual(tight_plan["mode"], "hybrid")
        self.assertEqual(tight_plan["resident_blocks"], 3)
        with (
            patch("torch.cuda.is_available", return_value=True),
            patch(
                "lsp.offload._move_module_to_device", side_effect=lambda m, *a, **kw: m
            ),
            patch(
                "lsp.offload._ResidentBlockStager._onload_blocks",
                return_value=False,
            ),
            patch("diffusers.utils.torch_utils.TorchDeviceBackend", _FakeBackend),
            patch("diffusers.hooks.group_offloading.TorchDeviceBackend", _FakeBackend),
        ):
            stager = _apply_transformer_offload(
                tr_tight,
                tight_plan,
                onload_device=torch.device("cuda:0"),
                vae_bytes=2 * b_size,
            )
        self.assertIsNotNone(stager)
        # Forward tier keeps 1 block alongside vae (non_block + 1*b <= budget - 2*b), so forward yields [1, 2];
        # backward tier reserves extra 8 GiB headroom so backward yields all 3 resident blocks [0, 1, 2].
        self.assertEqual(len(stager.forward_blocks), 2)
        self.assertIs(stager.forward_blocks[0], tr_tight.transformer_blocks[1])
        self.assertIs(stager.forward_blocks[1], tr_tight.transformer_blocks[2])
        self.assertEqual(len(stager.blocks), 3)
        self.assertIs(stager.blocks[0], tr_tight.transformer_blocks[0])
        self.assertEqual(_digest(tr_tight), before_tight)

    def test_attach_rejects_missing_int8_weights(self):
        from diffusers import MiniMaxH3Transformer3DModel

        plain_tr = MiniMaxH3Transformer3DModel(
            num_attention_heads=4,
            attention_head_dim=8,
            hidden_size=32,
            num_layers=2,
            num_refiner_layers=1,
            ffn_dim=64,
            text_dim=32,
            freq_dim=8,
            time_embed_hidden_dim=32,
            time_embed_dim=16,
            rope_freq_dim=1,
        )
        te = self._make_fake_text_encoder()
        pipe = self._make_h3_pipe()
        with (
            patch.dict(sys.modules, _fake_torchao_modules()),
            self.assertRaises(RuntimeError),
        ):
            attach_h3_int8(pipe, "transformer", plain_tr, te, device="cpu")


@unittest.skipUnless(find_spec("torchao"), "requires torchao")
class H3Int8Tests(unittest.TestCase):
    def test_local_checkpoint_denoises_and_decodes_with_both_clocks(self):
        from diffusers import (
            AutoencoderKLMiniMaxH3,
            MiniMaxH3ModularPipeline,
            MiniMaxH3Scheduler,
            MiniMaxH3Transformer3DModel,
        )
        from diffusers.modular_pipelines import insert_step_callback
        from torchao.quantization import Int8Tensor, Int8WeightOnlyConfig, quantize_
        from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

        from lsp.h3 import _workflow
        from lsp.h3_attention import temporal_attention

        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(27)
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        MiniMaxH3Transformer3DModel(
            num_attention_heads=4,
            attention_head_dim=8,
            hidden_size=32,
            num_layers=2,
            num_refiner_layers=1,
            ffn_dim=64,
            text_dim=32,
            freq_dim=8,
            time_embed_hidden_dim=32,
            time_embed_dim=16,
            rope_freq_dim=1,
        ).save_pretrained(root / "transformer")
        AutoencoderKLMiniMaxH3(
            block_out_channels=(2,) * 4,
            spatial_downsample_factors=(2,) * 4,
            temporal_downsample_factors=(1, 2, 2, 1),
            norm_num_groups=1,
            layers_per_block=1,
            decoder_num_layers=1,
            decoder_num_attention_heads=1,
            decoder_attention_head_dim=8,
            decoder_ffn_mult=1,
        ).save_pretrained(root / "vae")
        config = Qwen3VLConfig(
            text_config={
                "vocab_size": 32,
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 51,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "rope_parameters": {
                    "rope_type": "default",
                    "rope_theta": 500000.0,
                    "mrope_section": [1, 1, 2],
                },
            },
            vision_config={
                "depth": 1,
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_heads": 4,
                "out_hidden_size": 32,
                "num_position_embeddings": 16,
                "deepstack_visual_indexes": [],
            },
        )
        encoder = Qwen3VLForConditionalGeneration(config).bfloat16()
        encoder.save_pretrained(root / "text_encoder")
        quantize_(encoder.model.language_model, Int8WeightOnlyConfig(version=2))

        for warm in (None, encoder):
            blocks = _workflow(keyframes=False, pictures=False)
            blocks.sub_blocks.pop("decode.audio")
            pipe = MiniMaxH3ModularPipeline(
                blocks=blocks,
                pretrained_model_name_or_path=str(root),
                config_dict={"vae": ["diffusers", "AutoencoderKLMiniMaxH3"]},
            )
            insert_step_callback(pipe)
            pipe.scheduler = MiniMaxH3Scheduler()
            pipe.audio_scheduler = MiniMaxH3Scheduler(shift=3)
            pipe.tokenizer = lambda prompt, **kw: {"input_ids": [1, 2, 3]}
            pipe.processor = SimpleNamespace(
                create_mm_token_type_ids=lambda ids: [[0] * 3]
            )
            load_h3_int8(
                pipe,
                str(root),
                ["vae", "transformer", "text_encoder"],
                device="cpu",
                text_encoder=warm,
            )
            if warm is not None:
                self.assertIs(pipe.text_encoder, warm)
            self.assertIsInstance(
                pipe.transformer.transformer_blocks[0].attn.to_q.weight, Int8Tensor
            )
            self.assertNotIsInstance(
                pipe.transformer.context_embedder.weight, Int8Tensor
            )
            self.assertNotIsInstance(pipe.text_encoder.lm_head.weight, Int8Tensor)
            self.assertEqual(pipe.vae.dtype, torch.float32)
            models = (pipe.transformer, pipe.text_encoder, pipe.vae)
            for model in models:
                self.assertFalse(model.training)
                self.assertFalse(any(p.requires_grad for p in model.parameters()))
            before = _digest(*models)
            with temporal_attention(
                pipe,
                layers=[1],
                start=0,
                stop=2,
                mask=torch.ones(37, 2, 2, dtype=torch.bool),
                bias=1.0,
            ) as events:
                videos = pipe(
                    prompt="test",
                    height=64,
                    width=64,
                    num_frames=124,
                    generator=torch.Generator().manual_seed(1),
                    num_inference_steps=3,
                    output_type="pil",
                    output="videos",
                )
            self.assertEqual(events, [(0, 1), (1, 1)])
            self.assertEqual(
                (pipe.scheduler.step_index, pipe.audio_scheduler.step_index), (2, 2)
            )
            self.assertEqual(len(videos[0]), 124)
            self.assertTrue(all(frame.size == (64, 64) for frame in videos[0]))
            self.assertEqual(_digest(*models), before)
