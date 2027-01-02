"""Generic byte-budget hybrid offload, block discovery, and N-phase coordinator tests."""

import gc
import hashlib
import os
import unittest
import weakref
from dataclasses import FrozenInstanceError
from types import SimpleNamespace
from unittest.mock import patch

import torch

from lsp.offload import (
    DEFAULT_COMPONENT_ATTRS,
    DEFAULT_PHASES,
    DEFAULT_VAE_BACKWARD_EXTRA_GIB,
    DEFAULT_VRAM_HEADROOM_GIB,
    H3_OFFLOAD_SPEC,
    H3_PHASES,
    VRAM_HEADROOM_ENV,
    VRAM_HEADROOM_ENV_GENERIC,
    OffloadSpec,
    _apply_transformer_offload,
    _install_phase_coordinator,
    _move_module_to_device,
    _ResidentBlockStager,
    _resolve_block_list,
    attach_hybrid_offload,
    detach_h3_offload,
    detach_offload,
    ensure_audio_vae_onloaded,
    ensure_vae_onloaded,
    hash_parameter,
    module_bytes,
    offload_stranded,
    offload_stranded_h3,
    plan_resident_blocks,
    resolve_vram_reserve_bytes,
)

_GIB = 1024**3


def _digest(*models) -> str:
    digest = hashlib.sha256()
    for model in models:
        for param in model.parameters():
            hash_parameter(digest, param)
    return digest.hexdigest()


def _count_all_forward_hooks(module: torch.nn.Module) -> int:
    total = 0
    for sub in module.modules():
        total += len(sub._forward_pre_hooks)
        total += len(sub._forward_hooks)
    return total


def _count_diffusers_hooks(module: torch.nn.Module) -> int:
    total = 0
    for sub in module.modules():
        reg = getattr(sub, "_diffusers_hook", None)
        if reg is not None:
            total += len(getattr(reg, "hooks", {}))
    return total


class _BF16WanBlock(torch.nn.Module):
    """Minimal non-quantized BF16 transformer block with parameters and a buffer."""

    def __init__(self, dim: int = 32):
        super().__init__()
        self.proj1 = torch.nn.Linear(dim, dim, bias=False, dtype=torch.bfloat16)
        self.proj2 = torch.nn.Linear(dim, dim, bias=False, dtype=torch.bfloat16)
        self.register_buffer("scale_shift", torch.ones(dim, dtype=torch.bfloat16))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.proj2(torch.relu(self.proj1(x))) * self.scale_shift


class _SyntheticWanTransformer(torch.nn.Module):
    """Wan-style non-quantized BF16 DiT using ``.blocks`` (no ``.transformer_blocks``)."""

    def __init__(self, num_blocks: int = 4, dim: int = 32):
        super().__init__()
        self.patch_embedding = torch.nn.Linear(
            dim, dim, bias=False, dtype=torch.bfloat16
        )
        self.blocks = torch.nn.ModuleList(
            [_BF16WanBlock(dim) for _ in range(num_blocks)]
        )
        self.proj_out = torch.nn.Linear(dim, dim, bias=False, dtype=torch.bfloat16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.patch_embedding(x)
        for block in self.blocks:
            h = block(h)
        return self.proj_out(h)


class _SyntheticTextEncoder(torch.nn.Module):
    """Minimal BF16 text encoder (UMT5-style, non-quantized)."""

    def __init__(self, dim: int = 32):
        super().__init__()
        self.embed = torch.nn.Linear(dim, dim, bias=False, dtype=torch.bfloat16)
        self.norm = torch.nn.LayerNorm(dim, dtype=torch.bfloat16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.embed(x))


class _TrackedSyntheticVAE(torch.nn.Module):
    """Synthetic FP32 Video-VAE with Wan/Diffusers entry submodules and tracked device."""

    def __init__(self, dim: int = 16, initial_device: str = "cuda:0"):
        super().__init__()
        self.encoder = torch.nn.Linear(dim, dim, bias=False, dtype=torch.float32)
        self.quant_conv = torch.nn.Linear(dim, dim, bias=False, dtype=torch.float32)
        self.post_quant_conv = torch.nn.Linear(
            dim, dim, bias=False, dtype=torch.float32
        )
        self.decoder = torch.nn.Linear(dim, dim, bias=False, dtype=torch.float32)
        self._logical_device = torch.device(initial_device)
        self.moves: list[torch.device] = []
        self.events: list[str] | None = None

    @property
    def device(self) -> torch.device:
        return self._logical_device

    def to(self, *args, **kwargs):
        target = kwargs.get("device")
        if target is None and args and isinstance(args[0], (str, torch.device)):
            target = args[0]
        if target is not None:
            dev = torch.device(target)
            if dev.type == "cuda" and dev.index is None:
                dev = torch.device("cuda:0")
            self._logical_device = dev
            self.moves.append(dev)
            if self.events is not None:
                self.events.append(f"video_vae.to({dev.type})")
        return self

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.quant_conv(self.encoder(x))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.post_quant_conv(z))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(x))


class _TrackedComponent(torch.nn.Module):
    """Generic parkable auxiliary component (e.g. image_encoder / audio_vae)."""

    def __init__(self, name: str, dim: int = 8, initial_device: str = "cuda:0"):
        super().__init__()
        self._name = name
        self.encoder = torch.nn.Linear(dim, dim, bias=False, dtype=torch.float32)
        self._logical_device = torch.device(initial_device)
        self.moves: list[torch.device] = []
        self.events: list[str] | None = None

    @property
    def device(self) -> torch.device:
        return self._logical_device

    def to(self, *args, **kwargs):
        target = kwargs.get("device")
        if target is None and args and isinstance(args[0], (str, torch.device)):
            target = args[0]
        if target is not None:
            dev = torch.device(target)
            if dev.type == "cuda" and dev.index is None:
                dev = torch.device("cuda:0")
            self._logical_device = dev
            self.moves.append(dev)
            if self.events is not None:
                self.events.append(f"{self._name}.to({dev.type})")
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)


class OffloadSpecTests(unittest.TestCase):
    def test_defaults_frozen_hashable_and_dict_normalization(self):
        spec = OffloadSpec()
        self.assertIsNone(spec.block_attr)
        self.assertEqual(spec.phases, DEFAULT_PHASES)
        self.assertEqual(spec.component_attrs, DEFAULT_COMPONENT_ATTRS)
        self.assertFalse(spec.require_quantized)
        self.assertIsNone(spec.reserve_gib)
        self.assertEqual(spec.attr_for_phase("dit"), "transformer")
        self.assertEqual(spec.attr_for_phase("video_vae"), "vae")
        self.assertEqual(spec.attr_for_phase("custom_stage"), "custom_stage")

        # Frozen and hashable.
        with self.assertRaises(FrozenInstanceError):
            spec.block_attr = "blocks"  # type: ignore[misc]
        self.assertEqual(len({spec, OffloadSpec()}), 1)

        # Mapping normalization to immutable tuple + read-only mapping view.
        custom = OffloadSpec(
            block_attr="blocks",
            phases=["text_encoder", "dit", "video_vae"],
            component_attrs={
                "text_encoder": "umt5",
                "dit": "transformer_2",
                "video_vae": "vae",
            },
            require_quantized=False,
            reserve_gib=10,
        )
        self.assertEqual(custom.phases, ("text_encoder", "dit", "video_vae"))
        self.assertEqual(
            custom.component_attrs,
            (
                ("text_encoder", "umt5"),
                ("dit", "transformer_2"),
                ("video_vae", "vae"),
            ),
        )
        self.assertEqual(custom.reserve_gib, 10.0)
        mapping = custom.component_attr_map()
        self.assertEqual(mapping["dit"], "transformer_2")
        with self.assertRaises(TypeError):
            mapping["dit"] = "other"  # type: ignore[index]

        # H3 default spec preserves 4 phases and quantization enforcement.
        self.assertEqual(H3_OFFLOAD_SPEC.block_attr, "transformer_blocks")
        self.assertEqual(H3_OFFLOAD_SPEC.phases, H3_PHASES)
        self.assertTrue(H3_OFFLOAD_SPEC.require_quantized)

    def test_invalid_spec_fields_fail_closed(self):
        with self.assertRaises(ValueError):
            OffloadSpec(block_attr="")
        with self.assertRaises(ValueError):
            OffloadSpec(block_attr="   ")
        with self.assertRaises(ValueError):
            OffloadSpec(phases=())
        with self.assertRaises(TypeError):
            OffloadSpec(phases="dit")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            OffloadSpec(phases={"dit": 1})  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            OffloadSpec(phases=b"dit")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            OffloadSpec(phases=bytearray(b"dit"))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            OffloadSpec(phases=("dit", "dit"))
        with self.assertRaises(ValueError):
            OffloadSpec(phases=("dit", ""))
        # Reject phase-to-attribute aliasing (implicit fallback or explicit mapping).
        with self.assertRaisesRegex(ValueError, "alias"):
            OffloadSpec(phases=("dit", "video_vae", "vae"))
        with self.assertRaisesRegex(ValueError, "alias"):
            OffloadSpec(
                phases=("dit", "video_vae", "audio_vae"),
                component_attrs={
                    "dit": "transformer",
                    "video_vae": "vae",
                    "audio_vae": "vae",
                },
            )
        with self.assertRaises(ValueError):
            OffloadSpec(component_attrs=(("dit", "a"), ("dit", "b")))
        with self.assertRaises(ValueError):
            OffloadSpec(component_attrs={"": "vae"})
        with self.assertRaises(ValueError):
            OffloadSpec(component_attrs={"dit": "  "})
        with self.assertRaises(ValueError):
            OffloadSpec(component_attrs=[("only_one",)])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            OffloadSpec(require_quantized=1)  # type: ignore[arg-type]
        for bad_gib in (-1.0, float("nan"), float("inf"), True):
            with self.assertRaises(ValueError):
                OffloadSpec(reserve_gib=bad_gib)  # type: ignore[arg-type]


class GenericEnvHeadroomTests(unittest.TestCase):
    def test_generic_env_fallback_and_h3_env_precedence(self):
        clean_env = {
            k: v
            for k, v in os.environ.items()
            if k not in (VRAM_HEADROOM_ENV, VRAM_HEADROOM_ENV_GENERIC)
        }
        with patch.dict(os.environ, clean_env, clear=True):
            self.assertEqual(
                resolve_vram_reserve_bytes(),
                round(DEFAULT_VRAM_HEADROOM_GIB * _GIB),
            )

        # Generic LSP_VRAM_HEADROOM_GIB is used when H3 env is unset.
        with patch.dict(
            os.environ,
            {**clean_env, VRAM_HEADROOM_ENV_GENERIC: "9.5"},
            clear=True,
        ):
            self.assertEqual(resolve_vram_reserve_bytes(), round(9.5 * _GIB))
            # Explicit reserve_gib overrides generic env.
            self.assertEqual(resolve_vram_reserve_bytes(6.0), 6 * _GIB)

        # LSP_H3_VRAM_HEADROOM_GIB takes precedence over LSP_VRAM_HEADROOM_GIB.
        with patch.dict(
            os.environ,
            {
                **clean_env,
                VRAM_HEADROOM_ENV: "7.0",
                VRAM_HEADROOM_ENV_GENERIC: "14.0",
            },
            clear=True,
        ):
            self.assertEqual(resolve_vram_reserve_bytes(), 7 * _GIB)
            # Explicit reserve_gib overrides both env vars.
            self.assertEqual(resolve_vram_reserve_bytes(11.0), 11 * _GIB)

        # Invalid LSP_H3_VRAM_HEADROOM_GIB fails closed even if generic env is valid.
        with (
            patch.dict(
                os.environ,
                {
                    **clean_env,
                    VRAM_HEADROOM_ENV: "",
                    VRAM_HEADROOM_ENV_GENERIC: "10.0",
                },
                clear=True,
            ),
            self.assertRaisesRegex(ValueError, VRAM_HEADROOM_ENV),
        ):
            resolve_vram_reserve_bytes()

        # Invalid LSP_VRAM_HEADROOM_GIB fails closed with env var name in error.
        for bad in ("", "  ", "xyz", "-0.5", "nan", "inf", "-inf"):
            with (
                patch.dict(
                    os.environ,
                    {**clean_env, VRAM_HEADROOM_ENV_GENERIC: bad},
                    clear=True,
                ),
                self.assertRaisesRegex(ValueError, VRAM_HEADROOM_ENV_GENERIC),
            ):
                resolve_vram_reserve_bytes()


class BlockDiscoveryTests(unittest.TestCase):
    def test_auto_discovers_transformer_blocks_blocks_and_single_transformer_blocks(
        self,
    ):
        class _H3Style(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.transformer_blocks = torch.nn.ModuleList(
                    [torch.nn.Linear(4, 4) for _ in range(2)]
                )

        class _WanStyle(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.blocks = torch.nn.ModuleList(
                    [torch.nn.Linear(4, 4) for _ in range(3)]
                )

        class _FluxSingleStyle(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.single_transformer_blocks = torch.nn.ModuleList(
                    [torch.nn.Linear(4, 4) for _ in range(4)]
                )

        h3 = _H3Style()
        attr, mod_list = _resolve_block_list(h3)
        self.assertEqual(attr, "transformer_blocks")
        self.assertIs(mod_list, h3.transformer_blocks)

        wan = _WanStyle()
        attr, mod_list = _resolve_block_list(wan)
        self.assertEqual(attr, "blocks")
        self.assertIs(mod_list, wan.blocks)

        flux = _FluxSingleStyle()
        attr, mod_list = _resolve_block_list(flux)
        self.assertEqual(attr, "single_transformer_blocks")
        self.assertIs(mod_list, flux.single_transformer_blocks)

    def test_precedence_skips_empty_module_list_and_supports_custom_block_attr(self):
        class _MultiAttr(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.transformer_blocks = torch.nn.ModuleList()  # empty!
                self.blocks = torch.nn.ModuleList([torch.nn.Linear(4, 4)])
                self.dit_layers = torch.nn.ModuleList(
                    [torch.nn.Linear(4, 4), torch.nn.Linear(4, 4)]
                )

        mod = _MultiAttr()
        # Skips empty transformer_blocks and selects non-empty blocks.
        attr, mod_list = _resolve_block_list(mod)
        self.assertEqual(attr, "blocks")
        self.assertIs(mod_list, mod.blocks)

        # Explicit custom block_attr selects dit_layers.
        attr, mod_list = _resolve_block_list(mod, block_attr="dit_layers")
        self.assertEqual(attr, "dit_layers")
        self.assertIs(mod_list, mod.dit_layers)

        # Explicit empty attribute still fails closed.
        with self.assertRaises(ValueError):
            _resolve_block_list(mod, block_attr="transformer_blocks")

    def test_fail_closed_on_missing_empty_or_non_modulelist(self):
        class _NoBlocks(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = torch.nn.Linear(4, 4)

        class _WrongContainer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.blocks = torch.nn.Sequential(torch.nn.Linear(4, 4))
                self.transformer_blocks = torch.nn.ModuleList()
                self.single_transformer_blocks = [torch.nn.Linear(4, 4)]

        with self.assertRaises(TypeError):
            _resolve_block_list(SimpleNamespace(blocks=torch.nn.ModuleList()))  # type: ignore[arg-type]

        for bad_mod in (_NoBlocks(), _WrongContainer()):
            with self.assertRaises(ValueError):
                _resolve_block_list(bad_mod)
            with self.assertRaises(ValueError):
                plan_resident_blocks(bad_mod, total_bytes=10 * _GIB, reserve_bytes=0)

        with self.assertRaises(ValueError):
            _resolve_block_list(_NoBlocks(), block_attr="missing")
        with self.assertRaises(ValueError):
            _resolve_block_list(_NoBlocks(), block_attr="   ")
        with self.assertRaises(ValueError):
            _resolve_block_list(_WrongContainer(), block_attr="blocks")


class GenericWanBF16OffloadTests(unittest.TestCase):
    def test_wan_bf16_hybrid_split_parity_reattach_and_clean_detach(self):
        from diffusers.hooks.group_offloading import (
            _GROUP_OFFLOADING,
            _is_group_offload_enabled,
        )

        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(42)

        transformer = _SyntheticWanTransformer(num_blocks=4, dim=32)
        text_encoder = _SyntheticTextEncoder(dim=32)
        vae = _TrackedSyntheticVAE(dim=16, initial_device="cpu")
        pipe = SimpleNamespace(
            transformer=transformer,
            text_encoder=text_encoder,
            vae=vae,
        )

        x = torch.randn(2, 32, dtype=torch.bfloat16)
        with torch.no_grad():
            expected_out = transformer(x)
        before_digest = _digest(transformer, text_encoder, vae)

        block_bytes = module_bytes(transformer.blocks[0])
        non_block_bytes = module_bytes(transformer) - 4 * block_bytes
        # Exact tight budget: fits non_block + 2 blocks (resident=2, offloaded=2).
        tight_total = non_block_bytes + 2 * block_bytes

        plan = plan_resident_blocks(
            transformer, total_bytes=tight_total, reserve_bytes=0
        )
        self.assertEqual(plan["mode"], "hybrid")
        self.assertEqual(plan["block_attr"], "blocks")
        self.assertEqual(plan["resident_blocks"], 2)
        self.assertEqual(plan["offloaded_blocks"], 2)
        self.assertEqual(plan["total_blocks"], 4)
        self.assertEqual(plan["resident_bytes"], non_block_bytes + 2 * block_bytes)
        self.assertEqual(plan["offloaded_bytes"], 2 * block_bytes)

        spec = (
            OffloadSpec()
        )  # default: block_attr=None, 3-phase, require_quantized=False
        with patch("lsp.offload._device_total_bytes", return_value=tight_total):
            attach_hybrid_offload(
                pipe,
                transformer,
                text_encoder=text_encoder,
                spec=spec,
                device="cpu",
                reserve_bytes=0,
            )

        self.assertFalse(hasattr(pipe, "_lsp_int8_offload"))
        self.assertEqual(pipe._lsp_offload_plan, plan)
        self.assertEqual(transformer._lsp_offload_plan, plan)
        self.assertEqual(pipe._lsp_offload_spec, spec)
        self.assertFalse(hasattr(transformer, "_diffusers_hook"))

        # Resident blocks [0, 1] have NO group offloading; offloaded blocks [2, 3] DO.
        for idx in (0, 1):
            reg = getattr(transformer.blocks[idx], "_diffusers_hook", None)
            self.assertIsNone(reg.get_hook(_GROUP_OFFLOADING) if reg else None)
        for idx in (2, 3):
            hook = transformer.blocks[idx]._diffusers_hook.get_hook(_GROUP_OFFLOADING)
            self.assertIsNotNone(hook)
            self.assertIs(hook.group.onload_leader, transformer.blocks[idx])
            self.assertEqual(hook.group.modules, [transformer.blocks[idx]])
        self.assertTrue(_is_group_offload_enabled(text_encoder))

        # Exact numerical parity on BF16 forward + weight hash invariance.
        with torch.no_grad():
            actual_out = transformer(x)
        self.assertTrue(torch.equal(actual_out, expected_out))
        self.assertEqual(_digest(transformer, text_encoder, vae), before_digest)

        # Idempotent re-attach must not duplicate any hooks.
        hook_snapshot_1 = (
            _count_all_forward_hooks(transformer),
            _count_all_forward_hooks(text_encoder),
            _count_all_forward_hooks(vae),
            _count_diffusers_hooks(transformer),
            _count_diffusers_hooks(text_encoder),
        )
        with patch("lsp.offload._device_total_bytes", return_value=tight_total):
            attach_hybrid_offload(
                pipe,
                transformer,
                text_encoder=text_encoder,
                spec=spec,
                device="cpu",
                reserve_bytes=0,
            )
        hook_snapshot_2 = (
            _count_all_forward_hooks(transformer),
            _count_all_forward_hooks(text_encoder),
            _count_all_forward_hooks(vae),
            _count_diffusers_hooks(transformer),
            _count_diffusers_hooks(text_encoder),
        )
        self.assertEqual(hook_snapshot_1, hook_snapshot_2)

        # Clean detach leaves 0 dangling hooks and restores state.
        detach_offload(pipe)
        self.assertEqual(_count_all_forward_hooks(transformer), 0)
        self.assertEqual(_count_all_forward_hooks(text_encoder), 0)
        self.assertEqual(_count_all_forward_hooks(vae), 0)
        self.assertEqual(_count_diffusers_hooks(transformer), 0)
        self.assertEqual(_count_diffusers_hooks(text_encoder), 0)
        self.assertFalse(_is_group_offload_enabled(transformer))
        self.assertFalse(_is_group_offload_enabled(text_encoder))
        self.assertFalse(hasattr(pipe, "_lsp_offload_plan"))
        self.assertFalse(hasattr(pipe, "_lsp_offload_spec"))
        self.assertFalse(hasattr(pipe, "_lsp_managed_modules"))
        self.assertFalse(hasattr(transformer, "_lsp_offload_plan"))

        # Forward still produces identical output after detach.
        with torch.no_grad():
            after_detach_out = transformer(x)
        self.assertTrue(torch.equal(after_detach_out, expected_out))

    def test_wan_bf16_three_phase_lifecycle_yield_restore_reattach_and_detach(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(7)

        transformer = _SyntheticWanTransformer(num_blocks=6, dim=32)
        text_encoder = _SyntheticTextEncoder(dim=32)
        vae = _TrackedSyntheticVAE(dim=16, initial_device="cuda:0")
        pipe = SimpleNamespace(
            transformer=transformer,
            text_encoder=text_encoder,
            vae=vae,
        )
        self.assertFalse(hasattr(pipe, "audio_vae"))

        events: list[str] = []
        vae.events = events
        block_on_gpu = {id(b): False for b in transformer.blocks}
        non_block_on_gpu = {"flag": False}

        block_bytes = module_bytes(transformer.blocks[0])
        non_block_bytes = module_bytes(transformer) - 6 * block_bytes
        # Tight budget: keeps 4 of 6 blocks resident, offloads 2 blocks.
        # Combined with DEFAULT_VAE_BACKWARD_EXTRA_GIB (8 GiB), stager manages all 4 resident blocks!
        tight_total = non_block_bytes + 4 * block_bytes

        def fake_move(mod, dev, *, recurse=True):
            target = torch.device(dev)
            if id(mod) in block_on_gpu:
                block_on_gpu[id(mod)] = target.type == "cuda"
            else:
                non_block_on_gpu["flag"] = target.type == "cuda"
            return mod

        def fake_onload_blocks(stager_self, targets):
            moved = False
            for blk in targets:
                if not block_on_gpu[id(blk)]:
                    block_on_gpu[id(blk)] = True
                    moved = True
            if moved:
                events.append(f"stager.onload({len(targets)})")
            return moved

        def fake_offload(stager_self, *, backward=False):
            targets = (
                stager_self.blocks
                if backward
                else stager_self.blocks[stager_self.forward_offset :]
            )
            moved = False
            for blk in targets:
                if block_on_gpu[id(blk)]:
                    block_on_gpu[id(blk)] = False
                    moved = True
            if moved:
                events.append(f"stager.offload(backward={backward})")
            return moved

        spec = OffloadSpec(
            block_attr=None,
            phases=("text_encoder", "dit", "video_vae"),
            require_quantized=False,
        )

        with (
            patch("lsp.offload._device_total_bytes", return_value=tight_total),
            patch("lsp.offload._move_module_to_device", side_effect=fake_move),
            patch(
                "lsp.offload._ResidentBlockStager._onload_blocks",
                fake_onload_blocks,
            ),
            patch("lsp.offload._ResidentBlockStager.offload", fake_offload),
            patch(
                "lsp.offload._empty_cuda_cache",
                side_effect=lambda _d: events.append("empty_cache"),
            ),
        ):
            attach_hybrid_offload(
                pipe,
                transformer,
                text_encoder=text_encoder,
                spec=spec,
                device="cuda:0",
                reserve_bytes=0,
            )

            self.assertEqual(pipe._lsp_offload_plan["mode"], "hybrid")
            self.assertEqual(pipe._lsp_offload_plan["block_attr"], "blocks")
            self.assertEqual(pipe._lsp_offload_plan["resident_blocks"], 4)
            self.assertEqual(pipe._lsp_offload_plan["offloaded_blocks"], 2)
            self.assertIsNotNone(pipe._lsp_stager)
            self.assertEqual(len(pipe._lsp_stager.blocks), 4)
            self.assertTrue(callable(getattr(vae, "_lsp_ensure_onloaded", None)))

            # 3-phase video-only coordinator MUST reject audio_vae fail-closed!
            with self.assertRaisesRegex(ValueError, "unsupported GPU phase"):
                pipe._lsp_enter_phase("audio_vae")

            # Phase 1: text_encoder forward hook -> parks video_vae, yields all resident blocks.
            events.clear()
            pipe._lsp_enter_phase("text_encoder")
            self.assertEqual(vae.device, torch.device("cpu"))
            self.assertEqual(sum(block_on_gpu.values()), 0)
            self.assertIn("video_vae.to(cpu)", events)
            self.assertIn("empty_cache", events)

            # Phase 2: dit -> restores all 4 resident blocks to GPU while keeping video_vae parked.
            events.clear()
            pipe._lsp_enter_phase("dit")
            self.assertEqual(vae.device, torch.device("cpu"))
            self.assertEqual(sum(block_on_gpu.values()), 4)
            self.assertEqual(events, ["stager.onload(4)"])

            # Phase 3: video_vae.decode() forward pre-hook -> yields resident blocks, empties cache, onloads video_vae.
            events.clear()
            with torch.no_grad():
                vae.decode(torch.zeros(1, 16))
            self.assertEqual(vae.device, torch.device("cuda:0"))
            self.assertEqual(sum(block_on_gpu.values()), 0)
            self.assertEqual(
                events,
                [
                    "stager.offload(backward=True)",
                    "empty_cache",
                    "video_vae.to(cuda)",
                ],
            )

            # Phase 4: video_vae(backward=True) -> already yielded & on CUDA -> O(1) no-op!
            events.clear()
            ensure_vae_onloaded(vae, backward=True)
            self.assertEqual(vae.device, torch.device("cuda:0"))
            self.assertEqual(sum(block_on_gpu.values()), 0)
            self.assertEqual(events, [])

            # Phase 5: dit restore -> parks video_vae, empties cache, restores all 4 resident blocks!
            events.clear()
            pipe._lsp_enter_phase("dit")
            self.assertEqual(vae.device, torch.device("cpu"))
            self.assertEqual(sum(block_on_gpu.values()), 4)
            self.assertEqual(
                events,
                ["video_vae.to(cpu)", "empty_cache", "stager.onload(4)"],
            )

            # Also verify vae.encode() forward pre-hook triggers video_vae phase!
            events.clear()
            with torch.no_grad():
                vae.encode(torch.zeros(1, 16))
            self.assertEqual(vae.device, torch.device("cuda:0"))
            self.assertEqual(sum(block_on_gpu.values()), 0)
            self.assertEqual(
                events,
                [
                    "stager.offload(backward=True)",
                    "empty_cache",
                    "video_vae.to(cuda)",
                ],
            )

            # Return to dit, then verify direct dit -> ensure_vae_onloaded(vae, backward=True)!
            pipe._lsp_enter_phase("dit")
            self.assertEqual(sum(block_on_gpu.values()), 4)
            events.clear()
            ensure_vae_onloaded(vae, backward=True)
            self.assertEqual(vae.device, torch.device("cuda:0"))
            self.assertEqual(sum(block_on_gpu.values()), 0)
            self.assertEqual(
                events,
                [
                    "stager.offload(backward=True)",
                    "empty_cache",
                    "video_vae.to(cuda)",
                ],
            )

            # offload_stranded returns everything to CPU cleanly.
            events.clear()
            offload_stranded(pipe)
            self.assertEqual(vae.device, torch.device("cpu"))
            self.assertEqual(sum(block_on_gpu.values()), 0)

            # Idempotent re-attach leaves identical hook counts (0 duplicated hooks).
            handles_1 = len(pipe._lsp_offload_handles)
            pre_counts_1 = (
                _count_all_forward_hooks(transformer),
                _count_all_forward_hooks(text_encoder),
                _count_all_forward_hooks(vae),
            )
            attach_hybrid_offload(
                pipe,
                transformer,
                text_encoder=text_encoder,
                spec=spec,
                device="cuda:0",
                reserve_bytes=0,
            )
            self.assertEqual(len(pipe._lsp_offload_handles), handles_1)
            self.assertEqual(
                (
                    _count_all_forward_hooks(transformer),
                    _count_all_forward_hooks(text_encoder),
                    _count_all_forward_hooks(vae),
                ),
                pre_counts_1,
            )

            # Detach removes ALL hooks, clears stager cycles, and leaves 0 dangling handles.
            stager_ref = weakref.ref(pipe._lsp_stager)
            detach_offload(pipe)
            self.assertEqual(_count_all_forward_hooks(transformer), 0)
            self.assertEqual(_count_all_forward_hooks(text_encoder), 0)
            self.assertEqual(_count_all_forward_hooks(vae), 0)
            self.assertEqual(_count_diffusers_hooks(transformer), 0)
            self.assertEqual(_count_diffusers_hooks(text_encoder), 0)
            self.assertFalse(hasattr(pipe, "_lsp_enter_phase"))
            self.assertFalse(hasattr(pipe, "_lsp_park_all"))
            self.assertFalse(hasattr(pipe, "_lsp_stager"))
            self.assertFalse(hasattr(pipe, "_lsp_offload_handles"))
            self.assertFalse(hasattr(pipe, "_lsp_offload_spec"))
            self.assertFalse(hasattr(pipe, "_lsp_managed_modules"))
            self.assertFalse(hasattr(vae, "_lsp_ensure_onloaded"))
            gc.collect()
            self.assertIsNone(stager_ref())

    def test_bf16_resident_stager_zero_copy_yield_and_atomic_rollback(self):
        # Verify zero-copy CPU reference reuse and atomic per-block rollback on plain BF16 blocks.
        block_a = _BF16WanBlock(dim=16).eval().requires_grad_(False)
        block_b = _BF16WanBlock(dim=16).eval().requires_grad_(False)
        orig_a_ptr = block_a.proj1.weight.data_ptr()
        orig_b_ptr = block_b.proj1.weight.data_ptr()
        orig_b_buf = block_b.scale_shift.clone()
        before_digest = _digest(block_a, block_b)

        stager = _ResidentBlockStager(
            [block_a, block_b], onload_device="meta", offload_device="cpu"
        )
        self.assertFalse(stager.is_on_device())

        # Onload both blocks cleanly to meta, then yield back to CPU zero-copy!
        self.assertTrue(stager.onload())
        self.assertTrue(stager.is_on_device())
        self.assertEqual(block_a.proj1.weight.device.type, "meta")
        self.assertEqual(block_b.scale_shift.device.type, "meta")

        self.assertTrue(stager.offload(backward=True))
        self.assertFalse(stager.is_on_device())
        # Zero-copy proof: exact same CPU storage pointer restored without D2H copy!
        self.assertEqual(block_a.proj1.weight.data_ptr(), orig_a_ptr)
        self.assertEqual(block_b.proj1.weight.data_ptr(), orig_b_ptr)
        self.assertEqual(_digest(block_a, block_b), before_digest)

        # Simulate OOM mid-way through block_b (after block_a succeeded and block_b.proj1 moved).
        real_to = torch.Tensor.to
        meta_moves = {"count": 0}
        empty_cache_calls: list[torch.device] = []

        def fail_on_fifth_meta_move(tensor, *args, **kwargs):
            target = args[0] if args else kwargs.get("device")
            if target is not None and torch.device(target).type == "meta":
                meta_moves["count"] += 1
                # block_a uses 3 moves (proj1, proj2, scale_shift);
                # block_b.proj1 is move 4 (succeeds), block_b.proj2 is move 5 (FAILS!).
                if meta_moves["count"] == 5:
                    raise RuntimeError("simulated OOM on block_b.proj2")
            return real_to(tensor, *args, **kwargs)

        with (
            patch.object(torch.Tensor, "to", fail_on_fifth_meta_move),
            patch(
                "lsp.offload._empty_cuda_cache",
                side_effect=lambda dev: empty_cache_calls.append(dev),
            ),
            self.assertRaisesRegex(RuntimeError, "simulated OOM"),
        ):
            stager.onload()

        # Full multi-block rollback: BOTH block_a AND block_b MUST be back on CPU
        # with exact original pointers and _empty_cuda_cache called!
        self.assertEqual(len(empty_cache_calls), 1)
        for blk, orig_ptr in ((block_a, orig_a_ptr), (block_b, orig_b_ptr)):
            self.assertEqual(blk.proj1.weight.device.type, "cpu")
            self.assertEqual(blk.proj2.weight.device.type, "cpu")
            self.assertEqual(blk.scale_shift.device.type, "cpu")
            self.assertEqual(blk.proj1.weight.data_ptr(), orig_ptr)
        self.assertTrue(torch.equal(block_b.scale_shift, orig_b_buf))
        self.assertFalse(stager.is_on_device())
        # Zero stranded blocks remain on onload_device.
        self.assertFalse(stager.offload(backward=True))
        self.assertEqual(_digest(block_a, block_b), before_digest)

    def test_custom_n_phase_and_two_phase_without_text_encoder(self):
        # 1. 2-phase spec ("dit", "video_vae") without text_encoder works end-to-end
        #    and offload_stranded uses park_all() without requiring "text_encoder".
        tr2 = _SyntheticWanTransformer(num_blocks=2, dim=16)
        vae2 = _TrackedSyntheticVAE(dim=8, initial_device="cuda:0")
        pipe2 = SimpleNamespace(transformer=tr2, vae=vae2)
        spec2 = OffloadSpec(
            block_attr="blocks",
            phases=("dit", "video_vae"),
            component_attrs={"dit": "transformer", "video_vae": "vae"},
            require_quantized=False,
        )
        with (
            patch("lsp.offload._device_total_bytes", return_value=0),
            patch("lsp.offload._empty_cuda_cache"),
        ):
            attach_hybrid_offload(pipe2, tr2, spec=spec2, device="cuda:0")
            self.assertEqual(pipe2._lsp_offload_plan["mode"], "block_offload")
            with self.assertRaises(ValueError):
                pipe2._lsp_enter_phase("text_encoder")

            pipe2._lsp_enter_phase("dit")
            self.assertEqual(vae2.device, torch.device("cpu"))
            ensure_vae_onloaded(vae2, backward=True)
            self.assertEqual(vae2.device, torch.device("cuda:0"))
            offload_stranded(pipe2)
            self.assertEqual(vae2.device, torch.device("cpu"))
            detach_offload(pipe2)
            self.assertEqual(_count_all_forward_hooks(tr2), 0)
            self.assertEqual(_count_all_forward_hooks(vae2), 0)
            self.assertEqual(_count_diffusers_hooks(tr2), 0)

        # 2. Custom 4-phase I2V spec with non-default attribute names (umt5, transformer_2, clip).
        tr4 = _SyntheticWanTransformer(num_blocks=2, dim=16)
        umt5 = _SyntheticTextEncoder(dim=16)
        vae4 = _TrackedSyntheticVAE(dim=8, initial_device="cuda:0")
        clip = _TrackedComponent("image_encoder", dim=8, initial_device="cuda:0")
        events4: list[str] = []
        vae4.events = events4
        clip.events = events4
        pipe4 = SimpleNamespace(umt5=umt5, vae=vae4, clip=clip)
        spec4 = OffloadSpec(
            block_attr="blocks",
            phases=("text_encoder", "dit", "video_vae", "image_encoder"),
            component_attrs={
                "text_encoder": "umt5",
                "dit": "transformer_2",
                "video_vae": "vae",
                "image_encoder": "clip",
            },
            require_quantized=False,
        )
        with (
            patch("lsp.offload._device_total_bytes", return_value=0),
            patch(
                "lsp.offload._empty_cuda_cache",
                side_effect=lambda _d: events4.append("empty_cache"),
            ),
        ):
            attach_hybrid_offload(pipe4, tr4, spec=spec4, device="cuda:0")
            self.assertIs(pipe4.transformer_2, tr4)
            self.assertTrue(callable(getattr(clip, "_lsp_ensure_onloaded", None)))

            events4.clear()
            pipe4._lsp_enter_phase("image_encoder")
            self.assertEqual(vae4.device, torch.device("cpu"))
            self.assertEqual(clip.device, torch.device("cuda:0"))
            self.assertEqual(events4, ["video_vae.to(cpu)", "empty_cache"])

            events4.clear()
            pipe4._lsp_enter_phase("video_vae")
            self.assertEqual(clip.device, torch.device("cpu"))
            self.assertEqual(vae4.device, torch.device("cuda:0"))
            self.assertEqual(
                events4,
                ["image_encoder.to(cpu)", "empty_cache", "video_vae.to(cuda)"],
            )

            events4.clear()
            pipe4._lsp_enter_phase("dit")
            self.assertEqual(vae4.device, torch.device("cpu"))
            self.assertEqual(clip.device, torch.device("cpu"))

            detach_offload(pipe4)
            self.assertEqual(_count_all_forward_hooks(tr4), 0)
            self.assertEqual(_count_all_forward_hooks(umt5), 0)
            self.assertEqual(_count_all_forward_hooks(vae4), 0)
            self.assertEqual(_count_all_forward_hooks(clip), 0)
            self.assertEqual(_count_diffusers_hooks(tr4), 0)
            self.assertEqual(_count_diffusers_hooks(umt5), 0)
            self.assertFalse(hasattr(clip, "_lsp_ensure_onloaded"))

    def test_real_diffusers_wan_transformer_bf16_hybrid_offload_and_h3_wrappers(self):
        from diffusers import WanTransformer3DModel
        from diffusers.hooks.group_offloading import _GROUP_OFFLOADING

        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(99)

        wan_tr = (
            WanTransformer3DModel(
                patch_size=(1, 2, 2),
                num_attention_heads=2,
                attention_head_dim=16,
                in_channels=4,
                out_channels=4,
                text_dim=16,
                freq_dim=16,
                ffn_dim=32,
                num_layers=4,
                cross_attn_norm=True,
                qk_norm="rms_norm_across_heads",
            )
            .bfloat16()
            .eval()
            .requires_grad_(False)
        )
        # Auto-discovery finds WanTransformer3DModel.blocks.
        attr, blocks = _resolve_block_list(wan_tr)
        self.assertEqual(attr, "blocks")
        self.assertEqual(len(blocks), 4)

        b0 = module_bytes(wan_tr.blocks[0])
        non_block = module_bytes(wan_tr) - sum(module_bytes(b) for b in wan_tr.blocks)
        fake_total = non_block + 2 * b0 + 1

        hidden = torch.randn(1, 4, 1, 4, 4, dtype=torch.bfloat16)
        timestep = torch.tensor([500.0])
        encoder_hidden = torch.randn(1, 3, 16, dtype=torch.bfloat16)
        with torch.no_grad():
            ref = wan_tr(
                hidden_states=hidden,
                timestep=timestep,
                encoder_hidden_states=encoder_hidden,
                return_dict=False,
            )[0]

        pipe = SimpleNamespace(
            transformer=wan_tr,
            vae=_TrackedSyntheticVAE(dim=8, initial_device="cpu"),
        )
        with patch("lsp.offload._device_total_bytes", return_value=fake_total):
            attach_hybrid_offload(pipe, wan_tr, device="cpu", reserve_bytes=0)

        self.assertEqual(pipe._lsp_offload_plan["mode"], "hybrid")
        self.assertEqual(pipe._lsp_offload_plan["block_attr"], "blocks")
        self.assertEqual(pipe._lsp_offload_plan["resident_blocks"], 2)
        self.assertEqual(pipe._lsp_offload_plan["offloaded_blocks"], 2)
        self.assertIsNotNone(
            wan_tr.blocks[2]._diffusers_hook.get_hook(_GROUP_OFFLOADING)
        )
        self.assertIsNotNone(
            wan_tr.blocks[3]._diffusers_hook.get_hook(_GROUP_OFFLOADING)
        )

        with torch.no_grad():
            out = wan_tr(
                hidden_states=hidden,
                timestep=timestep,
                encoder_hidden_states=encoder_hidden,
                return_dict=False,
            )[0]
        self.assertTrue(torch.equal(out, ref))

        # Backward-compatible wrappers offload_stranded_h3 / detach_h3_offload / ensure_audio_vae_onloaded.
        called = []
        audio_stub = SimpleNamespace(
            _lsp_ensure_onloaded=lambda backward=False: called.append(backward)
        )
        ensure_audio_vae_onloaded(audio_stub)
        ensure_audio_vae_onloaded(audio_stub, backward=True)
        self.assertEqual(called, [False, True])

        offload_stranded_h3(pipe)
        detach_h3_offload(pipe)
        self.assertEqual(_count_diffusers_hooks(wan_tr), 0)
        self.assertEqual(_count_all_forward_hooks(wan_tr), 0)

    def test_attach_hybrid_offload_fail_closed_validation(self):
        tr = _SyntheticWanTransformer(num_blocks=2, dim=16)
        pipe = SimpleNamespace(transformer=tr)

        with self.assertRaises(ValueError):
            attach_hybrid_offload(None, tr, device="cpu")
        with self.assertRaises(TypeError):
            attach_hybrid_offload(pipe, SimpleNamespace(), device="cpu")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            attach_hybrid_offload(pipe, tr, spec="bad", device="cpu")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            attach_hybrid_offload(
                pipe,
                tr,
                spec=OffloadSpec(phases=("text_encoder", "video_vae")),
                device="cpu",
            )
        with self.assertRaises(TypeError):
            attach_hybrid_offload(pipe, tr, text_encoder="bad", device="cpu")  # type: ignore[arg-type]
        for bad_reserve in (-1, True, 1.5, "0"):
            with self.assertRaises(ValueError):
                attach_hybrid_offload(
                    pipe,
                    tr,
                    device="cpu",
                    reserve_bytes=bad_reserve,  # type: ignore[arg-type]
                )

    def test_wan_stream_prefetch_chain_and_full_gpu_stager_with_generic_env(self):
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

        tr = _SyntheticWanTransformer(num_blocks=4, dim=32)
        vae = _TrackedSyntheticVAE(dim=16, initial_device="cuda:0")
        pipe = SimpleNamespace(transformer=tr, vae=vae)

        block_bytes = module_bytes(tr.blocks[0])
        non_block_bytes = module_bytes(tr) - 4 * block_bytes
        # Set LSP_VRAM_HEADROOM_GIB="1.0" and total = 1 GiB + non_block + 2 * block -> hybrid 2/4!
        fake_total = _GIB + non_block_bytes + 2 * block_bytes
        clean_env = {
            k: v
            for k, v in os.environ.items()
            if k not in (VRAM_HEADROOM_ENV, VRAM_HEADROOM_ENV_GENERIC)
        }
        with (
            patch.dict(
                os.environ,
                {**clean_env, VRAM_HEADROOM_ENV_GENERIC: "1.0"},
                clear=True,
            ),
            patch("torch.cuda.is_available", return_value=True),
            patch("lsp.offload._device_total_bytes", return_value=fake_total),
            patch(
                "lsp.offload._move_module_to_device", side_effect=lambda m, *a, **kw: m
            ),
            patch(
                "lsp.offload._ResidentBlockStager._onload_blocks", return_value=False
            ),
            patch("lsp.offload._ResidentBlockStager.offload", return_value=False),
            patch("lsp.offload._empty_cuda_cache"),
            patch("diffusers.utils.torch_utils.TorchDeviceBackend", _FakeBackend),
            patch("diffusers.hooks.group_offloading.TorchDeviceBackend", _FakeBackend),
        ):
            attach_hybrid_offload(pipe, tr, device="cuda:0")

        self.assertEqual(pipe._lsp_offload_plan["mode"], "hybrid")
        self.assertEqual(pipe._lsp_offload_plan["block_attr"], "blocks")
        self.assertEqual(pipe._lsp_offload_plan["reserve_bytes"], _GIB)
        self.assertEqual(pipe._lsp_offload_plan["resident_blocks"], 2)
        self.assertEqual(pipe._lsp_offload_plan["offloaded_blocks"], 2)

        # Prefetch chain wired on Wan .blocks: block[1] prefetches block[2] -> block[3].
        h2 = tr.blocks[2]._diffusers_hook.get_hook(_GROUP_OFFLOADING)
        h3 = tr.blocks[3]._diffusers_hook.get_hook(_GROUP_OFFLOADING)
        self.assertIs(h2.next_group, h3.group)
        self.assertIsNone(h3.next_group)
        self.assertFalse(h2.group.onload_self)
        self.assertFalse(h3.group.onload_self)
        self.assertEqual(len(tr.blocks[1]._forward_pre_hooks), 1)
        self.assertEqual(len(tr.blocks[0]._forward_pre_hooks), 0)

        # Detach cleans up the prefetch hook on block[1] as well as all group hooks.
        with patch("torch.cuda.is_available", return_value=False):
            detach_offload(pipe)
        self.assertEqual(_count_all_forward_hooks(tr), 0)
        self.assertEqual(_count_diffusers_hooks(tr), 0)
        self.assertEqual(_count_all_forward_hooks(vae), 0)

        # Now test full_gpu mode WITH stager on Wan-style BF16 transformer!
        tr_full = _SyntheticWanTransformer(num_blocks=4, dim=32)
        vae_full = _TrackedSyntheticVAE(dim=16, initial_device="cuda:0")
        pipe_full = SimpleNamespace(transformer=tr_full, vae=vae_full)
        full_block_on_gpu = {id(b): False for b in tr_full.blocks}

        def fake_move_full(mod, dev, *, recurse=True):
            target = torch.device(dev)
            if id(mod) in full_block_on_gpu:
                full_block_on_gpu[id(mod)] = target.type == "cuda"
            return mod

        def fake_onload_full(stager_self, targets):
            moved = False
            for blk in targets:
                if not full_block_on_gpu[id(blk)]:
                    full_block_on_gpu[id(blk)] = True
                    moved = True
            return moved

        def fake_offload_full(stager_self, *, backward=False):
            targets = (
                stager_self.blocks
                if backward
                else stager_self.blocks[stager_self.forward_offset :]
            )
            moved = False
            for blk in targets:
                if full_block_on_gpu[id(blk)]:
                    full_block_on_gpu[id(blk)] = False
                    moved = True
            return moved

        # Total fits full transformer + vae, but NOT + 8 GiB backward extra -> full_gpu + stager!
        full_total = module_bytes(tr_full) + module_bytes(vae_full) + _GIB
        with (
            patch("lsp.offload._device_total_bytes", return_value=full_total),
            patch("lsp.offload._move_module_to_device", side_effect=fake_move_full),
            patch(
                "lsp.offload._ResidentBlockStager._onload_blocks",
                fake_onload_full,
            ),
            patch("lsp.offload._ResidentBlockStager.offload", fake_offload_full),
            patch("lsp.offload._empty_cuda_cache"),
        ):
            attach_hybrid_offload(pipe_full, tr_full, device="cuda:0", reserve_bytes=0)
            self.assertEqual(pipe_full._lsp_offload_plan["mode"], "full_gpu")
            self.assertEqual(pipe_full._lsp_offload_plan["resident_blocks"], 4)
            self.assertEqual(pipe_full._lsp_offload_plan["offloaded_blocks"], 0)
            self.assertIsNotNone(pipe_full._lsp_stager)
            self.assertEqual(len(pipe_full._lsp_stager.blocks), 4)
            self.assertEqual(_count_diffusers_hooks(tr_full), 0)

            # All 4 blocks start resident; video_vae(backward=True) yields all 4; dit restores all 4.
            self.assertEqual(sum(full_block_on_gpu.values()), 4)
            ensure_vae_onloaded(vae_full, backward=True)
            self.assertEqual(sum(full_block_on_gpu.values()), 0)
            pipe_full._lsp_enter_phase("dit")
            self.assertEqual(sum(full_block_on_gpu.values()), 4)
            detach_offload(pipe_full)
            self.assertEqual(_count_all_forward_hooks(tr_full), 0)
            self.assertEqual(_count_all_forward_hooks(vae_full), 0)

    def test_vram_backward_extra_constant_drives_stager_creation(self):
        # Verify full_gpu ALWAYS attaches a zero-copy backward stager even with large VRAM
        # headroom, while hybrid mode uses DEFAULT_VAE_BACKWARD_EXTRA_GIB as the exact threshold.
        tr = _SyntheticWanTransformer(num_blocks=4, dim=16)
        total_tr = module_bytes(tr)
        vae_bytes = 1024
        backward_extra = round(DEFAULT_VAE_BACKWARD_EXTRA_GIB * _GIB)

        # Case 1 (full_gpu, tight budget): stager created with all 4 blocks in backward_only_blocks.
        tight_budget = total_tr + vae_bytes + backward_extra - 1
        plan_tight = plan_resident_blocks(tr, total_bytes=tight_budget, reserve_bytes=0)
        self.assertEqual(plan_tight["mode"], "full_gpu")
        with (
            patch(
                "lsp.offload._move_module_to_device", side_effect=lambda m, *a, **kw: m
            ),
            patch(
                "lsp.offload._ResidentBlockStager._onload_blocks", return_value=False
            ),
        ):
            stager_tight = _apply_transformer_offload(
                tr,
                plan_tight,
                onload_device=torch.device("cuda:0"),
                vae_bytes=vae_bytes,
            )
        self.assertIsNotNone(stager_tight)
        self.assertEqual(len(stager_tight.forward_blocks), 0)
        self.assertEqual(len(stager_tight.backward_only_blocks), 4)
        self.assertEqual(len(stager_tight.blocks), 4)

        # Case 2 (full_gpu, plenty budget): STILL attaches zero-copy backward stager with zero
        # forward overhead so FP32 720p VAE backward can yield all resident DiT blocks cleanly.
        plenty_budget = total_tr + vae_bytes + backward_extra
        plan_plenty = plan_resident_blocks(
            tr, total_bytes=plenty_budget, reserve_bytes=0
        )
        self.assertEqual(plan_plenty["mode"], "full_gpu")
        with (
            patch(
                "lsp.offload._move_module_to_device", side_effect=lambda m, *a, **kw: m
            ),
            patch(
                "lsp.offload._ResidentBlockStager._onload_blocks", return_value=False
            ),
        ):
            stager_plenty = _apply_transformer_offload(
                tr,
                plan_plenty,
                onload_device=torch.device("cuda:0"),
                vae_bytes=vae_bytes,
            )
        self.assertIsNotNone(stager_plenty)
        self.assertEqual(len(stager_plenty.forward_blocks), 0)
        self.assertEqual(len(stager_plenty.backward_only_blocks), 4)
        self.assertEqual(len(stager_plenty.blocks), 4)

    def test_full_gpu_30_block_wan_yields_all_blocks_on_vae_backward_and_restores_on_dit(
        self,
    ):
        # Regression for A100-40GB Wan2.2-TI2V-5B (30 BF16 blocks, full_gpu with plenty_budget):
        # enter_phase("video_vae", backward=True) must yield ALL 30 blocks to CPU and
        # enter_phase("dit") must restore all 30 blocks to GPU.
        tr = _SyntheticWanTransformer(num_blocks=30, dim=16)
        vae = _TrackedSyntheticVAE(dim=16, initial_device="cuda:0")
        pipe = SimpleNamespace(transformer=tr, vae=vae)
        block_on_gpu = {id(b): False for b in tr.blocks}

        def fake_move(mod, dev, *, recurse=True):
            target = torch.device(dev)
            if id(mod) in block_on_gpu:
                block_on_gpu[id(mod)] = target.type == "cuda"
            return mod

        def fake_onload(stager_self, targets):
            moved = False
            for blk in targets:
                if not block_on_gpu[id(blk)]:
                    block_on_gpu[id(blk)] = True
                    moved = True
            return moved

        def fake_offload(stager_self, *, backward=False):
            targets = (
                stager_self.blocks
                if backward
                else stager_self.blocks[stager_self.forward_offset :]
            )
            moved = False
            for blk in targets:
                if block_on_gpu[id(blk)]:
                    block_on_gpu[id(blk)] = False
                    moved = True
            return moved

        # Large 40 GiB budget well above resident_bytes + vae_bytes + DEFAULT_VAE_BACKWARD_EXTRA_GIB.
        huge_total = 40 * _GIB
        with (
            patch("lsp.offload._device_total_bytes", return_value=huge_total),
            patch("lsp.offload._move_module_to_device", side_effect=fake_move),
            patch("lsp.offload._ResidentBlockStager._onload_blocks", fake_onload),
            patch("lsp.offload._ResidentBlockStager.offload", fake_offload),
            patch("lsp.offload._empty_cuda_cache"),
        ):
            attach_hybrid_offload(pipe, tr, device="cuda:0", reserve_bytes=0)
            self.assertEqual(pipe._lsp_offload_plan["mode"], "full_gpu")
            self.assertEqual(pipe._lsp_offload_plan["resident_blocks"], 30)
            self.assertIsNotNone(pipe._lsp_stager)
            self.assertEqual(len(pipe._lsp_stager.blocks), 30)
            self.assertEqual(len(pipe._lsp_stager.forward_blocks), 0)
            self.assertEqual(len(pipe._lsp_stager.backward_only_blocks), 30)
            self.assertEqual(sum(block_on_gpu.values()), 30)

            pipe._lsp_enter_phase("video_vae", backward=True)
            self.assertEqual(sum(block_on_gpu.values()), 0)
            self.assertEqual(vae.device, torch.device("cuda:0"))

            pipe._lsp_enter_phase("dit")
            self.assertEqual(sum(block_on_gpu.values()), 30)
            self.assertEqual(vae.device, torch.device("cpu"))
            detach_offload(pipe)


class RoundOneHardeningRegressionTests(unittest.TestCase):
    def _make_fake_backend(self):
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

        return _FakeBackend

    def _make_tiny_wan_vae(self):
        from diffusers import AutoencoderKLWan

        return (
            AutoencoderKLWan(
                base_dim=4,
                z_dim=4,
                dim_mult=[1, 1, 1, 1],
                num_res_blocks=1,
                attn_scales=[],
                temperal_downsample=[False, True, True],
            )
            .float()
            .eval()
            .requires_grad_(False)
        )

    def test_cuda_stream_block_offload_reattach_detach_switch_and_preserve_custom_hook(
        self,
    ):
        from diffusers.hooks.group_offloading import (
            _GROUP_OFFLOADING,
            _LAYER_EXECUTION_TRACKER,
            _LAZY_PREFETCH_GROUP_OFFLOADING,
        )
        from diffusers.hooks.hooks import HookRegistry, ModelHook

        fake_backend = self._make_fake_backend()
        tr = _SyntheticWanTransformer(num_blocks=4, dim=16)
        vae = _TrackedSyntheticVAE(dim=8, initial_device="cuda:0")
        pipe = SimpleNamespace(transformer=tr, vae=vae)
        x = torch.randn(2, 16, dtype=torch.bfloat16)
        with torch.no_grad():
            ref = tr(x)

        spec = OffloadSpec(phases=("dit", "video_vae"))

        # Register a non-offload Diffusers hook on tr that MUST survive detach_offload!
        custom_calls: list[int] = []

        class _CustomHook(ModelHook):
            def pre_forward(self, module, *args, **kwargs):
                custom_calls.append(1)
                return args, kwargs

        custom_reg = HookRegistry.check_if_exists_or_initialize(tr)
        custom_reg.register_hook(_CustomHook(), "custom_non_offload")

        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.empty_cache"),
            patch("lsp.offload._device_total_bytes", return_value=0),
            patch("lsp.offload._empty_cuda_cache"),
            patch("diffusers.utils.torch_utils.TorchDeviceBackend", fake_backend),
            patch("diffusers.hooks.group_offloading.TorchDeviceBackend", fake_backend),
        ):
            # 1. Attach CUDA use_stream=True block_offload -> installs all 3 Diffusers hook names!
            attach_hybrid_offload(pipe, tr, spec=spec, device="cuda:0")
            self.assertEqual(pipe._lsp_offload_plan["mode"], "block_offload")
            self.assertIsNotNone(
                tr._diffusers_hook.get_hook(_LAZY_PREFETCH_GROUP_OFFLOADING)
            )
            self.assertIsNotNone(
                tr.blocks[0]._diffusers_hook.get_hook(_LAYER_EXECUTION_TRACKER)
            )
            self.assertIsNotNone(
                tr.blocks[0]._diffusers_hook.get_hook(_GROUP_OFFLOADING)
            )

            # 2. Idempotent re-attach MUST NOT crash with "Hook already exists"!
            attach_hybrid_offload(pipe, tr, spec=spec, device="cuda:0")
            self.assertIsNotNone(
                tr._diffusers_hook.get_hook(_LAZY_PREFETCH_GROUP_OFFLOADING)
            )

            # 3. Detach removes all 3 offload hook names, invalidates child registry cache,
            #    preserves custom_non_offload, and tr(x) succeeds cleanly!
            with patch.object(
                tr._diffusers_hook,
                "invalidate_child_registries_cache",
                wraps=tr._diffusers_hook.invalidate_child_registries_cache,
            ) as inv_spy:
                detach_offload(pipe)
            self.assertGreaterEqual(inv_spy.call_count, 1)

            for hook_name in (
                _GROUP_OFFLOADING,
                _LAYER_EXECUTION_TRACKER,
                _LAZY_PREFETCH_GROUP_OFFLOADING,
            ):
                for sub in tr.modules():
                    reg = getattr(sub, "_diffusers_hook", None)
                    if reg is not None:
                        self.assertIsNone(reg.get_hook(hook_name))
            # Custom non-offload hook survives and fires on forward!
            self.assertIsNotNone(tr._diffusers_hook.get_hook("custom_non_offload"))
            custom_calls.clear()
            with torch.no_grad():
                out = tr(x)
            self.assertTrue(torch.equal(out, ref))
            self.assertEqual(custom_calls, [1])

            # 4. Re-attach block_offload then switch directly from block_offload -> hybrid!
            attach_hybrid_offload(pipe, tr, spec=spec, device="cuda:0")
            b0 = module_bytes(tr.blocks[0])
            non_block = module_bytes(tr) - 4 * b0
            hybrid_total = non_block + 2 * b0
            with (
                patch("lsp.offload._device_total_bytes", return_value=hybrid_total),
                patch(
                    "lsp.offload._move_module_to_device",
                    side_effect=lambda m, *a, **kw: m,
                ),
                patch(
                    "lsp.offload._ResidentBlockStager._onload_blocks",
                    return_value=False,
                ),
                patch("lsp.offload._ResidentBlockStager.offload", return_value=False),
            ):
                attach_hybrid_offload(
                    pipe, tr, spec=spec, device="cuda:0", reserve_bytes=0
                )
            self.assertEqual(pipe._lsp_offload_plan["mode"], "hybrid")
            self.assertIsNone(
                tr._diffusers_hook.get_hook(_LAZY_PREFETCH_GROUP_OFFLOADING)
            )
            self.assertIsNone(tr._diffusers_hook.get_hook(_GROUP_OFFLOADING))
            self.assertIsNone(
                getattr(tr.blocks[0], "_diffusers_hook", None)
            )  # resident block has 0 hooks
            self.assertIsNotNone(
                tr.blocks[2]._diffusers_hook.get_hook(_GROUP_OFFLOADING)
            )
            self.assertIsNone(
                tr.blocks[2]._diffusers_hook.get_hook(_LAYER_EXECUTION_TRACKER)
            )
            detach_offload(pipe)
            self.assertIsNotNone(tr._diffusers_hook.get_hook("custom_non_offload"))

    def test_onload_module_mid_transfer_oom_rolls_back_and_retries_cleanly(self):
        class _TwoParamVAE(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.w0 = torch.nn.Parameter(torch.ones(4, 4), requires_grad=False)
                self.w1 = torch.nn.Parameter(
                    torch.full((4, 4), 2.0), requires_grad=False
                )
                self.fail_next_cuda = True
                self.logical_devices = [torch.device("cpu"), torch.device("cpu")]

            @property
            def device(self):
                # Mirrors Diffusers' ModelMixin.device (returns first parameter's device!).
                return self.logical_devices[0]

            def to(self, *args, **kwargs):
                target = kwargs.get("device")
                if target is None and args and isinstance(args[0], (str, torch.device)):
                    target = args[0]
                if target is not None:
                    dev = torch.device(target)
                    if dev.type == "cuda":
                        dev = torch.device("cuda:0")
                        # Move param 0 to cuda, then simulate OOM on param 1!
                        self.logical_devices[0] = dev
                        if self.fail_next_cuda:
                            self.fail_next_cuda = False
                            raise RuntimeError("simulated VAE CUDA OOM on w1")
                        self.logical_devices[1] = dev
                    else:
                        self.logical_devices = [dev, dev]
                return self

        vae = _TwoParamVAE()
        tr = _SyntheticWanTransformer(num_blocks=2, dim=16)
        pipe = SimpleNamespace(transformer=tr, vae=vae)
        empty_caches: list[torch.device] = []

        with patch(
            "lsp.offload._empty_cuda_cache",
            side_effect=lambda dev: empty_caches.append(dev),
        ):
            _install_phase_coordinator(
                pipe,
                tr,
                spec=OffloadSpec(phases=("dit", "video_vae")),
                device="cuda:0",
            )
            with self.assertRaisesRegex(RuntimeError, "simulated VAE CUDA OOM"):
                ensure_vae_onloaded(vae, backward=True)

            # Mid-transfer OOM MUST have rolled vae back completely to CPU and emptied cache!
            self.assertEqual(vae.logical_devices, [torch.device("cpu")] * 2)
            self.assertEqual(vae.device, torch.device("cpu"))
            self.assertEqual(len(empty_caches), 1)

            # Subsequent retry MUST reload BOTH parameters to cuda:0 (not silently no-op!).
            ensure_vae_onloaded(vae, backward=True)
            self.assertEqual(vae.logical_devices, [torch.device("cuda:0")] * 2)
            self.assertEqual(vae.device, torch.device("cuda:0"))
            detach_offload(pipe)

    def test_inference_mode_device_transfers_preserve_autograd_on_autoencoder_kl_wan(
        self,
    ):
        vae = self._make_tiny_wan_vae()
        state = {"device": torch.device("cuda:0")}
        orig_cls = type(vae)

        class _ReallocatingTrackedWanVAE(orig_cls):
            @property
            def device(self):
                return state["device"]

            def to(self, *args, **kwargs):
                target = kwargs.get("device")
                if target is None and args and isinstance(args[0], (str, torch.device)):
                    target = args[0]
                if target is not None:
                    dev = torch.device(target)
                    if dev.type == "cuda" and dev.index is None:
                        dev = torch.device("cuda:0")
                    state["device"] = dev
                    # Reallocate parameter storage (exact tensor allocation behavior of CPU<->CUDA .to)
                    # so any missing inference_mode(False) guard immediately taints parameters!
                    for param in self.parameters():
                        param.data = param.data.clone()
                return self

        vae.__class__ = _ReallocatingTrackedWanVAE
        tr = _SyntheticWanTransformer(num_blocks=2, dim=16)
        pipe = SimpleNamespace(transformer=tr, vae=vae)

        block = _BF16WanBlock(dim=8).eval().requires_grad_(False)
        self.assertFalse(any(p.is_inference() for p in block.parameters()))

        with patch("lsp.offload._empty_cuda_cache"):
            _install_phase_coordinator(
                pipe,
                tr,
                spec=OffloadSpec(phases=("dit", "video_vae")),
                device="cuda:0",
            )
            # Execute phase transitions INSIDE torch.inference_mode(True) (matching runtime.py!).
            with torch.inference_mode(True):
                pipe._lsp_enter_phase("dit")
                self.assertEqual(vae.device, torch.device("cpu"))
                ensure_vae_onloaded(vae, backward=False)
                self.assertEqual(vae.device, torch.device("cuda:0"))

                # Also verify _move_module_to_device and _ResidentBlockStager under inference_mode(True).
                stager = _ResidentBlockStager(
                    [block], onload_device="meta", offload_device="cpu"
                )
                stager.onload()
                self.assertFalse(any(p.is_inference() for p in block.parameters()))
                self.assertFalse(any(b.is_inference() for b in block.buffers()))
                stager.offload(backward=True)
                self.assertFalse(any(p.is_inference() for p in block.parameters()))
                self.assertFalse(any(b.is_inference() for b in block.buffers()))
                with torch.inference_mode(False):
                    moved_block = _BF16WanBlock(dim=8).eval().requires_grad_(False)
                _move_module_to_device(moved_block, "meta")
                self.assertFalse(
                    any(p.is_inference() for p in moved_block.parameters())
                )
                self.assertFalse(any(b.is_inference() for b in moved_block.buffers()))

        # Zero parameters on AutoencoderKLWan may be tainted as inference tensors!
        self.assertFalse(any(p.is_inference() for p in vae.parameters()))

        # Real autograd backward through AutoencoderKLWan.decode MUST succeed!
        z = torch.zeros(1, 4, 2, 4, 4, requires_grad=True)
        out = vae.decode(z, return_dict=False)[0]
        (grad,) = torch.autograd.grad(out.sum(), z)
        self.assertEqual(tuple(grad.shape), tuple(z.shape))
        self.assertTrue(torch.isfinite(grad).all().item())
        detach_offload(pipe)

    def test_attach_freezes_all_parkable_modules(self):
        tr = _SyntheticWanTransformer(num_blocks=2, dim=16).train().requires_grad_(True)
        te = _SyntheticTextEncoder(dim=16).train().requires_grad_(True)
        vae = (
            _TrackedSyntheticVAE(dim=8, initial_device="cpu")
            .train()
            .requires_grad_(True)
        )
        clip = (
            _TrackedComponent("image_encoder", dim=8, initial_device="cpu")
            .train()
            .requires_grad_(True)
        )
        pipe = SimpleNamespace(transformer=tr, text_encoder=te, vae=vae, clip=clip)
        spec = OffloadSpec(
            phases=("text_encoder", "dit", "video_vae", "image_encoder"),
            component_attrs={
                "text_encoder": "text_encoder",
                "dit": "transformer",
                "video_vae": "vae",
                "image_encoder": "clip",
            },
        )
        attach_hybrid_offload(pipe, tr, text_encoder=te, spec=spec, device="cpu")
        for mod in (tr, te, vae, clip):
            self.assertFalse(mod.training)
            self.assertFalse(any(p.requires_grad for p in mod.parameters()))
        detach_offload(pipe)

    def test_parkable_pre_hook_relocates_kwargs_multi_args_and_nested_containers(self):
        observed: list[dict] = []

        class _KwargImageEncoder(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.w = torch.nn.Parameter(torch.ones(2, 2), requires_grad=False)
                self._logical = torch.device("cpu")

            @property
            def device(self):
                return self._logical

            def to(self, *args, **kwargs):
                target = kwargs.get("device") or (
                    args[0]
                    if args and isinstance(args[0], (str, torch.device))
                    else None
                )
                if target is not None:
                    self._logical = torch.device(target)
                return self

            def forward(self, tag=None, second=None, *, pixel_values=None, extra=None):
                observed.append(
                    {
                        "tag": tag,
                        "second_dev": (
                            second.device.type
                            if isinstance(second, torch.Tensor)
                            else None
                        ),
                        "pixel_dev": (
                            pixel_values.device.type
                            if isinstance(pixel_values, torch.Tensor)
                            else None
                        ),
                        "nested_list_dev": extra["nested"][0].device.type,
                        "nested_tuple_dev": extra["nested"][1][0].device.type,
                        "nested_str": extra["nested"][1][1],
                    }
                )
                return pixel_values

        clip = _KwargImageEncoder()
        tr = _SyntheticWanTransformer(num_blocks=2, dim=16)
        pipe = SimpleNamespace(transformer=tr, clip=clip)
        spec = OffloadSpec(
            phases=("dit", "image_encoder"),
            component_attrs={"dit": "transformer", "image_encoder": "clip"},
        )

        # Simulate onloaded clip living on "meta" while caller passes CPU tensors in args/kwargs/containers!
        with (
            patch("lsp.offload._empty_cuda_cache"),
            patch("lsp.offload._module_device", return_value=torch.device("meta")),
        ):
            _install_phase_coordinator(pipe, tr, spec=spec, device="cuda:0")
            out = clip(
                "keep-me",
                torch.zeros(2, 2),
                pixel_values=torch.ones(2, 2),
                extra={"nested": [torch.zeros(1), (torch.ones(1), "label")]},
            )
            self.assertEqual(clip.device.type, "cuda")
            self.assertEqual(out.device.type, "meta")
            self.assertEqual(
                observed,
                [
                    {
                        "tag": "keep-me",
                        "second_dev": "meta",
                        "pixel_dev": "meta",
                        "nested_list_dev": "meta",
                        "nested_tuple_dev": "meta",
                        "nested_str": "label",
                    }
                ],
            )
            detach_offload(pipe)

    def test_phase_module_aliasing_fails_closed_without_clobbering_existing_coordinator(
        self,
    ):
        tr = _SyntheticWanTransformer(num_blocks=2, dim=16)
        shared = _TrackedSyntheticVAE(dim=8, initial_device="cuda:0")
        other_vae = _TrackedSyntheticVAE(dim=8, initial_device="cuda:0")
        pipe = SimpleNamespace(transformer=tr, vae=other_vae, clip=shared)

        # First install a valid 2-phase coordinator.
        valid_spec = OffloadSpec(phases=("dit", "video_vae"))
        _install_phase_coordinator(pipe, tr, spec=valid_spec, device="cuda:0")
        orig_enter = pipe._lsp_enter_phase

        # Now point pipe.vae and pipe.clip to the SAME nn.Module instance!
        pipe.vae = shared
        aliased_spec = OffloadSpec(
            phases=("dit", "video_vae", "image_encoder"),
            component_attrs={
                "dit": "transformer",
                "video_vae": "vae",
                "image_encoder": "clip",
            },
        )
        with self.assertRaisesRegex(ValueError, "alias the same module"):
            _install_phase_coordinator(pipe, tr, spec=aliased_spec, device="cuda:0")
        # Existing coordinator was NOT wiped by the rejected call!
        self.assertIs(pipe._lsp_enter_phase, orig_enter)

        with self.assertRaisesRegex(ValueError, "alias the same module"):
            attach_hybrid_offload(pipe, tr, spec=aliased_spec, device="cpu")
        self.assertIs(pipe._lsp_enter_phase, orig_enter)
        detach_offload(pipe)

    def test_uncoordinated_text_encoder_reattach_orphan_cleanup_and_mid_attach_rollback(
        self,
    ):
        from diffusers.hooks.group_offloading import _is_group_offload_enabled

        # 1. Passing text_encoder when "text_encoder" is absent from spec.phases fails closed.
        tr1 = _SyntheticWanTransformer(num_blocks=2, dim=16)
        umt5 = _SyntheticTextEncoder(dim=16)
        vae = _TrackedSyntheticVAE(dim=8, initial_device="cuda:0")
        pipe = SimpleNamespace(transformer=tr1, text_encoder=umt5, vae=vae)
        spec2 = OffloadSpec(phases=("dit", "video_vae"))
        with self.assertRaisesRegex(ValueError, "text_encoder"):
            attach_hybrid_offload(
                pipe, tr1, text_encoder=umt5, spec=spec2, device="cpu"
            )

        # 2. Re-attach replacing tr1 -> tr2 and dropping umt5 cleans ALL hooks on tr1 and umt5!
        spec3 = OffloadSpec(phases=("text_encoder", "dit", "video_vae"))
        with (
            patch("lsp.offload._device_total_bytes", return_value=0),
            patch("lsp.offload._empty_cuda_cache"),
        ):
            attach_hybrid_offload(
                pipe, tr1, text_encoder=umt5, spec=spec3, device="cuda:0"
            )
            self.assertGreater(_count_all_forward_hooks(tr1), 0)
            self.assertTrue(_is_group_offload_enabled(tr1))
            self.assertTrue(_is_group_offload_enabled(umt5))

            # Re-attach with reused umt5 on same device STILL calls _offload_module_groups([umt5]).
            offloaded_roots: list[int] = []
            real_offload_groups = __import__(
                "lsp.offload", fromlist=["_offload_module_groups"]
            )._offload_module_groups

            def spy_offload_groups(mods):
                offloaded_roots.extend(id(m) for m in mods)
                return real_offload_groups(mods)

            with patch(
                "lsp.offload._offload_module_groups", side_effect=spy_offload_groups
            ):
                attach_hybrid_offload(
                    pipe, tr1, text_encoder=umt5, spec=spec3, device="cuda:0"
                )
            self.assertIn(id(umt5), offloaded_roots)
            self.assertTrue(_is_group_offload_enabled(umt5))

            # Now replace tr1 with tr2 AND drop umt5 (2-phase spec).
            tr2 = _SyntheticWanTransformer(num_blocks=2, dim=16)
            attach_hybrid_offload(pipe, tr2, spec=spec2, device="cuda:0")
            self.assertIs(pipe.transformer, tr2)
            # Old tr1 and dropped umt5 have ZERO dangling hooks or metadata!
            self.assertEqual(_count_all_forward_hooks(tr1), 0)
            self.assertEqual(_count_diffusers_hooks(tr1), 0)
            self.assertFalse(hasattr(tr1, "_lsp_offload_plan"))
            self.assertEqual(_count_all_forward_hooks(umt5), 0)
            self.assertEqual(_count_diffusers_hooks(umt5), 0)
            self.assertFalse(_is_group_offload_enabled(umt5))
            detach_offload(pipe)

        # 3. Mid-attach failure rolls back newly installed hooks, stager, plans, and empties cache!
        tr3 = _SyntheticWanTransformer(num_blocks=4, dim=16)
        te3 = _SyntheticTextEncoder(dim=16)
        vae3 = _TrackedSyntheticVAE(dim=8, initial_device="cuda:0")
        pipe3 = SimpleNamespace(transformer=tr3, text_encoder=te3, vae=vae3)
        b0 = module_bytes(tr3.blocks[0])
        non_block = module_bytes(tr3) - 4 * b0
        empty_caches: list[torch.device] = []
        with (
            patch("lsp.offload._device_total_bytes", return_value=non_block + 2 * b0),
            patch(
                "lsp.offload._move_module_to_device", side_effect=lambda m, *a, **kw: m
            ),
            patch(
                "lsp.offload._ResidentBlockStager._onload_blocks", return_value=False
            ),
            patch("lsp.offload._ResidentBlockStager.offload", return_value=False),
            patch(
                "lsp.offload._empty_cuda_cache",
                side_effect=lambda dev: empty_caches.append(dev),
            ),
            patch(
                "diffusers.hooks.apply_group_offloading",
                side_effect=RuntimeError("simulated mid-attach text_encoder failure"),
            ),
            self.assertRaisesRegex(RuntimeError, "simulated mid-attach"),
        ):
            attach_hybrid_offload(
                pipe3,
                tr3,
                text_encoder=te3,
                spec=spec3,
                device="cuda:0",
                reserve_bytes=0,
            )
        self.assertGreaterEqual(len(empty_caches), 1)
        self.assertEqual(_count_all_forward_hooks(tr3), 0)
        self.assertEqual(_count_diffusers_hooks(tr3), 0)
        self.assertEqual(_count_all_forward_hooks(te3), 0)
        self.assertEqual(_count_diffusers_hooks(te3), 0)
        self.assertEqual(_count_all_forward_hooks(vae3), 0)
        self.assertFalse(hasattr(pipe3, "_lsp_enter_phase"))
        self.assertFalse(hasattr(pipe3, "_lsp_stager"))
        self.assertFalse(hasattr(pipe3, "_lsp_offload_handles"))
        self.assertFalse(hasattr(pipe3, "_lsp_offload_plan"))
        self.assertFalse(hasattr(pipe3, "_lsp_offload_spec"))
        self.assertFalse(hasattr(tr3, "_lsp_offload_plan"))
        self.assertFalse(hasattr(vae3, "_lsp_ensure_onloaded"))

    def test_weights_sha256_invariance_on_real_wan_and_wrapper_subclass_stager_rollback(
        self,
    ):
        from diffusers import WanTransformer3DModel

        from lsp.runtime import weights

        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(123)

        # 1. Real WanTransformer3DModel + AutoencoderKLWan weights() SHA-256 invariance
        #    across attach, forward, dit <-> video_vae(backward=True) cycles, offload_stranded, detach.
        wan_tr = (
            WanTransformer3DModel(
                patch_size=(1, 2, 2),
                num_attention_heads=2,
                attention_head_dim=16,
                in_channels=4,
                out_channels=4,
                text_dim=16,
                freq_dim=16,
                ffn_dim=32,
                num_layers=4,
                cross_attn_norm=True,
                qk_norm="rms_norm_across_heads",
            )
            .bfloat16()
            .eval()
            .requires_grad_(False)
        )
        wan_vae = self._make_tiny_wan_vae()
        pipe = SimpleNamespace(
            transformer=wan_tr,
            vae=wan_vae,
            components={"transformer": wan_tr, "vae": wan_vae},
        )
        initial_digest = weights(pipe)

        b0 = module_bytes(wan_tr.blocks[0])
        non_block = module_bytes(wan_tr) - sum(module_bytes(b) for b in wan_tr.blocks)
        fake_total = non_block + 2 * b0 + 1

        hidden = torch.randn(1, 4, 1, 4, 4, dtype=torch.bfloat16)
        timestep = torch.tensor([500.0])
        encoder_hidden = torch.randn(1, 3, 16, dtype=torch.bfloat16)

        with patch("lsp.offload._device_total_bytes", return_value=fake_total):
            attach_hybrid_offload(pipe, wan_tr, device="cpu", reserve_bytes=0)
        self.assertEqual(weights(pipe), initial_digest)

        with torch.no_grad():
            wan_tr(
                hidden_states=hidden,
                timestep=timestep,
                encoder_hidden_states=encoder_hidden,
                return_dict=False,
            )
        self.assertEqual(weights(pipe), initial_digest)

        # Simulate GPU stager onload/offload cycle on Wan blocks and verify exact digest preservation.
        stager = _ResidentBlockStager(
            list(wan_tr.blocks[:2]), onload_device="meta", offload_device="cpu"
        )
        stager.onload()
        stager.offload(backward=True)
        self.assertEqual(weights(pipe), initial_digest)

        offload_stranded(pipe)
        self.assertEqual(weights(pipe), initial_digest)
        detach_offload(pipe)
        self.assertEqual(weights(pipe), initial_digest)

        # 2. _ResidentBlockStager zero-copy yield & full multi-block rollback on Int8Tensor-style wrapper!
        class _MiniInt8Wrapper(torch.Tensor):
            @staticmethod
            def __new__(cls, qdata, scale):
                return torch.Tensor._make_wrapper_subclass(
                    cls,
                    qdata.shape,
                    dtype=scale.dtype,
                    device=qdata.device,
                    requires_grad=False,
                )

            def __init__(self, qdata, scale):
                self.qdata = qdata
                self.scale = scale

            def __tensor_flatten__(self):
                return ["qdata", "scale"], {}

            @classmethod
            def __tensor_unflatten__(cls, inner, ctx, outer_size, outer_stride):
                return cls(inner["qdata"], inner["scale"])

            @classmethod
            def __torch_dispatch__(cls, func, types_, args=(), kwargs=None):
                kwargs = kwargs or {}
                if func is torch.ops.aten.detach.default:
                    return cls(args[0].qdata.detach(), args[0].scale.detach())
                if func is torch.ops.aten._to_copy.default:
                    dev = kwargs.get("device", args[0].device)
                    return cls(
                        args[0].qdata.to(device=dev), args[0].scale.to(device=dev)
                    )
                raise NotImplementedError(func)

        class _QuantBlock(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.w = torch.nn.Parameter(
                    _MiniInt8Wrapper(
                        torch.randint(-127, 127, (8, 8), dtype=torch.int8),
                        torch.ones((8, 1), dtype=torch.bfloat16),
                    ),
                    requires_grad=False,
                )

        qb0, qb1 = _QuantBlock(), _QuantBlock()
        q0_ptr, s0_ptr = qb0.w.qdata.data_ptr(), qb0.w.scale.data_ptr()
        q1_ptr, s1_ptr = qb1.w.qdata.data_ptr(), qb1.w.scale.data_ptr()
        before_q_digest = _digest(qb0, qb1)

        q_stager = _ResidentBlockStager(
            [qb0, qb1], onload_device="meta", offload_device="cpu"
        )
        self.assertTrue(q_stager.onload())
        self.assertEqual(qb0.w.qdata.device.type, "meta")
        self.assertEqual(qb1.w.scale.device.type, "meta")
        self.assertTrue(q_stager.offload(backward=True))
        self.assertEqual(qb0.w.qdata.data_ptr(), q0_ptr)
        self.assertEqual(qb0.w.scale.data_ptr(), s0_ptr)
        self.assertEqual(qb1.w.qdata.data_ptr(), q1_ptr)
        self.assertEqual(qb1.w.scale.data_ptr(), s1_ptr)
        self.assertEqual(_digest(qb0, qb1), before_q_digest)

        # Fail on qb1.w.scale move (move #4 to meta) -> BOTH qb0 and qb1 roll back zero-copy!
        real_to = torch.Tensor.to
        moves = {"n": 0}

        def fail_on_fourth(tensor, *args, **kwargs):
            target = args[0] if args else kwargs.get("device")
            if target is not None and torch.device(target).type == "meta":
                moves["n"] += 1
                if moves["n"] == 4:
                    raise RuntimeError("simulated INT8 OOM on qb1.scale")
            return real_to(tensor, *args, **kwargs)

        with (
            patch.object(torch.Tensor, "to", fail_on_fourth),
            self.assertRaisesRegex(RuntimeError, "simulated INT8 OOM"),
        ):
            q_stager.onload()

        self.assertEqual(qb0.w.qdata.device.type, "cpu")
        self.assertEqual(qb0.w.scale.device.type, "cpu")
        self.assertEqual(qb1.w.qdata.device.type, "cpu")
        self.assertEqual(qb1.w.scale.device.type, "cpu")
        self.assertEqual(qb0.w.qdata.data_ptr(), q0_ptr)
        self.assertEqual(qb1.w.qdata.data_ptr(), q1_ptr)
        self.assertEqual(_digest(qb0, qb1), before_q_digest)

    def test_detach_offload_moves_remaining_accelerator_tensors_to_cpu(self):
        tr = _SyntheticWanTransformer(num_blocks=2, dim=16)
        pipe = SimpleNamespace(transformer=tr, _lsp_managed_modules=(tr,))
        moved: list[tuple[int, torch.device]] = []

        with (
            patch("lsp.offload._has_accelerator_tensors", return_value=True),
            patch(
                "lsp.offload._move_module_to_device",
                side_effect=lambda mod, dev, **kw: moved.append((id(mod), dev)) or mod,
            ),
        ):
            detach_offload(pipe)
        self.assertEqual(moved, [(id(tr), torch.device("cpu"))])


if __name__ == "__main__":
    unittest.main()
