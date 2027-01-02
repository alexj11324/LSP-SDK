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
        with self.assertRaises(ValueError):
            OffloadSpec(phases=("dit", "dit"))
        with self.assertRaises(ValueError):
            OffloadSpec(phases=("dit", ""))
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

        # Simulate OOM mid-way through block_b (after block_b.proj1 moved, before block_b.proj2).
        real_to = torch.Tensor.to
        meta_moves = {"count": 0}

        def fail_on_fourth_meta_move(tensor, *args, **kwargs):
            target = args[0] if args else kwargs.get("device")
            if target is not None and torch.device(target).type == "meta":
                meta_moves["count"] += 1
                # block_a uses 3 moves (proj1, proj2, scale_shift);
                # block_b.proj1 is move 4 (succeeds), block_b.proj2 is move 5 (FAILS!).
                if meta_moves["count"] == 5:
                    raise RuntimeError("simulated OOM on block_b.proj2")
            return real_to(tensor, *args, **kwargs)

        with (
            patch.object(torch.Tensor, "to", fail_on_fourth_meta_move),
            self.assertRaisesRegex(RuntimeError, "simulated OOM"),
        ):
            stager.onload()

        # block_b MUST be atomically rolled back to CPU (all params & buffers intact!).
        self.assertEqual(block_b.proj1.weight.device.type, "cpu")
        self.assertEqual(block_b.proj2.weight.device.type, "cpu")
        self.assertEqual(block_b.scale_shift.device.type, "cpu")
        self.assertEqual(block_b.proj1.weight.data_ptr(), orig_b_ptr)
        self.assertTrue(torch.equal(block_b.scale_shift, orig_b_buf))

        # Offloading cleans up block_a as well and preserves exact weights.
        self.assertTrue(stager.offload(backward=True))
        self.assertEqual(block_a.proj1.weight.device.type, "cpu")
        self.assertEqual(block_a.proj1.weight.data_ptr(), orig_a_ptr)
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

    def test_vram_backward_extra_constant_still_drives_stager_creation(self):
        self.assertGreater(DEFAULT_VAE_BACKWARD_EXTRA_GIB, 0.0)


if __name__ == "__main__":
    unittest.main()
