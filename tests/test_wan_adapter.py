"""Comprehensive offline tests for Wan 2.2 TI2V-5B / Wan 2.1 adapters and unified attention."""

from __future__ import annotations

import hashlib
import math
import tempfile
import unittest
from contextlib import contextmanager, nullcontext
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

HAS_WAN = all(find_spec(name) for name in ("torch", "diffusers", "transformers"))

if HAS_WAN:
    import torch
    from diffusers import (
        AutoencoderKLWan,
        UniPCMultistepScheduler,
        WanPipeline,
        WanTransformer3DModel,
    )
    from PIL import Image

    import lsp.adapters.wan as wan_mod
    import lsp.attention as unified_attention
    import lsp.memory as lsp_memory
    from lsp.adapters.wan import (
        WAN21_OFFLOAD_SPEC,
        WAN22_KEY,
        WAN22_LICENSE,
        WAN22_OFFLOAD_SPEC,
        WAN22_REPO,
        WAN22_REVISION,
        WAN22_TI2V_CODEC,
        WAN22_TI2V_MODEL,
        WanAttentionAdapter,
        WanDenoiserAdapter,
        WanPipelineAdapter,
        WanSchedulePlan,
        WanSteerAttnProcessor,
        decode_wan,
        encode_wan,
        fork_wan_checkpoint,
        get_wan_attention_adapter,
        get_wan_denoiser_adapter,
        is_wan22,
        load_wan_pipeline,
        pause_wan,
        register_wan_models,
        resume_wan,
        wan22_model,
        wan_complete_holes,
        wan_flow_mix,
        wan_flow_x0,
        wan_scheduled_context,
    )
    from lsp.contracts import MODELS, Capability, Inputs, Model, Request
    from lsp.dataset import (
        ObservationBundle,
        export_jsonl,
        extract_repair_samples,
        load_jsonl,
        to_sft_messages,
    )
    from lsp.h3_attention import (
        AttentionEvent,
        H3AttentionAdapter,
        get_h3_attention_adapter,
    )
    from lsp.iteration import Attempt, Evaluation, Iteration
    from lsp.offload import (
        attach_hybrid_offload,
        detach_offload,
        hash_parameter,
        plan_resident_blocks,
    )
    from lsp.scene import Sample
    from lsp.specs import (
        AttentionAdapter,
        AttentionCapabilities,
        CodecSpec,
        DenoiserHookAdapter,
        ModelRegistration,
        PixelNormSpec,
        PreparedStep,
        get_attention_adapter,
        get_codec,
        get_denoiser_adapter,
        get_registration,
        is_registered_model,
        register_model,
        unregister_model,
    )
    from lsp.support import capabilities, preflight

    def _weights_digest(*modules: torch.nn.Module) -> str:
        digest = hashlib.sha256()
        for mod in modules:
            for name, param in mod.named_parameters():
                digest.update(f"{name}:{param.shape}:{param.dtype}".encode())
                hash_parameter(digest, param)
        return digest.hexdigest()

    class _TinyWordTokenizer:
        """Deterministic whitespace tokenizer with exact offset mappings and EOS token."""

        def __init__(self, vocab_words: tuple[str, ...]) -> None:
            self.pad_token_id = 0
            self.eos_token_id = 1
            self.unk_token_id = 2
            self._word_to_id = {w: i + 3 for i, w in enumerate(vocab_words)}
            self.vocab_size = len(self._word_to_id) + 3

        def __call__(
            self,
            text,
            *,
            padding=False,
            max_length: int | None = None,
            truncation: bool = False,
            add_special_tokens: bool = True,
            return_attention_mask: bool = False,
            return_offsets_mapping: bool = False,
            return_tensors: str | None = None,
        ):
            batch = isinstance(text, list)
            texts = text if batch else [text]
            all_ids: list[list[int]] = []
            all_masks: list[list[int]] = []
            all_offsets: list[list[tuple[int, int]]] = []
            for s in texts:
                ids: list[int] = []
                offsets: list[tuple[int, int]] = []
                i = 0
                n = len(s)
                while i < n:
                    while i < n and s[i].isspace():
                        i += 1
                    if i >= n:
                        break
                    j = i
                    while j < n and not s[j].isspace():
                        j += 1
                    word = s[i:j]
                    ids.append(self._word_to_id.get(word, self.unk_token_id))
                    offsets.append((i, j))
                    i = j
                if add_special_tokens:
                    ids.append(self.eos_token_id)
                    offsets.append((0, 0))
                if truncation and max_length is not None and len(ids) > max_length:
                    ids = ids[:max_length]
                    offsets = offsets[:max_length]
                mask = [1] * len(ids)
                if padding == "max_length" and max_length is not None:
                    pad_n = max(0, max_length - len(ids))
                    ids = ids + [self.pad_token_id] * pad_n
                    mask = mask + [0] * pad_n
                    offsets = offsets + [(0, 0)] * pad_n
                all_ids.append(ids)
                all_masks.append(mask)
                all_offsets.append(offsets)

            if return_tensors == "pt":
                out_ids = torch.tensor(all_ids, dtype=torch.long)
                out_mask = torch.tensor(all_masks, dtype=torch.long)
                return SimpleNamespace(
                    input_ids=out_ids,
                    attention_mask=out_mask,
                    offset_mapping=all_offsets if return_offsets_mapping else None,
                )
            res = {
                "input_ids": all_ids if batch else all_ids[0],
            }
            if return_attention_mask:
                res["attention_mask"] = all_masks if batch else all_masks[0]
            if return_offsets_mapping:
                res["offset_mapping"] = all_offsets if batch else all_offsets[0]
            return res

    class _TinyUMT5Encoder(torch.nn.Module):
        """Minimal frozen UMT5-compatible text encoder returning ``last_hidden_state``."""

        def __init__(self, vocab_size: int = 32, text_dim: int = 16) -> None:
            super().__init__()
            self.embed = torch.nn.Embedding(vocab_size, text_dim)
            self.proj = torch.nn.Linear(text_dim, text_dim, bias=False)
            self.norm = torch.nn.LayerNorm(text_dim)

        @property
        def device(self) -> torch.device:
            return self.proj.weight.device

        @property
        def dtype(self) -> torch.dtype:
            return self.proj.weight.dtype

        def forward(self, input_ids: torch.Tensor, attention_mask=None):
            h = self.norm(self.proj(self.embed(input_ids)))
            return SimpleNamespace(last_hidden_state=h)

    def _tiny_wan22_transformer(
        *,
        num_layers: int = 2,
        heads: int = 2,
        head_dim: int = 8,
        in_channels: int = 48,
        text_dim: int = 16,
        dtype: torch.dtype = torch.float32,
    ) -> WanTransformer3DModel:
        model = WanTransformer3DModel(
            num_attention_heads=heads,
            attention_head_dim=head_dim,
            in_channels=in_channels,
            out_channels=in_channels,
            text_dim=text_dim,
            freq_dim=8,
            ffn_dim=heads * head_dim * 2,
            num_layers=num_layers,
            patch_size=(1, 2, 2),
            qk_norm="rms_norm_across_heads",
            cross_attn_norm=True,
        )
        if dtype != torch.float32:
            model = model.to(dtype=dtype)
        return model.eval().requires_grad_(False)

    def _tiny_wan22_vae(*, z_dim: int = 48) -> AutoencoderKLWan:
        means = [round(-0.4 + 0.02 * i, 4) for i in range(z_dim)]
        stds = [round(1.1 + 0.03 * i, 4) for i in range(z_dim)]
        return (
            AutoencoderKLWan(
                base_dim=8,
                z_dim=z_dim,
                dim_mult=[1, 2, 2, 2],
                num_res_blocks=1,
                temperal_downsample=[False, True, True],
                latents_mean=means,
                latents_std=stds,
                in_channels=12,
                out_channels=12,
                patch_size=2,
                scale_factor_spatial=16,
                scale_factor_temporal=4,
            )
            .eval()
            .requires_grad_(False)
        )

    def _tiny_wan21_vae(*, z_dim: int = 16) -> AutoencoderKLWan:
        means = [round(-0.3 + 0.04 * i, 4) for i in range(z_dim)]
        stds = [round(1.2 + 0.05 * i, 4) for i in range(z_dim)]
        return (
            AutoencoderKLWan(
                base_dim=8,
                z_dim=z_dim,
                dim_mult=[1, 2, 2, 2],
                num_res_blocks=1,
                temperal_downsample=[False, True, True],
                latents_mean=means,
                latents_std=stds,
                in_channels=3,
                out_channels=3,
                patch_size=None,
                scale_factor_spatial=8,
                scale_factor_temporal=4,
            )
            .eval()
            .requires_grad_(False)
        )

    def _tiny_wan_scheduler() -> UniPCMultistepScheduler:
        return UniPCMultistepScheduler(
            prediction_type="flow_prediction",
            use_flow_sigmas=True,
            flow_shift=5.0,
            predict_x0=True,
            solver_order=2,
            solver_type="bh2",
            timestep_spacing="linspace",
        )

    def _make_wan22_pipe(
        *,
        num_layers: int = 2,
        in_channels: int = 48,
        text_dim: int = 16,
        expand_timesteps: bool = True,
        with_vae: bool = False,
        dtype: torch.dtype = torch.float32,
    ) -> WanPipeline:
        vocab = (
            "a",
            "red",
            "lantern",
            "glows",
            "over",
            "calm",
            "water",
            "blurry",
            "dark",
            "blue",
            "car",
        )
        tokenizer = _TinyWordTokenizer(vocab)
        text_encoder = (
            _TinyUMT5Encoder(tokenizer.vocab_size, text_dim)
            .eval()
            .requires_grad_(False)
        )
        transformer = _tiny_wan22_transformer(
            num_layers=num_layers,
            in_channels=in_channels,
            text_dim=text_dim,
            dtype=dtype,
        )
        vae = _tiny_wan22_vae(z_dim=in_channels) if with_vae else None
        pipe = WanPipeline(
            tokenizer=tokenizer,
            text_encoder=text_encoder,
            vae=vae,
            transformer=transformer,
            scheduler=_tiny_wan_scheduler(),
            expand_timesteps=expand_timesteps,
        )
        pipe.set_progress_bar_config(disable=True)
        return pipe

    class _TrackedWanVAE(torch.nn.Module):
        """Wraps a real tiny ``AutoencoderKLWan`` to track CPU/CUDA phase transitions offline."""

        def __init__(
            self, inner: AutoencoderKLWan, initial_device: str = "cuda:0"
        ) -> None:
            super().__init__()
            self.inner = inner
            self.encoder = inner.encoder
            self.quant_conv = inner.quant_conv
            self.post_quant_conv = inner.post_quant_conv
            self.decoder = inner.decoder
            self.config = inner.config
            self._logical_device = torch.device(initial_device)
            self.moves: list[torch.device] = []
            self.events: list[str] = []

        @property
        def device(self) -> torch.device:
            return self._logical_device

        @property
        def dtype(self) -> torch.dtype:
            return torch.float32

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
                self.events.append(f"video_vae.to({dev.type})")
            return self

        def encode(self, x: torch.Tensor):
            return self.inner.encode(x)

        def decode(self, z: torch.Tensor, return_dict: bool = True):
            return self.inner.decode(z, return_dict=return_dict)


@unittest.skipUnless(HAS_WAN, "requires torch, diffusers, and transformers")
class WanRegistrationAndContractsTests(unittest.TestCase):
    def setUp(self) -> None:
        self._had_wan22 = WAN22_KEY in MODELS

    def tearDown(self) -> None:
        if not self._had_wan22 and WAN22_KEY in MODELS:
            unregister_model(WAN22_KEY)

    def test_register_wan_models_idempotent_and_specs(self) -> None:
        keys1 = register_wan_models()
        keys2 = register_wan_models(include_wan22=True)
        self.assertEqual(keys1, (WAN22_KEY,))
        self.assertEqual(keys2, (WAN22_KEY,))
        self.assertEqual(register_wan_models(include_wan22=False), ())

        reg = get_registration(WAN22_KEY)
        codec = get_codec(WAN22_KEY)
        self.assertEqual(reg.model, WAN22_TI2V_MODEL)
        self.assertEqual(reg.model.id, WAN22_REPO)
        self.assertEqual(reg.model.revision, WAN22_REVISION)
        self.assertEqual(reg.model.license, WAN22_LICENSE)
        self.assertEqual(reg.model.frames, 49)
        self.assertEqual(reg.min_acceptance_steps, 20)
        self.assertEqual(reg.offload_block_attr, "blocks")
        self.assertEqual(reg.offload_phases, ("text_encoder", "dit", "video_vae"))
        self.assertEqual(codec, WAN22_TI2V_CODEC)
        self.assertEqual(codec.fps, 24)
        self.assertEqual(codec.latent_channels, 48)
        self.assertEqual(codec.spatial_compression, 16)
        self.assertEqual(codec.temporal_compression, 4)
        self.assertEqual(codec.patch_size, (1, 2, 2))
        self.assertEqual(codec.velocity_direction, "noise")
        self.assertIsNone(codec.audio)
        self.assertTrue(is_registered_model(WAN22_TI2V_MODEL))
        self.assertTrue(is_wan22(WAN22_TI2V_MODEL))
        self.assertFalse(is_wan22(MODELS["wan"]))

    def test_frame_grid_and_resolutions_validation(self) -> None:
        register_wan_models()
        codec = get_codec(WAN22_KEY)

        # 4k+1 frames in [17, 121]
        self.assertEqual(codec.video_latents(17), 5)
        self.assertEqual(codec.video_latents(49), 13)
        self.assertEqual(codec.video_latents(81), 21)
        self.assertEqual(codec.video_latents(121), 31)
        for bad in (13, 16, 18, 48, 50, 122, 125, True, False):
            self.assertFalse(codec.is_valid_frames(bad), f"expected {bad!r} invalid")

        # Exact grid shapes for 49f
        self.assertEqual(WAN22_TI2V_MODEL.grid_shape((1280, 704)), (1, 48, 13, 44, 80))
        self.assertEqual(WAN22_TI2V_MODEL.grid_shape((832, 480)), (1, 48, 13, 30, 52))
        self.assertEqual(WAN22_TI2V_MODEL.grid_shape((384, 256)), (1, 48, 13, 16, 24))
        self.assertEqual(
            wan22_model(frames=81, exact=True).grid_shape((1280, 704)),
            (1, 48, 21, 44, 80),
        )
        self.assertEqual(
            wan22_model(frames=121, exact=True).grid_shape((1280, 704)),
            (1, 48, 31, 44, 80),
        )

        # 816x480 has 816 / 16 = 51 (odd patch grid for 2x2 patches) -> must fail closed!
        with self.assertRaisesRegex(ValueError, "unsupported model resolution"):
            WAN22_TI2V_MODEL.grid_shape((816, 480))
        with self.assertRaisesRegex(ValueError, "divisible by patch_size"):
            CodecSpec(
                name="bad-odd-patch",
                fps=24,
                latent_channels=48,
                spatial_compression=16,
                temporal_compression=4,
                patch_size=(1, 2, 2),
                min_frames=17,
                max_frames=121,
                default_frames=49,
                variable_duration=True,
                supported_resolutions=((816, 480),),
                native_resolution=(816, 480),
                pixel_norm=PixelNormSpec(kind="minus_one_to_one"),
            )

    def test_capabilities_and_preflight_keyframes_audio_and_steps(self) -> None:
        register_wan_models()
        caps = capabilities(WAN22_KEY, backend="local")
        self.assertFalse(caps["audio"])
        self.assertFalse(caps["audio_hooks"])
        self.assertEqual(caps["keyframes"], ["first_frame"])
        self.assertEqual(caps["resolutions"], ["384x256", "832x480", "1280x704"])
        self.assertTrue(caps["variable_duration"])

        cap_smoke = Capability(
            schema_id="lsp.capability/v1",
            id="wan22-smoke",
            version="0.1.0",
            sdk="0.1.0",
            model=WAN22_TI2V_MODEL,
            steps=10,
            program={"op": "renoise", "start": 0, "stop": 10, "strength": 0.5},
        )
        req_smoke = Request(
            capability=cap_smoke,
            inputs=Inputs(
                prompt="A red lantern glows over calm water",
                target_region=(0.2, 0.2, 0.8, 0.8),
                resolution="832x480",
            ),
            seed=42,
            max_inference_steps=20,
        )
        smoke_plan = preflight(req_smoke, first_frame=True)
        self.assertEqual(smoke_plan["workflow"], "fl2v")
        self.assertEqual(smoke_plan["keyframes"], ["first_frame"])
        self.assertFalse(smoke_plan["audio"])
        self.assertEqual(smoke_plan["quality_tier"], "smoke")
        self.assertTrue(any("20" in w for w in smoke_plan["quality_warnings"]))

        # Reject last_frame and audio=True
        with self.assertRaisesRegex(ValueError, "last_frame"):
            preflight(req_smoke, last_frame=True)
        with self.assertRaisesRegex(ValueError, "audio"):
            preflight(req_smoke, audio=True)

        # Native acceptance resolution (1280x704) + steps >= 20 -> acceptance tier
        cap_acc = Capability.model_validate(
            cap_smoke.model_dump()
            | {
                "steps": 20,
                "program": {"op": "renoise", "start": 0, "stop": 20, "strength": 0.5},
            }
        )
        req_acc = Request(
            capability=cap_acc,
            inputs=Inputs(
                prompt="A red lantern glows over calm water",
                target_region=(0.2, 0.2, 0.8, 0.8),
                resolution="1280x704",
            ),
            seed=42,
            max_inference_steps=25,
        )
        acc_plan = preflight(req_acc)
        self.assertEqual(acc_plan["quality_tier"], "acceptance")
        self.assertEqual(acc_plan["quality_warnings"], [])

    def test_protocol_conformance_and_pipeline_adapter_validation(self) -> None:
        register_wan_models()
        denoiser = get_denoiser_adapter(WAN22_KEY)
        attn = get_attention_adapter(WAN22_KEY)
        self.assertIsInstance(denoiser, DenoiserHookAdapter)
        self.assertIsInstance(denoiser, WanDenoiserAdapter)
        self.assertIsInstance(attn, AttentionAdapter)
        self.assertIsInstance(attn, WanAttentionAdapter)
        self.assertIsInstance(get_h3_attention_adapter(), AttentionAdapter)
        self.assertIsInstance(get_h3_attention_adapter(), H3AttentionAdapter)

        img = Image.new("RGB", (64, 64), (180, 40, 20))
        adapter = WanPipelineAdapter(WAN22_TI2V_MODEL, first_frame=img, offload=False)
        self.assertIn("first_frame", adapter.keyframes)
        self.assertEqual(len(adapter.keyframe_digests["first_frame"]), 64)

        for bad_kwargs in (
            {"last_frame": img},
            {"audio": True},
            {"int8_offload": True},
            {"pictures": [img]},
            {"references": [img]},
        ):
            with self.subTest(bad_kwargs=bad_kwargs), self.assertRaises(ValueError):
                WanPipelineAdapter(WAN22_TI2V_MODEL, **bad_kwargs)
        with self.assertRaisesRegex(ValueError, "Wan 2.2"):
            WanPipelineAdapter(MODELS["wan"], first_frame=img)


@unittest.skipUnless(HAS_WAN, "requires torch, diffusers, and transformers")
class WanDenoiserAndScheduleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(17)
        self.denoiser = get_wan_denoiser_adapter()

    def test_step_clock_1d_and_2d_timesteps_and_flow_math(self) -> None:
        pipe = _make_wan22_pipe(in_channels=4, expand_timesteps=True)
        pipe.scheduler.set_timesteps(10)

        # Protocol signature (pipe, step_index, timestep, values) with 1D timestep
        t1d = pipe.scheduler.timesteps[2:3]
        c1 = self.denoiser.step_clock(pipe, 2, t1d, {})
        self.assertEqual(c1.step, 2)
        self.assertEqual(c1.total_steps, 10)
        self.assertAlmostEqual(
            c1.sigma, float(pipe.scheduler.sigmas[2].item()), places=6
        )
        self.assertAlmostEqual(
            c1.next_sigma, float(pipe.scheduler.sigmas[3].item()), places=6
        )
        self.assertAlmostEqual(c1.timestep, float(t1d.item()), places=4)
        self.assertIsNone(c1.audio_sigma)

        # Convenience signature (pipe, step_index, total_steps, timestep) with 2D per-patch timestep
        # Frame 0 locked at 0.0, frames 1..2 at active timestep t_2
        t2d = torch.zeros((1, 12), dtype=torch.float32)
        t2d[0, 4:] = float(t1d.item())
        c2 = self.denoiser.step_clock(pipe, 2, 10, t2d)
        self.assertEqual(c2.step, 2)
        self.assertEqual(c2.total_steps, 10)
        self.assertAlmostEqual(
            c2.sigma, float(pipe.scheduler.sigmas[2].item()), places=6
        )
        self.assertAlmostEqual(c2.timestep, float(t1d.item()), places=4)

        # Fallback when scheduler.sigmas is not yet populated: sigma = t / 1000
        fresh_sched = _tiny_wan_scheduler()
        fresh_pipe = SimpleNamespace(scheduler=fresh_sched)
        c3 = self.denoiser.step_clock(
            fresh_pipe, 0, 20, torch.tensor([[0.0, 625.0, 625.0]])
        )
        self.assertAlmostEqual(c3.sigma, 0.625, places=6)
        self.assertIsNone(c3.next_sigma)

        # Flow ODE math (velocity_direction="noise": v = eps - x0, x0_hat = x_t - sigma * v)
        x0 = torch.randn(1, 4, 3, 4, 4)
        eps = torch.randn_like(x0)
        sigma = 0.65
        x_t = wan_flow_mix(x0, eps, sigma)
        v = eps - x0
        x0_hat = wan_flow_x0(x_t, v, sigma)
        torch.testing.assert_close(x0_hat, x0, atol=1e-6, rtol=1e-6)

    def test_scheduled_context_expand_timesteps_and_unipc_reset(self) -> None:
        pipe = _make_wan22_pipe(in_channels=4, expand_timesteps=True)
        # 9 frames -> 3 latent frames; 32x32 with vae=None uses scale 8 -> 4x4 latents -> 2x2 patches
        source = torch.randn(1, 4, 3, 4, 4)
        # Frame 0 locked (g=0), frame 1 partial (g=0.5), frame 2 fully active (g=1.0)
        schedule = torch.zeros(3, 4, 4, dtype=torch.float32)
        schedule[1] = 0.5
        schedule[2] = 1.0
        plan = WanSchedulePlan(source=source, schedule=schedule, seed=42)

        seen_timesteps: list[tuple[int, torch.Tensor]] = []
        scheduler_states_after_step: list[tuple[object, int]] = []

        def observe_dit(module, args, kwargs):
            step = pipe.scheduler.step_index or 0
            seen_timesteps.append((step, kwargs["timestep"].detach().clone()))

        def observe_cb(p, i, t, values):
            scheduler_states_after_step.append(
                (p.scheduler.last_sample, p.scheduler.lower_order_nums)
            )
            return {}

        info: dict = {}
        with (
            self.denoiser.scheduled_context(pipe, plan, start=0, info=info),
            pipe.transformer.register_forward_pre_hook(observe_dit, with_kwargs=True),
        ):
            out = pipe(
                prompt="a red lantern glows over calm water",
                negative_prompt="blurry dark",
                height=32,
                width=32,
                num_frames=9,
                num_inference_steps=4,
                guidance_scale=5.0,
                output_type="latent",
                generator=torch.Generator().manual_seed(42),
                callback_on_step_end=observe_cb,
                callback_on_step_end_tensor_inputs=["latents"],
            ).frames

        # Verify 2-pass CFG saw 2D (1, 12) per-patch timesteps t_p = g_p * sigma * 1000
        self.assertEqual(len(seen_timesteps), 8)  # 4 steps * 2 CFG passes
        for step_idx, t_tensor in seen_timesteps:
            self.assertEqual(t_tensor.shape, (1, 12))
            sigma = float(pipe.scheduler.sigmas[step_idx].item())
            # Locked frame 0 patches (0..3) strictly 0.0
            torch.testing.assert_close(
                t_tensor[0, :4], torch.zeros(4), atol=0.0, rtol=0.0
            )
            # Partial frame 1 patches (4..7) == 0.5 * sigma * 1000
            torch.testing.assert_close(
                t_tensor[0, 4:8],
                torch.full((4,), 0.5 * sigma * 1000.0),
                atol=1e-4,
                rtol=1e-4,
            )
            # Active frame 2 patches (8..11) == 1.0 * sigma * 1000
            torch.testing.assert_close(
                t_tensor[0, 8:12],
                torch.full((4,), sigma * 1000.0),
                atol=1e-4,
                rtol=1e-4,
            )

        # Locked anchor cells remain bit-exact (locked_cell_diff == 0.0) at EVERY step and output
        self.assertEqual(len(info["steps"]), 4)
        for s_rec in info["steps"]:
            self.assertEqual(s_rec["locked_cell_diff"], 0.0)
            self.assertTrue(s_rec["expand_timesteps"])
            self.assertEqual(s_rec["timestep_shape"], (1, 12))
        torch.testing.assert_close(
            out[:, :, 0:1], source[:, :, 0:1], atol=0.0, rtol=0.0
        )
        self.assertFalse(torch.equal(out[:, :, 2:3], source[:, :, 2:3]))

        # UniPC multistep state was reset on every latent modification
        for last_sample, lower_order in scheduler_states_after_step:
            self.assertIsNone(last_sample)
            self.assertEqual(lower_order, 0)
        self.assertTrue(all(m is None for m in pipe.scheduler.model_outputs))
        self.assertFalse(hasattr(pipe, "_lsp_wan_schedule_active"))
        self.assertFalse(hasattr(pipe, "_lsp_expected_times"))
        self.assertFalse(hasattr(pipe, "_lsp_clean_rows"))

    def test_scheduled_context_scalar_fallback_when_expand_timesteps_false(
        self,
    ) -> None:
        pipe = _make_wan22_pipe(in_channels=4, expand_timesteps=False)
        source = torch.randn(1, 4, 3, 4, 4)
        schedule = torch.zeros(3, 4, 4, dtype=torch.float32)
        schedule[1] = 0.5
        schedule[2] = 1.0
        plan = WanSchedulePlan(
            source=source, schedule=schedule, seed=11, blend_mode="cosine"
        )
        seen_shapes: list[tuple[int, ...]] = []

        def observe_dit(module, args, kwargs):
            seen_shapes.append(tuple(kwargs["timestep"].shape))

        info: dict = {}
        with (
            wan_scheduled_context(pipe, plan, start=0, info=info),
            pipe.transformer.register_forward_pre_hook(observe_dit, with_kwargs=True),
        ):
            out = pipe(
                prompt="a red lantern glows over calm water",
                negative_prompt="blurry dark",
                height=32,
                width=32,
                num_frames=9,
                num_inference_steps=3,
                guidance_scale=5.0,
                output_type="latent",
                generator=torch.Generator().manual_seed(11),
            ).frames

        self.assertTrue(all(s == (1,) for s in seen_shapes))
        self.assertFalse(info["expand_timesteps"])
        torch.testing.assert_close(
            out[:, :, 0:1], source[:, :, 0:1], atol=0.0, rtol=0.0
        )

    def test_complete_holes_bidirectional_and_align_drift(self) -> None:
        pipe = _make_wan22_pipe(in_channels=4, expand_timesteps=True)
        source = torch.randn(1, 4, 3, 4, 4) * 2.0 + 0.75
        spatial = torch.zeros(4, 4, dtype=torch.bool)
        spatial[:2, :2] = True

        plan_no_align = wan_complete_holes(
            source, (1, 2), seed=9, spatial_mask=spatial, align_drift=False
        )
        self.assertEqual(plan_no_align.holes, ((1, 2),))
        plan_align = wan_complete_holes(
            source,
            (1, 2),
            seed=9,
            align_drift=True,
            align_mode="mean_std",
            align_strength=1.0,
        )

        with wan_scheduled_context(pipe, plan_no_align, start=0) as info_no_align:
            out_no_align = pipe(
                prompt="a red lantern glows over calm water",
                negative_prompt="blurry dark",
                height=32,
                width=32,
                num_frames=9,
                num_inference_steps=3,
                guidance_scale=5.0,
                output_type="latent",
                generator=torch.Generator().manual_seed(9),
            ).frames
        # Prefix (t=0), suffix (t=2), and masked-out spatial quadrant at t=1 stay bit-exact!
        torch.testing.assert_close(
            out_no_align[:, :, 0:1], source[:, :, 0:1], atol=0.0, rtol=0.0
        )
        torch.testing.assert_close(
            out_no_align[:, :, 2:3], source[:, :, 2:3], atol=0.0, rtol=0.0
        )
        torch.testing.assert_close(
            out_no_align[:, :, 1:2, 2:, :], source[:, :, 1:2, 2:, :], atol=0.0, rtol=0.0
        )
        self.assertFalse(
            torch.equal(out_no_align[:, :, 1:2, :2, :2], source[:, :, 1:2, :2, :2])
        )
        self.assertTrue(
            all(s["locked_cell_diff"] == 0.0 for s in info_no_align["steps"])
        )

        with wan_scheduled_context(pipe, plan_align, start=0) as info_align:
            out_align = pipe(
                prompt="a red lantern glows over calm water",
                negative_prompt="blurry dark",
                height=32,
                width=32,
                num_frames=9,
                num_inference_steps=3,
                guidance_scale=5.0,
                output_type="latent",
                generator=torch.Generator().manual_seed(9),
            ).frames
        self.assertTrue(info_align["align_drift"])
        torch.testing.assert_close(
            out_align[:, :, 0:1], source[:, :, 0:1], atol=0.0, rtol=0.0
        )
        torch.testing.assert_close(
            out_align[:, :, 2:3], source[:, :, 2:3], atol=0.0, rtol=0.0
        )

    def test_on_latent_replaced_resets_unipc_only_on_positive_delta(self) -> None:
        pipe = _make_wan22_pipe(in_channels=4)
        sched = pipe.scheduler
        sched.set_timesteps(4)
        sample = torch.randn(1, 4, 3, 4, 4)
        sched.step(torch.randn_like(sample), sched.timesteps[0], sample)
        self.assertIsNotNone(sched.last_sample)
        self.assertEqual(sched.lower_order_nums, 1)

        # Zero delta preserves multistep state
        self.denoiser.on_latent_replaced(pipe, 0, 0.0)
        self.assertIsNotNone(sched.last_sample)
        self.assertEqual(sched.lower_order_nums, 1)

        # Positive delta resets multistep state cleanly
        self.denoiser.on_latent_replaced(pipe, 0, 0.05)
        self.assertIsNone(sched.last_sample)
        self.assertEqual(sched.lower_order_nums, 0)
        self.assertTrue(all(x is None for x in sched.model_outputs))

        # Next scheduler step succeeds cleanly at order 1
        out = sched.step(torch.randn_like(sample), sched.timesteps[1], sample)[0]
        self.assertTrue(torch.isfinite(out).all())

    def test_wan_checkpoint_pause_fork_and_resume(self) -> None:
        pipe = _make_wan22_pipe(in_channels=4, expand_timesteps=True)
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "wan.safetensors"
            forked = Path(tmp) / "wan_fork.safetensors"
            digest = pause_wan(
                pipe,
                ckpt,
                prompt="a red lantern glows over calm water",
                negative_prompt="blurry dark",
                height=32,
                width=32,
                num_frames=9,
                num_inference_steps=4,
                after_step=1,
                guidance_scale=5.0,
                seed=19,
                max_sequence_length=16,
                model=MODELS["wan"],
            )
            resumed = resume_wan(
                pipe, ckpt, expected_digest=digest, output_type="latent"
            )
            self.assertEqual(resumed.shape, (1, 4, 3, 4, 4))
            self.assertTrue(torch.isfinite(resumed).all())

            # Fork with a latent perturbation -> different resumed output, original unchanged
            fork_digest = fork_wan_checkpoint(
                ckpt,
                forked,
                expected_digest=digest,
                edit_latents=lambda z: z + 0.25,
            )
            self.assertNotEqual(fork_digest, digest)
            resumed_fork = resume_wan(
                pipe, forked, expected_digest=fork_digest, output_type="latent"
            )
            self.assertFalse(torch.equal(resumed, resumed_fork))

            # Tampered digest fails closed
            with self.assertRaisesRegex(ValueError, "untrusted"):
                resume_wan(pipe, ckpt, expected_digest="0" * 64)


@unittest.skipUnless(HAS_WAN, "requires torch, diffusers, and transformers")
class WanAttentionAndUnifiedDispatchTests(unittest.TestCase):
    def setUp(self) -> None:
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(23)
        self._had_wan22 = WAN22_KEY in MODELS

    def tearDown(self) -> None:
        if not self._had_wan22 and WAN22_KEY in MODELS:
            unregister_model(WAN22_KEY)

    def _run_pipe(
        self,
        pipe: WanPipeline,
        *,
        prompt: str = "a red lantern glows over calm water",
        negative_prompt: str = "blurry dark",
        steps: int = 3,
        guidance_scale: float = 5.0,
        seed: int = 42,
        **extra,
    ) -> torch.Tensor:
        return pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            height=32,
            width=32,
            num_frames=9,
            num_inference_steps=steps,
            guidance_scale=guidance_scale,
            max_sequence_length=16,
            output_type="latent",
            generator=torch.Generator().manual_seed(seed),
            **extra,
        ).frames

    def test_neutral_processor_bit_exact_with_diffusers_wan_attn_processor(
        self,
    ) -> None:
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                model = _tiny_wan22_transformer(in_channels=48, dtype=dtype)
                x = torch.randn(1, 48, 3, 4, 4, dtype=dtype)
                enc = torch.randn(1, 10, 16, dtype=dtype)
                t = torch.full((1, 12), 500.0, dtype=torch.float32)

                with torch.no_grad():
                    native_out = model(
                        hidden_states=x,
                        timestep=t,
                        encoder_hidden_states=enc,
                        return_dict=False,
                    )[0]

                # Wrap every block's attn1 and attn2 with neutral WanSteerAttnProcessor
                saved = []
                for block in model.blocks:
                    for attn in (block.attn1, block.attn2):
                        orig = attn.processor
                        saved.append((attn, orig))
                        attn.processor = WanSteerAttnProcessor(
                            orig, steer_fn=lambda *a: None
                        )
                try:
                    with torch.no_grad():
                        wrapped_out = model(
                            hidden_states=x,
                            timestep=t,
                            encoder_hidden_states=enc,
                            return_dict=False,
                        )[0]
                finally:
                    for attn, orig in saved:
                        attn.processor = orig

                self.assertTrue(
                    torch.equal(native_out, wrapped_out),
                    f"neutral WanSteerAttnProcessor drifted for {dtype}",
                )

    def test_unified_dispatch_routing_and_capability_fail_closed(self) -> None:
        register_wan_models()
        pipe = _make_wan22_pipe(in_channels=48)
        pipe._lsp_model = WAN22_TI2V_MODEL

        resolved = unified_attention.resolve_attention_adapter(pipe)
        self.assertIsInstance(resolved, WanAttentionAdapter)

        # Bare Wan pipe without _lsp_model resolves via matches_pipe
        bare_pipe = _make_wan22_pipe(in_channels=4)
        self.assertIsInstance(
            unified_attention.resolve_attention_adapter(bare_pipe),
            WanAttentionAdapter,
        )

        # Qwen-Image tagged pipe fails closed
        qwen_pipe = SimpleNamespace(_lsp_model=MODELS["qwen-image"])
        with self.assertRaisesRegex(ValueError, "AttentionAdapter"):
            unified_attention.resolve_attention_adapter(qwen_pipe)

        # Custom adapter advertising temporal-only rejects text/trajectory before install()
        class _TemporalOnlyAdapter:
            @property
            def capabilities(self) -> AttentionCapabilities:
                return AttentionCapabilities(
                    temporal_self_attention=True,
                    text_cross_attention=False,
                    trajectory_attention=False,
                    max_layers=4,
                    max_history=2,
                )

            def matches_pipe(self, p) -> bool:
                return getattr(p, "_tag", None) == "temporal-only"

            def transformer_blocks(self, p):
                return ()

            def prepare_step(self, p, step, timestep, hidden_states) -> PreparedStep:
                return PreparedStep(step=step, sigma=0.5)

            @contextmanager
            def install(self, p, *, layers, start, stop, **options):
                yield [("installed", options.get("mode"))]

        custom_key = "synth-temporal-only"
        custom_model = Model(
            id="SynthOrg/TemporalOnly",
            revision="a" * 40,
            adapter="synth-temporal-only@0.1.0",
            layout="BCTHW",
            frames=17,
            scheduler="UniPCMultistepScheduler",
        )
        custom_codec = CodecSpec(
            name=custom_key,
            fps=24,
            latent_channels=16,
            spatial_compression=16,
            temporal_compression=4,
            patch_size=(1, 2, 2),
            min_frames=17,
            max_frames=17,
            default_frames=17,
            variable_duration=False,
            supported_resolutions=((384, 256),),
            native_resolution=(384, 256),
            pixel_norm=PixelNormSpec(kind="minus_one_to_one"),
        )
        register_model(
            ModelRegistration(
                key=custom_key,
                model=custom_model,
                codec=custom_codec,
                adapter_factory=lambda m, **kw: SimpleNamespace(model=m),
                attention=_TemporalOnlyAdapter(),
            ),
            replace=True,
        )
        try:
            custom_pipe = SimpleNamespace(_lsp_model=custom_model, _tag="temporal-only")
            with unified_attention.temporal_attention(
                custom_pipe,
                layers=(0,),
                start=0,
                stop=1,
                mask=torch.ones(2, 2, 2, dtype=torch.bool),
                bias=1.0,
            ) as ev:
                self.assertEqual(ev, [("installed", "temporal")])

            with self.assertRaisesRegex(ValueError, "text cross-attention"):
                unified_attention.text_attention(
                    custom_pipe,
                    prompt="a b",
                    phrase="a",
                    layers=(0,),
                    start=0,
                    stop=1,
                    mask=torch.ones(2, 2, 2, dtype=torch.bool),
                    bias=1.0,
                )
            with self.assertRaisesRegex(ValueError, "trajectory"):
                unified_attention.trajectory_attention(
                    custom_pipe,
                    layers=(0,),
                    start=0,
                    stop=1,
                    keys=[(0, 0, 0)],
                    path=[(0.0, 0.0), (1.0, 1.0)],
                    sigma_patch=1.0,
                    strength=1.0,
                )
            with self.assertRaisesRegex(ValueError, "history"):
                unified_attention.temporal_attention(
                    custom_pipe,
                    layers=(0,),
                    start=0,
                    stop=1,
                    mask=torch.ones(4, 2, 2, dtype=torch.bool),
                    bias=1.0,
                    history=3,
                )
        finally:
            unregister_model(custom_key)

    def test_temporal_and_trajectory_attention_on_wan_attn1_with_3d_rope(self) -> None:
        pipe = _make_wan22_pipe(in_channels=4, expand_timesteps=True)
        baseline = self._run_pipe(pipe)

        # Temporal attention with history=2 on expand_timesteps=True (2D timesteps!)
        mask = torch.zeros(3, 2, 2, dtype=torch.bool)
        mask[0, 0, 1] = mask[1, 1, 0] = mask[2, 1, 1] = True
        with unified_attention.temporal_attention(
            pipe, layers=(1,), start=1, stop=2, mask=mask, bias=2.0, history=2
        ) as temp_events:
            temp_guided = self._run_pipe(pipe)
        self.assertEqual(temp_events, [(1, 1), (1, 1)])
        self.assertFalse(torch.equal(baseline, temp_guided))
        torch.testing.assert_close(self._run_pipe(pipe), baseline, atol=0.0, rtol=0.0)

        # Trajectory attention on attn1: verify dense Gaussian logit bias WITH 3D RoPE intact
        keys = [(0, 0, 1), (0, 1, 0)]
        path = [(0.1, 0.2), (0.9, 0.8)]
        sigma_patch = 1.1
        strength = 2.5
        dense_checks = 0
        orig_proc = pipe.transformer.blocks[1].attn1.processor

        def verify_attn1(attn, args, output):
            nonlocal dense_checks
            step = pipe.scheduler.step_index or 0
            x, enc, _mask, rotary = args
            self.assertIsNone(enc)
            self.assertIsNotNone(rotary)  # 3D RoPE intact!
            unsteered = orig_proc(attn, x, None, None, rotary)
            if step != 1:
                self.assertTrue(torch.equal(output, unsteered))
                return
            # Build exact dense Gaussian bias over (3, 2, 2) -> 12 tokens
            scores = x.new_zeros((1, 1, 12, 12))
            key_idx = [y * 2 + xc for _, y, xc in keys]
            for t_i in range(1, 3):
                frac = t_i / 2.0
                tx = (0.1 + frac * 0.8) * 2.0 - 0.5
                ty = (0.2 + frac * 0.6) * 2.0 - 0.5
                for py in range(2):
                    for px in range(2):
                        d2 = (px - tx) ** 2 + (py - ty) ** 2
                        b = strength * math.exp(-d2 / (2.0 * sigma_patch**2))
                        q_idx = t_i * 4 + py * 2 + px
                        scores[0, 0, q_idx, key_idx] = b
            expected = orig_proc(attn, x, None, scores, rotary)
            torch.testing.assert_close(output, expected, atol=1e-5, rtol=1e-5)
            # Frame-0 queries (0..3) are strictly untouched (bit-exact)
            self.assertTrue(torch.equal(output[:, :4], unsteered[:, :4]))
            dense_checks += 1

        with (
            pipe.transformer.blocks[1].attn1.register_forward_hook(verify_attn1),
            unified_attention.trajectory_attention(
                pipe,
                layers=(1,),
                start=1,
                stop=2,
                keys=keys,
                path=path,
                sigma_patch=sigma_patch,
                strength=strength,
            ) as traj_events,
        ):
            traj_guided = self._run_pipe(pipe)

        self.assertEqual(dense_checks, 2)  # Both CFG passes verified
        self.assertEqual(len(traj_events), 2)
        self.assertTrue(all(isinstance(e, AttentionEvent) for e in traj_events))
        self.assertEqual([e.active_queries for e in traj_events], [8, 8])
        self.assertFalse(torch.equal(baseline, traj_guided))

        # cond_only=True steers only pass 0 (cond), leaving pass 1 (uncond) bit-exact
        with unified_attention.trajectory_attention(
            pipe,
            layers=(1,),
            start=1,
            stop=2,
            keys=keys,
            path=path,
            sigma_patch=sigma_patch,
            strength=strength,
            cond_only=True,
        ) as cond_only_events:
            self._run_pipe(pipe)
        self.assertEqual(len(cond_only_events), 1)

    def test_text_attention_strictly_gates_cond_pass_and_leaves_uncond_bit_exact(
        self,
    ) -> None:
        pipe = _make_wan22_pipe(in_channels=4, expand_timesteps=True)
        prompt = "a red lantern glows over calm water"
        phrase = "red lantern"
        mask = torch.zeros(3, 2, 2, dtype=torch.bool)
        mask[1, 0, 1] = mask[2, 1, 0] = True
        active_rows = [1 * 4 + 1, 2 * 4 + 2]  # [5, 10]
        inactive_rows = [i for i in range(12) if i not in active_rows]

        # Record baseline attn2 outputs for every (step, pass_idx)
        baseline_attn2: dict[tuple[int, int], torch.Tensor] = {}
        pass_counter: dict[int, int] = {}

        def record_baseline(attn, args, output):
            step = pipe.scheduler.step_index or 0
            p = pass_counter.get(step, 0)
            pass_counter[step] = p + 1
            baseline_attn2[(step, p)] = output.detach().clone()

        with pipe.transformer.blocks[1].attn2.register_forward_hook(record_baseline):
            baseline = self._run_pipe(
                pipe, prompt=prompt, negative_prompt="blurry dark"
            )

        # Steered run: verify cond pass is steered to dense match & uncond pass is BIT-EXACT!
        steered_pass_counter: dict[int, int] = {}
        cond_checked = 0
        uncond_checked = 0
        orig_proc = pipe.transformer.blocks[1].attn2.processor
        # Token indices of "red lantern" in "a red lantern glows over calm water": 1, 2
        phrase_token_indices = [1, 2]

        def check_steered(attn, args, output):
            nonlocal cond_checked, uncond_checked
            step = pipe.scheduler.step_index or 0
            p = steered_pass_counter.get(step, 0)
            steered_pass_counter[step] = p + 1
            ref = baseline_attn2[(step, p)]
            x, enc, _, _ = args
            if step == 0:
                self.assertTrue(torch.equal(output, ref))
                return
            if step > 1:
                # Neutral after stop=2: output matches native WanAttnProcessor bit-for-bit
                self.assertTrue(
                    torch.equal(output, orig_proc(attn, x, enc, None, None))
                )
                return
            if p == 1:
                # CRITICAL INVARIANT: Unconditional CFG pass MUST be BIT-EXACTLY unchanged!
                self.assertTrue(
                    torch.equal(output, ref),
                    "Unconditional CFG pass was mutated by text_attention!",
                )
                uncond_checked += 1
            else:
                # Conditional CFG pass: active rows match dense bias, inactive rows bit-exact
                scores = x.new_zeros((1, 1, 12, enc.shape[1]))
                for r in active_rows:
                    scores[0, 0, r, phrase_token_indices] = 2.0
                expected = orig_proc(attn, x, enc, scores, None)
                torch.testing.assert_close(output, expected, atol=1e-5, rtol=1e-5)
                self.assertTrue(
                    torch.equal(output[:, inactive_rows], ref[:, inactive_rows])
                )
                self.assertFalse(
                    torch.equal(output[:, active_rows], ref[:, active_rows])
                )
                cond_checked += 1

        with (
            pipe.transformer.blocks[1].attn2.register_forward_hook(check_steered),
            unified_attention.text_attention(
                pipe,
                prompt=prompt,
                phrase=phrase,
                layers=(1,),
                start=1,
                stop=2,
                mask=mask,
                bias=2.0,
            ) as text_events,
        ):
            guided = self._run_pipe(pipe, prompt=prompt, negative_prompt="blurry dark")

        self.assertEqual(text_events, [(1, 1)])
        self.assertEqual(cond_checked, 1)
        self.assertEqual(uncond_checked, 1)
        self.assertFalse(torch.equal(baseline, guided))

        # Prompt mismatch fails closed!
        with (
            self.assertRaisesRegex(ValueError, "specified prompt"),
            unified_attention.text_attention(
                pipe,
                prompt=prompt,
                phrase=phrase,
                layers=(1,),
                start=1,
                stop=2,
                mask=mask,
                bias=2.0,
            ),
        ):
            self._run_pipe(pipe, prompt="a blue car", negative_prompt="blurry dark")

    def test_text_attention_uncond_protection_without_cache_context_and_reversed_order(
        self,
    ) -> None:
        """Even on a custom fake pipeline that omits cache_context and runs uncond FIRST,
        embedding identity still gates attn2 strictly to the conditional pass!
        """
        pipe = _make_wan22_pipe(in_channels=4, expand_timesteps=True)
        prompt = "a red lantern glows over calm water"
        neg = "blurry dark"
        mask = torch.zeros(3, 2, 2, dtype=torch.bool)
        mask[1, 0, 0] = True

        def run_reversed_fake_pipe():
            pipe._guidance_scale = 5.0
            pos_emb, neg_emb = pipe.encode_prompt(
                prompt=prompt,
                negative_prompt=neg,
                do_classifier_free_guidance=True,
                max_sequence_length=16,
                device=torch.device("cpu"),
            )
            pipe.scheduler.set_timesteps(2)
            latents = torch.randn(
                1, 4, 3, 4, 4, generator=torch.Generator().manual_seed(7)
            )
            uncond_outs = []
            cond_outs = []
            for i, t in enumerate(pipe.scheduler.timesteps):
                t2d = torch.full((1, 12), float(t.item()))
                # Deliberately run UNCOND FIRST without cache_context!
                u = pipe.transformer(
                    hidden_states=latents,
                    timestep=t2d,
                    encoder_hidden_states=neg_emb,
                    return_dict=False,
                )[0]
                c = pipe.transformer(
                    hidden_states=latents,
                    timestep=t2d,
                    encoder_hidden_states=pos_emb,
                    return_dict=False,
                )[0]
                uncond_outs.append(u.detach().clone())
                cond_outs.append(c.detach().clone())
                pred = u + 5.0 * (c - u)
                latents = pipe.scheduler.step(pred, t, latents, return_dict=False)[0]
            return uncond_outs, cond_outs

        base_uncond, base_cond = run_reversed_fake_pipe()
        with unified_attention.text_attention(
            pipe,
            prompt=prompt,
            phrase="red lantern",
            layers=(1,),
            start=1,
            stop=2,
            mask=mask,
            bias=2.5,
        ) as ev:
            steered_uncond, steered_cond = run_reversed_fake_pipe()

        self.assertEqual(ev, [(1, 1)])
        # Uncond pass at step 1 is BIT-EXACTLY UNCHANGED even though it ran first!
        self.assertTrue(torch.equal(base_uncond[0], steered_uncond[0]))
        self.assertTrue(torch.equal(base_uncond[1], steered_uncond[1]))
        # Cond pass at step 1 IS steered!
        self.assertTrue(torch.equal(base_cond[0], steered_cond[0]))
        self.assertFalse(torch.equal(base_cond[1], steered_cond[1]))

    def test_boost_text_kv_duplicate_kv_equivalence_and_cond_only_cfg(self) -> None:
        pipe = _make_wan22_pipe(in_channels=4, expand_timesteps=True)
        prompt = "a red lantern glows over calm water"
        phrase = "red lantern"
        mask = torch.zeros(3, 2, 2, dtype=torch.bool)
        mask[1, 0, 1] = mask[2, 1, 1] = True

        # Baseline attn2 captures for cond (p=0) and uncond (p=1)
        base_attn2: dict[tuple[int, int], torch.Tensor] = {}
        cnt: dict[int, int] = {}

        def rec(attn, args, output):
            step = pipe.scheduler.step_index or 0
            p = cnt.get(step, 0)
            cnt[step] = p + 1
            base_attn2[(step, p)] = output.detach().clone()

        with pipe.transformer.blocks[1].attn2.register_forward_hook(rec):
            baseline = self._run_pipe(
                pipe, prompt=prompt, negative_prompt="blurry dark"
            )

        # 1) Soft log(3) logit bias (duplicate_kv=False)
        soft_uncond_ok = 0
        soft_cnt: dict[int, int] = {}

        def chk_soft(attn, args, output):
            nonlocal soft_uncond_ok
            step = pipe.scheduler.step_index or 0
            p = soft_cnt.get(step, 0)
            soft_cnt[step] = p + 1
            if step == 1 and p == 1:
                self.assertTrue(torch.equal(output, base_attn2[(step, p)]))
                soft_uncond_ok += 1

        with (
            pipe.transformer.blocks[1].attn2.register_forward_hook(chk_soft),
            unified_attention.boost_text_kv(
                pipe,
                prompt=prompt,
                phrase=phrase,
                layers=(1,),
                start=1,
                stop=2,
                mask=mask,
                copies=3.0,
                duplicate_kv=False,
            ) as soft_events,
        ):
            soft_out = self._run_pipe(
                pipe, prompt=prompt, negative_prompt="blurry dark"
            )

        # 2) Explicit K/V duplication (duplicate_kv=True)
        dup_uncond_ok = 0
        dup_cnt: dict[int, int] = {}

        def chk_dup(attn, args, output):
            nonlocal dup_uncond_ok
            step = pipe.scheduler.step_index or 0
            p = dup_cnt.get(step, 0)
            dup_cnt[step] = p + 1
            if step == 1 and p == 1:
                self.assertTrue(torch.equal(output, base_attn2[(step, p)]))
                dup_uncond_ok += 1

        with (
            pipe.transformer.blocks[1].attn2.register_forward_hook(chk_dup),
            unified_attention.boost_text_kv(
                pipe,
                prompt=prompt,
                phrase=phrase,
                layers=(1,),
                start=1,
                stop=2,
                mask=mask,
                copies=3.0,
                duplicate_kv=True,
            ) as dup_events,
        ):
            dup_out = self._run_pipe(pipe, prompt=prompt, negative_prompt="blurry dark")

        self.assertEqual(soft_uncond_ok, 1)
        self.assertEqual(dup_uncond_ok, 1)
        self.assertEqual(len(soft_events), 1)
        self.assertEqual(len(dup_events), 1)
        self.assertAlmostEqual(soft_events[0].max_bias, math.log(3.0), places=5)
        self.assertAlmostEqual(dup_events[0].max_bias, math.log(3.0), places=5)
        self.assertFalse(torch.equal(baseline, soft_out))
        # Exact mathematical equivalence: log(copies) logit bias == explicit K/V duplication!
        torch.testing.assert_close(soft_out, dup_out, atol=1e-5, rtol=1e-5)

        # Continuous 2D spatial weight_map + min_sigma gating
        w2d = torch.tensor([[0.0, 0.5], [0.25, 1.0]], dtype=torch.float32)
        with unified_attention.boost_text_kv(
            pipe,
            prompt=prompt,
            phrase=phrase,
            layers=(1,),
            start=0,
            stop=3,
            mask=mask,
            copies=4.0,
            weight_map=w2d,
            min_sigma=0.95,
        ) as gated_events:
            self._run_pipe(pipe, prompt=prompt, negative_prompt="blurry dark", steps=3)
        self.assertEqual(len(gated_events), 3)
        self.assertGreater(gated_events[0].active_queries, 0)
        # Later step(s) with sigma < 0.95 cleanly record active_queries == 0
        self.assertTrue(any(e.active_queries == 0 for e in gated_events[1:]))

    def test_processor_restore_and_frozen_weight_invariance_on_normal_and_exception(
        self,
    ) -> None:
        pipe = _make_wan22_pipe(in_channels=4, expand_timesteps=True)
        orig_procs = {
            (i, name): getattr(block, name).processor
            for i, block in enumerate(pipe.transformer.blocks)
            for name in ("attn1", "attn2")
        }
        before_sha = _weights_digest(pipe.transformer, pipe.text_encoder)
        mask = torch.zeros(3, 2, 2, dtype=torch.bool)
        mask[0, 0, 0] = mask[1, 1, 1] = True

        # Normal exit
        with (
            unified_attention.temporal_attention(
                pipe, layers=(0,), start=0, stop=2, mask=mask, bias=1.5
            ),
            unified_attention.text_attention(
                pipe,
                prompt="a red lantern glows over calm water",
                phrase="red lantern",
                layers=(1,),
                start=0,
                stop=2,
                mask=mask,
                bias=1.5,
            ),
        ):
            self.assertIsInstance(
                pipe.transformer.blocks[0].attn1.processor, WanSteerAttnProcessor
            )
            self.assertIsInstance(
                pipe.transformer.blocks[1].attn2.processor, WanSteerAttnProcessor
            )
            self._run_pipe(pipe, steps=2)

        for (i, name), orig in orig_procs.items():
            self.assertIs(getattr(pipe.transformer.blocks[i], name).processor, orig)
        self.assertFalse(hasattr(pipe, "_lsp_attention_events"))
        self.assertFalse(hasattr(pipe, "_lsp_attention_slots"))
        self.assertFalse(hasattr(pipe.transformer, "_diffusers_hook"))
        self.assertEqual(
            _weights_digest(pipe.transformer, pipe.text_encoder), before_sha
        )

        # Exception exit mid-sampling
        def abort(*args):
            raise RuntimeError("mid-step abort")

        with (
            self.assertRaisesRegex(RuntimeError, "mid-step abort"),
            unified_attention.boost_text_kv(
                pipe,
                prompt="a red lantern glows over calm water",
                phrase="red lantern",
                layers=(0, 1),
                start=0,
                stop=2,
                mask=mask,
                copies=2.0,
            ),
        ):
            self._run_pipe(pipe, steps=2, callback_on_step_end=abort)

        for (i, name), orig in orig_procs.items():
            self.assertIs(getattr(pipe.transformer.blocks[i], name).processor, orig)
        self.assertFalse(hasattr(pipe, "_lsp_attention_events"))
        self.assertFalse(hasattr(pipe, "_lsp_attention_slots"))
        self.assertFalse(hasattr(pipe.transformer, "_diffusers_hook"))
        self.assertEqual(
            _weights_digest(pipe.transformer, pipe.text_encoder), before_sha
        )

    def test_batched_cfg_b2_and_chunked_temporal_and_scheduled_composition(
        self,
    ) -> None:
        # 1) Batched CFG (B=2, [uncond, cond]): only cond batch element is steered in attn2!
        pipe = _make_wan22_pipe(in_channels=4, expand_timesteps=True)
        prompt = "a red lantern glows over calm water"
        neg = "blurry dark"
        mask = torch.zeros(3, 2, 2, dtype=torch.bool)
        mask[1, 0, 1] = True

        def run_batched_b2():
            pipe._guidance_scale = 5.0
            pos_emb, neg_emb = pipe.encode_prompt(
                prompt=prompt,
                negative_prompt=neg,
                do_classifier_free_guidance=True,
                max_sequence_length=16,
                device=torch.device("cpu"),
            )
            pipe.scheduler.set_timesteps(2)
            latents = torch.randn(
                1, 4, 3, 4, 4, generator=torch.Generator().manual_seed(13)
            )
            enc_b2 = torch.cat([neg_emb, pos_emb], dim=0)
            outs = []
            for t in pipe.scheduler.timesteps:
                t2d = torch.full((2, 12), float(t.item()))
                pred_b2 = pipe.transformer(
                    hidden_states=latents.repeat(2, 1, 1, 1, 1),
                    timestep=t2d,
                    encoder_hidden_states=enc_b2,
                    return_dict=False,
                )[0]
                outs.append(pred_b2.detach().clone())
                u, c = pred_b2.chunk(2, dim=0)
                latents = pipe.scheduler.step(
                    u + 5.0 * (c - u), t, latents, return_dict=False
                )[0]
            return outs

        base_b2 = run_batched_b2()
        with unified_attention.text_attention(
            pipe,
            prompt=prompt,
            phrase="red lantern",
            layers=(1,),
            start=1,
            stop=2,
            mask=mask,
            bias=2.0,
        ):
            steered_b2 = run_batched_b2()

        # Batch item 0 (uncond) MUST be bit-exact; batch item 1 (cond) at step 1 is steered!
        self.assertTrue(torch.equal(base_b2[1][0], steered_b2[1][0]))
        self.assertFalse(torch.equal(base_b2[1][1], steered_b2[1][1]))

        # 2) Chunked temporal_attention path matches dense temporal_attention path!
        t_mask = torch.zeros(3, 2, 2, dtype=torch.bool)
        t_mask[0, 0, 1] = t_mask[1, 1, 0] = t_mask[2, 1, 1] = True
        with unified_attention.temporal_attention(
            pipe, layers=(1,), start=1, stop=2, mask=t_mask, bias=1.75
        ):
            dense_out = self._run_pipe(pipe)
        with (
            patch.object(wan_mod, "_WAN_DENSE_BIAS_LIMIT", 4),
            unified_attention.temporal_attention(
                pipe, layers=(1,), start=1, stop=2, mask=t_mask, bias=1.75
            ),
        ):
            chunked_out = self._run_pipe(pipe)
        torch.testing.assert_close(dense_out, chunked_out, atol=1e-5, rtol=1e-5)

        # 3) Compose wan_scheduled_context (locked frame 0) + text_attention (frames 1..2)
        source = torch.randn(1, 4, 3, 4, 4)
        schedule = torch.zeros(3, 4, 4, dtype=torch.float32)
        schedule[1:] = 1.0
        plan = WanSchedulePlan(source=source, schedule=schedule, seed=42)
        comp_mask = torch.ones(3, 2, 2, dtype=torch.bool)
        with (
            wan_scheduled_context(pipe, plan, start=0) as sched_info,
            unified_attention.text_attention(
                pipe,
                prompt=prompt,
                phrase="red lantern",
                layers=(1,),
                start=1,
                stop=2,
                mask=comp_mask,
                bias=1.5,
            ) as comp_events,
        ):
            comp_out = self._run_pipe(pipe)
        self.assertEqual(comp_events, [(1, 1)])
        self.assertTrue(all(s["locked_cell_diff"] == 0.0 for s in sched_info["steps"]))
        torch.testing.assert_close(
            comp_out[:, :, 0:1], source[:, :, 0:1], atol=0.0, rtol=0.0
        )

        # 4) prepare_step & transformer_blocks protocol methods
        adapter = get_wan_attention_adapter()
        self.assertEqual(len(adapter.transformer_blocks(pipe)), 2)
        pipe.scheduler.set_timesteps(4)
        prep = adapter.prepare_step(
            pipe, 1, pipe.scheduler.timesteps[1:2], torch.zeros(1, 4, 3, 4, 4)
        )
        self.assertEqual(prep.step, 1)
        self.assertEqual(prep.passes_per_step, 2)
        self.assertAlmostEqual(
            prep.sigma, float(pipe.scheduler.sigmas[1].item()), places=6
        )


@unittest.skipUnless(HAS_WAN, "requires torch, diffusers, and transformers")
class WanVaeAutogradDeltaAndDatasetTests(unittest.TestCase):
    def setUp(self) -> None:
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(31)
        self._had_wan22 = WAN22_KEY in MODELS

    def tearDown(self) -> None:
        if not self._had_wan22 and WAN22_KEY in MODELS:
            unregister_model(WAN22_KEY)

    def test_encode_decode_wan22_48ch_and_wan21_16ch_exact_norm(self) -> None:
        # 1) Wan 2.2 48ch (patch_size=2, scale_factor_spatial=16, scale_factor_temporal=4)
        vae22 = _tiny_wan22_vae(z_dim=48)
        rgb22 = torch.rand(1, 3, 5, 32, 32, dtype=torch.float32)
        z22 = encode_wan(vae22, rgb22)
        self.assertEqual(z22.shape, (1, 48, 2, 2, 2))

        # Verify exact [-1, 1] pixel norm + (z - latents_mean) / latents_std
        with torch.no_grad():
            raw_z = vae22.encode(rgb22 * 2.0 - 1.0).latent_dist.mode()
            mean = torch.tensor(vae22.config.latents_mean).view(1, 48, 1, 1, 1)
            std = torch.tensor(vae22.config.latents_std).view(1, 48, 1, 1, 1)
            expected_z = (raw_z - mean) / std
        torch.testing.assert_close(z22, expected_z, atol=0.0, rtol=0.0)

        decoded_t = decode_wan(vae22, z22, output_type="tensor")
        self.assertEqual(decoded_t.shape, (1, 3, 5, 32, 32))
        self.assertGreaterEqual(float(decoded_t.min().item()), 0.0)
        self.assertLessEqual(float(decoded_t.max().item()), 1.0)
        with torch.no_grad():
            expected_rgb = (
                (vae22.decode(z22 * std + mean, return_dict=False)[0].float() + 1.0)
                * 0.5
            ).clamp(0.0, 1.0)
        torch.testing.assert_close(decoded_t, expected_rgb, atol=0.0, rtol=0.0)

        # PIL frame encode/decode round-trip
        pil_frames = [
            Image.new("RGB", (32, 32), (100 + 20 * i, 80, 60)) for i in range(5)
        ]
        z_pil = encode_wan(vae22, pil_frames)
        self.assertEqual(z_pil.shape, (1, 48, 2, 2, 2))
        out_pils = decode_wan(vae22, z_pil, output_type="pil")
        self.assertEqual(len(out_pils), 5)
        self.assertEqual(out_pils[0].size, (32, 32))

        # 2) Wan 2.1 16ch (scale_factor_spatial=8, scale_factor_temporal=4)
        vae21 = _tiny_wan21_vae(z_dim=16)
        rgb21 = torch.rand(1, 3, 5, 16, 16, dtype=torch.float32)
        z21 = encode_wan(vae21, rgb21)
        self.assertEqual(z21.shape, (1, 16, 2, 2, 2))
        dec21 = decode_wan(vae21, z21, output_type="tensor")
        self.assertEqual(dec21.shape, (1, 3, 5, 16, 16))

    def test_decode_wan_frozen_weight_autograd_backward(self) -> None:
        vae = _tiny_wan22_vae(z_dim=48)
        before_sha = _weights_digest(vae)
        leaf = torch.randn(1, 48, 2, 2, 2, dtype=torch.float32, requires_grad=True)

        # Works even when decode_wan is invoked inside torch.inference_mode()!
        with torch.inference_mode():
            rgb = decode_wan(vae, leaf, output_type="tensor", enable_grad=True)
            self.assertTrue(rgb.requires_grad)
        target = torch.zeros_like(rgb)
        target[:, 0] = 1.0  # red target loss
        loss = (rgb - target).square().mean()
        (grad,) = torch.autograd.grad(loss, leaf)

        self.assertEqual(grad.shape, leaf.shape)
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(float(grad.abs().max().item()), 0.0)
        # All VAE weights remain strictly frozen with zero grads and bit-exact SHA-256
        for param in vae.parameters():
            self.assertFalse(param.requires_grad)
            self.assertIsNone(param.grad)
        self.assertEqual(_weights_digest(vae), before_sha)

    def test_latent_delta_extract_apply_save_load_on_wan22_48ch(self) -> None:
        register_wan_models()
        # 49f @ 384x256 -> (1, 48, 13, 16, 24)
        before_grid = torch.randn(1, 48, 13, 16, 24, dtype=torch.float32)
        after_grid = before_grid.clone()
        after_grid[:, :, 3:6, 4:8, 6:12] += 0.45

        before_sample = Sample(WAN22_TI2V_MODEL, before_grid)
        after_sample = Sample(WAN22_TI2V_MODEL, after_grid)
        self.assertEqual(before_sample.size, (384, 256))

        # Bridge pre-Slice-2A memory._is_supported_model cleanly if not yet registry-backed
        mem_ctx = (
            patch.object(lsp_memory, "_is_supported_model", is_registered_model)
            if hasattr(lsp_memory, "_is_supported_model")
            and not lsp_memory._is_supported_model(WAN22_TI2V_MODEL)
            else nullcontext()
        )
        with mem_ctx, tempfile.TemporaryDirectory() as tmp:
            delta = lsp_memory.extract_delta(
                before_sample, after_sample, frames=(3, 6), note="wan22-48ch-edit"
            )
            self.assertEqual(delta.delta.shape, (1, 48, 13, 16, 24))
            self.assertEqual(delta.changed_cells, 3 * 4 * 6)

            delta_path = Path(tmp) / "wan22_delta.safetensors"
            sha = delta.save(delta_path)
            loaded = lsp_memory.LatentDelta.load(delta_path, expected_digest=sha)
            torch.testing.assert_close(loaded.delta, delta.delta, atol=0.0, rtol=0.0)

            protect = torch.zeros(13, 16, 24, dtype=torch.bool)
            protect[3, 4:6, 6:9] = True
            applied, stats = lsp_memory.apply_delta(
                before_sample, loaded, strength=0.5, protect=protect
            )
            self.assertEqual(stats["protected_blocked_cells"], 2 * 3)
            # Protected cells are bit-exact with before_sample
            torch.testing.assert_close(
                applied.grid[:, :, 3, 4:6, 6:9],
                before_sample.grid[:, :, 3, 4:6, 6:9],
                atol=0.0,
                rtol=0.0,
            )
            # Unprotected cells received exact 0.5 * 0.45 delta
            torch.testing.assert_close(
                applied.grid[:, :, 4, 4:8, 6:12]
                - before_sample.grid[:, :, 4, 4:8, 6:12],
                torch.full((1, 48, 4, 6), 0.225),
                atol=1e-5,
                rtol=1e-5,
            )

    def test_dataset_repair_pair_recording_for_wan22(self) -> None:
        register_wan_models()
        fix_cap = Capability(
            schema_id="lsp.capability/v1",
            id="wan22-fix",
            version="0.1.0",
            sdk="0.1.0",
            model=WAN22_TI2V_MODEL,
            steps=20,
            program={"op": "renoise", "start": 4, "stop": 20, "strength": 0.6},
        )
        base_attempt = Attempt(
            evaluation=Evaluation(score=0.45, feedback="subject drifts off path"),
            frozen_weights_verified=True,
            latent_only_verified=True,
        )
        fix_attempt = Attempt(
            capability=fix_cap,
            code="with trajectory_attention(pipe, ...): ...",
            rationale="Apply attn1 trajectory attention and attn2 cond-only text boost",
            evaluation=Evaluation(score=0.88, feedback="path aligned", stop=True),
            frozen_weights_verified=True,
            latent_only_verified=True,
        )
        iteration = Iteration(
            best=None,
            trace=(base_attempt, fix_attempt),
        )
        pairs = extract_repair_samples(
            iteration,
            goal="Keep lantern centered over water on Wan 2.2 TI2V-5B",
            model_id=WAN22_REPO,
            model_revision=WAN22_REVISION,
            observation_before=ObservationBundle(frames=49, fps=24.0, size=(1280, 704)),
            observation_after=ObservationBundle(frames=49, fps=24.0, size=(1280, 704)),
        )
        self.assertEqual(len(pairs), 1)
        pair = pairs[0]
        self.assertEqual(pair.model_id, WAN22_REPO)
        self.assertEqual(pair.model_revision, WAN22_REVISION)
        self.assertAlmostEqual(pair.reward, 0.43, places=6)
        self.assertTrue(pair.verified_frozen_weights)
        self.assertTrue(pair.verified_latent_only)

        with tempfile.TemporaryDirectory() as tmp:
            jsonl = Path(tmp) / "wan22_samples.jsonl"
            digest = export_jsonl(pairs, jsonl)
            reloaded = load_jsonl(jsonl, expected_digest=digest)
            self.assertEqual(reloaded, pairs)
            sft = to_sft_messages(reloaded[0])
            self.assertEqual(len(sft["messages"]), 3)
            self.assertIn(WAN22_REPO, sft["messages"][1]["content"])


@unittest.skipUnless(HAS_WAN, "requires torch, diffusers, and transformers")
class WanOffloadIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(37)

    def test_three_phase_hybrid_offload_on_wan22_pipeline(self) -> None:
        self.assertEqual(
            WAN22_OFFLOAD_SPEC.phases, ("text_encoder", "dit", "video_vae")
        )
        self.assertEqual(WAN22_OFFLOAD_SPEC.block_attr, "blocks")
        self.assertFalse(WAN22_OFFLOAD_SPEC.require_quantized)
        self.assertEqual(WAN21_OFFLOAD_SPEC.block_attr, "blocks")

        transformer = _tiny_wan22_transformer(
            num_layers=4, in_channels=48, dtype=torch.bfloat16
        )
        text_encoder = (
            _TinyUMT5Encoder(32, 16)
            .to(dtype=torch.bfloat16)
            .eval()
            .requires_grad_(False)
        )
        inner_vae = _tiny_wan22_vae(z_dim=48)
        tracked_vae = _TrackedWanVAE(inner_vae, initial_device="cuda:0")

        # Verify plan_resident_blocks discovers real WanTransformer3DModel.blocks cleanly
        plan = plan_resident_blocks(
            transformer,
            total_bytes=64 * 1024**2,
            reserve_bytes=0,
            block_attr=WAN22_OFFLOAD_SPEC.block_attr,
        )
        self.assertEqual(plan["block_attr"], "blocks")
        self.assertEqual(plan["total_blocks"], 4)
        self.assertEqual(plan["mode"], "full_gpu")

        # Verify 3-phase offload coordinator on fake WanPipeline + real Wan DiT & AutoencoderKLWan
        fake_pipe = SimpleNamespace(
            transformer=transformer,
            text_encoder=text_encoder,
            vae=tracked_vae,
            components={
                "transformer": transformer,
                "text_encoder": text_encoder,
                "vae": tracked_vae,
            },
        )
        before_sha = _weights_digest(transformer, text_encoder, inner_vae)

        # Simulate GPU device transitions without requiring physical CUDA hardware
        with (
            patch("lsp.offload._device_total_bytes", return_value=40 * 1024**3),
            patch("lsp.offload._empty_cuda_cache"),
            patch(
                "lsp.offload._move_module_to_device", side_effect=lambda m, d, **kw: m
            ),
            patch(
                "lsp.offload._ResidentBlockStager._onload_blocks", return_value=False
            ),
            patch("lsp.offload._ResidentBlockStager.offload", return_value=False),
            patch(
                "lsp.offload._same_device", side_effect=lambda a, b: a.type == b.type
            ),
            patch("lsp.offload._has_accelerator_tensors", return_value=False),
            patch("diffusers.hooks.apply_group_offloading"),
        ):
            attached_pipe = attach_hybrid_offload(
                fake_pipe,
                transformer,
                text_encoder=text_encoder,
                spec=WAN22_OFFLOAD_SPEC,
                device="cuda:0",
                reserve_bytes=12 * 1024**3,
            )
            self.assertIs(attached_pipe, fake_pipe)
            self.assertEqual(fake_pipe._lsp_offload_plan["block_attr"], "blocks")
            self.assertEqual(fake_pipe._lsp_offload_plan["total_blocks"], 4)
            self.assertIsNotNone(fake_pipe._lsp_stager)
            self.assertEqual(len(fake_pipe._lsp_stager.blocks), 4)
            self.assertIs(fake_pipe._lsp_offload_spec, WAN22_OFFLOAD_SPEC)

            # Phase 1: text_encoder parks video_vae to CPU
            fake_pipe._lsp_enter_phase("text_encoder")
            self.assertEqual(tracked_vae.device.type, "cpu")

            # Phase 2: dit keeps video_vae parked on CPU
            fake_pipe._lsp_enter_phase("dit")
            self.assertEqual(tracked_vae.device.type, "cpu")

            # Phase 3: video_vae onloads to CUDA
            fake_pipe._lsp_enter_phase("video_vae")
            self.assertEqual(tracked_vae.device.type, "cuda")

            # Returning to dit parks video_vae back to CPU cleanly
            fake_pipe._lsp_enter_phase("dit")
            self.assertEqual(tracked_vae.device.type, "cpu")

            # Audio phase does not exist in 3-phase WAN22_OFFLOAD_SPEC -> fails closed!
            with self.assertRaisesRegex(ValueError, "audio_vae"):
                fake_pipe._lsp_enter_phase("audio_vae")

            detach_offload(fake_pipe)

        # Clean detach leaves zero leaked hooks or attributes and preserves frozen weights
        self.assertFalse(hasattr(fake_pipe, "_lsp_enter_phase"))
        self.assertFalse(hasattr(fake_pipe, "_lsp_offload_spec"))
        self.assertFalse(hasattr(tracked_vae, "_lsp_ensure_onloaded"))
        for mod in (transformer, text_encoder, tracked_vae):
            for sub in mod.modules():
                self.assertEqual(len(sub._forward_pre_hooks), 0)
        self.assertEqual(
            _weights_digest(transformer, text_encoder, inner_vae), before_sha
        )

    def test_load_wan_pipeline_loads_fp32_vae_directly_freezes_and_attaches_offload(
        self,
    ) -> None:
        had_wan22 = WAN22_KEY in MODELS
        if had_wan22:
            unregister_model(WAN22_KEY, force=True)
        try:
            fake_pipe = _make_wan22_pipe(in_channels=48, with_vae=True)
            fp32_vae = fake_pipe.vae
            fake_pipe.transformer.requires_grad_(True).train()
            fp32_vae.requires_grad_(True).train()

            with (
                patch.object(
                    AutoencoderKLWan, "from_pretrained", return_value=fp32_vae
                ) as mock_vae_load,
                patch.object(
                    WanPipeline, "from_pretrained", return_value=fake_pipe
                ) as mock_load,
                patch("lsp.adapters.wan.attach_hybrid_offload") as mock_offload,
            ):
                loaded = load_wan_pipeline(
                    WAN22_TI2V_MODEL, offload=True, device="cuda:0"
                )

            self.assertIs(loaded, fake_pipe)
            mock_vae_load.assert_called_once_with(
                WAN22_REPO,
                subfolder="vae",
                revision=WAN22_REVISION,
                torch_dtype=torch.float32,
                use_safetensors=True,
            )
            mock_load.assert_called_once_with(
                WAN22_REPO,
                revision=WAN22_REVISION,
                vae=fp32_vae,
                torch_dtype=torch.bfloat16,
                use_safetensors=True,
            )
            self.assertEqual(loaded._lsp_model, WAN22_TI2V_MODEL)
            self.assertTrue(is_registered_model(WAN22_TI2V_MODEL))
            self.assertIsInstance(
                unified_attention.resolve_attention_adapter(loaded), WanAttentionAdapter
            )
            self.assertEqual(loaded.vae.dtype, torch.float32)
            self.assertFalse(loaded.transformer.training)
            self.assertFalse(loaded.vae.training)
            self.assertTrue(
                all(not p.requires_grad for p in loaded.transformer.parameters())
            )
            self.assertTrue(all(not p.requires_grad for p in loaded.vae.parameters()))
            mock_offload.assert_called_once_with(
                fake_pipe,
                fake_pipe.transformer,
                text_encoder=fake_pipe.text_encoder,
                spec=WAN22_OFFLOAD_SPEC,
                device="cuda:0",
                reserve_bytes=None,
            )

            # Non-Wan and tampered/unpinned models fail closed
            for bad_model in (
                MODELS["minimax-h3"],
                MODELS["qwen-image"],
                WAN22_TI2V_MODEL.model_copy(update={"revision": "0" * 40}),
            ):
                with self.assertRaisesRegex(ValueError, "pinned Wan"):
                    load_wan_pipeline(bad_model)
                with self.assertRaisesRegex(ValueError, "pinned Wan"):
                    WanPipelineAdapter(bad_model)
        finally:
            if had_wan22 and WAN22_KEY not in MODELS:
                register_wan_models(include_wan22=True)
            elif not had_wan22 and WAN22_KEY in MODELS:
                unregister_model(WAN22_KEY, force=True)


@unittest.skipUnless(HAS_WAN, "requires torch, diffusers, and transformers")
class WanReviewRegressionTests(unittest.TestCase):
    """Deterministic regressions locking all Round-1 P1 and P2 invariants."""

    def setUp(self) -> None:
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(41)
        self._had_wan22 = WAN22_KEY in MODELS

    def tearDown(self) -> None:
        if not self._had_wan22 and WAN22_KEY in MODELS:
            unregister_model(WAN22_KEY)

    def _run_pipe(
        self,
        pipe: WanPipeline,
        *,
        prompt: str = "a red lantern glows over calm water",
        negative_prompt: str = "blurry dark",
        steps: int = 3,
        guidance_scale: float = 5.0,
        seed: int = 42,
        **extra,
    ) -> torch.Tensor:
        return pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            height=32,
            width=32,
            num_frames=9,
            num_inference_steps=steps,
            guidance_scale=guidance_scale,
            max_sequence_length=16,
            output_type="latent",
            generator=torch.Generator().manual_seed(seed),
            **extra,
        ).frames

    def test_p1_1_cross_tagged_pipes_fail_closed_and_generator_layers(self) -> None:
        register_wan_models()
        self.assertIs(unified_attention.AttentionEvent, AttentionEvent)
        self.assertIs(wan_mod.AttentionEvent, AttentionEvent)

        # 48ch Wan 2.2 pipe tagged as 16ch Wan 2.1 -> fails closed!
        pipe_48 = _make_wan22_pipe(in_channels=48)
        pipe_48._lsp_model = MODELS["wan"]
        with self.assertRaises(ValueError):
            unified_attention.resolve_attention_adapter(pipe_48)
        with self.assertRaisesRegex(ValueError, "latent_channels"):
            wan_mod._validate_wan_pipe_core(pipe_48)

        # 16ch Wan 2.1 pipe tagged as 48ch Wan 2.2 -> fails closed!
        pipe_16 = _make_wan22_pipe(in_channels=16)
        pipe_16._lsp_model = WAN22_TI2V_MODEL
        with self.assertRaises(ValueError):
            unified_attention.resolve_attention_adapter(pipe_16)
        with self.assertRaisesRegex(ValueError, "latent_channels"):
            wan_mod._validate_wan_pipe_core(pipe_16)

        # Wan pipe tagged as MiniMax-H3 -> fails closed (never falls back to Wan!)
        pipe_h3_tag = _make_wan22_pipe(in_channels=48)
        pipe_h3_tag._lsp_model = MODELS["minimax-h3"]
        with self.assertRaises(ValueError):
            unified_attention.resolve_attention_adapter(pipe_h3_tag)

        # Non-Wan object tagged as Wan 2.2 -> fails closed (registered adapter verifies matches_pipe!)
        fake_h3 = SimpleNamespace(
            _lsp_model=WAN22_TI2V_MODEL, transformer=object(), scheduler=object()
        )
        with self.assertRaisesRegex(ValueError, "does not match"):
            unified_attention.resolve_attention_adapter(fake_h3)

        # Single-use generator layers are materialized once across all public entrypoints
        pipe = _make_wan22_pipe(in_channels=4)
        mask = torch.zeros(3, 2, 2, dtype=torch.bool)
        mask[0, 0, 0] = mask[1, 1, 1] = True
        with unified_attention.temporal_attention(
            pipe, layers=(i for i in (1,)), start=1, stop=2, mask=mask, bias=1.25
        ) as ev_temp:
            self._run_pipe(pipe, steps=2)
        self.assertEqual(ev_temp, [(1, 1), (1, 1)])

        with unified_attention.text_attention(
            pipe,
            prompt="a red lantern glows over calm water",
            phrase="red lantern",
            layers=(i for i in (1,)),
            start=1,
            stop=2,
            mask=mask,
            bias=1.25,
        ) as ev_text:
            self._run_pipe(pipe, steps=2)
        self.assertEqual(ev_text, [(1, 1)])

        with unified_attention.trajectory_attention(
            pipe,
            layers=(i for i in (1,)),
            start=1,
            stop=2,
            keys=[(0, 0, 0)],
            path=[(0.1, 0.1), (0.9, 0.9)],
            sigma_patch=1.0,
            strength=1.5,
        ) as ev_traj:
            self._run_pipe(pipe, steps=2)
        self.assertEqual(len(ev_traj), 2)

        with unified_attention.boost_text_kv(
            pipe,
            prompt="a red lantern glows over calm water",
            phrase="red lantern",
            layers=(i for i in (1,)),
            start=1,
            stop=2,
            mask=mask,
            copies=2.0,
        ) as ev_kv:
            self._run_pipe(pipe, steps=2)
        self.assertEqual(len(ev_kv), 1)

    def test_p1_2_bf16_dit_preserves_fp32_locked_anchors_bit_exact(self) -> None:
        pipe = _make_wan22_pipe(
            in_channels=4, expand_timesteps=True, dtype=torch.bfloat16
        )
        # Ensure source values cannot be represented exactly in BF16 (truncation would be ~0.003+)
        source = torch.randn(1, 4, 3, 4, 4, dtype=torch.float32) + 0.1234567
        self.assertGreater(
            float((source.bfloat16().float() - source).abs().max().item()), 1e-3
        )
        schedule = torch.zeros(3, 4, 4, dtype=torch.float32)
        schedule[1] = 0.5
        schedule[2] = 1.0
        plan = WanSchedulePlan(source=source, schedule=schedule, seed=7)

        for start_step in (0, 1):
            with self.subTest(start=start_step):
                info: dict = {}
                with wan_scheduled_context(pipe, plan, start=start_step, info=info):
                    out = self._run_pipe(pipe, steps=4, seed=7)
                self.assertEqual(out.dtype, torch.float32)
                self.assertTrue(
                    all(s["locked_cell_diff"] == 0.0 for s in info["steps"])
                )
                diff = float((out[:, :, 0:1] - source[:, :, 0:1]).abs().max().item())
                self.assertEqual(diff, 0.0)
                self.assertFalse(torch.equal(out[:, :, 2:3], source[:, :, 2:3]))

    def test_p1_3_nested_chaining_and_attn1_attn2_same_slot_composition(self) -> None:
        pipe = _make_wan22_pipe(in_channels=4, expand_timesteps=True)
        orig_procs = {
            (i, name): getattr(block, name).processor
            for i, block in enumerate(pipe.transformer.blocks)
            for name in ("attn1", "attn2")
        }
        prompt = "a red lantern glows over calm water"
        mask = torch.zeros(3, 2, 2, dtype=torch.bool)
        mask[0, 0, 1] = mask[1, 1, 0] = mask[2, 1, 1] = True

        # 1) Same (step=1, layer=1) across attn1 (trajectory) + attn2 (text)
        with (
            unified_attention.trajectory_attention(
                pipe,
                layers=(1,),
                start=1,
                stop=2,
                keys=[(0, 0, 1)],
                path=[(0.1, 0.1), (0.9, 0.9)],
                sigma_patch=1.0,
                strength=2.0,
            ) as traj_ev,
            unified_attention.text_attention(
                pipe,
                prompt=prompt,
                phrase="red lantern",
                layers=(1,),
                start=1,
                stop=2,
                mask=mask,
                bias=2.0,
            ) as text_ev,
        ):
            self.assertIn(("attn1", 1, 1), pipe._lsp_attention_slots)
            self.assertIn(("attn2", 1, 1), pipe._lsp_attention_slots)
            self._run_pipe(pipe, prompt=prompt, steps=3)
        self.assertEqual(len(traj_ev), 2)
        self.assertEqual(len(text_ev), 3)  # shared list: 2 from attn1 + 1 from attn2

        # 2) Same (step=1, layer=1) across attn1 (temporal) + attn2 (boost_text_kv)
        with (
            unified_attention.temporal_attention(
                pipe, layers=(1,), start=1, stop=2, mask=mask, bias=1.5
            ) as temp_ev,
            unified_attention.boost_text_kv(
                pipe,
                prompt=prompt,
                phrase="red lantern",
                layers=(1,),
                start=1,
                stop=2,
                mask=mask,
                copies=2.0,
            ) as kv_ev,
        ):
            self._run_pipe(pipe, prompt=prompt, steps=3)
        self.assertEqual(len(kv_ev), 1)
        self.assertEqual(len(temp_ev), 3)

        # 3) Disjoint step windows [0, 1) and [1, 2) on the SAME attn1 layer (processor chaining!)
        with (
            unified_attention.trajectory_attention(
                pipe,
                layers=(1,),
                start=0,
                stop=1,
                keys=[(0, 0, 1)],
                path=[(0.1, 0.1), (0.5, 0.5)],
                sigma_patch=1.0,
                strength=1.5,
            ) as traj_early,
            unified_attention.trajectory_attention(
                pipe,
                layers=(1,),
                start=1,
                stop=2,
                keys=[(0, 0, 1)],
                path=[(0.5, 0.5), (0.9, 0.9)],
                sigma_patch=1.0,
                strength=2.0,
            ) as traj_late,
        ):
            self.assertIsInstance(
                pipe.transformer.blocks[1].attn1.processor, WanSteerAttnProcessor
            )
            self.assertIsInstance(
                pipe.transformer.blocks[1].attn1.processor._base, WanSteerAttnProcessor
            )
            self._run_pipe(pipe, prompt=prompt, steps=3)
        self.assertEqual([(e.step, e.layer) for e in traj_early], [(0, 1), (0, 1)])
        self.assertEqual([(e.step, e.layer) for e in traj_late], [(1, 1), (1, 1)])

        # 4) Disjoint step windows [0, 1) and [1, 2) on the SAME attn2 layer (processor chaining!)
        with (
            unified_attention.text_attention(
                pipe,
                prompt=prompt,
                phrase="red lantern",
                layers=(1,),
                start=0,
                stop=1,
                mask=mask,
                bias=1.5,
            ),
            unified_attention.boost_text_kv(
                pipe,
                prompt=prompt,
                phrase="calm water",
                layers=(1,),
                start=1,
                stop=2,
                mask=mask,
                copies=2.0,
            ) as kv_late,
        ):
            self._run_pipe(pipe, prompt=prompt, steps=3)
        self.assertEqual([(e.step, e.layer) for e in kv_late], [(1, 1)])

        # 5) Overlapping same-target (attn1 + attn1 OR attn2 + attn2) still fails closed
        with (
            self.assertRaisesRegex(RuntimeError, "already active"),
            unified_attention.temporal_attention(
                pipe, layers=(1,), start=1, stop=2, mask=mask, bias=1.5
            ),
            unified_attention.trajectory_attention(
                pipe,
                layers=(1,),
                start=1,
                stop=2,
                keys=[(0, 0, 1)],
                path=[(0.1, 0.1), (0.9, 0.9)],
                sigma_patch=1.0,
                strength=1.5,
            ),
        ):
            pass

        # Exact processor restoration
        for (i, name), orig in orig_procs.items():
            self.assertIs(getattr(pipe.transformer.blocks[i], name).processor, orig)
        self.assertFalse(hasattr(pipe, "_lsp_attention_slots"))
        self.assertFalse(hasattr(pipe, "_lsp_attention_events"))

    def test_p1_4_pipeline_adapter_variable_duration_and_first_frame_fail_closed(
        self,
    ) -> None:
        register_wan_models()
        img = Image.new("RGB", (64, 64), (180, 40, 20))
        adapter = WanPipelineAdapter(WAN22_TI2V_MODEL, first_frame=img, offload=False)

        req_81 = Request(
            capability=Capability(
                schema_id="lsp.capability/v1",
                id="wan22-81f",
                version="0.1.0",
                sdk="0.1.0",
                model=wan22_model(frames=81, exact=True),
                steps=2,
                program={"op": "renoise", "start": 0, "stop": 2, "strength": 0.5},
            ),
            inputs=Inputs(
                prompt="a red lantern glows over calm water",
                target_region=(0.2, 0.2, 0.8, 0.8),
                resolution="384x256",
            ),
            seed=7,
            max_inference_steps=4,
        )

        captured_plan: list[WanSchedulePlan] = []
        captured_kwargs: dict = {}

        class _StubPipe:
            def __init__(self, *, image_encoder=None, expand_timesteps=True, vae=True):
                self.image_encoder = image_encoder
                self.config = SimpleNamespace(expand_timesteps=expand_timesteps)
                self.vae = _tiny_wan22_vae(z_dim=48) if vae else None
                self.transformer = _tiny_wan22_transformer(in_channels=48)
                self.scheduler = _tiny_wan_scheduler()
                self._execution_device = torch.device("cpu")

            def __call__(self, **kw):
                captured_kwargs.update(kw)
                return SimpleNamespace(frames=[[img]])

        # 1) image_encoder=None MUST NOT drop first_frame; num_frames & plan use 81f (21 latents)!
        adapter.pipe = _StubPipe(image_encoder=None, expand_timesteps=True, vae=True)

        @contextmanager
        def _capture_sched(p, plan, start=0):
            captured_plan.append(plan)
            yield {}

        with (
            patch(
                "lsp.adapters.wan.encode_wan",
                return_value=torch.zeros(1, 48, 1, 16, 24),
            ),
            patch("lsp.adapters.wan.wan_scheduled_context", side_effect=_capture_sched),
        ):
            frames_out = adapter.generate(req_81, callback=None)
        self.assertEqual(frames_out, [img])
        self.assertEqual(captured_kwargs["num_frames"], 81)
        self.assertEqual(len(captured_plan), 1)
        self.assertEqual(captured_plan[0].source.shape, (1, 48, 21, 16, 24))

        # 2) Fail closed when first_frame cannot be routed (image_encoder set, expand=False, or vae=None)
        for bad_pipe, pattern in (
            (_StubPipe(image_encoder=object()), "image_encoder"),
            (_StubPipe(expand_timesteps=False), "expand_timesteps"),
            (_StubPipe(vae=False), "VAE"),
        ):
            adapter.pipe = bad_pipe
            with self.assertRaisesRegex(ValueError, pattern):
                adapter.generate(req_81, callback=None)

    def test_p1_5_steer_request_capability_gating_and_multi_selection_accumulation(
        self,
    ) -> None:
        from lsp.contracts import AttentionSelection, TextCue

        custom_key = "synth-steer-test"
        custom_model = Model(
            id="SynthOrg/SteerTest",
            revision="b" * 40,
            adapter="synth-steer-test@0.1.0",
            layout="BCTHW",
            frames=17,
            scheduler="UniPCMultistepScheduler",
        )
        custom_codec = CodecSpec(
            name=custom_key,
            fps=24,
            latent_channels=16,
            spatial_compression=16,
            temporal_compression=4,
            patch_size=(1, 2, 2),
            min_frames=17,
            max_frames=17,
            default_frames=17,
            variable_duration=False,
            supported_resolutions=((384, 256),),
            native_resolution=(384, 256),
            pixel_norm=PixelNormSpec(kind="minus_one_to_one"),
        )

        # Case A: Custom adapter with custom steer_request MUST still be gated by capabilities!
        custom_steer_called = False

        class _NoTextCustomSteerAdapter:
            @property
            def capabilities(self) -> AttentionCapabilities:
                return AttentionCapabilities(
                    temporal_self_attention=True,
                    text_cross_attention=False,
                    trajectory_attention=False,
                    max_layers=4,
                    max_history=2,
                )

            def matches_pipe(self, p) -> bool:
                return True

            def transformer_blocks(self, p):
                return ()

            def prepare_step(self, p, step, timestep, hidden_states) -> PreparedStep:
                return PreparedStep(step=step, sigma=0.5)

            @contextmanager
            def install(self, p, *, layers, start, stop, **options):
                yield []

            @contextmanager
            def steer_request(self, p, req):
                nonlocal custom_steer_called
                custom_steer_called = True
                yield []

        register_model(
            ModelRegistration(
                key=custom_key,
                model=custom_model,
                codec=custom_codec,
                adapter_factory=lambda m, **kw: SimpleNamespace(model=m),
                attention=_NoTextCustomSteerAdapter(),
            ),
            replace=True,
        )
        try:
            fake_pipe = SimpleNamespace(_lsp_model=custom_model)
            req_with_text = SimpleNamespace(
                latent_shape=(1, 16, 5, 16, 24),
                inputs=SimpleNamespace(prompt="a red lantern"),
                capability=SimpleNamespace(
                    model=custom_model,
                    selections=(
                        TextCue(
                            phrase="red lantern",
                            layers=(0,),
                            start=0,
                            stop=1,
                            mask_xyxy=(0, 0, 2, 2),
                            frames=(0, 5),
                            bias=1.0,
                        ),
                    ),
                ),
            )
            with (
                self.assertRaisesRegex(ValueError, "text cross-attention"),
                unified_attention.steer_request(fake_pipe, req_with_text),
            ):
                pass
            self.assertFalse(custom_steer_called)

            # Case B: Generic multi-selection loop accumulates events across distinct lists!
            per_call_lists: list[list] = []

            class _MultiListAdapter:
                @property
                def capabilities(self) -> AttentionCapabilities:
                    return AttentionCapabilities(
                        temporal_self_attention=True,
                        text_cross_attention=True,
                        trajectory_attention=False,
                        max_layers=4,
                        max_history=2,
                    )

                def matches_pipe(self, p) -> bool:
                    return True

                def transformer_blocks(self, p):
                    return ()

                def prepare_step(
                    self, p, step, timestep, hidden_states
                ) -> PreparedStep:
                    return PreparedStep(step=step, sigma=0.5)

                @contextmanager
                def install(self, p, *, layers, start, stop, **options):
                    local: list = [(options["mode"], layers[0], "enter")]
                    per_call_lists.append(local)
                    yield local

            register_model(
                ModelRegistration(
                    key=custom_key,
                    model=custom_model,
                    codec=custom_codec,
                    adapter_factory=lambda m, **kw: SimpleNamespace(model=m),
                    attention=_MultiListAdapter(),
                ),
                replace=True,
            )
            req_multi = SimpleNamespace(
                latent_shape=(1, 16, 5, 16, 24),
                inputs=SimpleNamespace(prompt="a red lantern"),
                capability=SimpleNamespace(
                    model=custom_model,
                    selections=(
                        AttentionSelection(
                            layers=(0,),
                            start=0,
                            stop=1,
                            mask_xyxy=(0, 0, 2, 2),
                            bias=1.0,
                        ),
                        TextCue(
                            phrase="red lantern",
                            layers=(1,),
                            start=0,
                            stop=1,
                            mask_xyxy=(0, 0, 2, 2),
                            frames=(0, 5),
                            bias=1.0,
                        ),
                    ),
                ),
            )
            with unified_attention.steer_request(fake_pipe, req_multi) as ev:
                # Dynamically record runtime events inside the with block
                per_call_lists[0].append(("temporal", 0, "step"))
                per_call_lists[1].append(("text", 1, "step"))
                # Live view sees ALL selections even inside the with block!
                self.assertEqual(
                    list(ev),
                    [
                        ("temporal", 0, "enter"),
                        ("text", 1, "enter"),
                        ("temporal", 0, "step"),
                        ("text", 1, "step"),
                    ],
                )
            self.assertEqual(
                ev,
                [
                    ("temporal", 0, "enter"),
                    ("text", 1, "enter"),
                    ("temporal", 0, "step"),
                    ("text", 1, "step"),
                ],
            )
        finally:
            unregister_model(custom_key)

    def test_p1_6_temporal_attention_honors_clean_rows_and_max_history_30(self) -> None:
        self.assertEqual(wan_mod._WAN_MAX_HISTORY, 30)
        self.assertEqual(get_wan_attention_adapter().capabilities.max_history, 30)

        pipe = _make_wan22_pipe(in_channels=4, expand_timesteps=True)
        with self.assertRaisesRegex(ValueError, "history"):
            unified_attention.temporal_attention(
                pipe,
                layers=(1,),
                start=0,
                stop=1,
                mask=torch.ones(32, 2, 2, dtype=torch.bool),
                bias=1.0,
                history=31,
            )

        # Lock frames 0 and 1, leave frame 2 active -> dense & chunked skip locked frame-1 queries!
        source = torch.randn(1, 4, 3, 4, 4)
        schedule = torch.zeros(3, 4, 4, dtype=torch.float32)
        schedule[2] = 1.0
        plan = WanSchedulePlan(source=source, schedule=schedule, seed=5)

        mask_mixed = torch.zeros(3, 2, 2, dtype=torch.bool)
        mask_mixed[0, 0, 0] = True  # key
        mask_mixed[1, 0, 1] = True  # locked query (must get 0 bias!)
        mask_mixed[2, 1, 1] = True  # unlocked query (must get bias!)

        seen_dense_masks: list[torch.Tensor] = []

        def capture_mask(attn, args):
            if args[2] is not None:
                seen_dense_masks.append(args[2].detach().clone())

        with (
            wan_scheduled_context(pipe, plan, start=0),
            unified_attention.temporal_attention(
                pipe, layers=(1,), start=1, stop=2, mask=mask_mixed, bias=2.0
            ),
            pipe.transformer.blocks[1].attn1.register_forward_pre_hook(capture_mask),
        ):
            dense_out = self._run_pipe(pipe, steps=3, seed=5)
        self.assertEqual(len(seen_dense_masks), 2)
        for m in seen_dense_masks:
            # Frame 1 row 5 (1*4 + 1) is locked -> strictly 0.0 bias!
            self.assertEqual(float(m[5].abs().max().item()), 0.0)
            # Frame 2 row 11 (2*4 + 3) is unlocked -> receives 2.0 bias toward key 0!
            self.assertAlmostEqual(float(m[11, 0].item()), 2.0, places=5)
        torch.testing.assert_close(
            dense_out[:, :, :2], source[:, :, :2], atol=0.0, rtol=0.0
        )

        # Chunked path matches dense path with locked rows filtered out
        with (
            patch.object(wan_mod, "_WAN_DENSE_BIAS_LIMIT", 4),
            wan_scheduled_context(pipe, plan, start=0),
            unified_attention.temporal_attention(
                pipe, layers=(1,), start=1, stop=2, mask=mask_mixed, bias=2.0
            ),
        ):
            chunked_out = self._run_pipe(pipe, steps=3, seed=5)
        torch.testing.assert_close(dense_out, chunked_out, atol=1e-5, rtol=1e-5)

        # Selecting ONLY locked queries fails closed on both dense and chunked paths!
        mask_only_locked = torch.zeros(3, 2, 2, dtype=torch.bool)
        mask_only_locked[0, 0, 0] = True
        mask_only_locked[1, 0, 1] = True  # only locked frame 1!
        for limit in (4096, 4):
            with (
                self.subTest(dense_limit=limit),
                patch.object(wan_mod, "_WAN_DENSE_BIAS_LIMIT", limit),
                self.assertRaisesRegex(ValueError, "only locked Wan patches"),
                wan_scheduled_context(pipe, plan, start=0),
                unified_attention.temporal_attention(
                    pipe, layers=(1,), start=1, stop=2, mask=mask_only_locked, bias=2.0
                ),
            ):
                self._run_pipe(pipe, steps=3, seed=5)

    def test_p1_7_encode_wan_require_grad_inside_inference_mode(self) -> None:
        vae = _tiny_wan22_vae(z_dim=48)
        before_sha = _weights_digest(vae)
        leaf_rgb = torch.rand(1, 3, 5, 32, 32, dtype=torch.float32, requires_grad=True)

        with torch.inference_mode():
            z = encode_wan(vae, leaf_rgb, require_grad=True)
            self.assertTrue(z.requires_grad)

        (grad,) = torch.autograd.grad(z.square().mean(), leaf_rgb)
        self.assertEqual(grad.shape, leaf_rgb.shape)
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(float(grad.abs().max().item()), 0.0)
        for param in vae.parameters():
            self.assertFalse(param.requires_grad)
            self.assertIsNone(param.grad)
        self.assertEqual(_weights_digest(vae), before_sha)

    def test_p1_8_sequential_cfg_b2_and_ambiguous_batched_b2_fail_closed(self) -> None:
        pipe = _make_wan22_pipe(in_channels=4, expand_timesteps=True)
        prompt = "a red lantern glows over calm water"
        neg = "blurry dark"
        mask = torch.zeros(3, 2, 2, dtype=torch.bool)
        mask[1, 0, 1] = True

        # 1) Sequential CFG with num_videos_per_prompt=2 (B=2 under cache_context("cond"/"uncond"))
        def run_seq_b2():
            pipe._guidance_scale = 5.0
            pos_emb, neg_emb = pipe.encode_prompt(
                prompt=prompt,
                negative_prompt=neg,
                do_classifier_free_guidance=True,
                num_videos_per_prompt=2,
                max_sequence_length=16,
                device=torch.device("cpu"),
            )
            pipe.scheduler.set_timesteps(2)
            latents = torch.randn(
                2, 4, 3, 4, 4, generator=torch.Generator().manual_seed(29)
            )
            cond_outs, uncond_outs = [], []
            for t in pipe.scheduler.timesteps:
                t2d = torch.full((2, 12), float(t.item()))
                with pipe.transformer.cache_context("cond"):
                    c = pipe.transformer(
                        hidden_states=latents,
                        timestep=t2d,
                        encoder_hidden_states=pos_emb,
                        return_dict=False,
                    )[0]
                with pipe.transformer.cache_context("uncond"):
                    u = pipe.transformer(
                        hidden_states=latents,
                        timestep=t2d,
                        encoder_hidden_states=neg_emb,
                        return_dict=False,
                    )[0]
                cond_outs.append(c.detach().clone())
                uncond_outs.append(u.detach().clone())
                latents = pipe.scheduler.step(
                    u + 5.0 * (c - u), t, latents, return_dict=False
                )[0]
            return cond_outs, uncond_outs

        base_c, base_u = run_seq_b2()
        with unified_attention.text_attention(
            pipe,
            prompt=prompt,
            phrase="red lantern",
            layers=(1,),
            start=1,
            stop=2,
            mask=mask,
            bias=2.0,
        ):
            steered_c, steered_u = run_seq_b2()
        # Both batch items in "uncond" pass MUST remain bit-exact; BOTH in "cond" steered!
        self.assertTrue(torch.equal(base_u[1], steered_u[1]))
        self.assertFalse(torch.equal(base_c[1][0], steered_c[1][0]))
        self.assertFalse(torch.equal(base_c[1][1], steered_c[1][1]))

        # 2) Ambiguous batched B=2 without cache_context (identical embeddings) -> fails closed!
        with (
            self.assertRaisesRegex(ValueError, "ambiguous batched Wan CFG"),
            unified_attention.text_attention(
                pipe,
                prompt=prompt,
                phrase="red lantern",
                layers=(1,),
                start=1,
                stop=2,
                mask=mask,
                bias=2.0,
            ),
        ):
            pipe._guidance_scale = 5.0
            pos_emb, _ = pipe.encode_prompt(
                prompt=prompt,
                negative_prompt=prompt,
                do_classifier_free_guidance=True,
                max_sequence_length=16,
                device=torch.device("cpu"),
            )
            pipe.scheduler.set_timesteps(2)
            lat = torch.randn(2, 4, 3, 4, 4)
            pipe.scheduler.step(
                torch.zeros(1, 4, 3, 4, 4),
                pipe.scheduler.timesteps[0],
                lat[:1],
                return_dict=False,
            )
            t2d_1 = torch.full((2, 12), float(pipe.scheduler.timesteps[1].item()))
            pipe.transformer(
                hidden_states=lat,
                timestep=t2d_1,
                encoder_hidden_states=torch.cat([pos_emb, pos_emb], dim=0),
                return_dict=False,
            )

    def test_p1_9_scheduled_context_early_stop_fails_closed_and_cleans_up(self) -> None:
        pipe = _make_wan22_pipe(in_channels=4, expand_timesteps=True)
        source = torch.randn(1, 4, 3, 4, 4)
        schedule = torch.zeros(3, 4, 4, dtype=torch.float32)
        schedule[2] = 1.0
        plan = WanSchedulePlan(source=source, schedule=schedule, seed=3)

        with (
            self.assertRaisesRegex(ValueError, "final denoising step"),
            wan_scheduled_context(pipe, plan, start=0, stop=2),
        ):
            self._run_pipe(pipe, steps=4, seed=3)
        self.assertFalse(hasattr(pipe, "_lsp_clean_rows"))
        self.assertFalse(hasattr(pipe, "_lsp_expected_times"))
        self.assertFalse(hasattr(pipe, "_lsp_wan_schedule_active"))

    def test_p2_fused_projections_attn2_mask_rejection_and_step_loop_cleanup(
        self,
    ) -> None:
        # 1) fused_projections=True works across temporal, trajectory, and text attention
        pipe = _make_wan22_pipe(in_channels=4, expand_timesteps=True)
        pipe.transformer.fuse_qkv_projections()
        self.assertTrue(pipe.transformer.blocks[1].attn1.fused_projections)
        self.assertTrue(pipe.transformer.blocks[1].attn2.fused_projections)
        mask = torch.zeros(3, 2, 2, dtype=torch.bool)
        mask[0, 0, 0] = mask[1, 1, 1] = True
        with (
            unified_attention.trajectory_attention(
                pipe,
                layers=(1,),
                start=1,
                stop=2,
                keys=[(0, 0, 0)],
                path=[(0.1, 0.1), (0.9, 0.9)],
                sigma_patch=1.0,
                strength=1.5,
            ),
            unified_attention.text_attention(
                pipe,
                prompt="a red lantern glows over calm water",
                phrase="red lantern",
                layers=(1,),
                start=1,
                stop=2,
                mask=mask,
                bias=1.5,
            ),
        ):
            out = self._run_pipe(pipe, steps=2)
        self.assertTrue(torch.isfinite(out).all())

        # 2) Chunked WanSteerAttnProcessor avoids full-sequence to_q on unfused attn2
        pipe_unfused = _make_wan22_pipe(in_channels=4, expand_timesteps=True)
        q_shapes: list[tuple[int, ...]] = []
        attn2 = pipe_unfused.transformer.blocks[1].attn2

        def record_q(mod, args):
            q_shapes.append(tuple(args[0].shape))

        single_row_mask = torch.zeros(3, 2, 2, dtype=torch.bool)
        single_row_mask[1, 0, 1] = True  # only 1 active query out of 12!
        with (
            attn2.to_q.register_forward_pre_hook(record_q),
            unified_attention.text_attention(
                pipe_unfused,
                prompt="a red lantern glows over calm water",
                phrase="red lantern",
                layers=(1,),
                start=1,
                stop=2,
                mask=single_row_mask,
                bias=2.0,
            ),
        ):
            self._run_pipe(pipe_unfused, steps=2)
        # Step 1 cond pass calls base_out (12) + single chunk (1), NOT an extra discarded 12!
        # Across 2 steps * 2 CFG passes: 4 base calls of len 12 + 1 chunked call of len 1 = 5 total
        self.assertEqual(q_shapes.count((1, 12, 16)), 4)
        self.assertEqual(q_shapes.count((1, 1, 16)), 1)

        # 3) attention_mask is not None rejected in attn2 steer paths
        def inject_bad_mask(attn, args):
            x, enc, _, rot = args
            return x, enc, x.new_zeros((1, 1, x.shape[1], enc.shape[1])), rot

        with (
            self.assertRaisesRegex(ValueError, "unsupported Wan cross-attention call"),
            attn2.register_forward_pre_hook(inject_bad_mask),
            unified_attention.text_attention(
                pipe_unfused,
                prompt="a red lantern glows over calm water",
                phrase="red lantern",
                layers=(1,),
                start=1,
                stop=2,
                mask=single_row_mask,
                bias=2.0,
            ),
        ):
            self._run_pipe(pipe_unfused, steps=2)

        # 4) _wan_step_loop clears pipe._current_timestep on exception
        def boom(*args):
            raise RuntimeError("step boom")

        pos_emb, neg_emb = pipe_unfused.encode_prompt(
            prompt="a red lantern glows over calm water",
            negative_prompt="blurry dark",
            do_classifier_free_guidance=True,
            max_sequence_length=16,
            device=torch.device("cpu"),
        )
        with self.assertRaisesRegex(RuntimeError, "step boom"):
            wan_mod._wan_step_loop(
                pipe_unfused,
                latents=torch.randn(1, 4, 3, 4, 4),
                prompt_embeds=pos_emb,
                negative_prompt_embeds=neg_emb,
                start_step=0,
                stop_step=2,
                num_inference_steps=2,
                guidance_scale=5.0,
                expand_timesteps=True,
                callback_on_step_end=boom,
            )
        self.assertIsNone(pipe_unfused._current_timestep)


if __name__ == "__main__":
    unittest.main()
