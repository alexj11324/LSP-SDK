"""Offline CPU tests for Wan 2.2 auto-registration, Runtime 3-tuple attention slots, and verify_multimodel.py."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
import zipfile
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace

import lsp
from lsp.contracts import MODELS, Capability, Inputs, Request
from lsp.specs import (
    _WAN22_TI2V_PINNED_MODEL,
    WAN22_TI2V_CODEC,
    get_adapter_factory,
    get_attention_adapter,
    get_codec,
    get_denoiser_adapter,
    get_registration,
    list_registered_models,
    unregister_model,
)
from lsp.support import capabilities

HAS_WAN = all(find_spec(name) for name in ("torch", "diffusers", "transformers"))
ROOT = Path(__file__).resolve().parents[1]
VERIFY_MULTIMODEL_PATH = ROOT / "scripts" / "verify_multimodel.py"

if HAS_WAN:
    import torch
    import torch.nn.functional as F
    from diffusers import (
        AutoencoderKLWan,
        UniPCMultistepScheduler,
        WanPipeline,
        WanTransformer3DModel,
    )

    from lsp.adapters.wan import (
        WAN22_KEY,
        WAN22_REPO,
        WAN22_REVISION,
        WAN22_TI2V_MODEL,
        WanAttentionAdapter,
        WanDenoiserAdapter,
        WanPipelineAdapter,
        WanSchedulePlan,
        register_wan_models,
        wan22_model,
        wan_complete_holes,
        wan_scheduled_context,
    )
    from lsp.attention import boost_text_kv, trajectory_attention
    from lsp.dataset import load_jsonl
    from lsp.h3_attention import H3AttentionAdapter
    from lsp.runtime import Runtime, _expected_external_attention_counts

    def _load_verify_multimodel():
        spec = importlib.util.spec_from_file_location(
            "lsp_verify_multimodel_test", VERIFY_MULTIMODEL_PATH
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    verify_multimodel = _load_verify_multimodel()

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
                return SimpleNamespace(
                    input_ids=torch.tensor(all_ids, dtype=torch.long),
                    attention_mask=torch.tensor(all_masks, dtype=torch.long),
                    offset_mapping=all_offsets if return_offsets_mapping else None,
                )
            res: dict[str, object] = {"input_ids": all_ids if batch else all_ids[0]}
            if return_attention_mask:
                res["attention_mask"] = all_masks if batch else all_masks[0]
            if return_offsets_mapping:
                res["offset_mapping"] = all_offsets if batch else all_offsets[0]
            return res

    class _TinyUMT5Encoder(torch.nn.Module):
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
            return SimpleNamespace(
                last_hidden_state=self.norm(self.proj(self.embed(input_ids)))
            )

    class _SmoothTinyAutoencoderKLWan(AutoencoderKLWan):
        """Real AutoencoderKLWan subclass decoding smooth, non-strobing differentiable RGB on CPU."""

        def __init__(self, *, z_dim: int = 48) -> None:
            means = [round(-0.2 + 0.01 * i, 4) for i in range(z_dim)]
            stds = [round(1.0 + 0.01 * i, 4) for i in range(z_dim)]
            super().__init__(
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
            self.smooth_enc = torch.nn.Conv3d(3, z_dim, kernel_size=1)
            self.smooth_dec = torch.nn.Conv3d(z_dim, 3, kernel_size=1)
            with torch.no_grad():
                self.smooth_enc.weight.zero_()
                self.smooth_enc.bias.zero_()
                self.smooth_dec.weight.zero_()
                self.smooth_dec.bias.zero_()
                for c in range(3):
                    self.smooth_enc.weight[c, c, 0, 0, 0] = 1.0
                    self.smooth_dec.weight[c, c, 0, 0, 0] = 1.0
                for c in range(3, z_dim):
                    self.smooth_dec.weight[c % 3, c, 0, 0, 0] = 0.02
            self.eval().requires_grad_(False)

        def encode(self, x: torch.Tensor, return_dict: bool = True):
            t_in = x.shape[2]
            slices = [x[:, :, 0:1]]
            for start in range(1, t_in, 4):
                slices.append(x[:, :, start : start + 4].mean(dim=2, keepdim=True))
            pooled_t = torch.cat(slices, dim=2)
            pooled = F.avg_pool3d(pooled_t, kernel_size=(1, 16, 16), stride=(1, 16, 16))
            z = self.smooth_enc(pooled)
            return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda z=z: z))

        def decode(self, z: torch.Tensor, return_dict: bool = True):
            t_lat, h_lat, w_lat = z.shape[2:]
            t_out = 1 if t_lat == 1 else 1 + (t_lat - 1) * 4
            h_out, w_out = h_lat * 16, w_lat * 16
            # Differentiable latent modulation + smooth drifting spatial scene for media QA.
            lat_rgb = 0.14 * torch.tanh(self.smooth_dec(z))
            lat_up = F.interpolate(
                lat_rgb,
                size=(t_out, h_out, w_out),
                mode="trilinear",
                align_corners=True,
            )
            dev, dt = z.device, z.dtype
            tt = torch.linspace(0.0, 1.0, t_out, device=dev, dtype=dt).view(
                1, 1, t_out, 1, 1
            )
            yy = torch.linspace(-1.0, 1.0, h_out, device=dev, dtype=dt).view(
                1, 1, 1, h_out, 1
            )
            xx = torch.linspace(-1.0, 1.0, w_out, device=dev, dtype=dt).view(
                1, 1, 1, 1, w_out
            )
            shape = (z.shape[0], 1, t_out, h_out, w_out)
            r = (0.45 * xx + 0.18 * tt - 0.10).expand(shape)
            g = (0.35 * yy - 0.12 * tt).expand(shape)
            b = (-0.30 * xx + 0.25 * yy + 0.14 * tt).expand(shape)
            base = torch.cat([r, g, b], dim=1)
            rgb = (base + lat_up).clamp(-0.98, 0.98)
            return SimpleNamespace(sample=rgb) if return_dict else (rgb,)

    def _make_fake_wan22_pipe(*, num_layers: int = 2) -> WanPipeline:
        vocab = (
            "A",
            "a",
            "bright",
            "glowing",
            "red",
            "sports",
            "car",
            "driving",
            "forward",
            "away",
            "from",
            "the",
            "camera",
            "down",
            "sunlit",
            "coastal",
            "highway",
            "beside",
            "sparkling",
            "blue",
            "ocean,",
            "steady",
            "rear",
            "tracking",
            "camera,",
            "crisp",
            "daylight,",
            "cinematic",
            "24fps",
            "film",
            "lantern",
            "drifting",
            "smoothly",
            "across",
            "calm",
            "dark",
            "water",
            "at",
            "twilight",
            "blurry",
        )
        tokenizer = _TinyWordTokenizer(vocab)
        text_encoder = (
            _TinyUMT5Encoder(tokenizer.vocab_size, 16).eval().requires_grad_(False)
        )
        transformer = (
            WanTransformer3DModel(
                num_attention_heads=2,
                attention_head_dim=8,
                in_channels=48,
                out_channels=48,
                text_dim=16,
                freq_dim=8,
                ffn_dim=32,
                num_layers=num_layers,
                patch_size=(1, 2, 2),
                qk_norm="rms_norm_across_heads",
                cross_attn_norm=True,
            )
            .eval()
            .requires_grad_(False)
        )
        vae = _SmoothTinyAutoencoderKLWan(z_dim=48)
        scheduler = UniPCMultistepScheduler(
            prediction_type="flow_prediction",
            use_flow_sigmas=True,
            flow_shift=5.0,
            predict_x0=True,
            solver_order=2,
            solver_type="bh2",
            timestep_spacing="linspace",
        )
        pipe = WanPipeline(
            tokenizer=tokenizer,
            text_encoder=text_encoder,
            vae=vae,
            transformer=transformer,
            scheduler=scheduler,
            expand_timesteps=True,
        )
        pipe.set_progress_bar_config(disable=True)
        return pipe


class Wan22BuiltinRegistrationAndPurityTests(unittest.TestCase):
    def test_pure_python_auto_registration_and_blocked_import_purity(self) -> None:
        src_dir = str(ROOT / "src")
        heavy = (
            "torch",
            "numpy",
            "PIL",
            "imageio_ffmpeg",
            "diffusers",
            "transformers",
        )
        code = (
            "import json, sys\n"
            f"blocked = set({heavy!r})\n"
            "class _Blocker:\n"
            "    def find_spec(self, name, path=None, target=None):\n"
            "        if name.split('.')[0] in blocked:\n"
            "            raise ImportError(f'blocked optional dep: {name}')\n"
            "sys.meta_path.insert(0, _Blocker())\n"
            f"sys.path.insert(0, {src_dir!r})\n"
            "import lsp, lsp.specs, lsp.runtime, lsp.support\n"
            "reg = lsp.specs.get_registration('wan22-ti2v-5b')\n"
            "h3_reg = lsp.specs.get_registration('minimax-h3')\n"
            "wan_reg = lsp.specs.get_registration('wan')\n"
            "caps = lsp.support.capabilities('wan22-ti2v-5b')\n"
            "loaded = [m for m in blocked if m in sys.modules]\n"
            "print(json.dumps({\n"
            "    'loaded': loaded,\n"
            "    'models': list(lsp.specs.list_registered_models()),\n"
            "    'in_MODELS': 'wan22-ti2v-5b' in lsp.MODELS,\n"
            "    'min_steps': reg.min_acceptance_steps,\n"
            "    'audio': caps['audio'],\n"
            "    'keyframes': caps['keyframes'],\n"
            "    'h3_has_attn_factory': h3_reg.attention_factory is not None,\n"
            "    'wan_has_factories': all([\n"
            "        wan_reg.adapter_factory is not None,\n"
            "        wan_reg.denoiser_factory is not None,\n"
            "        wan_reg.attention_factory is not None,\n"
            "    ]),\n"
            "    'wan22_has_factories': all([\n"
            "        reg.adapter_factory is not None,\n"
            "        reg.denoiser_factory is not None,\n"
            "        reg.attention_factory is not None,\n"
            "    ]),\n"
            "}))\n"
        )
        out = subprocess.check_output([sys.executable, "-c", code], text=True).strip()
        info = json.loads(out)
        self.assertEqual(info["loaded"], [])
        self.assertTrue(info["in_MODELS"])
        self.assertIn("wan22-ti2v-5b", info["models"])
        self.assertEqual(info["min_steps"], 20)
        self.assertFalse(info["audio"])
        self.assertEqual(info["keyframes"], ["first_frame"])
        self.assertTrue(info["h3_has_attn_factory"])
        self.assertTrue(info["wan_has_factories"])
        self.assertTrue(info["wan22_has_factories"])

    def test_builtin_protection_and_codec_contract(self) -> None:
        self.assertIn("wan22-ti2v-5b", MODELS)
        self.assertIn("wan22-ti2v-5b", list_registered_models())
        reg = get_registration("wan22-ti2v-5b")
        self.assertEqual(get_codec("wan22-ti2v-5b"), WAN22_TI2V_CODEC)
        self.assertEqual(reg.min_acceptance_steps, 20)
        self.assertEqual(reg.offload_block_attr, "blocks")
        self.assertEqual(reg.offload_phases, ("text_encoder", "dit", "video_vae"))
        caps = capabilities("wan22-ti2v-5b")
        self.assertFalse(caps["audio"])
        self.assertEqual(caps["keyframes"], ["first_frame"])
        with self.assertRaisesRegex(ValueError, "force=True"):
            unregister_model("wan22-ti2v-5b")

    @unittest.skipUnless(HAS_WAN, "requires torch, diffusers, and transformers")
    def test_lazy_factories_resolve_h3_and_wan_and_register_idempotent(self) -> None:
        self.assertEqual(register_wan_models(), (WAN22_KEY,))
        self.assertIsInstance(get_attention_adapter("minimax-h3"), H3AttentionAdapter)
        self.assertIsInstance(get_attention_adapter("wan"), WanAttentionAdapter)
        self.assertIsInstance(get_attention_adapter(WAN22_KEY), WanAttentionAdapter)
        self.assertIsInstance(get_denoiser_adapter("wan"), WanDenoiserAdapter)
        self.assertIsInstance(get_denoiser_adapter(WAN22_KEY), WanDenoiserAdapter)
        self.assertIsInstance(
            get_adapter_factory(WAN22_KEY)(WAN22_TI2V_MODEL, offload=False),
            WanPipelineAdapter,
        )
        self.assertIsInstance(
            get_adapter_factory("wan")(MODELS["wan"], offload=False),
            WanPipelineAdapter,
        )
        self.assertEqual(lsp.MODELS[WAN22_KEY], WAN22_TI2V_MODEL)
        # Single source of truth: adapters/wan aliases specs definitions directly.
        self.assertIs(WAN22_TI2V_MODEL, _WAN22_TI2V_PINNED_MODEL)
        from lsp.adapters import wan as wan_mod

        self.assertIs(wan_mod.WAN22_TI2V_CODEC, WAN22_TI2V_CODEC)

    def test_colab_bundle_includes_nested_adapters_subpackage(self) -> None:
        colab_spec = importlib.util.spec_from_file_location(
            "lsp_colab_bundle_test", ROOT / "scripts" / "colab.py"
        )
        assert colab_spec is not None and colab_spec.loader is not None
        colab = importlib.util.module_from_spec(colab_spec)
        colab_spec.loader.exec_module(colab)
        with tempfile.TemporaryDirectory() as tmp:
            archive_path = Path(tmp) / "sdk.zip"
            colab.bundle(archive_path, root=ROOT)
            with zipfile.ZipFile(archive_path) as zf:
                names = set(zf.namelist())
        for expected in (
            "src/lsp/adapters/__init__.py",
            "src/lsp/adapters/base.py",
            "src/lsp/adapters/h3.py",
            "src/lsp/adapters/wan.py",
        ):
            self.assertIn(expected, names)
        self.assertFalse(any("__pycache__" in name for name in names))


@unittest.skipUnless(HAS_WAN, "requires torch, diffusers, and transformers")
class RuntimeExternalAttentionSlotNormalizationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(13)
        self.pipe = _make_fake_wan22_pipe(num_layers=2)
        self.model = wan22_model(frames=17, exact=True)
        self.adapter = WanPipelineAdapter(self.model, offload=False, device="cpu")
        self.adapter.pipe = self.pipe
        self.runtime = Runtime(self.adapter)
        cap = Capability(
            schema_id="lsp.capability/v1",
            id="wan22-ext-attn",
            version="0.1.0",
            sdk="0.1.0",
            model=self.model,
            steps=2,
            program={"op": "renoise", "start": 0, "stop": 2, "strength": 0.5},
        )
        self.prompt = "A glowing red lantern drifting smoothly across calm dark water"
        self.request = Request(
            capability=cap,
            inputs=Inputs(
                prompt=self.prompt,
                target_region=(0.2, 0.2, 0.8, 0.8),
                resolution="384x256",
            ),
            seed=42,
            max_inference_steps=2,
        )

    def test_runtime_execute_validates_attn1_attn2_and_composed_3tuple_slots(
        self,
    ) -> None:
        # 17f @ 384x256 -> (1, 48, 5, 16, 24) latents -> (5, 8, 12) patches
        mask = torch.zeros(5, 8, 12, dtype=torch.bool)
        mask[:, 2:6, 3:9] = True

        def noop(grid, step, sigma, inputs):
            return grid

        # 1. External attn1 (trajectory_attention) with CFG -> 2 passes per slot
        with trajectory_attention(
            self.pipe,
            layers=(1,),
            start=0,
            stop=1,
            keys=[(0, 4, 6)],
            path=[(0.25, 0.5), (0.75, 0.5)],
            sigma_patch=1.5,
            strength=1.5,
        ):
            res_attn1 = self.runtime.execute(self.request, hook=noop)
        self.assertTrue(res_attn1.metrics["external_attention"])
        self.assertEqual(res_attn1.metrics["attention_events"], [(0, 1), (0, 1)])

        # 2. External attn2 (boost_text_kv, cond-pass only!) -> 1 pass per slot
        with boost_text_kv(
            self.pipe,
            prompt=self.prompt,
            phrase="red lantern",
            layers=(1,),
            start=0,
            stop=1,
            mask=mask,
            copies=2.0,
        ):
            res_attn2 = self.runtime.execute(self.request, hook=noop)
        self.assertTrue(res_attn2.metrics["external_attention"])
        self.assertEqual(res_attn2.metrics["attention_events"], [(0, 1)])

        # 3. Composed attn1 + attn2 on the SAME (step=0, layer=1) -> 2 + 1 = 3 events!
        with (
            trajectory_attention(
                self.pipe,
                layers=(1,),
                start=0,
                stop=1,
                keys=[(0, 4, 6)],
                path=[(0.25, 0.5), (0.75, 0.5)],
                sigma_patch=1.5,
                strength=1.5,
            ),
            boost_text_kv(
                self.pipe,
                prompt=self.prompt,
                phrase="red lantern",
                layers=(1,),
                start=0,
                stop=1,
                mask=mask,
                copies=2.0,
            ),
        ):
            res_both = self.runtime.execute(self.request, hook=noop)
        self.assertTrue(res_both.metrics["external_attention"])
        self.assertEqual(res_both.metrics["attention_events"].count((0, 1)), 3)

        # 4. External attn1 (trajectory_attention, cond_only=True) -> 1 pass under CFG
        with trajectory_attention(
            self.pipe,
            layers=(1,),
            start=0,
            stop=1,
            keys=[(0, 4, 6)],
            path=[(0.25, 0.5), (0.75, 0.5)],
            sigma_patch=1.5,
            strength=1.5,
            cond_only=True,
        ):
            res_cond = self.runtime.execute(self.request, hook=noop)
        self.assertTrue(res_cond.metrics["external_attention"])
        self.assertEqual(res_cond.metrics["attention_events"], [(0, 1)])
        self.assertFalse(hasattr(self.pipe, "_lsp_attention_cond_only_slots"))

        # 5. Composed cond_only=True attn1 + attn2 on SAME (step=0, layer=1) -> 1 + 1 = 2 events
        with (
            trajectory_attention(
                self.pipe,
                layers=(1,),
                start=0,
                stop=1,
                keys=[(0, 4, 6)],
                path=[(0.25, 0.5), (0.75, 0.5)],
                sigma_patch=1.5,
                strength=1.5,
                cond_only=True,
            ),
            boost_text_kv(
                self.pipe,
                prompt=self.prompt,
                phrase="red lantern",
                layers=(1,),
                start=0,
                stop=1,
                mask=mask,
                copies=2.0,
            ),
        ):
            res_cond_both = self.runtime.execute(self.request, hook=noop)
        self.assertTrue(res_cond_both.metrics["external_attention"])
        self.assertEqual(res_cond_both.metrics["attention_events"].count((0, 1)), 2)
        self.assertFalse(hasattr(self.pipe, "_lsp_attention_cond_only_slots"))

    def test_wan_denoiser_post_step_clock_and_zero_channel_fail_closed(self) -> None:
        denoiser = WanDenoiserAdapter()
        pipe = _make_fake_wan22_pipe(num_layers=2)
        pipe.scheduler.set_timesteps(4)
        sample = torch.randn(1, 48, 5, 16, 24)

        # Valid post-step callback progression reaches exact terminal sigma == 0.0.
        for idx, t in enumerate(pipe.scheduler.timesteps):
            pipe.scheduler.step(torch.zeros_like(sample), t, sample)
            clock = denoiser.step_clock(pipe, idx, t, {"latents": sample})
            self.assertEqual(clock.step, idx)
            self.assertAlmostEqual(
                clock.sigma, float(pipe.scheduler.sigmas[idx + 1]), places=6
            )
            if idx == len(pipe.scheduler.timesteps) - 1:
                self.assertEqual(clock.sigma, 0.0)
                self.assertIsNone(clock.next_sigma)

        # Desynced step_index or unpopulated sigmas in post-step callback must fail closed.
        pipe.scheduler.set_timesteps(4)
        with self.assertRaisesRegex(RuntimeError, "unexpected scheduler step index"):
            denoiser.step_clock(
                pipe, 0, pipe.scheduler.timesteps[0], {"latents": sample}
            )
        pipe.scheduler._step_index = 3
        with self.assertRaisesRegex(RuntimeError, "unexpected scheduler step index"):
            denoiser.step_clock(
                pipe, 0, pipe.scheduler.timesteps[0], {"latents": sample}
            )
        fresh = SimpleNamespace(
            scheduler=UniPCMultistepScheduler(
                prediction_type="flow_prediction", use_flow_sigmas=True
            )
        )
        with self.assertRaisesRegex(RuntimeError, "unexpected scheduler step index"):
            denoiser.step_clock(fresh, 0, 500.0, {"latents": sample})

        # Zero-channel latent grid must fail closed in unpack_latents.
        with self.assertRaisesRegex(ValueError, "C>0"):
            denoiser.unpack_latents(torch.zeros(1, 0, 5, 16, 24))

    def test_expected_slot_counts_rejects_unknown_target(self) -> None:
        fake_pipe = SimpleNamespace(
            do_classifier_free_guidance=True,
            _lsp_attention_slots={("attn99", 0, 1)},
        )
        reg = get_registration(WAN22_KEY)
        with self.assertRaisesRegex(RuntimeError, "unsupported external attention"):
            _expected_external_attention_counts(fake_pipe, reg)


@unittest.skipUnless(HAS_WAN, "requires torch, diffusers, and transformers")
class VerifyMultimodelRunnerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(29)

    def test_cli_rejects_smoke_steps_without_allow_smoke(self) -> None:
        pipe = _make_fake_wan22_pipe(num_layers=2)
        with (
            tempfile.TemporaryDirectory() as tmp,
            self.assertRaisesRegex(ValueError, "allow-smoke"),
        ):
            verify_multimodel.main(
                [
                    "--output",
                    tmp,
                    "--steps",
                    "4",
                    "--frames",
                    "17",
                    "--size",
                    "384x256",
                ],
                pipe=pipe,
            )

    def test_full_four_stage_cpu_verification_with_compare(self) -> None:
        pipe = _make_fake_wan22_pipe(num_layers=2)
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "run"
            summary = verify_multimodel.main(
                [
                    "--output",
                    str(out_dir),
                    "--steps",
                    "2",
                    "--allow-smoke",
                    "--frames",
                    "17",
                    "--size",
                    "384x256",
                    "--seed",
                    "42",
                    "--compare",
                ],
                pipe=pipe,
            )

            self.assertTrue(summary["all_passed"], json.dumps(summary, indent=2))
            self.assertTrue(summary["weights_frozen"])
            self.assertEqual(summary["weights_before"], summary["weights_after"])
            self.assertEqual(summary["model"]["key"], WAN22_KEY)
            self.assertEqual(summary["model"]["id"], WAN22_REPO)
            self.assertEqual(summary["model"]["revision"], WAN22_REVISION)
            self.assertEqual(
                set(summary["stages"].keys()),
                {"baseline", "holes", "attention", "refine"},
            )
            self.assertTrue((out_dir / "summary.json").is_file())

            # Stage 1: baseline
            base_check = json.loads(
                (out_dir / "baseline" / "check.json").read_text(encoding="utf-8")
            )
            self.assertTrue(base_check["checks_met"])
            self.assertTrue(base_check["quality"]["passed"])
            self.assertEqual(base_check["latent_shape"], [1, 48, 5, 16, 24])
            self.assertTrue((out_dir / "baseline" / "render" / "video.mp4").is_file())
            for png in ("frame_000.png", "frame_008.png", "frame_016.png"):
                self.assertTrue((out_dir / "baseline" / "review" / png).is_file())

            # Stage 2: holes (expand_timesteps=True, locked_cell_diff == 0.0)
            holes_check = json.loads(
                (out_dir / "holes" / "check.json").read_text(encoding="utf-8")
            )
            self.assertTrue(holes_check["checks_met"])
            self.assertTrue(holes_check["expand_timesteps"])
            self.assertEqual(holes_check["locked_cell_diff"], 0.0)
            self.assertGreater(holes_check["hole_changed_max"], 0.0)
            self.assertTrue(holes_check["hole_contrast"]["passed"])
            self.assertGreaterEqual(
                holes_check["hole_contrast"]["contrast_ratio"], 0.50
            )
            self.assertLessEqual(
                holes_check["hole_contrast"]["boundary_seam_mae_max"], 25.0
            )
            self.assertTrue(holes_check["quality"]["passed"])
            self.assertTrue((out_dir / "holes" / "review" / "compare.mp4").is_file())

            # Stage 3: attention (attn1 trajectory + attn2 cond-only boost_text_kv)
            attn_check = json.loads(
                (out_dir / "attention" / "check.json").read_text(encoding="utf-8")
            )
            self.assertTrue(attn_check["checks_met"])
            self.assertTrue(attn_check["processors_restored"])
            self.assertGreater(attn_check["trajectory_events"], 0)
            self.assertGreater(attn_check["text_kv_events"], 0)
            self.assertTrue(attn_check["quality"]["passed"])
            self.assertTrue(
                (out_dir / "attention" / "review" / "compare.mp4").is_file()
            )

            # Stage 4: refine (frozen VAE autograd + 48ch LatentDelta + RepairPair/SFT)
            ref_check = json.loads(
                (out_dir / "refine" / "check.json").read_text(encoding="utf-8")
            )
            self.assertTrue(ref_check["checks_met"])
            self.assertTrue(ref_check["weights_frozen"])
            self.assertTrue(ref_check["direct_autograd_ok"])
            self.assertLess(ref_check["after_loss"], ref_check["before_loss"])
            self.assertEqual(ref_check["latent_channels"], 48)
            self.assertEqual(ref_check["delta_apply"]["outside_changed_cells"], 0)
            self.assertTrue(ref_check["delta_apply"]["applied"])
            self.assertEqual(ref_check["repair_pairs"], 1)
            self.assertTrue(ref_check["quality"]["passed"])
            self.assertTrue((out_dir / "refine" / "review" / "compare.mp4").is_file())

            pairs_path = out_dir / "refine" / "dataset" / "repair_pairs.jsonl"
            sft_path = out_dir / "refine" / "dataset" / "sft.jsonl"
            reloaded = load_jsonl(
                pairs_path, expected_digest=ref_check["repair_pairs_sha256"]
            )
            self.assertEqual(len(reloaded), 1)
            self.assertTrue(reloaded[0].verified_frozen_weights)
            self.assertTrue(reloaded[0].verified_latent_only)
            sft_line = json.loads(sft_path.read_text(encoding="utf-8").strip())
            self.assertEqual(len(sft_line["messages"]), 3)
            self.assertGreater(sft_line["reward"], 0.0)

    def test_expand_timesteps_align_drift_preserves_hole_contrast_and_unipc_order(
        self,
    ) -> None:
        from unittest.mock import patch

        pipe = _make_fake_wan22_pipe(num_layers=2)
        # 9f -> 3 latent frames, 64x64 @ spatial_scale=16 -> 4x4 latents
        pipe.vae = None
        source = torch.randn(1, 48, 3, 4, 4) * 2.5 + 0.4
        target_hole = torch.randn(1, 48, 1, 4, 4) * 2.5 + 0.4

        # 1. Zero-drift perfect flow model (v = -x0 on locked t=0, v = (x - target)/sigma on hole):
        #    Even with align_drift=True, hole contrast must NOT collapse to 0.37x fog!
        def perfect_flow(hidden_states, timestep, **kwargs):
            vel = torch.empty_like(hidden_states)
            sigma = float(pipe.scheduler.sigmas[pipe.scheduler.step_index or 0].item())
            # Locked frames 0 and 2 sit at clean t=0 -> flow model predicts v = -x0
            vel[:, :, 0:1] = -hidden_states[:, :, 0:1]
            vel[:, :, 2:3] = -hidden_states[:, :, 2:3]
            # Hole frame 1 at active sigma -> exact target flow velocity (x - x0_target)/sigma
            denom = max(sigma, 1e-6)
            vel[:, :, 1:2] = (hidden_states[:, :, 1:2] - target_hole) / denom
            return (vel,)

        plan_align = wan_complete_holes(source, (1, 2), seed=9, align_drift=True)
        with (
            patch.object(pipe.transformer, "forward", side_effect=perfect_flow),
            wan_scheduled_context(pipe, plan_align, start=0) as info_align,
        ):
            out_align = pipe(
                prompt="A bright red sports car driving forward",
                negative_prompt="blurry dark",
                height=64,
                width=64,
                num_frames=9,
                num_inference_steps=10,
                guidance_scale=1.0,
                output_type="latent",
                generator=torch.Generator().manual_seed(9),
            ).frames
        self.assertTrue(all(s["locked_cell_diff"] == 0.0 for s in info_align["steps"]))
        hole_std = float(out_align[:, :, 1:2].std().item())
        target_std = float(target_hole.std().item())
        self.assertGreaterEqual(hole_std, 0.98 * target_std)

        # 2. Binary {0, 1} holes preserve 2nd-order UniPC (lower_order_nums > 0, unlocked_delta == 0.0)
        plan_binary = wan_complete_holes(source, (1, 2), seed=9, align_drift=False)
        observed_orders: list[int] = []

        def record_order(p, i, t, values):
            observed_orders.append(int(p.scheduler.lower_order_nums))
            return {}

        with wan_scheduled_context(pipe, plan_binary, start=0) as info_bin:
            pipe(
                prompt="A bright red sports car driving forward",
                negative_prompt="blurry dark",
                height=64,
                width=64,
                num_frames=9,
                num_inference_steps=4,
                guidance_scale=5.0,
                output_type="latent",
                generator=torch.Generator().manual_seed(9),
                callback_on_step_end=record_order,
                callback_on_step_end_tensor_inputs=["latents"],
            )
        self.assertTrue(all(s["unlocked_delta"] == 0.0 for s in info_bin["steps"]))
        self.assertTrue(all(s["locked_cell_diff"] == 0.0 for s in info_bin["steps"]))
        self.assertGreater(max(observed_orders), 0)

        # 3. Partial 0 < g < 1 schedule still resets UniPC (unlocked_delta > 0, lower_order_nums == 0)
        partial_sched = torch.zeros(3, 4, 4, dtype=torch.float32)
        partial_sched[1] = 0.5
        partial_sched[2] = 1.0
        plan_partial = WanSchedulePlan(source=source, schedule=partial_sched, seed=9)
        partial_orders: list[int] = []

        def record_partial(p, i, t, values):
            partial_orders.append(int(p.scheduler.lower_order_nums))
            return {}

        with wan_scheduled_context(pipe, plan_partial, start=0) as info_part:
            pipe(
                prompt="A bright red sports car driving forward",
                negative_prompt="blurry dark",
                height=64,
                width=64,
                num_frames=9,
                num_inference_steps=4,
                guidance_scale=5.0,
                output_type="latent",
                generator=torch.Generator().manual_seed(9),
                callback_on_step_end=record_partial,
                callback_on_step_end_tensor_inputs=["latents"],
            )
        self.assertTrue(all(s["unlocked_delta"] > 0.0 for s in info_part["steps"]))
        self.assertEqual(partial_orders, [0, 0, 0, 0])

    def test_hole_contrast_and_boundary_seam_gate_fails_closed(self) -> None:
        import numpy as np
        from PIL import Image

        # Smooth 17-frame clip with high contrast (~55 std) across all frames -> passes
        xx = np.linspace(20.0, 220.0, 64, dtype=np.float32)[None, :]
        grad = np.repeat(xx, 64, axis=0)
        good_frames = [
            Image.fromarray(
                np.stack([grad, grad * 0.9, grad * 0.8], axis=-1)
                .clip(0, 255)
                .astype(np.uint8)
            )
            for _ in range(17)
        ]
        good = verify_multimodel._assess_hole_contrast(good_frames, (1, 4))
        self.assertTrue(good["passed"])
        self.assertGreaterEqual(good["contrast_ratio"], 0.99)

        # Collapsed 0.37x grey fog inside hole frames (indices 1..12) -> fails closed!
        fog = (128.0 + 0.35 * (grad - 120.0)).clip(0, 255).astype(np.uint8)
        fog_img = Image.fromarray(np.stack([fog, fog, fog], axis=-1))
        fog_frames = [good_frames[0], *[fog_img] * 12, *good_frames[13:]]
        bad_fog = verify_multimodel._assess_hole_contrast(fog_frames, (1, 4))
        self.assertFalse(bad_fog["passed"])
        self.assertLess(bad_fog["contrast_ratio"], 0.50)

        # High contrast but >25 luma jump seam cliff at hole boundary -> fails closed!
        inverted = (255.0 - grad).clip(0, 255).astype(np.uint8)
        inv_img = Image.fromarray(np.stack([inverted, inverted, inverted], axis=-1))
        cliff_frames = [good_frames[0], *[inv_img] * 12, *good_frames[13:]]
        bad_cliff = verify_multimodel._assess_hole_contrast(cliff_frames, (1, 4))
        self.assertFalse(bad_cliff["passed"])
        self.assertGreater(bad_cliff["boundary_seam_mae_max"], 25.0)


if __name__ == "__main__":
    unittest.main()
