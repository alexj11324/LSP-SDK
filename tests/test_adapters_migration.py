"""Comprehensive offline tests for Issue #13 Slice 2A: core adapters and pipeline decoupling."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from diffusers import FlowMatchEulerDiscreteScheduler
from PIL import Image

from lsp import (
    MODELS,
    Capability,
    CodecSpec,
    Inputs,
    ModelRegistration,
    PixelNormSpec,
    Request,
    Runtime,
    get_codec,
    register_model,
    unregister_model,
)
from lsp.adapters import (
    BaseDenoiserAdapter,
    PipelineAdapter,
    QwenImageAdapter,
    QwenImageDenoiserAdapter,
    SchedulePlan,
    scheduled_context,
)
from lsp.audio import load_audio_latents, save_audio_latents
from lsp.contracts import Model
from lsp.latent import (
    Capture,
    complete_holes,
    reinject,
    schedule,
    scheduled_guide,
    splice_latents,
)
from lsp.memory import (
    LatentDelta,
    SceneMemory,
    SubjectView,
    apply_delta,
    extract_delta,
    reuse_span,
)
from lsp.refine import (
    RefineStage,
    decoder_refine,
    red_loss,
    refine_region,
    refine_return,
    refine_stages,
)
from lsp.regions import (
    moving_envelope,
    patch_schedule,
    release_map,
    resolve_schedule_grids,
    schedule_map,
    time_ramp,
)
from lsp.runtime import DiffusersAdapter, _sdk_digest, weights
from lsp.scene import Sample, decode, encode
from lsp.search import LookaheadSearch, flow_preview_x0
from lsp.sound import AudioSample, encode_audio
from lsp.specs import (
    MINUS_ONE_TO_ONE_PIXEL_NORM,
    DenoiserHookAdapter,
    get_adapter_factory,
    get_attention_adapter,
    get_denoiser_adapter,
    list_registered_models,
    model_with_frames,
)

HAS_H3 = find_spec("diffusers.models.transformers.transformer_minimax_h3") is not None


class _TinyVideoVAE(torch.nn.Module):
    """Differentiable synthetic 4x8x8 16-channel video VAE supporting mean/std or scaling/shift."""

    def __init__(
        self,
        *,
        channels: int = 16,
        stats_mode: str = "config_mean_std",
        pixel_norm: PixelNormSpec = MINUS_ONE_TO_ONE_PIXEL_NORM,
    ):
        super().__init__()
        self.dtype = torch.float32
        self.device = torch.device("cpu")
        self.pixel_norm = pixel_norm
        self.encode_inputs: list[torch.Tensor] = []
        self.decode_inputs: list[torch.Tensor] = []

        if stats_mode == "config_mean_std":
            self.config = SimpleNamespace(
                z_dim=channels,
                latents_mean=[0.25 * ((i % 4) - 1.5) for i in range(channels)],
                latents_std=[0.5 + 0.1 * (i % 3) for i in range(channels)],
            )
        elif stats_mode == "config_scaling_shift":
            self.config = SimpleNamespace(
                z_dim=channels,
                scaling_factor=0.5,
                shift_factor=0.2,
            )
        else:
            self.config = SimpleNamespace(z_dim=channels)

        self.encoder = SimpleNamespace(
            conv_in=torch.nn.Conv3d(3, channels, kernel_size=1)
        )
        self.proj_dec = torch.nn.Conv3d(channels, 3, kernel_size=1)
        with torch.no_grad():
            self.encoder.conv_in.weight.zero_()
            self.encoder.conv_in.bias.zero_()
            self.proj_dec.weight.zero_()
            self.proj_dec.bias.zero_()
            for c in range(3):
                self.encoder.conv_in.weight[c, c, 0, 0, 0] = 1.0
                self.proj_dec.weight[c, c, 0, 0, 0] = 1.0

    def encode(self, pixels: torch.Tensor):
        self.encode_inputs.append(pixels.detach().clone())
        feats = self.encoder.conv_in(pixels)
        # Causal 4k+1 temporal pooling: frame 0 alone, then groups of 4.
        t_in = feats.shape[2]
        t_slices = [feats[:, :, 0:1]]
        for start in range(1, t_in, 4):
            t_slices.append(feats[:, :, start : start + 4].mean(dim=2, keepdim=True))
        pooled_t = torch.cat(t_slices, dim=2)
        z = torch.nn.functional.avg_pool3d(
            pooled_t, kernel_size=(1, 8, 8), stride=(1, 8, 8)
        )
        return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda z=z: z))

    def decode(self, z: torch.Tensor, return_dict: bool = False):
        self.decode_inputs.append(z.detach().clone())
        rgb_low = self.proj_dec(z)
        t_lat = z.shape[2]
        t_out = 1 if t_lat == 1 else 1 + (t_lat - 1) * 4
        # Expand first frame as 1, subsequent latent frames as 4 frames each.
        frames = [rgb_low[:, :, 0:1]]
        if t_lat > 1:
            frames.append(rgb_low[:, :, 1:].repeat_interleave(4, dim=2))
        temporal = torch.cat(frames, dim=2)[:, :, :t_out]
        rgb = torch.nn.functional.interpolate(
            temporal,
            size=(t_out, z.shape[3] * 8, z.shape[4] * 8),
            mode="nearest",
        )
        return (rgb,) if not return_dict else SimpleNamespace(sample=rgb)


class _TinyTransformer(torch.nn.Module):
    """Minimal frozen transformer returning a deterministic nonzero velocity."""

    def __init__(self, channels: int = 16):
        super().__init__()
        self.proj = torch.nn.Conv3d(channels, channels, kernel_size=1)
        with torch.no_grad():
            self.proj.weight.zero_()
            for c in range(channels):
                self.proj.weight[c, c, 0, 0, 0] = 0.05
            self.proj.bias.fill_(0.02)

    def forward(self, hidden_states: torch.Tensor, timestep: torch.Tensor, **kwargs):
        return (self.proj(hidden_states),)


class _SynthDenoiserAdapter(BaseDenoiserAdapter):
    """Custom DenoiserHookAdapter for synthetic 4k+1 plugin tracking all hook calls."""

    def __init__(self):
        self.validated = 0
        self.replaced_calls: list[tuple[int, float]] = []

    def validate_scheduler(self, pipe, model) -> None:
        self.validated += 1
        super().validate_scheduler(pipe, model)

    def on_latent_replaced(self, pipe, step_index: int, delta: float) -> None:
        self.replaced_calls.append((step_index, delta))


class _SynthPipelineAdapter(PipelineAdapter):
    """Custom adapter created via ModelRegistration.adapter_factory."""

    def __init__(self, model: Model, **options):
        super().__init__(model)
        self.options = dict(options)
        self.load_calls = 0

    def load(self):
        self.load_calls += 1
        if self.pipe is None:
            transformer = _TinyTransformer(self.codec.latent_channels)
            vae = _TinyVideoVAE(
                channels=self.codec.latent_channels,
                stats_mode=self.codec.vae_stats_source,
                pixel_norm=self.codec.pixel_norm,
            )
            scheduler = FlowMatchEulerDiscreteScheduler()
            self.pipe = SimpleNamespace(
                transformer=transformer,
                vae=vae,
                scheduler=scheduler,
                components={"transformer": transformer, "vae": vae},
            )
        return self.stamp_pipeline(self.pipe)

    def generate(self, request: Request, callback):
        pipe = self.load()
        pipe.scheduler.set_timesteps(request.capability.steps)
        shape = request.latent_shape
        latents = torch.randn(
            shape,
            dtype=torch.float32,
            generator=torch.Generator().manual_seed(request.seed),
        )
        for i, t in enumerate(pipe.scheduler.timesteps):
            vel = pipe.transformer(hidden_states=latents, timestep=t)[0]
            latents = pipe.scheduler.step(vel, t, latents, return_dict=False)[0]
            updates = callback(pipe, i, t, {"latents": latents}) or {}
            if "latents" in updates:
                latents = updates["latents"]
        sample = Sample(request.capability.model, latents)
        return decode(pipe.vae, sample)


def _make_synth_4k1_registration(
    *,
    key: str = "synth-4k1-test",
    model_id: str = "SynthOrg/Synth4k1-16ch",
    revision: str = "11223344556677889900aabbccddeeff00112233",
    stats_source: str = "config_mean_std",
    pixel_norm: PixelNormSpec = MINUS_ONE_TO_ONE_PIXEL_NORM,
    denoiser: DenoiserHookAdapter | None = None,
    adapter_factory=None,
) -> ModelRegistration:
    codec = CodecSpec(
        name=key,
        fps=24,
        latent_channels=16,
        spatial_compression=8,
        temporal_compression=4,
        patch_size=(1, 2, 2),
        min_frames=9,
        max_frames=65,
        default_frames=17,
        variable_duration=True,
        supported_resolutions=((128, 96), (256, 192)),
        native_resolution=(256, 192),
        pixel_norm=pixel_norm,
        vae_channels_attr="z_dim",
        vae_stats_source=stats_source,
        pixel_unshuffle_factor=1,
        stem_taps=1,
        stem_clip_length=None,
        audio=None,
        velocity_direction="noise",
    )
    model = Model(
        id=model_id,
        revision=revision,
        adapter=f"{key}@0.1.0",
        layout="BCTHW",
        frames=17,
        scheduler="FlowMatchEulerDiscreteScheduler",
        license="Apache-2.0",
    )
    return ModelRegistration(
        key=key,
        model=model,
        codec=codec,
        adapter_factory=adapter_factory
        or (lambda m, **kw: _SynthPipelineAdapter(m, **kw)),
        denoiser=denoiser,
        offload_block_attr="blocks",
        offload_phases=("text_encoder", "dit", "video_vae"),
        generator_name="Synth4k1",
        distilled=False,
        min_acceptance_steps=4,
    )


class BuiltinAdaptersAndPurityTests(unittest.TestCase):
    def test_builtin_lazy_denoiser_and_adapter_factories(self):
        qwen_denoiser = get_denoiser_adapter("qwen-image")
        self.assertIsInstance(qwen_denoiser, QwenImageDenoiserAdapter)
        self.assertIsInstance(qwen_denoiser, DenoiserHookAdapter)
        self.assertIs(get_denoiser_adapter(MODELS["qwen-image"]), qwen_denoiser)

        qwen_factory = get_adapter_factory("qwen-image")
        qwen_adapter = qwen_factory(MODELS["qwen-image"])
        self.assertIsInstance(qwen_adapter, QwenImageAdapter)
        self.assertIsInstance(qwen_adapter, DiffusersAdapter)

        # Round-trip pack/unpack on QwenImageDenoiserAdapter
        req = SimpleNamespace(latent_shape=(1, 64, 1, 16, 24))
        tokens = torch.randn(1, 384, 64)
        grid = qwen_denoiser.unpack_latents(tokens, req)
        self.assertEqual(grid.shape, (1, 64, 1, 16, 24))
        repacked = qwen_denoiser.pack_latents(grid, req)
        self.assertTrue(torch.equal(repacked, tokens))
        with self.assertRaises(ValueError):
            qwen_denoiser.unpack_latents(torch.randn(1, 64, 1, 16, 24), req)

        if HAS_H3:
            from lsp.adapters.h3 import H3Adapter, H3DenoiserAdapter

            h3_denoiser = get_denoiser_adapter("minimax-h3")
            self.assertIsInstance(h3_denoiser, H3DenoiserAdapter)
            self.assertIsInstance(h3_denoiser, DenoiserHookAdapter)
            self.assertIs(get_denoiser_adapter(MODELS["minimax-h3"]), h3_denoiser)

            h3_factory = get_adapter_factory("minimax-h3")
            h3_adapter = h3_factory(MODELS["minimax-h3"])
            self.assertIsInstance(h3_adapter, H3Adapter)
            self.assertIsInstance(h3_adapter, DiffusersAdapter)

    def test_clean_subprocess_import_purity_with_wired_lazy_factories(self):
        src_dir = str(Path(__file__).resolve().parents[1] / "src")
        heavy = (
            "torch",
            "numpy",
            "PIL",
            "imageio_ffmpeg",
            "diffusers",
            "transformers",
        )
        for stmt in ("import lsp", "import lsp.specs", "import lsp.runtime"):
            with self.subTest(stmt=stmt):
                code = (
                    "import sys, json\n"
                    f"blocked = set({heavy!r})\n"
                    "class _Blocker:\n"
                    "    def find_spec(self, name, path=None, target=None):\n"
                    "        if name.split('.')[0] in blocked:\n"
                    "            raise ImportError(f'blocked optional dep: {name}')\n"
                    "sys.meta_path.insert(0, _Blocker())\n"
                    f"sys.path.insert(0, {src_dir!r})\n"
                    f"{stmt}\n"
                    "loaded = [m for m in blocked if m in sys.modules]\n"
                    "print(json.dumps(loaded))\n"
                )
                out = subprocess.check_output(
                    [sys.executable, "-c", code],
                    text=True,
                ).strip()
                self.assertEqual(json.loads(out), [])

    def test_sdk_digest_recursively_hashes_adapters_subpackage(self):
        with tempfile.TemporaryDirectory() as tmp:
            pkg = Path(tmp) / "lsp"
            adapters_dir = pkg / "adapters"
            adapters_dir.mkdir(parents=True)
            (pkg / "__init__.py").write_text("# root\n", encoding="utf-8")
            (pkg / "runtime.py").write_text("# runtime\n", encoding="utf-8")
            (adapters_dir / "__init__.py").write_text("# adapters\n", encoding="utf-8")
            (adapters_dir / "custom.py").write_text("X = 1\n", encoding="utf-8")

            with patch("lsp.runtime.__file__", str(pkg / "runtime.py")):
                before = _sdk_digest()
                (adapters_dir / "custom.py").write_text("X = 2\n", encoding="utf-8")
                after = _sdk_digest()
                self.assertNotEqual(before, after)

                # Adding a brand-new adapter plugin also changes the digest.
                (adapters_dir / "extra.py").write_text("Y = 3\n", encoding="utf-8")
                after_add = _sdk_digest()
                self.assertNotEqual(after, after_add)

    @unittest.skipUnless(HAS_H3, "requires Diffusers with MiniMax-H3")
    def test_h3_facade_backward_compatibility_and_patch_forwarding(self):
        import lsp.adapters.h3 as h3_plugin
        import lsp.h3 as h3_facade

        for sym in (
            "ComponentsManager",
            "H3Adapter",
            "H3DenoiserAdapter",
            "MiniMaxH3Blocks",
            "SchedulePlan",
            "_align_affine_from_probe",
            "_grid",
            "_scheduler_flow_shift",
            "_workflow",
            "clean_context",
            "generate",
            "load_pipeline",
            "patchify_video_latents",
            "scheduled_context",
            "shift_threshold",
            "snapshot_download",
        ):
            self.assertTrue(hasattr(h3_facade, sym), f"lsp.h3 missing {sym}")

        self.assertIs(h3_facade.SchedulePlan, SchedulePlan)
        self.assertIs(h3_facade.generate, h3_plugin.generate)
        self.assertIs(h3_facade.clean_context, h3_plugin.clean_context)
        self.assertIs(h3_facade.scheduled_context, h3_plugin.scheduled_context)

        fake_pipe = SimpleNamespace(
            load_components=MagicMock(),
            blocks=SimpleNamespace(sub_blocks={}),
        )
        fake_blocks = SimpleNamespace(init_pipeline=MagicMock(return_value=fake_pipe))
        fake_manager = MagicMock()
        with (
            patch("lsp.h3.snapshot_download", return_value="/fake/root") as dl,
            patch("lsp.h3.ComponentsManager", return_value=fake_manager),
            patch("lsp.adapters.h3._workflow", return_value=fake_blocks),
            patch("lsp.adapters.h3.insert_step_callback"),
            patch("lsp.h3.community_only", return_value=False),
        ):
            pipe = h3_facade.load_pipeline(MODELS["minimax-h3"], audio=False)
        dl.assert_called_once()
        fake_manager.enable_auto_cpu_offload.assert_called_once()
        self.assertIs(pipe._lsp_model, MODELS["minimax-h3"])


class SyntheticCustomPluginEndToEndTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(123)

        self.denoiser = _SynthDenoiserAdapter()
        self.reg = _make_synth_4k1_registration(denoiser=self.denoiser)
        register_model(self.reg)
        self.addCleanup(self._cleanup_regs)

        self.scale_reg = _make_synth_4k1_registration(
            key="synth-4k1-scale",
            model_id="SynthOrg/Synth4k1-ScaleShift",
            revision="aabbccddeeff00112233445566778899aabbccdd",
            stats_source="config_scaling_shift",
            pixel_norm=PixelNormSpec(
                kind="custom", mean=(0.25, 0.5, 0.75), std=(0.5, 0.25, 0.25)
            ),
            denoiser=_SynthDenoiserAdapter(),
        )
        register_model(self.scale_reg)

    def _cleanup_regs(self):
        for key in (self.reg.key, self.scale_reg.key):
            if key in list_registered_models():
                unregister_model(key)

    def _make_request(self, model: Model, *, steps: int = 4, seed: int = 7) -> Request:
        cap = Capability(
            schema_id="lsp.capability/v1",
            id="synth-run",
            version="0.1.0",
            sdk="0.1.0",
            model=model,
            steps=steps,
            program={"op": "renoise", "start": 0, "stop": steps, "strength": 0.5},
        )
        return Request(
            capability=cap,
            inputs=Inputs(
                prompt="a gliding paper airplane",
                target_region=(0.0, 0.0, 0.5, 0.5),
                resolution="128x96",
            ),
            seed=seed,
            max_inference_steps=steps,
        )

    def test_encode_decode_mean_std_and_scaling_shift_round_trip(self):
        # 1. [-1, 1] pixel norm + per-channel latents_mean / latents_std
        model = self.reg.model
        vae = (
            _TinyVideoVAE(
                channels=16,
                stats_mode="config_mean_std",
                pixel_norm=MINUS_ONE_TO_ONE_PIXEL_NORM,
            )
            .eval()
            .requires_grad_(False)
        )
        frames = [
            Image.new("RGB", (128, 96), (64 + i * 8, 128, 192 - i * 4))
            for i in range(model.frames)
        ]
        sample = encode(vae, model, frames)
        self.assertEqual(sample.size, (128, 96))
        self.assertEqual(sample.grid.shape, (1, 16, 5, 12, 16))
        # Verify [-1, 1] normalization entered VAE encode!
        entered = vae.encode_inputs[-1]
        self.assertAlmostEqual(float(entered.min()), (64 / 127.5) - 1.0, places=4)
        self.assertAlmostEqual(float(entered.max()), (192 / 127.5) - 1.0, places=4)
        decoded = decode(vae, sample)
        self.assertEqual(len(decoded), model.frames)
        self.assertTrue(all(f.size == (128, 96) for f in decoded))

        # Sample save/load round-trip for dynamically registered model
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "custom_sample.safetensors"
            digest = sample.save(path)
            loaded = Sample.load(path, expected_digest=digest)
            self.assertEqual(loaded.model, model)
            self.assertTrue(torch.equal(loaded.grid, sample.grid))

        # 2. Custom PixelNormSpec + scaling_factor/shift_factor VAE stats
        s_model = self.scale_reg.model
        s_vae = (
            _TinyVideoVAE(
                channels=16,
                stats_mode="config_scaling_shift",
                pixel_norm=self.scale_reg.codec.pixel_norm,
            )
            .eval()
            .requires_grad_(False)
        )
        s_sample = encode(s_vae, s_model, frames)
        self.assertEqual(s_sample.grid.shape, (1, 16, 5, 12, 16))
        # Verify custom pixel norm (rgb/255 - mean)/std entered s_vae!
        s_entered = s_vae.encode_inputs[-1]
        expected_r0 = (64 / 255.0 - 0.25) / 0.5
        self.assertAlmostEqual(float(s_entered[0, 0, 0, 0, 0]), expected_r0, places=5)
        s_decoded = decode(s_vae, s_sample)
        self.assertEqual(len(s_decoded), s_model.frames)

    def test_sample_delta_latent_ops_memory_and_regions_on_custom_model(self):
        model25 = model_with_frames(self.reg.key, frames=25, exact=True)
        codec = get_codec(model25)
        shape = model25.grid_shape((128, 96))
        self.assertEqual(shape, (1, 16, 7, 12, 16))

        base = Sample(model25, torch.randn(shape))
        edited_grid = base.grid.clone()
        edited_grid[:, :, 2:5, 2:6, 4:8] += 0.75
        after = Sample(model25, edited_grid)

        # Pixel-space (25, 96, 128) mask projection via codec.latent_windows + stride=8
        px_mask = torch.zeros(25, 96, 128, dtype=torch.bool)
        px_mask[5:17, 16:48, 32:64] = True  # latent frames 2..4, y 2..6, x 4..8
        delta = extract_delta(base, after, mask=px_mask, note="custom-delta")
        self.assertEqual(delta.size, (128, 96))
        self.assertGreater(delta.changed_cells, 0)

        # Save/load LatentDelta for custom model
        with tempfile.TemporaryDirectory() as tmp:
            delta_path = Path(tmp) / "delta.safetensors"
            digest = delta.save(delta_path)
            loaded = LatentDelta.load(delta_path, expected_digest=digest)
            self.assertEqual(loaded.model, model25)
            self.assertTrue(torch.equal(loaded.delta, delta.delta))

        # Apply delta with protect mask
        protect = torch.zeros(shape[2:], dtype=torch.bool)
        protect[2, 2, 4] = True
        reapplied, report = apply_delta(base, delta, strength=1.0, protect=protect)
        self.assertTrue(report["applied"])
        self.assertEqual(report["outside_changed_cells"], 0)
        self.assertEqual(report["protected_blocked_cells"], 1)
        self.assertTrue(
            torch.equal(reapplied.grid[:, :, 2, 2, 4], base.grid[:, :, 2, 2, 4])
        )

        # Latent splice & hole completion (soft + clean continuous via DenoiserHookAdapter)
        spliced = splice_latents(base, after, (2, 5))
        self.assertTrue(torch.equal(spliced.grid[:, :, 2:5], after.grid[:, :, 2:5]))
        self.assertTrue(torch.equal(spliced.grid[:, :, :2], base.grid[:, :, :2]))
        soft_hole = complete_holes(base, (2, 5), seed=7, clean=False)
        self.assertEqual(soft_hole.holes, ((2, 5),))
        clean_hole = complete_holes(base, (2, 5), seed=7, clean=True, continuous=True)
        self.assertEqual(clean_hole.holes, ((2, 5),))

        # SceneMemory remember / match / reuse / dump / load using custom codec windows
        sel_a = Inputs(
            prompt="subject a", target_region=(0.0, 0.0, 0.5, 0.5), resolution="128x96"
        )
        sel_b = Inputs(
            prompt="subject b", target_region=(0.5, 0.5, 1.0, 1.0), resolution="128x96"
        )
        mem = SceneMemory()
        mem.remember("hero", base, SubjectView(sel_a, ((0, 13),)), tag="custom")
        match = mem.match(
            "hero",
            base,
            {
                "same": SubjectView(sel_a, ((0, 13),)),
                "other": SubjectView(sel_b, ((0, 13),)),
            },
            min_similarity=0.8,
            min_margin=0.01,
        )
        self.assertEqual(match.candidate, "same")
        req = self._make_request(model25, steps=4, seed=7)
        reuse_hook = reuse_span(
            base, req.capability, source=sel_a, source_frame=1, target_frame=2
        )
        reused = reuse_hook(after.grid.clone(), 3, 0.0, sel_a)
        self.assertFalse(torch.equal(reused, after.grid))
        with tempfile.TemporaryDirectory() as tmp:
            mem_dir = Path(tmp) / "mem"
            mem.dump(mem_dir, names=["hero"])
            restored = SceneMemory.load(mem_dir)
            s_restored, facts = restored.recall("hero")
            self.assertEqual(s_restored.model, model25)
            self.assertEqual(facts["tag"], "custom")
            self.assertTrue(torch.equal(s_restored.grid, base.grid))

        # Regions with explicit custom codec (stride=8, patch=(2,2) => 16x16 token cells)
        labels = torch.zeros(25, 96, 128, dtype=torch.uint8)
        labels[:, :48, :64] = 1
        rel = release_map(
            labels,
            {"fg": 1},
            [{"region": "all", "noise": 0.8}, {"region": "fg", "noise": 0.0}],
            change={"frame": 5, "ramp": 8, "before": 0.2},
            codec=codec,
        )
        self.assertEqual(rel.shape, (7, 12, 16))
        self.assertTrue((rel[:, :6, :8] == 0.0).all())
        ramped = time_ramp(
            torch.ones(7, 12, 16), {"frame": 5, "ramp": 8, "before": 0.0}, codec=codec
        )
        self.assertEqual(float(ramped[0, 0, 0]), 0.0)
        self.assertAlmostEqual(float(ramped[-1, 0, 0]), 1.0, places=5)
        env = moving_envelope(
            (7, 12, 16),
            ((0.0, 0.2, 0.5), (1.0, 0.8, 0.5)),
            radius=0.2,
            codec=codec,
        )
        self.assertEqual(env.shape, (7, 12, 16))
        smap = schedule_map((7, 12, 16), layers=[env], reduce="mean", codec=codec)
        self.assertEqual(smap.shape, (7, 6, 8))
        # Explicit patch_size=(1, 1) works too
        cell_11, patch_11 = resolve_schedule_grids(env, (7, 12, 16), patch_size=(1, 1))
        self.assertEqual(patch_11.shape, (7, 12, 16))
        self.assertTrue(torch.equal(cell_11, patch_schedule(env, patch_size=(1, 1))))

    def test_refine_stages_and_decoder_refine_on_custom_models_keep_weights_frozen(
        self,
    ):
        for reg in (self.reg, self.scale_reg):
            with self.subTest(model=reg.key):
                model = reg.model
                codec = reg.codec
                vae = (
                    _TinyVideoVAE(
                        channels=codec.latent_channels,
                        stats_mode=codec.vae_stats_source,
                        pixel_norm=codec.pixel_norm,
                    )
                    .eval()
                    .requires_grad_(False)
                )
                pipe = SimpleNamespace(vae=vae, components={"vae": vae})
                before_w = weights(pipe)

                shape = model.grid_shape((128, 96))
                sample = Sample(model, torch.randn(shape) * 0.2)
                target = torch.full((1, 3, model.frames, 96, 128), 0.75)
                mask = torch.zeros(model.frames, 96, 128, dtype=torch.bool)
                mask[1:9, 0:48, 0:64] = True
                protect = torch.zeros(shape[2:], dtype=torch.bool)
                protect[1, 0, 0] = True

                stage = RefineStage(
                    name="custom-detail",
                    steps=4,
                    lr=0.1,
                    max_delta=0.25,
                    mask=mask,
                    weights={
                        "detail": 1.0,
                        "motion": 0.2,
                        "edge": 0.1,
                        "delta_l2": 0.01,
                    },
                )
                refined, report = refine_stages(
                    vae, sample, target, [stage], protect=protect
                )
                self.assertTrue(report["applied"])
                self.assertLess(
                    report["stages"][0]["after_loss"],
                    report["stages"][0]["before_loss"],
                )
                self.assertTrue(
                    torch.equal(refined.grid[:, :, protect], sample.grid[:, :, protect])
                )
                self.assertEqual(weights(pipe), before_w)
                self.assertTrue(all(p.grad is None for p in vae.parameters()))

                # decoder_refine hook executes cleanly inside Runtime.execute
                rt = Runtime.local(model.id, model.revision)
                rt.adapter.pipe = SimpleNamespace(
                    transformer=_TinyTransformer(codec.latent_channels),
                    vae=vae,
                    scheduler=FlowMatchEulerDiscreteScheduler(),
                    components={
                        "transformer": _TinyTransformer(codec.latent_channels),
                        "vae": vae,
                    },
                )
                rt.adapter.pipe.components["transformer"] = rt.adapter.pipe.transformer
                req = self._make_request(model, steps=2, seed=11)
                refine_hook = decoder_refine(rt, red_loss, iterations=2, max_delta=0.05)

                def final_only(grid, step, sigma, inputs, _hook=refine_hook):
                    if sigma == 0.0:
                        return _hook(grid, step, sigma, inputs)
                    return grid

                res = rt.execute(req, hook=final_only, capture=True)
                self.assertEqual(
                    res.metrics["weights_before"], res.metrics["weights_after"]
                )
                self.assertEqual(res.metrics["fps"], 24)
                self.assertEqual(res.metrics["generator"], "Synth4k1")

    def test_flow_preview_x0_velocity_directions_and_lookahead_search(self):
        z = torch.randn(1, 16, 5, 12, 16)
        v = torch.randn(1, 16, 5, 12, 16)
        sigma = 0.4

        # Custom plugin has velocity_direction="noise" -> x0 = z - sigma * v
        x0_custom = flow_preview_x0(z, v, sigma, model=self.reg.model)
        torch.testing.assert_close(x0_custom, z - sigma * v)
        x0_custom_key = flow_preview_x0(z, v, sigma, model=self.reg.key)
        torch.testing.assert_close(x0_custom_key, z - sigma * v)

        # MiniMax-H3 has velocity_direction="data" -> x0 = z + sigma * v
        x0_h3 = flow_preview_x0(z, v, sigma, model=MODELS["minimax-h3"])
        torch.testing.assert_close(x0_h3, z + sigma * v)
        self.assertFalse(torch.allclose(x0_custom, x0_h3))

        # LookaheadSearch integrated with Runtime.execute on custom model
        rt = Runtime.local(self.reg.model.id, self.reg.model.revision)
        req = self._make_request(self.reg.model, steps=4, seed=19)
        mask = torch.zeros(req.latent_shape[2:], dtype=torch.bool)
        mask[1:3, 2:6, 2:6] = True

        target = torch.full(req.latent_shape, 2.0)

        def preview(cand_z, step, s):
            return flow_preview_x0(
                cand_z, torch.zeros_like(cand_z), s, model=self.reg.model
            )

        def scorer(est):
            return -float((est[:, :, mask] - target[:, :, mask]).square().mean())

        search = LookaheadSearch(
            search_steps=[1, 2],
            trials=4,
            mask=mask,
            preview=preview,
            scorer=scorer,
            max_evaluations=12,
            seed=99,
            strength=0.4,
            min_gain=1e-6,
        )
        res = rt.execute(req, hook=search, capture=True)
        self.assertEqual(len(search.decisions), 2)
        self.assertGreater(search.evaluations_used, 2)
        self.assertEqual(res.metrics["weights_before"], res.metrics["weights_after"])
        self.assertIs(rt.adapter.pipe._lsp_model, self.reg.model)

    def test_generic_schedule_plan_and_scheduled_context_end_to_end(self):
        model = self.reg.model
        rt = Runtime.local(model.id, model.revision)
        pipe = rt.adapter.load()
        req = self._make_request(model, steps=4, seed=23)
        before_w = weights(pipe)

        source = Sample(model, torch.randn(req.latent_shape))
        g = torch.ones(req.latent_shape[2:], dtype=torch.float32)
        g[0] = 0.0  # locked cells
        g[1:3] = 0.5  # partial continuous schedule
        g[3:] = 1.0  # fully active

        plan = SchedulePlan(
            source,
            g,
            seed=23,
            align_drift=True,
            align_mode="mean_std",
            align_strength=0.8,
            align_per_frame=False,
        )
        self.assertEqual(plan.patch_size, (2, 2))
        self.assertEqual(plan.patch_schedule.shape, (5, 6, 8))

        orig_step = pipe.scheduler.step
        info: dict = {}
        final_latents = None
        with scheduled_context(pipe, req, plan, info):
            pipe.scheduler.set_timesteps(req.capability.steps)
            latents = torch.randn(
                req.latent_shape,
                dtype=torch.float32,
                generator=torch.Generator().manual_seed(req.seed),
            )
            for _i, t in enumerate(pipe.scheduler.timesteps):
                vel = pipe.transformer(hidden_states=latents, timestep=t)[0]
                latents = pipe.scheduler.step(vel, t, latents, return_dict=False)[0]
            final_latents = latents

        self.assertEqual(pipe.scheduler.step, orig_step)
        self.assertNotIn("step", pipe.scheduler.__dict__)
        self.assertFalse(hasattr(pipe, "_lsp_schedule_active"))
        self.assertEqual(len(info["steps"]), 4)
        self.assertGreater(info["locked_patches"], 0)
        self.assertGreater(info["partial_patches"], 0)
        self.assertGreater(info["active_patches"], 0)
        # Locked frame 0 is bit-for-bit identical to source.grid!
        self.assertTrue(torch.equal(final_latents[:, :, 0], source.grid[:, :, 0]))
        # Active frames diverged from source.grid
        self.assertFalse(torch.equal(final_latents[:, :, 3:], source.grid[:, :, 3:]))
        # DenoiserHookAdapter.on_latent_replaced received notifications
        self.assertEqual(len(self.denoiser.replaced_calls), 4)
        # Frozen weights strictly preserved
        self.assertEqual(weights(pipe), before_w)

        # scheduled_guide hook helper constructs valid SchedulePlan anchor for custom model
        hook = scheduled_guide(source, g, seed=23)
        self.assertIsInstance(hook.plan, SchedulePlan)

        # Exception inside scheduled_context still cleanly restores scheduler.step
        with (
            self.assertRaisesRegex(RuntimeError, "abort"),
            scheduled_context(pipe, req, plan, {}),
        ):
            raise RuntimeError("abort")
        self.assertEqual(pipe.scheduler.step, orig_step)
        self.assertNotIn("step", pipe.scheduler.__dict__)
        self.assertFalse(hasattr(pipe, "_lsp_schedule_active"))

    def test_runtime_local_adapter_factory_stamping_and_close_detach(self):
        rt = Runtime.local(self.reg.model.id, self.reg.model.revision, frames=25)
        self.assertIsInstance(rt.adapter, _SynthPipelineAdapter)
        self.assertEqual(rt.adapter.model.frames, 25)

        req = self._make_request(rt.adapter.model, steps=3, seed=5)
        cap_hook = Capture(req, step=1)

        def bump(grid, step, sigma, inputs):
            return grid + 0.1

        combined = schedule(req, (0, 3, bump), (1, 2, cap_hook))
        res = rt.execute(req, hook=combined, capture=True)
        self.assertEqual(len(res.frames), 25)
        self.assertEqual(self.denoiser.validated, 1)
        self.assertGreaterEqual(len(self.denoiser.replaced_calls), 3)
        self.assertEqual(rt.adapter.pipe._lsp_model, rt.adapter.model)
        self.assertIsNone(get_attention_adapter(rt.adapter.pipe))

        # Capture + reinject round-trip on custom model
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "step1.safetensors"
            digest = cap_hook.save(ckpt)
            re_hook = reinject(ckpt, request=req, expected_digest=digest)
            rt.execute(req, hook=re_hook)

        # Runtime.close delegates to generic offload.detach_offload
        live_pipe = rt.adapter.pipe
        with patch("lsp.offload.detach_offload") as detach_mock:
            rt.close()
        detach_mock.assert_called_once_with(live_pipe)
        self.assertIsNone(rt.adapter.pipe)

        # Execution error delegates to generic offload.offload_stranded
        def fail_hook(grid, step, sigma, inputs):
            raise RuntimeError("step boom")

        with (
            patch("lsp.offload.offload_stranded") as stranded_mock,
            self.assertRaisesRegex(RuntimeError, "step boom"),
        ):
            rt.execute(req, hook=fail_hook)
        stranded_mock.assert_called_once()

    def test_video_only_custom_model_fails_closed_on_audio_and_h3_only_ops(self):
        model = self.reg.model
        with self.assertRaisesRegex(ValueError, "audio"):
            AudioSample(torch.zeros(2, 32, 10), model=model)
        with self.assertRaisesRegex(ValueError, "audio"):
            encode_audio(_TinyVideoVAE(), torch.zeros(2, 8000), model=model)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "a.safetensors"
            with self.assertRaisesRegex(ValueError, "audio"):
                save_audio_latents(torch.zeros(2, 32, 10), p, model=model)
            # Load also rejects video-only model
            save_audio_latents(torch.zeros(2, 32, 10), p)
            with self.assertRaisesRegex(ValueError, "audio"):
                load_audio_latents(p, model=model)

        sample = Sample(model, torch.zeros(model.grid_shape((128, 96))))
        vae = _TinyVideoVAE().eval().requires_grad_(False)
        with self.assertRaisesRegex(ValueError, "MiniMax H3"):
            refine_return(vae, sample, torch.zeros(17, 96, 128, 3, dtype=torch.uint8))
        with self.assertRaisesRegex(ValueError, "MiniMax H3"):
            refine_region(
                vae,
                sample,
                torch.zeros(17, 96, 128, 3, dtype=torch.uint8),
                torch.ones(17, 96, 128, dtype=torch.bool),
            )
        if HAS_H3:
            from lsp.checkpoint import pause

            rt = Runtime.local(model.id, model.revision)
            req = self._make_request(model, steps=3, seed=7)
            with (
                tempfile.TemporaryDirectory() as tmp,
                self.assertRaisesRegex(ValueError, "checkpoint"),
            ):
                pause(rt, req, Path(tmp) / "ckpt.safetensors", after_step=0)


if __name__ == "__main__":
    unittest.main()
