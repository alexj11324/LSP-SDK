"""Tests for core plugin specs, dynamic model registry, and decoupled contracts."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import lsp
from lsp.cli import main
from lsp.contracts import (
    MODELS,
    Capability,
    Contract,
    Inputs,
    Model,
    Request,
    h3_audio_latents,
    h3_audio_samples,
    h3_model,
    h3_video_latents,
)
from lsp.keyframes import parse_request
from lsp.ops import frame_end, time_at
from lsp.registry import LocalProgram
from lsp.specs import (
    AttentionAdapter,
    AttentionCapabilities,
    AudioCodecSpec,
    CodecSpec,
    DenoiserHookAdapter,
    ModelRegistration,
    PixelNormSpec,
    PreparedStep,
    StepClock,
    get_adapter_factory,
    get_attention_adapter,
    get_codec,
    get_denoiser_adapter,
    get_model,
    get_registration,
    is_registered_model,
    list_registered_models,
    model_with_frames,
    register_model,
    unregister_model,
)
from lsp.support import adapter_plan, capabilities, preflight


class _SynthInputs(Contract):
    prompt: str


def _synth_local_fn(
    data, *, source=None, seed=0, budget=None, capture=False, runtime=None
):
    return SimpleNamespace(metrics={"prompt": data.prompt})


def _make_synth_registration(
    *,
    key: str = "synth-video-4k1",
    model_id: str = "SynthOrg/SynthVideo-5B",
    revision: str = "0123456789abcdef0123456789abcdef01234567",
    denoiser=None,
    attention=None,
    distilled: bool = False,
    min_acceptance_steps: int = 16,
) -> ModelRegistration:
    codec = CodecSpec(
        name=key,
        fps=24,
        latent_channels=48,
        spatial_compression=16,
        temporal_compression=4,
        patch_size=(1, 2, 2),
        min_frames=17,
        max_frames=145,
        default_frames=81,
        variable_duration=True,
        supported_resolutions=((832, 480), (1280, 704)),
        native_resolution=(1280, 704),
        pixel_norm=PixelNormSpec(kind="minus_one_to_one"),
        vae_channels_attr="z_dim",
        vae_stats_source="config_mean_std",
        pixel_unshuffle_factor=1,
        stem_taps=1,
        stem_clip_length=None,
        frame_validator=lambda n: (
            type(n) is int and 17 <= n <= 145 and (n - 1) % 4 == 0
        ),
        audio=None,
        velocity_direction="noise",
    )
    model = Model(
        id=model_id,
        revision=revision,
        adapter=f"{key}@0.1.0",
        layout="BCTHW",
        frames=81,
        scheduler="FlowMatchEulerDiscreteScheduler",
        license="Apache-2.0",
    )
    return ModelRegistration(
        key=key,
        model=model,
        codec=codec,
        adapter_factory=lambda m, **kw: SimpleNamespace(model=m, options=kw),
        denoiser=denoiser,
        attention=attention,
        offload_block_attr="blocks",
        offload_phases=("text_encoder", "dit", "video_vae"),
        generator_name="SynthVideo",
        distilled=distilled,
        min_acceptance_steps=min_acceptance_steps,
    )


class _DummyDenoiser:
    def validate_scheduler(self, pipe, model) -> None:
        return None

    def unpack_latents(self, latents, request):
        return latents

    def pack_latents(self, grid, request):
        return grid

    def step_clock(self, pipe, step_index, timestep, values) -> StepClock:
        return StepClock(step=step_index, total_steps=16, sigma=0.5)

    def on_latent_replaced(self, pipe, step_index, delta) -> None:
        return None


class _DummyAttention:
    @property
    def capabilities(self) -> AttentionCapabilities:
        return AttentionCapabilities(
            temporal_self_attention=True, max_layers=24, max_history=4
        )

    def matches_pipe(self, pipe) -> bool:
        return getattr(pipe, "tag", None) == "synth-pipe"

    def transformer_blocks(self, pipe):
        return getattr(pipe, "blocks", ())

    def prepare_step(self, pipe, step, timestep, hidden_states) -> PreparedStep:
        return PreparedStep(step=step, sigma=0.5, active=True, passes_per_step=1)

    @contextmanager
    def install(self, pipe, *, layers, start, stop, **options):
        yield []


class BuiltinSpecsTests(unittest.TestCase):
    def test_builtin_registrations_match_existing_invariants(self):
        self.assertEqual(
            set(list_registered_models()) >= {"minimax-h3", "qwen-image", "wan"}, True
        )
        self.assertIs(lsp.MODELS, MODELS)

        # MiniMax-H3
        h3_reg = get_registration("minimax-h3")
        h3_codec = get_codec("minimax-h3")
        self.assertEqual(get_model("minimax-h3"), MODELS["minimax-h3"])
        self.assertEqual(h3_codec.fps, 24)
        self.assertEqual(h3_codec.latent_channels, 24)
        self.assertEqual(h3_codec.spatial_compression, 16)
        self.assertEqual(h3_codec.temporal_compression, 4)
        self.assertEqual(h3_codec.min_frames, 124)
        self.assertEqual(h3_codec.max_frames, 345)
        self.assertEqual(h3_codec.default_frames, 124)
        self.assertTrue(h3_codec.variable_duration)
        self.assertEqual(h3_codec.supported_resolutions, ((384, 256), (1344, 768)))
        self.assertEqual(h3_codec.native_resolution, (1344, 768))
        self.assertEqual(h3_codec.pixel_norm.kind, "imagenet")
        self.assertEqual(h3_codec.velocity_direction, "data")
        self.assertEqual(h3_reg.offload_block_attr, "transformer_blocks")
        self.assertEqual(
            h3_reg.offload_phases, ("text_encoder", "dit", "video_vae", "audio_vae")
        )
        self.assertEqual(h3_reg.min_acceptance_steps, 16)
        self.assertIsNotNone(h3_codec.audio)
        assert h3_codec.audio is not None
        self.assertEqual(h3_codec.audio.channels, 2)
        self.assertEqual(h3_codec.audio.latent_channels, 32)
        self.assertEqual(h3_codec.audio.sample_rate, 32000)
        self.assertEqual(h3_codec.audio.latent_rate, 40)
        self.assertEqual(h3_codec.audio.hop_samples, 800)
        for frames in (124, 243, 345):
            self.assertEqual(
                h3_codec.audio.audio_latents(frames, 24), h3_audio_latents(frames)
            )
            self.assertEqual(
                h3_codec.audio.audio_samples(frames, 24), h3_audio_samples(frames)
            )
            windows = h3_codec.latent_windows(frames)
            self.assertEqual(len(windows), h3_video_latents(frames))
            self.assertEqual(windows[0], slice(0, 1))
            self.assertEqual(windows[-1].stop, frames)
        self.assertEqual(
            h3_codec.size_from_grid(h3_model(seconds=10).grid_shape((1344, 768))),
            (1344, 768),
        )
        self.assertEqual(
            model_with_frames("minimax-h3", seconds=10), h3_model(seconds=10)
        )
        self.assertEqual(time_at(5, 37, codec=h3_codec), frame_end(5) / frame_end(36))

        # Qwen-Image
        qwen_codec = get_codec("qwen-image")
        self.assertEqual(qwen_codec.pixel_unshuffle_factor, 2)
        self.assertEqual(qwen_codec.grid_channels, 64)
        self.assertEqual(qwen_codec.grid_spatial_stride, 16)
        self.assertEqual(
            MODELS["qwen-image"].grid_shape((384, 256)), (1, 64, 1, 16, 24)
        )
        self.assertEqual(qwen_codec.size_from_grid((1, 64, 1, 16, 24)), (384, 256))
        self.assertEqual(qwen_codec.velocity_direction, "noise")
        self.assertIsNone(qwen_codec.audio)
        self.assertFalse(qwen_codec.variable_duration)

        # Wan legacy
        wan_reg = get_registration("wan")
        wan_codec = get_codec("wan")
        self.assertIsNone(wan_codec.velocity_direction)
        self.assertFalse(wan_codec.variable_duration)
        self.assertEqual(wan_codec.supported_resolutions, ((384, 256),))
        self.assertEqual(MODELS["wan"].grid_shape((384, 256)), (1, 16, 5, 32, 48))
        self.assertEqual(wan_codec.size_from_grid((1, 16, 5, 32, 48)), (384, 256))
        self.assertEqual(wan_reg.offload_block_attr, "blocks")
        self.assertIsNone(wan_codec.audio)
        self.assertEqual(len(wan_codec.latent_windows(17)), 5)

    def test_builtin_unregister_protection(self):
        for builtin in ("minimax-h3", "qwen-image", "wan"):
            with self.assertRaisesRegex(ValueError, "force=True"):
                unregister_model(builtin)

        # force=True removes and allows re-registration cleanly.
        saved = get_registration("wan")
        try:
            unregister_model("wan", force=True)
            self.assertNotIn("wan", MODELS)
            self.assertFalse(is_registered_model(saved.model))
        finally:
            register_model(saved, replace=True)
        self.assertIn("wan", MODELS)
        self.assertTrue(is_registered_model(saved.model))


class DynamicCustomModelTests(unittest.TestCase):
    def setUp(self):
        self.reg = _make_synth_registration(
            denoiser=_DummyDenoiser(), attention=_DummyAttention()
        )
        register_model(self.reg)
        self.addCleanup(self._cleanup_custom)

    def _cleanup_custom(self):
        if self.reg.key in list_registered_models():
            unregister_model(self.reg.key)

    def test_custom_video_model_end_to_end_without_core_changes(self):
        key = self.reg.key
        model = self.reg.model
        codec = self.reg.codec

        # MODELS live sync & registry lookups
        self.assertIn(key, MODELS)
        self.assertEqual(MODELS[key], model)
        self.assertEqual(get_model(key), model)
        self.assertEqual(get_codec(key), codec)
        self.assertEqual(get_codec(model), codec)
        self.assertTrue(is_registered_model(model))
        self.assertIs(get_denoiser_adapter(key), self.reg.denoiser)
        self.assertIs(get_attention_adapter(key), self.reg.attention)
        self.assertIs(get_attention_adapter(model), self.reg.attention)
        self.assertIs(
            get_attention_adapter(SimpleNamespace(tag="synth-pipe")),
            self.reg.attention,
        )
        self.assertIsNone(get_attention_adapter(SimpleNamespace(tag="other")))
        self.assertIs(get_adapter_factory(key), self.reg.adapter_factory)
        self.assertIsInstance(self.reg.denoiser, DenoiserHookAdapter)
        self.assertIsInstance(self.reg.attention, AttentionAdapter)

        # Variable 4k+1 durations & grid shapes
        m49 = model_with_frames(key, frames=49, exact=True)
        self.assertEqual(m49.frames, 49)
        self.assertTrue(is_registered_model(m49))
        self.assertEqual(model_with_frames(key, frames=80).frames, 81)
        self.assertEqual(model_with_frames(key, seconds=2).frames, 49)
        self.assertEqual(m49.grid_shape((832, 480)), (1, 48, 13, 30, 52))
        self.assertEqual(model.grid_shape((832, 480)), (1, 48, 21, 30, 52))
        self.assertEqual(model.grid_shape((1280, 704)), (1, 48, 21, 44, 80))
        self.assertEqual(codec.size_from_grid((1, 48, 21, 44, 80)), (1280, 704))

        # 145 pixel frames -> 37 latent frames, which MUST use codec's uniform clock
        # rather than colliding with H3's 37-frame causal clock heuristic!
        m145 = model_with_frames(key, frames=145, exact=True)
        self.assertEqual(m145.grid_shape((1280, 704)), (1, 48, 37, 44, 80))
        self.assertAlmostEqual(time_at(5, 37, codec=codec), 5 / 36, places=7)
        self.assertNotAlmostEqual(
            time_at(5, 37, codec=codec), time_at(5, 37, clock="h3_latent"), places=3
        )
        windows = codec.latent_windows(81)
        self.assertEqual(len(windows), 21)
        self.assertEqual(windows[0], slice(0, 1))
        self.assertEqual(windows[-1], slice(77, 81))

        # capabilities() reflects custom resolutions, video-only audio, and variable_duration
        caps = capabilities(key)
        self.assertEqual(caps["resolutions"], ["832x480", "1280x704"])
        self.assertFalse(caps["audio"])
        self.assertFalse(caps["audio_hooks"])
        self.assertTrue(caps["variable_duration"])
        self.assertEqual(caps["source_operations"], [])

        # Capability + Request + preflight + adapter_plan + LocalProgram
        cap = Capability(
            schema_id="lsp.capability/v1",
            id="synth-move",
            version="0.1.0",
            sdk="0.1.0",
            model=model,
            steps=16,
            program={"op": "renoise", "start": 0, "stop": 16, "strength": 0.5},
        )
        req_native = Request(
            capability=cap,
            inputs=Inputs(
                prompt="A red kite in clear sky",
                target_region=(0.1, 0.1, 0.5, 0.5),
                resolution="1280x704",
            ),
            seed=7,
            max_inference_steps=16,
        )
        self.assertEqual(req_native.latent_shape, (1, 48, 21, 44, 80))
        plan_native = preflight(req_native)
        self.assertEqual(plan_native["workflow"], "t2v")
        self.assertFalse(plan_native["audio"])
        self.assertEqual(plan_native["quality_tier"], "acceptance")
        self.assertEqual(plan_native["quality_warnings"], [])

        # Variable duration adapter_plan allows default-frame adapter to plan 49-frame request
        cap_49 = cap.model_copy(update={"model": m49})
        req_49 = req_native.model_copy(update={"capability": cap_49})
        stub_adapter = SimpleNamespace(model=model, audio=False)
        self.assertEqual(adapter_plan(stub_adapter, req_49)["workflow"], "t2v")

        # Smoke tier detection for non-native resolution and steps < min_acceptance_steps
        req_low_res = req_native.model_copy(
            update={
                "inputs": req_native.inputs.model_copy(update={"resolution": "832x480"})
            }
        )
        plan_low_res = preflight(req_low_res)
        self.assertEqual(plan_low_res["quality_tier"], "smoke")
        self.assertEqual(len(plan_low_res["quality_warnings"]), 1)

        cap_low_steps = cap.model_copy(
            update={
                "steps": 4,
                "program": cap.program.model_copy(update={"start": 0, "stop": 4}),
            }
        )
        req_low_steps = Request(
            capability=cap_low_steps,
            inputs=req_native.inputs,
            seed=7,
            max_inference_steps=4,
        )
        plan_low_steps = preflight(req_low_steps)
        self.assertEqual(plan_low_steps["quality_tier"], "smoke")
        self.assertIn("< 16", plan_low_steps["quality_warnings"][0])

        # LocalProgram accepts registered custom models (including variable-duration copies)
        local_prog = LocalProgram(
            id="synth-local",
            version="0.1.0",
            model=m49,
            scope="custom synthetic model test",
            total_steps=16,
            function=_synth_local_fn,
            input_schema=_SynthInputs,
        )
        manifest = local_prog.manifest()
        self.assertEqual(manifest.model, m49)

        # CLI `models list / inspect / support` and `plan --frames` work dynamically
        with (
            patch("sys.argv", ["lsp", "models", "list"]),
            redirect_stdout(StringIO()) as out,
        ):
            main()
        self.assertIn(key, out.getvalue().splitlines())

        with (
            patch("sys.argv", ["lsp", "models", "support", key]),
            redirect_stdout(StringIO()) as out,
        ):
            main()
        self.assertEqual(
            json.loads(out.getvalue())["resolutions"], ["832x480", "1280x704"]
        )

        with tempfile.TemporaryDirectory() as tmp:
            cap_path = Path(tmp) / "cap.json"
            inputs_path = Path(tmp) / "inputs.json"
            cap_path.write_text(cap.model_dump_json())
            inputs_path.write_text(req_native.inputs.model_dump_json())
            with (
                patch(
                    "sys.argv",
                    [
                        "lsp",
                        "plan",
                        str(cap_path),
                        "--inputs",
                        str(inputs_path),
                        "--max-steps",
                        "16",
                        "--frames",
                        "49",
                    ],
                ),
                redirect_stdout(StringIO()) as out,
            ):
                main()
            self.assertEqual(json.loads(out.getvalue())["workflow"], "t2v")

    def test_fail_closed_on_tampered_unregistered_resolution_and_frames(self):
        model = self.reg.model
        valid_cap = Capability(
            schema_id="lsp.capability/v1",
            id="synth-check",
            version="0.1.0",
            sdk="0.1.0",
            model=model,
            steps=16,
            program={"op": "renoise", "start": 0, "stop": 16, "strength": 0.5},
        )
        valid_inputs = Inputs(
            prompt="A red kite",
            target_region=(0.1, 0.1, 0.5, 0.5),
            resolution="1280x704",
        )

        # 1. Tampered revision / adapter / scheduler / license / invalid frame count fail closed
        for field_name, bad_val in (
            ("revision", "deadbeef"),
            ("adapter", "evil@9.9.9"),
            ("scheduler", "OtherScheduler"),
            ("license", "proprietary"),
            ("frames", 80),  # violates 4k+1
            ("frames", 13),  # below min_frames=17
            ("frames", 149),  # above max_frames=145
        ):
            bad_model = model.model_copy(update={field_name: bad_val})
            with self.subTest(tampered=field_name, value=bad_val):
                self.assertFalse(is_registered_model(bad_model))
                with self.assertRaises(ValueError):
                    get_codec(bad_model)
                with self.assertRaises(ValueError):
                    bad_model.grid_shape((1280, 704))
                with self.assertRaisesRegex(
                    ValueError, "unsupported model, revision, license or adapter"
                ):
                    Capability(
                        schema_id="lsp.capability/v1",
                        id="synth-bad",
                        version="0.1.0",
                        sdk="0.1.0",
                        model=bad_model,
                        steps=16,
                        program={
                            "op": "renoise",
                            "start": 0,
                            "stop": 16,
                            "strength": 0.5,
                        },
                    )
                with self.assertRaisesRegex(ValueError, "unknown model"):
                    capabilities(bad_model)

        # 2. Unsupported resolutions fail closed for custom model AND built-ins
        for bad_res in ("384x256", "1344x768", "640x480"):
            with (
                self.subTest(custom_bad_res=bad_res),
                self.assertRaisesRegex(ValueError, "unsupported model resolution"),
            ):
                Request(
                    capability=valid_cap,
                    inputs=valid_inputs.model_copy(update={"resolution": bad_res}),
                    seed=1,
                    max_inference_steps=16,
                )
        for bad_pattern in ("0x256", "384x0", "0384x256", "10000x1000", "hd"):
            with (
                self.subTest(bad_pattern=bad_pattern),
                self.assertRaises(ValueError),
            ):
                Inputs(
                    prompt="test",
                    target_region=(0.0, 0.0, 0.5, 0.5),
                    resolution=bad_pattern,
                )
        # Built-in H3 rejects custom model's resolution
        h3_cap = Capability(
            schema_id="lsp.capability/v1",
            id="h3-bad-res",
            version="0.1.0",
            sdk="0.1.0",
            model=MODELS["minimax-h3"],
            steps=16,
            program={"op": "renoise", "start": 0, "stop": 16, "strength": 0.5},
        )
        with self.assertRaisesRegex(ValueError, "unsupported model resolution"):
            Request(
                capability=h3_cap,
                inputs=valid_inputs,  # 1280x704 is not supported by H3
                seed=1,
                max_inference_steps=16,
            )

        # 3. Video-only custom model fails closed on explicit audio control
        req = Request(
            capability=valid_cap,
            inputs=valid_inputs,
            seed=1,
            max_inference_steps=16,
        )
        with self.assertRaisesRegex(ValueError, "audio control"):
            preflight(req, audio=False)
        with self.assertRaisesRegex(ValueError, "audio control"):
            preflight(req, audio=True)
        with self.assertRaisesRegex(ValueError, "audio control"):
            parse_request(req.model_dump(mode="json"), with_frames=False, audio=False)

        # 4. Duplicate key, cross-key (id, revision) collision, and bad frames fail closed
        with self.assertRaisesRegex(ValueError, "already registered"):
            register_model(self.reg)
        with self.assertRaisesRegex(ValueError, "already registered"):
            register_model(
                _make_synth_registration(
                    key="synth-alias",
                    model_id=model.id,
                    revision=model.revision,
                )
            )
        with self.assertRaises(ValueError):
            ModelRegistration(
                key="bad-frames",
                model=model.model_copy(update={"frames": 80}),
                codec=self.reg.codec,
                adapter_factory=self.reg.adapter_factory,
            )
        with self.assertRaises(ValueError):
            ModelRegistration(
                key="empty-rev",
                model=model.model_copy(update={"revision": "   "}),
                codec=self.reg.codec,
                adapter_factory=self.reg.adapter_factory,
            )
        with self.assertRaises(TypeError):
            ModelRegistration(
                key="bad-denoiser",
                model=model,
                codec=self.reg.codec,
                adapter_factory=self.reg.adapter_factory,
                denoiser=object(),  # type: ignore[arg-type]
            )
        with self.assertRaises(TypeError):
            ModelRegistration(
                key="bad-attention",
                model=model,
                codec=self.reg.codec,
                adapter_factory=self.reg.adapter_factory,
                attention=object(),  # type: ignore[arg-type]
            )

        # 5. Unregistering cleans up MODELS and causes subsequent requests to fail closed
        unregister_model(self.reg.key)
        self.assertNotIn(self.reg.key, MODELS)
        self.assertFalse(is_registered_model(model))
        with self.assertRaises(ValueError):
            get_model(self.reg.key)
        with self.assertRaises(ValueError):
            get_codec(model)
        with self.assertRaises(ValueError):
            Capability.model_validate(valid_cap.model_dump())
        with self.assertRaises(ValueError):
            unregister_model(self.reg.key)

    def test_replace_and_thread_safe_concurrent_registration(self):
        replacement = _make_synth_registration(
            key=self.reg.key,
            model_id=self.reg.model.id,
            revision="fedcba9876543210fedcba9876543210fedcba98",
            distilled=True,
            min_acceptance_steps=4,
        )
        register_model(replacement, replace=True)
        self.assertEqual(MODELS[self.reg.key].revision, replacement.model.revision)
        self.assertFalse(is_registered_model(self.reg.model))
        self.assertTrue(is_registered_model(replacement.model))

        def worker(idx: int) -> str:
            k = f"concurrent-model-{idx}"
            reg = _make_synth_registration(
                key=k,
                model_id=f"Org/Model-{idx}",
                revision=f"{idx:040x}",
            )
            register_model(reg)
            try:
                assert get_model(k) == reg.model
                assert is_registered_model(reg.model)
                assert k in MODELS
            finally:
                unregister_model(k)
            return k

        with ThreadPoolExecutor(max_workers=8) as pool:
            done = list(pool.map(worker, range(16)))
        self.assertEqual(len(done), 16)
        for idx in range(16):
            self.assertNotIn(f"concurrent-model-{idx}", MODELS)


class MinimalImportPurityTests(unittest.TestCase):
    def test_import_lsp_and_specs_do_not_load_heavy_optional_dependencies(self):
        src_dir = str(Path(__file__).resolve().parents[1] / "src")
        heavy = (
            "torch",
            "numpy",
            "PIL",
            "imageio_ffmpeg",
            "diffusers",
            "transformers",
        )
        for stmt in ("import lsp", "import lsp.specs"):
            with self.subTest(stmt=stmt):
                code = (
                    f"import sys, json; sys.path.insert(0, {src_dir!r}); {stmt}; "
                    f"loaded = [m for m in {heavy!r} if m in sys.modules]; "
                    "print(json.dumps(loaded))"
                )
                out = subprocess.check_output(
                    [sys.executable, "-c", code],
                    text=True,
                ).strip()
                self.assertEqual(json.loads(out), [])

    def test_audio_and_pixel_norm_spec_validations(self):
        audio = AudioCodecSpec(
            channels=2,
            latent_channels=16,
            sample_rate=24000,
            latent_rate=25,
            hop_samples=960,
        )
        self.assertEqual(audio.audio_latents(24, 24), 25)
        self.assertEqual(audio.audio_samples(24, 24), 24000)
        with self.assertRaises(ValueError):
            audio.audio_latents(0, 24)
        with self.assertRaises(ValueError):
            audio.audio_latents(24, -1)
        with self.assertRaises(ValueError):
            AudioCodecSpec(
                channels=0,
                latent_channels=16,
                sample_rate=24000,
                latent_rate=25,
                hop_samples=960,
            )

        norm_imagenet = PixelNormSpec(kind="imagenet")
        self.assertEqual(norm_imagenet.mean, (0.485, 0.456, 0.406))
        self.assertEqual(norm_imagenet.std, (0.229, 0.224, 0.225))
        norm_custom = PixelNormSpec(
            kind="custom", mean=(0.1, 0.2, 0.3), std=(0.5, 0.5, 0.5)
        )
        self.assertEqual(norm_custom.mean, (0.1, 0.2, 0.3))
        with self.assertRaises(ValueError):
            PixelNormSpec(kind="custom")
        with self.assertRaises(ValueError):
            PixelNormSpec(kind="custom", mean=(0.0, 0.0, 0.0), std=(0.0, 1.0, 1.0))

    def test_top_level_exports_present(self):
        for symbol in (
            "AudioCodecSpec",
            "CodecSpec",
            "ModelRegistration",
            "PixelNormSpec",
            "get_codec",
            "get_model",
            "register_model",
            "unregister_model",
        ):
            self.assertTrue(hasattr(lsp, symbol), f"missing top-level export {symbol}")
            self.assertIn(symbol, lsp.__all__)


if __name__ == "__main__":
    unittest.main()
