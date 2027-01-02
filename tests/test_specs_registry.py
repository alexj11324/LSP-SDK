"""Tests for core plugin specs, dynamic model registry, and decoupled contracts."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from collections.abc import Sequence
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
    is_h3,
)
from lsp.keyframes import parse_request
from lsp.ops import frame_end, time_at
from lsp.registry import LocalProgram, _same_model_family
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
    find_registration,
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
    denoiser_factory=None,
    attention_factory=None,
    capabilities_fn=None,
    audio=None,
    distilled: bool = False,
    min_acceptance_steps: int | None = None,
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
        audio=audio,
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
        denoiser_factory=denoiser_factory,
        attention_factory=attention_factory,
        capabilities_fn=capabilities_fn,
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
    def __init__(self, tag: str = "synth-pipe", *, match_all: bool = False):
        self.tag = tag
        self.match_all = match_all

    @property
    def capabilities(self) -> AttentionCapabilities:
        return AttentionCapabilities(
            temporal_self_attention=True, max_layers=24, max_history=4
        )

    def matches_pipe(self, pipe) -> bool:
        return self.match_all or getattr(pipe, "tag", None) == self.tag

    def transformer_blocks(self, pipe):
        return getattr(pipe, "blocks", ())

    def prepare_step(self, pipe, step, timestep, hidden_states) -> PreparedStep:
        return PreparedStep(step=step, sigma=0.5, active=True, passes_per_step=1)

    @contextmanager
    def install(self, pipe, *, layers, start, stop, **options):
        yield []


class _CustomGridSeq(Sequence):
    def __init__(self, dims: tuple[int, ...]):
        self._dims = dims

    def __getitem__(self, idx):
        return self._dims[idx]

    def __len__(self) -> int:
        return len(self._dims)


class BuiltinSpecsTests(unittest.TestCase):
    def test_builtin_registrations_match_existing_invariants(self):
        self.assertTrue(
            set(list_registered_models()) >= {"minimax-h3", "qwen-image", "wan"}
        )
        self.assertIs(lsp.MODELS, MODELS)

        # MiniMax-H3
        h3_reg = get_registration("minimax-h3")
        h3_codec = get_codec("minimax-h3")
        self.assertEqual(get_model("minimax-h3"), MODELS["minimax-h3"])
        self.assertIs(find_registration(h3_reg.model.id, h3_reg.model.revision), h3_reg)
        self.assertIsNone(find_registration(h3_reg.model.id, "0" * 40))
        self.assertEqual(h3_codec.fps, 24)
        self.assertEqual(h3_codec.latent_channels, 24)
        self.assertEqual(h3_codec.spatial_compression, 16)
        self.assertEqual(h3_codec.temporal_compression, 4)
        self.assertEqual(h3_codec.grid_patch_size, (1, 2, 2))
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

        # Qwen-Image (pixel_unshuffle_factor=2 absorbs 2x2 patch packing)
        qwen_codec = get_codec("qwen-image")
        self.assertEqual(qwen_codec.pixel_unshuffle_factor, 2)
        self.assertEqual(qwen_codec.grid_channels, 64)
        self.assertEqual(qwen_codec.grid_spatial_stride, 16)
        self.assertEqual(qwen_codec.grid_patch_size, (1, 1, 1))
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
        self.assertEqual(wan_codec.grid_patch_size, (1, 2, 2))
        self.assertEqual(MODELS["wan"].grid_shape((384, 256)), (1, 16, 5, 32, 48))
        self.assertEqual(wan_codec.size_from_grid((1, 16, 5, 32, 48)), (384, 256))
        self.assertEqual(wan_reg.offload_block_attr, "blocks")
        self.assertIsNone(wan_codec.audio)
        self.assertEqual(len(wan_codec.latent_windows(17)), 5)

    def test_bool_frames_bypass_fails_closed(self):
        # P0-1: Python True == 1 must NEVER bypass fixed-duration or variable-duration checks.
        bool_qwen = MODELS["qwen-image"].model_copy(update={"frames": True})
        self.assertFalse(is_registered_model(bool_qwen))
        with self.assertRaisesRegex(
            ValueError, "unsupported model, revision, license or adapter"
        ):
            get_registration(bool_qwen)
        with self.assertRaises(ValueError):
            get_codec(bool_qwen)
        with self.assertRaises(ValueError):
            bool_qwen.grid_shape((384, 256))
        with self.assertRaises(ValueError):
            Capability(
                schema_id="lsp.capability/v1",
                id="bool-qwen",
                version="0.1.0",
                sdk="0.1.0",
                model=bool_qwen,
                steps=4,
                program={"op": "renoise", "start": 0, "stop": 4, "strength": 0.5},
            )
        bool_wan = MODELS["wan"].model_copy(update={"frames": False})
        self.assertFalse(is_registered_model(bool_wan))

    def test_builtin_protection_and_models_dict_tampering_isolation(self):
        # P0-2: Built-ins cannot be replaced or unregistered without force=True.
        for builtin in ("minimax-h3", "qwen-image", "wan"):
            with self.assertRaisesRegex(ValueError, "force=True"):
                unregister_model(builtin)

        h3_reg = get_registration("minimax-h3")
        tampered_h3 = h3_reg.model.model_copy(update={"revision": "deadbeef"})
        tampered_reg = ModelRegistration(
            key="minimax-h3",
            model=tampered_h3,
            codec=h3_reg.codec,
            adapter_factory=h3_reg.adapter_factory,
        )
        with self.assertRaisesRegex(ValueError, "force=True"):
            register_model(tampered_reg, replace=True)

        # Direct mutation of contracts.MODELS cannot spoof is_h3() or h3_model().
        orig_h3 = h3_reg.model
        try:
            MODELS["minimax-h3"] = tampered_h3
            self.assertFalse(is_h3(tampered_h3))
            self.assertTrue(is_h3(orig_h3))
            self.assertEqual(h3_model(seconds=10).revision, orig_h3.revision)
            self.assertEqual(h3_model(seconds=10).frames, 243)
        finally:
            MODELS["minimax-h3"] = orig_h3

        # Unregistering built-in with force=True makes is_h3/h3_model fail closed,
        # and re-registering requires force=True.
        try:
            unregister_model("minimax-h3", force=True)
            self.assertNotIn("minimax-h3", MODELS)
            self.assertFalse(is_h3(orig_h3))
            with self.assertRaisesRegex(ValueError, "minimax-h3"):
                h3_model()
            with self.assertRaisesRegex(ValueError, "force=True"):
                register_model(h3_reg)
        finally:
            register_model(h3_reg, replace=True, force=True)
        self.assertIn("minimax-h3", MODELS)
        self.assertTrue(is_h3(orig_h3))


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
        self.assertIs(find_registration(model.id, model.revision), self.reg)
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
        self.assertEqual(
            codec.size_from_grid(_CustomGridSeq((1, 48, 21, 44, 80))), (1280, 704)
        )
        for bad_grid in ("12345", b"12345", {0: 1, 1: 48, 2: 21, 3: 44, 4: 80}):
            with self.assertRaises(ValueError):
                codec.size_from_grid(bad_grid)  # type: ignore[arg-type]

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

        # String model key must NEVER masquerade as a Model in adapter_plan or _same_model_family
        with self.assertRaisesRegex(ValueError, "adapter mismatch"):
            adapter_plan(SimpleNamespace(model=key, audio=False), req_49)
        self.assertFalse(_same_model_family(key, model))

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
            ("frames", True),  # bool bypass
        ):
            bad_model = model.model_copy(update={field_name: bad_val})
            with self.subTest(tampered=field_name, value=bad_val):
                self.assertFalse(is_registered_model(bad_model))
                with self.assertRaises(ValueError):
                    get_codec(bad_model)
                with self.assertRaises(ValueError):
                    bad_model.grid_shape((1280, 704))
                with self.assertRaises(ValueError):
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

        # 4. Duplicate key, cross-key (id, revision) collision, bad frames, and
        #    ModelRegistration revalidation / default-frame mismatch fail closed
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
        # P1-4: non-default frames (even if valid 4k+1) and tampered model_copy fields fail closed.
        with self.assertRaisesRegex(ValueError, "default_frames"):
            ModelRegistration(
                key="wrong-default-frames",
                model=model.model_copy(update={"frames": 49}),
                codec=self.reg.codec,
                adapter_factory=self.reg.adapter_factory,
            )
        for bad_copy in (
            {"frames": True},
            {"hook": "invalid.hook"},
            {"license": "   "},
            {"revision": "   "},
        ):
            with self.subTest(bad_copy=bad_copy), self.assertRaises(ValueError):
                ModelRegistration(
                    key="tampered-copy",
                    model=model.model_copy(update=bad_copy),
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
                assert find_registration(reg.model.id, reg.model.revision) is reg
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


class Round1RegressionTests(unittest.TestCase):
    def _register_temp(self, reg: ModelRegistration) -> ModelRegistration:
        register_model(reg)
        self.addCleanup(
            lambda k=reg.key: (
                unregister_model(k) if k in list_registered_models() else None
            )
        )
        return reg

    def test_codec_temporal_consistency_patch_divisibility_and_overflow_guards(self):
        # P1-3: inconsistent fixed-duration temporal mapping fails fast on construction
        with self.assertRaises(ValueError):
            CodecSpec(
                name="bad-temporal",
                fps=24,
                latent_channels=16,
                spatial_compression=8,
                temporal_compression=4,
                patch_size=(1, 2, 2),
                min_frames=16,
                max_frames=16,
                default_frames=16,
                variable_duration=False,
                supported_resolutions=((384, 256),),
                native_resolution=(384, 256),
                pixel_norm=PixelNormSpec(kind="minus_one_to_one"),
            )
        with self.assertRaisesRegex(ValueError, "temporal mismatch"):
            CodecSpec(
                name="mismatched-latents",
                fps=24,
                latent_channels=16,
                spatial_compression=8,
                temporal_compression=4,
                patch_size=(1, 2, 2),
                min_frames=17,
                max_frames=17,
                default_frames=17,
                variable_duration=False,
                supported_resolutions=((384, 256),),
                native_resolution=(384, 256),
                pixel_norm=PixelNormSpec(kind="minus_one_to_one"),
                video_latents_fn=lambda _frames: 99,
            )

        # P1-10: Wan2.2-TI2V-5B odd latent grid width (816/16 = 51, not divisible by pw=2) fails fast
        with self.assertRaisesRegex(ValueError, "patch_size"):
            CodecSpec(
                name="odd-grid-wan22",
                fps=24,
                latent_channels=48,
                spatial_compression=16,
                temporal_compression=4,
                patch_size=(1, 2, 2),
                min_frames=17,
                max_frames=121,
                default_frames=81,
                variable_duration=True,
                supported_resolutions=((816, 480),),
                native_resolution=(816, 480),
                pixel_norm=PixelNormSpec(kind="minus_one_to_one"),
            )
        with self.assertRaisesRegex(ValueError, "pixel_unshuffle_factor"):
            CodecSpec(
                name="bad-unshuffle-patch",
                fps=1,
                latent_channels=16,
                spatial_compression=8,
                temporal_compression=1,
                patch_size=(1, 3, 3),
                min_frames=1,
                max_frames=1,
                default_frames=1,
                variable_duration=False,
                supported_resolutions=((384, 256),),
                native_resolution=(384, 256),
                pixel_norm=PixelNormSpec(kind="minus_one_to_one"),
                pixel_unshuffle_factor=2,
            )

        # P1-8: float overflow raises ValueError, never unhandled OverflowError
        reg = _make_synth_registration(key="overflow-check")
        with self.assertRaises(ValueError):
            reg.codec.snap_frames(seconds=1e308)
        audio = AudioCodecSpec(
            channels=2,
            latent_channels=16,
            sample_rate=24000,
            latent_rate=25,
            hop_samples=960,
        )
        with self.assertRaises(ValueError):
            audio.audio_latents(24, 1e-308)

    def test_partial_keyframes_distilled_steps_and_backend_audio_capabilities(self):
        # P1-5: first_frame-only model rejects last_frame=True fail-closed
        reg_ti2v = self._register_temp(
            _make_synth_registration(
                key="synth-ti2v",
                model_id="SynthOrg/SynthTI2V-5B",
                revision="1111111111111111111111111111111111111111",
                capabilities_fn=lambda _m, *, backend="local": {
                    "keyframes": ["first_frame"],
                    "native_reference_images": 2 if backend == "local" else 0,
                },
                distilled=True,
                min_acceptance_steps=4,
            )
        )
        cap4 = Capability(
            schema_id="lsp.capability/v1",
            id="ti2v-test",
            version="0.1.0",
            sdk="0.1.0",
            model=reg_ti2v.model,
            steps=4,
            program={"op": "renoise", "start": 0, "stop": 4, "strength": 0.5},
        )
        req4 = Request(
            capability=cap4,
            inputs=Inputs(
                prompt="A glider over mountains",
                target_region=(0.1, 0.1, 0.5, 0.5),
                resolution="1280x704",
            ),
            seed=7,
            max_inference_steps=4,
        )
        self.assertEqual(preflight(req4, first_frame=True)["workflow"], "fl2v")
        self.assertEqual(preflight(req4, references=2)["workflow"], "ref2v")
        with self.assertRaisesRegex(ValueError, "last_frame"):
            preflight(req4, last_frame=True)
        with self.assertRaisesRegex(ValueError, "last_frame"):
            preflight(req4, first_frame=True, last_frame=True)

        # P1-6: distilled=True with explicit min_acceptance_steps=4 flags steps=2 as smoke
        self.assertEqual(preflight(req4)["quality_tier"], "acceptance")
        self.assertEqual(preflight(req4)["quality_warnings"], [])
        cap2 = cap4.model_copy(
            update={
                "steps": 2,
                "program": cap4.program.model_copy(update={"start": 0, "stop": 2}),
            }
        )
        req2 = Request(
            capability=cap2,
            inputs=req4.inputs,
            seed=7,
            max_inference_steps=2,
        )
        plan2 = preflight(req2)
        self.assertEqual(plan2["quality_tier"], "smoke")
        self.assertIn("distilled", plan2["quality_warnings"][0])
        self.assertIn("< 4", plan2["quality_warnings"][0])

        # distilled=True with default min_acceptance_steps=None -> resolves to 0
        reg_distilled_default = _make_synth_registration(
            key="synth-distilled-default",
            model_id="SynthOrg/SynthDistilled",
            revision="2222222222222222222222222222222222222222",
            distilled=True,
        )
        self.assertEqual(reg_distilled_default.min_acceptance_steps, 0)

        # P1-7: backend-disabled audio defaults audio=False cleanly without crashing
        custom_audio = AudioCodecSpec(
            channels=2,
            latent_channels=16,
            sample_rate=24000,
            latent_rate=25,
            hop_samples=960,
        )
        reg_av = self._register_temp(
            _make_synth_registration(
                key="synth-av",
                model_id="SynthOrg/SynthAV",
                revision="3333333333333333333333333333333333333333",
                audio=custom_audio,
                capabilities_fn=lambda _m, *, backend="local": {
                    "audio": backend == "local",
                    "audio_hooks": backend == "local",
                    "native_reference_images": 2 if backend == "local" else 0,
                },
            )
        )
        cap_av = Capability(
            schema_id="lsp.capability/v1",
            id="av-test",
            version="0.1.0",
            sdk="0.1.0",
            model=reg_av.model,
            steps=16,
            program={"op": "renoise", "start": 0, "stop": 16, "strength": 0.5},
        )
        req_av = Request(
            capability=cap_av,
            inputs=req4.inputs,
            seed=7,
            max_inference_steps=16,
        )
        local_plan = preflight(req_av, backend="local")
        self.assertTrue(local_plan["audio"])
        self.assertEqual(local_plan["workflow"], "t2va")
        self.assertEqual(
            preflight(req_av, backend="local", references=1)["workflow"], "ref2va"
        )
        remote_plan = preflight(req_av, backend="runpod")
        self.assertFalse(remote_plan["audio"])
        self.assertEqual(remote_plan["workflow"], "t2v")
        with self.assertRaisesRegex(ValueError, "audio control"):
            preflight(req_av, backend="runpod", audio=False)
        with self.assertRaisesRegex(ValueError, "audio control"):
            parse_request(
                req_av.model_dump(mode="json"), with_frames=False, audio=False
            )

    def test_lazy_factories_and_lsp_model_first_attention_routing(self):
        # P1-9: lazy denoiser_factory / attention_factory are deferred, cached, and lock-free
        denoiser_calls = 0
        attention_calls = 0

        def make_denoiser():
            nonlocal denoiser_calls
            denoiser_calls += 1
            # Re-entering registry inside factory proves global _LOCK is not held
            assert get_codec("lazy-model").latent_channels == 48
            return _DummyDenoiser()

        def make_attention():
            nonlocal attention_calls
            attention_calls += 1
            assert get_codec("lazy-model").latent_channels == 48
            return _DummyAttention(tag="lazy-pipe")

        reg_lazy = self._register_temp(
            _make_synth_registration(
                key="lazy-model",
                model_id="SynthOrg/LazyModel",
                revision="4444444444444444444444444444444444444444",
                denoiser_factory=make_denoiser,
                attention_factory=make_attention,
            )
        )
        self.assertEqual((denoiser_calls, attention_calls), (0, 0))
        d1 = get_denoiser_adapter("lazy-model")
        d2 = get_denoiser_adapter(reg_lazy.model)
        self.assertIs(d1, d2)
        self.assertEqual(denoiser_calls, 1)

        a1 = get_attention_adapter("lazy-model")
        a2 = get_attention_adapter(reg_lazy.model)
        self.assertIs(a1, a2)
        self.assertEqual(attention_calls, 1)

        # Reject setting both eager instance and factory simultaneously
        with self.assertRaisesRegex(ValueError, "not both"):
            _make_synth_registration(
                key="both-denoiser",
                denoiser=_DummyDenoiser(),
                denoiser_factory=make_denoiser,
            )
        with self.assertRaisesRegex(ValueError, "not both"):
            _make_synth_registration(
                key="both-attention",
                attention=_DummyAttention(),
                attention_factory=make_attention,
            )

        # Factory returning wrong type fails closed without poisoning cache
        self._register_temp(
            _make_synth_registration(
                key="bad-factory",
                model_id="SynthOrg/BadFactory",
                revision="5555555555555555555555555555555555555555",
                denoiser_factory=lambda: object(),  # type: ignore[arg-type,return-value]
                attention_factory=lambda: object(),  # type: ignore[arg-type,return-value]
            )
        )
        with self.assertRaises(TypeError):
            get_denoiser_adapter("bad-factory")
        with self.assertRaises(TypeError):
            get_attention_adapter("bad-factory")
        unregister_model("bad-factory")

        # Replacing registration evicts cached lazy adapter
        reg_lazy_v2 = _make_synth_registration(
            key="lazy-model",
            model_id="SynthOrg/LazyModel",
            revision="6666666666666666666666666666666666666666",
            denoiser_factory=make_denoiser,
            attention_factory=make_attention,
        )
        register_model(reg_lazy_v2, replace=True)
        d3 = get_denoiser_adapter("lazy-model")
        self.assertIsNot(d3, d1)
        self.assertEqual(denoiser_calls, 2)
        a3 = get_attention_adapter("lazy-model")
        self.assertIsNot(a3, a1)
        self.assertEqual(attention_calls, 2)

        # P1-11: _lsp_model is checked BEFORE matches_pipe and fails closed if tampered
        greedy_attn = _DummyAttention(tag="greedy", match_all=True)
        self._register_temp(
            _make_synth_registration(
                key="greedy-matcher",
                model_id="SynthOrg/Greedy",
                revision="7777777777777777777777777777777777777777",
                attention=greedy_attn,
            )
        )
        # Tagged with lazy-model key or Model -> gets lazy-model's adapter, NOT greedy!
        self.assertIs(
            get_attention_adapter(SimpleNamespace(_lsp_model="lazy-model")), a3
        )
        self.assertIs(
            get_attention_adapter(SimpleNamespace(_lsp_model=reg_lazy_v2.model)), a3
        )
        # Tampered or unregistered _lsp_model fails closed (never falls back to greedy)
        with self.assertRaises(ValueError):
            get_attention_adapter(SimpleNamespace(_lsp_model="unregistered-model"))
        with self.assertRaises(ValueError):
            get_attention_adapter(
                SimpleNamespace(
                    _lsp_model=reg_lazy_v2.model.model_copy(
                        update={"revision": "deadbeef"}
                    )
                )
            )
        with self.assertRaises(TypeError):
            get_attention_adapter(SimpleNamespace(_lsp_model=12345))
        # Untagged pipe falls back to matches_pipe
        self.assertIs(get_attention_adapter(SimpleNamespace(tag="other")), greedy_attn)

    def test_ops_region_mask_and_intervene_respect_explicit_codec(self):
        import torch

        from lsp.ops import intervene, region_mask

        reg = self._register_temp(
            _make_synth_registration(
                key="ops-codec-model",
                model_id="SynthOrg/OpsCodec",
                revision="8888888888888888888888888888888888888888",
            )
        )
        # 37 latent frames with a non-linear path differentiates uniform vs H3 causal clock!
        inputs = Inputs(
            prompt="moving dot",
            target_region=(0.0, 0.4, 0.1, 0.6),
            path=((0.0, 0.05, 0.5), (0.14, 0.9, 0.5), (1.0, 0.9, 0.5)),
        )
        x = torch.zeros(1, 1, 37, 10, 100, dtype=torch.float32)
        mask_default = region_mask(x, inputs)  # auto -> H3 causal clock for T=37
        mask_uniform_codec = region_mask(x, inputs, codec=reg.codec)
        self.assertFalse(torch.equal(mask_default, mask_uniform_codec))

        prog = SimpleNamespace(op="transport", strength=1.0)
        x_val = torch.arange(37 * 10 * 100, dtype=torch.float32).reshape(
            1, 1, 37, 10, 100
        )
        out_default = intervene(x_val, inputs, prog, 0.5, None)
        out_codec = intervene(x_val, inputs, prog, 0.5, None, codec=reg.codec)
        self.assertFalse(torch.equal(out_default, out_codec))
        with self.assertRaises(TypeError):
            region_mask(x, inputs, codec="not-a-codec")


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
        # P2: contradicting preset mean/std fails closed
        with self.assertRaisesRegex(ValueError, "kind='custom'"):
            PixelNormSpec(kind="imagenet", mean=(0.5, 0.5, 0.5))
        with self.assertRaisesRegex(ValueError, "kind='custom'"):
            PixelNormSpec(kind="minus_one_to_one", std=(0.25, 0.25, 0.25))

    def test_top_level_exports_present(self):
        for symbol in (
            "AudioCodecSpec",
            "CodecSpec",
            "ModelRegistration",
            "PixelNormSpec",
            "find_registration",
            "get_codec",
            "get_model",
            "register_model",
            "unregister_model",
        ):
            self.assertTrue(hasattr(lsp, symbol), f"missing top-level export {symbol}")
            self.assertIn(symbol, lsp.__all__)


if __name__ == "__main__":
    unittest.main()
