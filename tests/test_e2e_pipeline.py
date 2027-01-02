"""CPU fake-backend end-to-end integration tests for CI.

Exercises the full production stack on CPU in seconds without downloading weights:
1. scripts/verify_h3.py CLI entrypoint across all 7 modules (scene, camera, object,
   motion, appearance, repair, memory) with --steps 16 and --compare.
2. Real Runtime._execute + h3.clean_context + shift_threshold + frozen-weight hashing.
3. Registry.export + Registry.run multi-hop continuation + audio join + lsp.quality seam gate.
4. iterate() + dataset JSONL/bundle/SFT export closed loop with frozen-weight verification.
"""

from __future__ import annotations

import importlib.util
import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from lsp import Capability, Inputs, Registry, Runtime, ShotSequence, ShotStep, h3_model
from lsp.contracts import Program, ShotProgram
from lsp.dataset import (
    export_bundle,
    export_jsonl,
    extract_repair_samples,
    load_jsonl,
    to_sft_messages,
)
from lsp.h3 import _grid, patchify_video_latents
from lsp.iteration import Candidate, Evaluation, iterate
from lsp.quality import assess_media, probe_streams
from lsp.runtime import Result
from lsp.scene import Sample, decode

ROOT = Path(__file__).resolve().parents[1]
VERIFY_H3_PATH = ROOT / "scripts" / "verify_h3.py"


def _load_verify_h3():
    spec = importlib.util.spec_from_file_location("lsp_verify_h3_e2e", VERIFY_H3_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


verify_h3 = _load_verify_h3()


def _write_mp4(
    dest: Path,
    frames: np.ndarray,
    *,
    fps: int = 24,
    audio_pcm: np.ndarray,
    sample_rate: int = 32000,
) -> Path:
    images = [Image.fromarray(frame) for frame in frames]
    out_dir = dest.parent / f"{dest.stem}_bundle"
    res = Result(
        images,
        {"fps": fps},
        h3_model(frames=len(images)).revision,
        audio=torch.from_numpy(audio_pcm),
        sample_rate=sample_rate,
    )
    return res.save(out_dir)


def _synthetic_scene_frames(frames: int = 124, h: int = 256, w: int = 384):
    """Non-periodic textured green/slate background + vivid magenta moving disk."""
    rng = np.random.default_rng(1234)
    # Non-periodic multi-scale random texture gives sharp unique phase-correlation peaks.
    coarse = rng.uniform(-1.0, 1.0, (h // 8, w // 8, 3)).astype(np.float32)
    fine = rng.uniform(-1.0, 1.0, (h // 4, w // 4, 3)).astype(np.float32)
    tex = (
        np.repeat(np.repeat(coarse, 8, axis=0), 8, axis=1) * 32.0
        + np.repeat(np.repeat(fine, 4, axis=0), 4, axis=1) * 18.0
    )
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    bg = np.stack(
        [
            65.0 + 0.10 * xx + tex[..., 0],
            120.0 + 0.08 * yy + tex[..., 1],
            80.0 + 0.06 * (xx - yy) + tex[..., 2],
        ],
        axis=-1,
    )
    bg = np.clip(bg, 25.0, 175.0)
    # Ensure zero accidental overlap with the magenta tracker threshold.
    bg[..., 0] = np.minimum(bg[..., 0], bg[..., 1] + 20.0)
    bg[..., 2] = np.minimum(bg[..., 2], bg[..., 1] + 20.0)

    video = np.empty((frames, h, w, 3), dtype=np.uint8)
    radius = 22.0
    for t in range(frames):
        u = t / (frames - 1)
        cx = (0.25 + 0.30 * u) * w
        cy = (0.42 + 0.10 * u) * h
        frame = bg.copy()
        frame[..., 0] += 4.0 * math.sin(2 * math.pi * u)
        frame[..., 2] += 4.0 * math.cos(2 * math.pi * u)
        disk = ((xx - cx) ** 2 + (yy - cy) ** 2) <= radius**2
        # Distinct mid-luma crimson-magenta disk: zero overlap with background AND leaves +1 EV headroom!
        frame[disk] = (155.0, 20.0, 145.0)
        video[t] = np.clip(frame, 0, 255).astype(np.uint8)
    box0 = (
        round(0.25 * w - radius - 2),
        round(0.42 * h - radius - 2),
        round(0.25 * w + radius + 2),
        round(0.42 * h + radius + 2),
    )
    return video, box0


def _color_tracker(frames: np.ndarray, boxes, *, device="cpu") -> np.ndarray:
    """Fast deterministic color-threshold tracker for the synthetic magenta disk."""
    r = frames[..., 0].astype(np.float32)
    g = frames[..., 1].astype(np.float32)
    b = frames[..., 2].astype(np.float32)
    mask = ((r - g) > 55.0) & ((b - g) > 45.0) & (r > 100.0)
    return mask.astype(np.float32)


def _fake_depth(frames: np.ndarray) -> np.ndarray:
    t, h, w, _ = frames.shape
    grad = np.linspace(0.2, 0.8, h, dtype=np.float32)[None, :, None]
    return np.broadcast_to(grad, (t, h, w)).copy()


def _clean_stereo(frames: int = 124, *, fps: int = 24, rate: int = 32000) -> np.ndarray:
    n = round(frames * rate / fps)
    t = np.arange(n, dtype=np.float32) / rate
    left = 0.22 * np.sin(2 * math.pi * 330.0 * t)
    right = 0.22 * np.sin(2 * math.pi * 440.0 * t)
    return np.stack([left, right], axis=0)


class MiniMaxH3Scheduler:
    """Minimal shifted flow scheduler matching H3's exact class name & contract."""

    def __init__(self, shift: float = 12.0):
        self.config = SimpleNamespace(flow_shift=shift, stochastic_sampling=False)
        self.shift = shift
        self.sigmas = torch.tensor([1.0, 0.0], dtype=torch.float32)
        self.timesteps = torch.tensor([1.0], dtype=torch.float32)
        self.step_index: int | None = None

    def set_timesteps(self, steps: int) -> None:
        g = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float64)
        s = float(self.shift)
        shifted = (s * g) / (1.0 + (s - 1.0) * g)
        shifted[0] = 1.0
        shifted[-1] = 0.0
        self.sigmas = shifted.float()
        self.timesteps = self.sigmas[:-1].clone()
        self.step_index = 0


class _FakeEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_in = torch.nn.Conv3d(
            3, 3, kernel_size=3, padding=(0, 1, 1), bias=False
        )
        with torch.no_grad():
            self.conv_in.weight.zero_()
            for c in range(3):
                self.conv_in.weight[c, c, 2, 1, 1] = 1.0
        self.conv_in.spatial_padding_mode = "constant"
        self.conv_in.temporal_padding = 2


class _FakeLatentDist:
    def __init__(self, grid: torch.Tensor):
        self._grid = grid

    def mode(self) -> torch.Tensor:
        return self._grid


class FakeH3VAE(torch.nn.Module):
    """Differentiable CPU fake matching H3's exact stem, 24-ch latent grid, and FP32 contract."""

    def __init__(self, *, frames: int = 124):
        super().__init__()
        self._frames = frames
        self.encoder = _FakeEncoder()
        self.decoder = torch.nn.Identity()
        self.use_tiling = False
        self.temporal_compression_ratio = 4
        self.spatial_compression_ratio = 16
        self.tokens_chunk_size = 5
        self.token_overlap = 2
        self.frame_overlap = 5
        self.config = SimpleNamespace(
            clip_length=17,
            token_drop=3,
            latent_channels=24,
            decoder_num_layers=36,
            latents_mean=[0.0] * 24,
            latents_std=[1.0] * 24,
        )
        self._lsp_weights_source = {
            "repo": "fake/e2e-h3",
            "revision": "0" * 40,
        }

    @property
    def device(self) -> torch.device:
        return self.encoder.conv_in.weight.device

    @property
    def dtype(self) -> torch.dtype:
        return self.encoder.conv_in.weight.dtype

    def encode(self, pixels: torch.Tensor) -> _FakeLatentDist:
        clip_len = self.config.clip_length
        chunks = []
        for offset in range(0, pixels.shape[2], clip_len):
            clip = pixels[:, :, offset : offset + clip_len]
            padded = F.pad(clip, (0, 0, 0, 0, 2, 0), mode="replicate")
            chunks.append(self.encoder.conv_in(padded))
        feat = torch.cat(chunks, dim=2)[:, :, : self._frames]
        _, _, _, h, w = feat.shape
        lt = h3_model(frames=self._frames).grid_shape((w, h))[2]
        lh, lw = h // 16, w // 16
        down = F.interpolate(
            feat, size=(lt * 2, lh * 2, lw * 2), mode="trilinear", align_corners=False
        )
        packed = (
            down.view(1, 3, lt, 2, lh, 2, lw, 2)
            .permute(0, 1, 3, 5, 7, 2, 4, 6)
            .reshape(1, 24, lt, lh, lw)
        )
        return SimpleNamespace(latent_dist=_FakeLatentDist(packed))

    def _decode_clip(
        self, z: torch.Tensor, use_reentrant: bool = False
    ) -> torch.Tensor:
        return self.decoder(z)

    def decode(self, z: torch.Tensor, return_dict: bool = False):
        b, _c, lt, lh, lw = z.shape
        out_t = (
            ((lt - 2) // 5) * 17 + 5 if lt >= 7 and (lt - 2) % 5 == 0 else self._frames
        )
        z = self._decode_clip(z)
        unpacked = (
            z.view(b, 3, 2, 2, 2, lt, lh, lw)
            .permute(0, 1, 5, 2, 6, 3, 7, 4)
            .reshape(b, 3, lt * 2, lh * 2, lw * 2)
        )
        rgb = F.interpolate(
            unpacked,
            size=(out_t, lh * 16, lw * 16),
            mode="trilinear",
            align_corners=False,
        )
        return (rgb,)


class _FakeH3Transformer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.velocity_scale = torch.nn.Parameter(torch.tensor(0.85))

    def forward(
        self,
        *,
        hidden_states: torch.Tensor,
        video_indices: torch.Tensor,
        timestep: torch.Tensor,
        timestep_indices: torch.Tensor,
    ) -> torch.Tensor:
        # Smooth velocity toward a structured 2D isotropic spatial target across all
        # 96 packed features (24 channels x 2x2 latent sub-cells) so synthesized borders
        # have realistic horizontal and vertical gradients (matching real H3 DiT patches).
        idx = video_indices.to(hidden_states.dtype)
        # Spatial row/col inside each 8x12 patch grid (96 patches/frame) + gentle temporal drift.
        t_idx = torch.floor(idx / 96.0)
        rem = idx - t_idx * 96.0
        py = torch.floor(rem / 12.0)
        px = rem - py * 12.0
        ch = torch.arange(
            hidden_states.shape[-1],
            device=hidden_states.device,
            dtype=hidden_states.dtype,
        )
        # Packed feature layout: (c=24, sub_y=2, sub_x=2) with c=(rgb=3, dt=2, dy=2, dx=2).
        sub_x = ch % 2
        sub_y = torch.floor(ch / 2.0) % 2
        c_idx = torch.floor(ch / 4.0)
        fine_x = c_idx % 2
        fine_y = torch.floor(c_idx / 2.0) % 2
        gx = px[:, None] * 4.0 + sub_x[None, :] * 2.0 + fine_x[None, :]
        gy = py[:, None] * 4.0 + sub_y[None, :] * 2.0 + fine_y[None, :]
        phase = t_idx[:, None] * 0.06
        tex = (
            0.35 * torch.sin(gx * 0.95 + gy * 0.55 + phase)
            + 0.35 * torch.cos(gy * 0.90 - gx * 0.60 + phase * 0.7)
            + 0.25 * torch.sin(gx * 1.85 - gy * 1.35)
        )[None, :, :]
        return (hidden_states - tex) * self.velocity_scale


class FakeH3Adapter:
    """CPU ModelAdapter driving real Runtime._execute + h3.clean_context + MiniMaxH3Scheduler."""

    def __init__(self, *, frames: int = 124, audio: bool = True):
        self.model = h3_model(frames=frames)
        self.audio = audio
        self.vae = FakeH3VAE(frames=frames)
        self.transformer = _FakeH3Transformer()
        self.scheduler = MiniMaxH3Scheduler(shift=12.0)
        self.pipe = SimpleNamespace(
            vae=self.vae,
            transformer=self.transformer,
            scheduler=self.scheduler,
            patch_size=(1, 2, 2),
            keyframe_noise_aug=0.05,
            components={"vae": self.vae, "transformer": self.transformer},
            _lsp_weights_source={"repo": "fake/e2e-h3", "revision": "0" * 40},
            _lsp_int8_offload=False,
        )
        self.pictures = ()
        self.references = ()
        self.keyframes = {}

    def load(self):
        return self.pipe

    def generate(self, request, callback, **kwargs):
        shape = request.latent_shape
        steps = request.capability.steps
        self.scheduler.set_timesteps(steps)
        gen = torch.Generator().manual_seed(request.seed)
        x = torch.randn(shape, generator=gen, dtype=torch.float32) * 0.15

        rows_n = shape[2] * (shape[3] // 2) * (shape[4] // 2)
        video_indices = torch.arange(rows_n, dtype=torch.long)
        zero_indices = torch.zeros(rows_n, dtype=torch.long)

        for i, t in enumerate(self.scheduler.timesteps):
            self.scheduler.step_index = i
            packed = patchify_video_latents(x, self.pipe.patch_size).unsqueeze(0)
            vel_packed = self.transformer(
                hidden_states=packed,
                video_indices=video_indices,
                timestep=t[None],
                timestep_indices=zero_indices,
            )
            # Re-read packed in case clean_context updated rows in-place on step 0.
            x = _grid(packed[0], shape)
            vel = _grid(vel_packed[0], shape)
            dt = float(self.scheduler.sigmas[i + 1] - self.scheduler.sigmas[i])
            x = x + dt * vel
            self.scheduler.step_index = i + 1
            updates = callback(self.pipe, i, t, {"latents": x})
            if isinstance(updates, dict) and "latents" in updates:
                x = updates["latents"]

        frames = decode(self.vae, Sample(self.model, x))
        if self.audio:
            audio_tensor = torch.from_numpy(_clean_stereo(self.model.frames))
            return frames, audio_tensor, 32000
        return frames


class EndToEndPipelineTests(unittest.TestCase):
    def test_verify_h3_cli_full_pipeline_on_cpu_fake_backend(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        frames, box0 = _synthetic_scene_frames(124, 256, 384)
        src_mp4 = _write_mp4(
            tmp / "source.mp4", frames, audio_pcm=_clean_stereo(124), sample_rate=32000
        )

        adapter = FakeH3Adapter(frames=124, audio=True)
        runtime = Runtime(adapter)
        out_dir = tmp / "verify_out"

        summary = verify_h3.main(
            [
                "--source",
                str(src_mp4),
                "--box",
                *(str(v) for v in box0),
                "--output",
                str(out_dir),
                "--only",
                "scene",
                "camera",
                "object",
                "motion",
                "appearance",
                "repair",
                "memory",
                "--steps",
                "16",
                "--path-mode",
                "along-track",
                "--compare",
            ],
            runtime=runtime,
            vae=adapter.vae,
            tracker=_color_tracker,
            depth_estimator=_fake_depth,
        )

        for mod in (
            "scene",
            "camera",
            "object",
            "motion",
            "appearance",
            "repair",
            "memory",
        ):
            check = json.loads((out_dir / mod / "check.json").read_text())
            self.assertEqual(summary[mod], "measured", msg=f"{mod} failed: {check}")
            self.assertTrue(check["checks_met"], msg=f"{mod} checks_met false: {check}")

        cam_check = json.loads((out_dir / "camera" / "check.json").read_text())
        self.assertEqual(cam_check["integrity"]["event_count"], 16)
        self.assertTrue(cam_check["integrity"]["weights_verified"])
        self.assertEqual(cam_check["audio_source"], "source")
        self.assertTrue(cam_check["quality"]["passed"])
        self.assertEqual(cam_check["quality_tier"], "smoke")
        self.assertFalse(cam_check["acceptance_ready"])

        cmp_mp4 = out_dir / "camera" / "review" / "compare.mp4"
        self.assertTrue(cmp_mp4.is_file())
        cmp_streams = probe_streams(cmp_mp4)
        self.assertTrue(cmp_streams["has_audio"])
        self.assertEqual(cmp_streams["video"]["nb_frames"], 124)
        self.assertEqual(cmp_streams["video"]["width"], 768)
        self.assertEqual(cmp_streams["video"]["height"], 256)
        border_rows = [
            row for row in cam_check["landmark_patches"] if row["border_width_px"] >= 8
        ]
        self.assertTrue(border_rows)
        for row in border_rows:
            self.assertTrue(row["border_ok"], msg=row)
            self.assertIn("border_anisotropy", row)
            self.assertIn("border_gx_ratio", row)

        app_check = json.loads((out_dir / "appearance" / "check.json").read_text())
        self.assertGreater(app_check["inside_luma_delta"], 5.0)
        self.assertEqual(app_check["quality_tier"], "smoke")

        rep_check = json.loads((out_dir / "repair" / "check.json").read_text())
        self.assertLess(rep_check["decoded_mse"], rep_check["feedback"]["before_mse"])

    def test_registry_sequence_continuation_and_seam_quality_gate_e2e(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        frames, _ = _synthetic_scene_frames(124, 256, 384)
        src_mp4 = _write_mp4(
            tmp / "source.mp4", frames, audio_pcm=_clean_stereo(124), sample_rate=32000
        )

        model = h3_model(frames=124)
        step_cap = Capability(
            schema_id="lsp.capability/v1",
            id="continue-shot",
            version="1.0.0",
            sdk="0.1.0",
            model=model,
            steps=16,
            program=ShotProgram(op="continue", overlap=22, clean=True),
        )
        store = Registry(tmp / "registry")
        cap_digest = store.export(step_cap)
        seq = ShotSequence(
            id="e2e-seq",
            version="1.0.0",
            schema_id="lsp.shot-sequence/v1",
            sdk="0.1.0",
            model=model,
            total_steps=32,
            steps=(
                ShotStep(
                    id=step_cap.id,
                    version=step_cap.version,
                    sha256=cap_digest,
                    input="part1",
                ),
                ShotStep(
                    id=step_cap.id,
                    version=step_cap.version,
                    sha256=cap_digest,
                    input="part2",
                ),
            ),
        )
        seq_digest = store.export(seq)
        runtime = Runtime(FakeH3Adapter(frames=124, audio=True))
        step_input = Inputs(
            prompt="smooth continuation",
            target_region=(0.0, 0.0, 1.0, 1.0),
            resolution="384x256",
        ).model_dump()
        result = store.run(
            "e2e-seq",
            "1.0.0",
            expected_digest=seq_digest,
            inputs={"part1": step_input, "part2": step_input},
            source=src_mp4,
            runtime=runtime,
            seed=7,
            budget={"max_inference_steps": 32},
        )
        self.assertEqual(len(result.sequence), 328)
        seq_dir = tmp / "seq_out"
        result.save(seq_dir)
        saved_mp4 = seq_dir / "sequence.mp4"
        self.assertTrue(saved_mp4.is_file())
        quality = assess_media(
            saved_mp4,
            expected_frames=328,
            expected_size=(384, 256),
            expect_audio=True,
            seam_times_s=[124 / 24.0, 226 / 24.0],
        )
        self.assertTrue(quality["passed"], msg=f"sequence quality failed: {quality}")
        self.assertEqual(len(quality["audio"]["seams"]), 2)
        self.assertTrue(all(s["passed"] for s in quality["audio"]["seams"]))

    def test_iterate_and_dataset_export_closed_loop_e2e(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        model = h3_model(frames=124)
        runtime = Runtime(FakeH3Adapter(frames=124, audio=True))

        def make_cap(strength: float) -> Capability:
            return Capability(
                schema_id="lsp.capability/v1",
                id="iter-e2e",
                version="1.0.0",
                sdk="0.1.0",
                model=model,
                steps=4,
                program=Program(op="renoise", start=0, stop=4, strength=strength),
            )

        base_inputs = Inputs(
            prompt="clean e2e iteration",
            target_region=(0.2, 0.2, 0.8, 0.8),
            resolution="384x256",
        )

        def author(goal_text, history):
            if not history:
                return Candidate(
                    capability=make_cap(0.4),
                    hook=lambda x, s, sigma, inp: x - 0.25,
                    code="def hook(x, s, sigma, inp): return x - 0.25",
                    rationale="initial baseline attempt",
                )
            return Candidate(
                capability=make_cap(0.8),
                hook=lambda x, s, sigma, inp: x + 0.35,
                code="def hook(x, s, sigma, inp): return x + 0.35",
                rationale="positive latent exposure shift increases brightness toward target",
            )

        def evaluator(goal_text, result):
            # Score directly from decoded result frames and verify denoising events executed.
            self.assertEqual(len(result.metrics.get("events", [])), 4)
            mean_rgb = float(
                np.mean([np.asarray(f, dtype=np.float32) for f in result.frames])
            )
            score = round(mean_rgb / 255.0, 4)
            return Evaluation(
                score=score,
                feedback=f"mean_rgb={mean_rgb:.2f} score={score:.4f}",
                stop=score >= 0.65,
            )

        report = iterate(
            runtime,
            goal="improve latent alignment cleanly",
            inputs=base_inputs.model_dump(),
            seed=42,
            author=author,
            evaluator=evaluator,
            max_attempts=2,
            max_total_steps=8,
        )
        self.assertEqual(len(report.trace), 2)
        self.assertTrue(report.trace[0].custom_hook)
        self.assertTrue(report.trace[1].custom_hook)
        self.assertGreater(
            report.trace[1].evaluation.score, report.trace[0].evaluation.score
        )
        self.assertTrue(report.trace[-1].accepted_best)
        self.assertTrue(report.trace[-1].frozen_weights_verified)
        self.assertTrue(report.trace[-1].latent_only_verified)

        samples = extract_repair_samples(
            report,
            goal="improve latent alignment cleanly",
            model_id=model.id,
            model_revision=model.revision,
        )
        self.assertEqual(len(samples), 1)
        jsonl_path = tmp / "trajectories.jsonl"
        export_jsonl(samples, jsonl_path)
        reloaded = load_jsonl(jsonl_path)
        self.assertEqual(len(reloaded), 1)
        self.assertEqual(reloaded[0].sample_id, samples[0].sample_id)
        self.assertTrue(reloaded[0].verified_frozen_weights)
        self.assertTrue(reloaded[0].verified_latent_only)

        bundle_dir = tmp / "bundle"
        export_bundle(samples, bundle_dir)
        self.assertTrue((bundle_dir / "manifest.json").is_file())
        sft = to_sft_messages(reloaded[0])
        self.assertEqual(
            [m["role"] for m in sft["messages"]], ["system", "user", "assistant"]
        )


if __name__ == "__main__":
    unittest.main()
