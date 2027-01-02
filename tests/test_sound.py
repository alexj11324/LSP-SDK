"""Offline unit and synthetic-H3 integration tests for lsp.sound."""

import json
import math
import os
import stat
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from lsp.audio import read_audio
from lsp.contracts import (
    MODELS,
    Capability,
    Inputs,
    Request,
    h3_audio_latents,
    h3_audio_samples,
    h3_model,
)
from lsp.scene import Sample, _clean_anchor
from lsp.sound import (
    H3_AUDIO_CHANNELS,
    H3_AUDIO_HOP_SAMPLES,
    H3_AUDIO_LATENT_CHANNELS,
    H3_AUDIO_LATENT_FRAMES,
    H3_AUDIO_LATENT_RATE,
    H3_AUDIO_SAMPLE_RATE,
    AudioSample,
    align_events,
    audio_release,
    decode_audio,
    encode_audio,
    fade_envelope,
    frame_span_to_slots,
    frame_to_slot,
    insert_audio,
    inspect_audio,
    lock_video,
    refine_audio,
    retime_audio,
    reuse_audio,
    sample_to_slot,
    seconds_to_slot,
    select_window,
    slot_to_frame,
    slot_to_sample,
    slot_to_seconds,
    spectral_loss,
    tile_room_tone,
)

HAS_H3 = all(find_spec(name) for name in ("torch", "diffusers", "transformers")) and (
    find_spec("diffusers.models.transformers.transformer_minimax_h3") is not None
)


class _Posterior:
    def __init__(self, mean: torch.Tensor):
        self._mean = mean

    def mode(self) -> torch.Tensor:
        return self._mean


class MockAudioVAE(torch.nn.Module):
    """Lightweight differentiable Audio-VAE matching Diffusers' MiniMax-H3 audio contract."""

    def __init__(self, *, seed: int = 11):
        super().__init__()
        rng = torch.Generator().manual_seed(seed)
        self.config = SimpleNamespace(
            sampling_rate=H3_AUDIO_SAMPLE_RATE,
            latent_channels=H3_AUDIO_LATENT_CHANNELS,
            latents_mean=[0.1 * ((i % 5) - 2) for i in range(H3_AUDIO_LATENT_CHANNELS)],
            latents_std=[0.5 + 0.1 * (i % 4) for i in range(H3_AUDIO_LATENT_CHANNELS)],
        )
        # Synthesize per-slot harmonic waveforms from the 32 latent channels.
        t = torch.linspace(0.0, 1.0, H3_AUDIO_HOP_SAMPLES, dtype=torch.float32)
        basis = []
        for idx in range(H3_AUDIO_LATENT_CHANNELS):
            freq = 1.0 + idx * 0.5
            wave = (
                torch.sin(2.0 * math.pi * freq * t)
                if idx % 2 == 0
                else torch.cos(2.0 * math.pi * freq * t)
            )
            basis.append(wave)
        self.register_buffer("basis", torch.stack(basis, dim=0))  # [32, 800]
        self.proj = torch.nn.Conv1d(
            H3_AUDIO_LATENT_CHANNELS, H3_AUDIO_LATENT_CHANNELS, kernel_size=1
        )
        with torch.no_grad():
            eye = torch.eye(H3_AUDIO_LATENT_CHANNELS).unsqueeze(-1)
            jitter = torch.randn(eye.shape, generator=rng) * 0.05
            self.proj.weight.copy_(eye + jitter)
            self.proj.bias.zero_()
        self.eval().requires_grad_(False)

    def encode(self, sample: torch.Tensor, return_dict: bool = True):
        if sample.ndim != 3 or sample.shape[1] != 1:
            raise ValueError("expected [B, 1, N]")
        rem = (-sample.shape[-1]) % H3_AUDIO_HOP_SAMPLES
        if rem:
            sample = torch.nn.functional.pad(sample, (0, rem))
        frames = sample.shape[-1] // H3_AUDIO_HOP_SAMPLES
        blocks = sample[:, 0, :].reshape(sample.shape[0], frames, H3_AUDIO_HOP_SAMPLES)
        # Project each 800-sample hop onto the harmonic basis -> [B, 32, T].
        coeffs = torch.einsum("btn,cn->bct", blocks, self.basis) / (
            H3_AUDIO_HOP_SAMPLES * 0.5
        )
        posterior = _Posterior(coeffs)
        if not return_dict:
            return (posterior,)
        return SimpleNamespace(latent_dist=posterior)

    def decode(self, latents: torch.Tensor, return_dict: bool = True):
        if latents.ndim != 3 or latents.shape[1] != H3_AUDIO_LATENT_CHANNELS:
            raise ValueError("expected [B, 32, T]")
        mixed = self.proj(latents)  # [B, 32, T]
        # Reconstruct [B, 1, T * 800] smoothly and differentiably.
        wav = torch.einsum("bct,cn->btn", mixed, self.basis).reshape(
            latents.shape[0], 1, latents.shape[2] * H3_AUDIO_HOP_SAMPLES
        )
        wav = torch.tanh(wav * 0.25)
        if not return_dict:
            return (wav,)
        return SimpleNamespace(sample=wav)


class ClockMappingTests(unittest.TestCase):
    def test_constants_and_guitar_to_piano_clock_math(self):
        self.assertEqual(H3_AUDIO_CHANNELS, 2)
        self.assertEqual(H3_AUDIO_LATENT_CHANNELS, 32)
        self.assertEqual(H3_AUDIO_LATENT_FRAMES, 207)
        self.assertEqual(H3_AUDIO_LATENT_RATE, 40)
        self.assertEqual(H3_AUDIO_SAMPLE_RATE, 32000)
        self.assertEqual(H3_AUDIO_HOP_SAMPLES, 800)

        # CMU Guitar-to-Piano: frames [18, 46, 80] with 8-slot lead -> [22, 69, 125].
        slots = [frame_to_slot(f, fps=24, lead_slots=8) for f in (18, 46, 80)]
        self.assertEqual(slots, [22, 69, 125])
        self.assertEqual(
            [slot_to_frame(s, fps=24, lead_slots=8) for s in slots], [18, 46, 80]
        )

    def test_exact_round_trips_and_bounds(self):
        for frame in range(125):
            slot = frame_to_slot(frame, fps=24)
            self.assertEqual(slot_to_frame(slot, fps=24), frame)
        self.assertEqual(frame_to_slot(124, fps=24), 207)
        self.assertEqual(frame_to_slot(0, fps=24, lead_slots=8), 0)
        self.assertEqual(frame_span_to_slots(0, 124, fps=24), (0, 207))
        self.assertEqual(frame_span_to_slots(18, 46, fps=24, lead_slots=8), (22, 69))
        self.assertEqual(frame_span_to_slots(80, 124, fps=24, total=207), (133, 207))

        self.assertEqual(seconds_to_slot(5.175), 207)
        self.assertAlmostEqual(slot_to_seconds(207), 5.175)
        self.assertEqual(slot_to_sample(207), 165600)
        self.assertEqual(sample_to_slot(165600), 207)
        self.assertEqual(sample_to_slot(799), 0)
        self.assertEqual(sample_to_slot(800), 1)

    def test_rejects_invalid_clock_arguments(self):
        with self.assertRaises(TypeError):
            seconds_to_slot(True)
        for bad in (
            lambda: seconds_to_slot(-0.1),
            lambda: seconds_to_slot(float("nan")),
            lambda: slot_to_seconds(-1),
            lambda: frame_to_slot(-1),
            lambda: frame_to_slot(10, fps=0),
            lambda: slot_to_frame(-1),
            lambda: slot_to_sample(-1),
            lambda: sample_to_slot(-1),
            lambda: frame_span_to_slots(10, 10),
            lambda: frame_span_to_slots(20, 10),
            lambda: frame_span_to_slots(100, 124, total=50),
        ):
            with self.assertRaises(ValueError):
                bad()


class AudioSampleAndVAETests(unittest.TestCase):
    def setUp(self):
        self.vae = MockAudioVAE()

    def test_encode_decode_normalization_and_zero_dit_reuse(self):
        t = torch.linspace(0.0, 0.25, 10 * H3_AUDIO_HOP_SAMPLES, dtype=torch.float32)
        left = 0.4 * torch.sin(2.0 * math.pi * 220.0 * t)
        right = 0.3 * torch.cos(2.0 * math.pi * 330.0 * t)
        wav = torch.stack([left, right], dim=0)

        sample = encode_audio(self.vae, wav)
        self.assertIsInstance(sample, AudioSample)
        self.assertEqual(sample.shape, (2, 32, 10))
        self.assertEqual(sample.grid.dtype, torch.float32)
        self.assertEqual(sample.grid.device.type, "cpu")
        self.assertEqual(sample.sample_rate, 32000)
        self.assertEqual(sample.latent_rate, 40)
        self.assertAlmostEqual(sample.duration_s, 0.25)
        self.assertEqual(sample.num_samples, 8000)

        # Verify explicit (z - mean) / std normalization matches Diffusers H3 Audio VAE.
        raw = self.vae.encode(wav[:, None, :], return_dict=False)[0].mode()
        mean = torch.tensor(self.vae.config.latents_mean).view(1, 32, 1)
        std = torch.tensor(self.vae.config.latents_std).view(1, 32, 1)
        torch.testing.assert_close(sample.grid, (raw - mean) / std)

        # Mono waveform expands cleanly to identical stereo channels.
        mono_sample = encode_audio(self.vae, left.unsqueeze(0))
        self.assertTrue(torch.equal(mono_sample.grid[0], mono_sample.grid[1]))

        # Direct zero-DiT decode round trip.
        decoded, sr = decode_audio(self.vae, sample)
        self.assertEqual(sr, 32000)
        self.assertEqual(decoded.shape, (2, 10 * H3_AUDIO_HOP_SAMPLES))
        self.assertEqual(decoded.dtype, torch.float32)
        self.assertTrue(torch.isfinite(decoded).all())

    def test_vae_frozen_eval_and_input_guards(self):
        wav = torch.randn(2, 1600, dtype=torch.float32)
        sample = encode_audio(self.vae, wav)

        # Training mode rejected.
        self.vae.train()
        with self.assertRaisesRegex(ValueError, "frozen in eval mode"):
            encode_audio(self.vae, wav)
        with self.assertRaisesRegex(ValueError, "frozen in eval mode"):
            decode_audio(self.vae, sample)
        self.vae.eval()

        # Unfrozen parameters rejected.
        self.vae.requires_grad_(True)
        with self.assertRaisesRegex(ValueError, "frozen in eval mode"):
            encode_audio(self.vae, wav)
        with self.assertRaisesRegex(ValueError, "frozen in eval mode"):
            decode_audio(self.vae, sample)
        self.vae.requires_grad_(False)

        # Bad sample rate, dtype, shape, or NaN rejected.
        with self.assertRaises(ValueError):
            encode_audio(self.vae, wav, sample_rate=44100)
        with self.assertRaises(ValueError):
            encode_audio(self.vae, wav.double())
        with self.assertRaises(ValueError):
            encode_audio(self.vae, torch.zeros(3, 1600))
        bad_wav = wav.clone()
        bad_wav[0, 5] = float("nan")
        with self.assertRaises(ValueError):
            encode_audio(self.vae, bad_wav)

    def test_persistence_save_load_and_digest_verification(self):
        from lsp import audio as audio_mod

        rng = torch.Generator().manual_seed(17)
        full = AudioSample(torch.randn(2, 32, H3_AUDIO_LATENT_FRAMES, generator=rng))
        short = AudioSample(torch.randn(2, 32, 24, generator=rng))

        with tempfile.TemporaryDirectory() as tmp:
            full_path = Path(tmp) / "full.safetensors"
            digest = full.save(full_path)
            self.assertEqual(stat.S_IMODE(os.stat(full_path).st_mode), 0o600)
            with self.assertRaises(FileExistsError):
                full.save(full_path)

            loaded = AudioSample.load(
                full_path, expected_digest=digest, model=MODELS["minimax-h3"]
            )
            self.assertTrue(torch.equal(loaded.grid, full.grid))
            self.assertEqual(loaded.sample_rate, 32000)
            self.assertEqual(loaded.latent_rate, 40)

            with self.assertRaisesRegex(ValueError, "digest"):
                AudioSample.load(full_path, expected_digest="0" * 64)

            # Shorter donor sample round-trips cleanly too.
            short_path = Path(tmp) / "donor.safetensors"
            short_digest = short.save(short_path)
            loaded_short = AudioSample.load(short_path, expected_digest=short_digest)
            self.assertTrue(torch.equal(loaded_short.grid, short.grid))

            # Fail closed if persistence helpers are unavailable.
            with (
                patch.object(audio_mod, "save_audio_latents", None),
                self.assertRaises(NotImplementedError),
            ):
                full.save(Path(tmp) / "missing.safetensors")
            with (
                patch.object(audio_mod, "load_audio_latents", None),
                self.assertRaises(NotImplementedError),
            ):
                AudioSample.load(full_path)


class DirectLatentAudioEditTests(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(123)
        self.base = AudioSample(
            torch.randn(2, 32, H3_AUDIO_LATENT_FRAMES, generator=rng) * 0.2
        )
        self.donor = AudioSample(torch.randn(2, 32, 90, generator=rng) + 3.0)

    def test_select_window_and_retime_audio(self):
        win = select_window(self.base, 10, 30)
        self.assertEqual(win.shape, (2, 32, 20))
        self.assertTrue(torch.equal(win, self.base.grid[:, :, 10:30]))

        stretched = retime_audio(win, target_slots=40)
        self.assertEqual(stretched.shape, (2, 32, 40))
        torch.testing.assert_close(stretched[:, :, 0], win[:, :, 0])
        torch.testing.assert_close(stretched[:, :, -1], win[:, :, -1])

        shrunk = retime_audio(win, target_slots=1)
        torch.testing.assert_close(shrunk, win.mean(dim=-1, keepdim=True))

        expanded = retime_audio(win[:, :, :1], target_slots=5)
        self.assertEqual(expanded.shape, (2, 32, 5))
        for i in range(5):
            self.assertTrue(torch.equal(expanded[:, :, i], win[:, :, 0]))

        # Verify align_corners=False on both upsampling and downsampling.
        down = retime_audio(win, target_slots=10)
        expected_down = torch.nn.functional.interpolate(
            win, size=10, mode="linear", align_corners=False
        )
        torch.testing.assert_close(down, expected_down)
        expected_up = torch.nn.functional.interpolate(
            win, size=40, mode="linear", align_corners=False
        )
        torch.testing.assert_close(stretched, expected_up)

    def test_tile_room_tone_defaults_to_sample_frames_on_long_h3_clips(self):
        for frames in (141, 243, 345):
            slots = h3_audio_latents(frames)
            sample = AudioSample(
                torch.randn(2, 32, slots), model=h3_model(frames=frames)
            )
            bed = tile_room_tone(sample, start=4, stop=16)
            self.assertEqual(bed.frames, slots)
            self.assertEqual(bed.model.frames, frames)

    def test_all_14_h3_durations_roundtrip_encode_guide_and_refine(self):
        import subprocess

        import imageio_ffmpeg

        vae = MockAudioVAE(seed=41)
        valid_frames = [17 * n + 5 for n in range(7, 21)]
        self.assertEqual(len(valid_frames), 14)

        for frames in valid_frames:
            model = h3_model(frames=frames)
            expected_slots = h3_audio_latents(frames)
            expected_samples = h3_audio_samples(frames)
            # Exact 24 fps video-duration sample count returned by read_audio().
            n_read = round(frames * H3_AUDIO_SAMPLE_RATE / 24)
            t = torch.arange(n_read, dtype=torch.float32) / H3_AUDIO_SAMPLE_RATE
            wav = torch.stack(
                [
                    0.35 * torch.sin(2.0 * math.pi * 220.0 * t),
                    0.30 * torch.cos(2.0 * math.pi * 330.0 * t),
                ],
                dim=0,
            )
            with self.subTest(frames=frames):
                sample = encode_audio(vae, wav, model=model)
                self.assertEqual(sample.frames, expected_slots)
                self.assertEqual(sample.num_samples, expected_samples)

                # Guide hook must accept exact native H3 latent shape for this duration.
                rel = audio_release(
                    [(0, min(10, expected_slots))], total=expected_slots
                )
                hook = sample.guide(rel, seed=7)
                live = torch.zeros((2, 32, expected_slots), dtype=torch.float32)
                out = hook(live, 0, 0.0, None)
                self.assertEqual(tuple(out.shape), (2, 32, expected_slots))

                # refine_audio accepts the exact read_audio waveform length (delta <= 800 samples).
                perturbed = AudioSample(sample.grid + 0.08, model=model)
                refined, report = refine_audio(
                    vae,
                    perturbed,
                    wav,
                    iterations=2,
                    lr=0.05,
                    max_delta=0.2,
                    fft_sizes=(128, 256),
                )
                self.assertEqual(refined.frames, expected_slots)
                self.assertLessEqual(report["after_loss"], report["before_loss"])

        # Genuinely mismatched durations (> 800 samples off) and align_to_slots=False still fail closed.
        sample_124 = AudioSample(torch.zeros(2, 32, 207), model=h3_model(frames=124))
        with self.assertRaisesRegex(ValueError, "target_waveform"):
            refine_audio(
                vae,
                sample_124,
                torch.zeros(2, 165600 + 801, dtype=torch.float32),
                iterations=1,
            )
        with self.assertRaisesRegex(ValueError, "target_waveform"):
            refine_audio(
                vae,
                sample_124,
                torch.zeros(2, 165333, dtype=torch.float32),
                iterations=1,
                align_to_slots=False,
            )

        # Real FFmpeg read_audio -> encode_audio -> refine_audio roundtrip for all F % 3 residues.
        with tempfile.TemporaryDirectory() as tmp:
            for frames in (124, 141, 158):
                clip = Path(tmp) / f"clip_{frames}.mp4"
                dur = frames / 24
                subprocess.run(
                    [
                        imageio_ffmpeg.get_ffmpeg_exe(),
                        "-nostdin",
                        "-loglevel",
                        "error",
                        "-xerror",
                        "-f",
                        "lavfi",
                        "-i",
                        f"color=black:s=384x256:r=24:d={dur:.6f}",
                        "-f",
                        "lavfi",
                        "-i",
                        f"sine=frequency=440:sample_rate=32000:duration={dur + 0.1:.6f}",
                        "-frames:v",
                        str(frames),
                        "-c:v",
                        "libx264",
                        "-preset",
                        "ultrafast",
                        "-c:a",
                        "aac",
                        "-b:a",
                        "128k",
                        "-shortest",
                        str(clip),
                    ],
                    check=True,
                )
                pcm, sr = read_audio(clip, frames=frames, fps=24)
                self.assertEqual(sr, 32000)
                model = h3_model(frames=frames)
                enc = encode_audio(vae, pcm, model=model)
                self.assertEqual(enc.frames, h3_audio_latents(frames))
                _, rep = refine_audio(
                    vae,
                    AudioSample(enc.grid + 0.05, model=model),
                    pcm,
                    iterations=2,
                    fft_sizes=(128, 256),
                )
                self.assertLessEqual(rep["after_loss"], rep["before_loss"])

    def test_tile_room_tone_ping_pong_seamless_boundaries(self):
        bed = tile_room_tone(self.base, start=10, stop=25, total=H3_AUDIO_LATENT_FRAMES)
        self.assertEqual(bed.shape, (2, 32, H3_AUDIO_LATENT_FRAMES))
        room = self.base.grid[:, :, 10:25]
        # First 15 slots are forward room tone; next 15 are reversed room tone.
        self.assertTrue(torch.equal(bed.grid[:, :, :15], room))
        self.assertTrue(torch.equal(bed.grid[:, :, 15:30], room.flip(-1)))
        # Turnaround and repeat seams have zero latent jump.
        self.assertTrue(torch.equal(bed.grid[:, :, 14], bed.grid[:, :, 15]))
        self.assertTrue(torch.equal(bed.grid[:, :, 29], bed.grid[:, :, 30]))

    def test_fade_envelope_cosine_and_linear(self):
        cos_env = fade_envelope(12, fade_in=2, fade_out=4, kind="cosine")
        self.assertEqual(cos_env.shape, (1, 1, 12))
        self.assertTrue(((cos_env > 0) & (cos_env <= 1)).all())
        self.assertTrue(torch.equal(cos_env[0, 0, 2:8], torch.ones(6)))
        self.assertLess(cos_env[0, 0, 0].item(), cos_env[0, 0, 1].item())
        self.assertGreater(cos_env[0, 0, 8].item(), cos_env[0, 0, 11].item())

        lin_env = fade_envelope(10, fade_in=2, fade_out=2, kind="linear")
        torch.testing.assert_close(lin_env[0, 0, :2], torch.tensor([1 / 3, 2 / 3]))
        torch.testing.assert_close(lin_env[0, 0, -2:], torch.tensor([2 / 3, 1 / 3]))

        # Short envelope where fade_in + fade_out > length stays valid in (0, 1].
        short_env = fade_envelope(3, fade_in=4, fade_out=4, kind="cosine")
        self.assertTrue(((short_env > 0) & (short_env <= 1)).all())
        torch.testing.assert_close(short_env[0, 0, 0], short_env[0, 0, 2])

    def test_insert_audio_alignment_and_protect_immutability(self):
        protect = torch.zeros((2, H3_AUDIO_LATENT_FRAMES), dtype=torch.bool)
        protect[0, 25:35] = True  # Protect left channel mid-event.
        protect[:, 0:22] = True  # Protect entire prefix.

        edited, report = insert_audio(
            self.base,
            self.donor,
            at_frame=18,
            fps=24,
            lead_slots=8,
            length=40,
            gain=0.9,
            fade_in=2,
            fade_out=4,
            protect=protect,
        )
        self.assertEqual(report["start_slot"], 22)
        self.assertEqual(report["stop_slot"], 62)
        self.assertEqual(report["at_frame"], 18)
        self.assertTrue(report["untouched_verified"])
        self.assertEqual(report["outside_changed_cells"], 0)
        self.assertEqual(report["protected_changed_cells"], 0)
        self.assertEqual(report["protected_slots"], 10)
        self.assertEqual(report["editable_slots"], 70)

        # Bit-for-bit untouched outside [22, 62) and inside protect mask.
        self.assertTrue(torch.equal(edited.grid[:, :, :22], self.base.grid[:, :, :22]))
        self.assertTrue(torch.equal(edited.grid[:, :, 62:], self.base.grid[:, :, 62:]))
        self.assertTrue(
            torch.equal(edited.grid[0, :, 25:35], self.base.grid[0, :, 25:35])
        )
        # Right channel in [25, 35) WAS edited.
        self.assertFalse(
            torch.equal(edited.grid[1, :, 25:35], self.base.grid[1, :, 25:35])
        )
        json.dumps(report, allow_nan=False)

    def test_align_events_guitar_to_piano_truncation_and_protect(self):
        protect = torch.zeros((2, H3_AUDIO_LATENT_FRAMES), dtype=torch.bool)
        protect[:, 75:85] = True

        bed = tile_room_tone(self.base, start=0, stop=20, total=H3_AUDIO_LATENT_FRAMES)
        edited, report = align_events(
            bed,
            self.donor,
            frames=[18, 46, 80],
            gains=[1.0, 0.85, 0.7],
            fps=24,
            lead_slots=8,
            fade_in=2,
            fade_out=4,
            protect=protect,
        )
        self.assertEqual(report["slots"], [22, 69, 125])
        self.assertEqual(
            [(e["start_slot"], e["stop_slot"], e["length"]) for e in report["events"]],
            [(22, 69, 47), (69, 125, 56), (125, 207, 82)],
        )
        self.assertTrue(report["untouched_verified"])
        self.assertEqual(report["outside_changed_cells"], 0)
        self.assertEqual(report["protected_changed_cells"], 0)
        self.assertTrue(torch.equal(edited.grid[:, :, :22], bed.grid[:, :, :22]))
        self.assertTrue(torch.equal(edited.grid[:, :, 75:85], bed.grid[:, :, 75:85]))
        # Interior of first event (gain=1.0, env=1.0) equals donor exactly.
        torch.testing.assert_close(
            edited.grid[:, :, 30:40], self.donor.grid[:, :, 8:18]
        )
        json.dumps(report, allow_nan=False)

        # Distinct per-event donors work and preserve untouched prefix.
        donor_a = AudioSample(torch.full((2, 32, 30), 1.5))
        donor_b = AudioSample(torch.full((2, 32, 30), -1.5))
        multi, multi_report = align_events(
            bed,
            [donor_a, donor_b],
            frames=[18, 60],
            fps=24,
            lead_slots=8,
            fade_in=1,
            fade_out=1,
        )
        self.assertEqual(multi_report["slots"], [22, 92])
        self.assertTrue(multi_report["untouched_verified"])
        torch.testing.assert_close(multi.grid[:, :, 25:35], donor_a.grid[:, :, 3:13])
        torch.testing.assert_close(multi.grid[:, :, 95:105], donor_b.grid[:, :, 3:13])
        # Gap [52, 92) between events remains bit-for-bit bed.
        self.assertTrue(torch.equal(multi.grid[:, :, 52:92], bed.grid[:, :, 52:92]))


class ConditioningAndLockingTests(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(77)
        self.audio = AudioSample(
            torch.randn(2, 32, H3_AUDIO_LATENT_FRAMES, generator=rng)
        )
        self.donor = AudioSample(
            torch.randn(2, 32, H3_AUDIO_LATENT_FRAMES, generator=rng) + 2.0
        )

    def test_audio_release_windows_ramps_and_channels(self):
        rel = audio_release(
            [(20, 50, 0.8), (100, 140)], total=207, ramp=4, channels=[1]
        )
        self.assertEqual(rel.shape, (2, 207))
        self.assertEqual(rel.dtype, torch.float32)
        # Channel 0 strictly locked everywhere.
        self.assertTrue((rel[0] == 0).all())
        # Unselected spans on channel 1 strictly locked.
        self.assertTrue((rel[1, :20] == 0).all())
        self.assertTrue((rel[1, 50:100] == 0).all())
        self.assertTrue((rel[1, 140:] == 0).all())
        # Interior reaches target level, boundaries strictly in (0, level).
        torch.testing.assert_close(rel[1, 24:46], torch.full((22,), 0.8))
        self.assertTrue(((rel[1, 20:24] > 0) & (rel[1, 20:24] < 0.8)).all())
        self.assertTrue(((rel[1, 46:50] > 0) & (rel[1, 46:50] < 0.8)).all())
        torch.testing.assert_close(rel[1, 104:136], torch.ones(32))

    def test_audio_sample_guide_and_lock(self):
        rel = audio_release([(40, 80, 0.5)], total=207)
        hook = self.audio.guide(rel, seed=42)
        live = torch.full((2, 32, 207), 9.0, dtype=torch.float32)

        # At sigma=0.7 (> 0.5), ALL slots are held to lerp(clean, noise, 0.7).
        noise = torch.randn((2, 32, 207), generator=torch.Generator().manual_seed(42))
        out_high = hook(live.clone(), 0, 0.7, None)
        torch.testing.assert_close(out_high, torch.lerp(self.audio.grid, noise, 0.7))

        # At sigma=0.3 (<= 0.5), [40, 80) opens to live while outside stays held.
        out_mid = hook(live.clone(), 1, 0.3, None)
        expected_held = torch.lerp(self.audio.grid, noise, 0.3)
        torch.testing.assert_close(out_mid[:, :, :40], expected_held[:, :, :40])
        torch.testing.assert_close(out_mid[:, :, 40:80], live[:, :, 40:80])
        torch.testing.assert_close(out_mid[:, :, 80:], expected_held[:, :, 80:])

        # At sigma=0.0, locked slots restore exact clean latents; open span stays live.
        out_end = hook(live.clone(), 2, 0.0, None)
        self.assertTrue(torch.equal(out_end[:, :, :40], self.audio.grid[:, :, :40]))
        self.assertTrue(torch.equal(out_end[:, :, 40:80], live[:, :, 40:80]))
        self.assertTrue(torch.equal(out_end[:, :, 80:], self.audio.grid[:, :, 80:]))

        # lock() holds every slot at every sigma and restores exact clean at sigma=0.
        lock_hook = self.audio.lock(seed=42)
        self.assertTrue(
            torch.equal(lock_hook(live.clone(), 2, 0.0, None), self.audio.grid)
        )
        torch.testing.assert_close(
            lock_hook(live.clone(), 0, 0.4, None),
            torch.lerp(self.audio.grid, noise, 0.4),
        )

    def test_reuse_audio_transfers_only_at_sigma_zero(self):
        hook = reuse_audio(self.donor, windows=[(30, 60)], strength=0.5, ramp=0)
        live = torch.zeros((2, 32, 207), dtype=torch.float32)

        # Noisy step is untouched.
        mid = hook(live.clone(), 0, 0.4, None)
        self.assertTrue(torch.equal(mid, live))

        # Final clean step transfers only [30, 60).
        end = hook(live.clone(), 1, 0.0, None)
        self.assertTrue(torch.equal(end[:, :, :30], live[:, :, :30]))
        torch.testing.assert_close(end[:, :, 30:60], 0.5 * self.donor.grid[:, :, 30:60])
        self.assertTrue(torch.equal(end[:, :, 60:], live[:, :, 60:]))

        with self.assertRaisesRegex(ValueError, "nonempty"):
            reuse_audio(self.donor, windows=[])

    def test_lock_video_wraps_sample_guide_with_clean_anchor(self):
        video_sample = Sample(
            MODELS["minimax-h3"], torch.randn(1, 24, 37, 16, 24, dtype=torch.float32)
        )
        clean_hook = lock_video(video_sample, seed=42, clean=True)
        self.assertIsNotNone(_clean_anchor(clean_hook))
        self.assertEqual(_clean_anchor(clean_hook).seed, 42)

        soft_hook = lock_video(video_sample, seed=42, clean=False)
        self.assertIsNone(_clean_anchor(soft_hook))
        out = soft_hook(torch.zeros_like(video_sample.grid), 0, 0.0, None)
        self.assertTrue(torch.equal(out, video_sample.grid))

        with self.assertRaises(TypeError):
            lock_video(self.audio, seed=42)


class SpectralRefinementTests(unittest.TestCase):
    def setUp(self):
        self.vae = MockAudioVAE(seed=23)
        rng = torch.Generator().manual_seed(29)
        self.target_sample = AudioSample(torch.randn(2, 32, 8, generator=rng) * 0.4)
        self.target_wav, _ = decode_audio(self.vae, self.target_sample)
        perturbation = torch.randn(2, 32, 8, generator=rng) * 0.15
        self.start_sample = AudioSample(self.target_sample.grid + perturbation)

    def test_spectral_loss_differentiability_and_masking(self):
        w = self.target_wav.clone().detach().requires_grad_(True)
        zero_loss = spectral_loss(w, self.target_wav)
        self.assertAlmostEqual(float(zero_loss.item()), 0.0, places=6)

        shifted = (self.target_wav * 0.6 + 0.05).detach().requires_grad_(True)
        mask = torch.zeros_like(shifted, dtype=torch.bool)
        mask[:, 1600:4800] = True
        loss = spectral_loss(shifted, self.target_wav, mask=mask)
        self.assertGreater(float(loss.item()), 0.0)
        loss.backward()
        self.assertTrue(shifted.grad.isfinite().all())
        # Samples outside mask must receive exact zero gradient.
        self.assertTrue(torch.equal(shifted.grad[:, :1600], torch.zeros(2, 1600)))
        self.assertTrue(torch.equal(shifted.grad[:, 4800:], torch.zeros(2, 1600)))
        self.assertGreater(float(shifted.grad[:, 1600:4800].abs().max().item()), 0.0)

    def test_refine_audio_reduces_loss_respects_mask_delta_and_frozen_vae(self):
        weights_before = {k: v.clone() for k, v in self.vae.state_dict().items()}
        # Must work even when mask and call originate inside an active inference_mode block.
        with torch.inference_mode():
            mask = torch.zeros((2, 8), dtype=torch.bool)
            mask[:, 2:6] = True
            refined, report = refine_audio(
                self.vae,
                self.start_sample,
                self.target_wav.clone(),
                mask=mask,
                iterations=14,
                lr=0.05,
                max_delta=0.25,
                fft_sizes=(128, 256, 512),
            )

        self.assertTrue(report["applied"])
        self.assertLess(report["after_loss"], report["before_loss"])
        self.assertGreater(report["best_step"], 0)
        self.assertLessEqual(report["max_abs_delta"], 0.25 + 1e-6)
        self.assertEqual(report["outside_changed_cells"], 0)
        self.assertEqual(report["editable_slots"], 8)
        # Slots outside mask are bit-for-bit identical.
        self.assertTrue(
            torch.equal(refined.grid[:, :, :2], self.start_sample.grid[:, :, :2])
        )
        self.assertTrue(
            torch.equal(refined.grid[:, :, 6:], self.start_sample.grid[:, :, 6:])
        )
        # Frozen Audio-VAE parameters are bit-for-bit unchanged.
        for key, before in weights_before.items():
            self.assertTrue(torch.equal(self.vae.state_dict()[key], before))
        json.dumps(report, allow_nan=False)

    def test_refine_audio_keep_best_rejects_non_improvement_and_enforces_frozen_vae(
        self,
    ):
        # Starting at exact target: cannot strictly improve -> applied=False.
        same, report = refine_audio(
            self.vae,
            self.target_sample,
            self.target_wav,
            iterations=4,
            lr=0.05,
            max_delta=0.25,
            fft_sizes=(128, 256),
        )
        self.assertFalse(report["applied"])
        self.assertEqual(report["best_step"], 0)
        self.assertEqual(report["max_abs_delta"], 0.0)
        self.assertTrue(torch.equal(same.grid, self.target_sample.grid))

        # Custom 2-arg and 3-arg loss functions plus float release mask work cleanly.
        custom_refined, custom_report = refine_audio(
            self.vae,
            self.start_sample,
            self.target_wav,
            iterations=6,
            lr=0.05,
            max_delta=0.25,
            loss_fn=lambda wav, tgt: (wav - tgt).square().mean(),
        )
        self.assertTrue(custom_report["applied"])
        self.assertLess(custom_report["after_loss"], custom_report["before_loss"])
        self.assertFalse(torch.equal(custom_refined.grid, self.start_sample.grid))

        rel_mask = audio_release([(2, 6)], total=8, ramp=1)
        rel_refined, rel_report = refine_audio(
            self.vae,
            self.start_sample,
            self.target_wav,
            mask=rel_mask,
            iterations=6,
            lr=0.05,
            max_delta=0.25,
            loss_fn=lambda wav, tgt, mask: ((wav - tgt).square() * mask).mean(),
        )
        self.assertTrue(rel_report["applied"])
        self.assertEqual(rel_report["outside_changed_cells"], 0)
        self.assertTrue(
            torch.equal(rel_refined.grid[:, :, :2], self.start_sample.grid[:, :, :2])
        )
        self.assertTrue(
            torch.equal(rel_refined.grid[:, :, 6:], self.start_sample.grid[:, :, 6:])
        )

        # Unfrozen or training VAE is rejected.
        self.vae.train()
        with self.assertRaisesRegex(ValueError, "frozen in eval mode"):
            refine_audio(self.vae, self.start_sample, self.target_wav, iterations=2)
        self.vae.eval().requires_grad_(True)
        with self.assertRaisesRegex(ValueError, "frozen in eval mode"):
            refine_audio(self.vae, self.start_sample, self.target_wav, iterations=2)
        self.vae.requires_grad_(False)


class InspectAudioTests(unittest.TestCase):
    def test_inspect_audio_metrics_windows_clicks_and_json(self):
        sr = H3_AUDIO_SAMPLE_RATE
        n = sr  # 1.0 second
        t = torch.arange(n, dtype=torch.float32) / sr
        left = 0.5 * torch.sin(2.0 * math.pi * 440.0 * t)
        # Decaying envelope inside [0.2, 0.6) so onset_rms > tail_rms.
        env = torch.ones_like(t)
        a, b = int(0.2 * sr), int(0.6 * sr)
        env[a:b] = torch.linspace(1.0, 0.1, b - a)
        left = left * env
        # Inject an audible step click right at 0.6s and 2 clipped samples.
        left[b:] += 0.7
        left[10] = 1.0
        left[11] = -1.0
        right = -left  # Anti-correlated stereo.
        wav = torch.stack([left, right], dim=0)

        report = inspect_audio(wav, sr, windows_s=[(0.2, 0.6)])
        self.assertEqual(report["channels"], 2)
        self.assertEqual(report["sample_rate"], sr)
        self.assertEqual(report["samples"], n)
        self.assertAlmostEqual(report["duration_s"], 1.0)
        self.assertGreaterEqual(report["clipping_samples"], 4)
        self.assertAlmostEqual(report["stereo_correlation"], -1.0, places=5)
        self.assertEqual(len(report["window_rms"]), 1)
        win = report["window_rms"][0]
        self.assertGreater(win["onset_rms"], win["tail_rms"])
        click = report["boundary_clicks"][0]
        self.assertGreater(click["stop_jump"], 0.6)
        json.dumps(report, allow_nan=False)

        # Silent stereo produces finite 0.0 correlation; mono produces None.
        silent = inspect_audio(torch.zeros(2, 800), sr)
        self.assertEqual(silent["stereo_correlation"], 0.0)
        mono = inspect_audio(torch.ones(1, 800) * 0.25, sr)
        self.assertIsNone(mono["stereo_correlation"])
        json.dumps(silent, allow_nan=False)
        json.dumps(mono, allow_nan=False)


@unittest.skipUnless(HAS_H3, "requires Diffusers with MiniMax-H3")
class H3RuntimeDualStreamTests(unittest.TestCase):
    def setUp(self):
        from diffusers import (
            MiniMaxH3ModularPipeline,
            MiniMaxH3Scheduler,
            MiniMaxH3Transformer3DModel,
        )
        from diffusers.modular_pipelines import insert_step_callback
        from diffusers.modular_pipelines.minimax_h3 import encoders
        from diffusers.modular_pipelines.minimax_h3.modular_blocks_minimax_h3 import (
            MiniMaxH3Blocks,
        )

        from lsp import Runtime

        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(19)
        cap = Capability.load(
            Path(__file__).resolve().parents[1] / "examples/minimax-h3"
        ).model_dump()
        cap["steps"] = 2
        cap.pop("attention", None)
        cap["program"].update(start=0, stop=2)
        self.cap = Capability.model_validate(cap)
        self.request = Request(
            capability=self.cap,
            inputs=Inputs(prompt="test", target_region=(0, 0, 0.25, 0.25)),
            seed=42,
            max_inference_steps=2,
        )
        self.runtime = Runtime.local(
            self.cap.model.id, self.cap.model.revision, audio=True
        )
        pipe = MiniMaxH3ModularPipeline(blocks=MiniMaxH3Blocks().get_workflow("t2va"))
        insert_step_callback(pipe)
        pipe.set_progress_bar_config(disable=True)
        pipe.transformer = MiniMaxH3Transformer3DModel(
            num_attention_heads=1,
            attention_head_dim=8,
            hidden_size=8,
            num_layers=1,
            num_refiner_layers=1,
            ffn_dim=16,
            text_dim=4,
            freq_dim=8,
            time_embed_hidden_dim=8,
            time_embed_dim=8,
            rope_freq_dim=1,
        )
        pipe.scheduler = MiniMaxH3Scheduler()
        pipe.audio_scheduler = MiniMaxH3Scheduler(shift=3)

        class _VideoDecoder:
            spatial_compression_ratio = 16
            tokens_chunk_size = 5
            config = SimpleNamespace(
                clip_length=17,
                latent_channels=24,
                latents_mean=[0.0] * 24,
                latents_std=[1.0] * 24,
            )

            def decode(self, latents, return_dict):
                self.latents = latents.clone()
                return (
                    torch.nn.functional.interpolate(
                        latents[:, :3], size=(124, 256, 384)
                    ),
                )

        pipe.vae = _VideoDecoder()
        pipe.audio_vae = MockAudioVAE(seed=31)
        pipe.tokenizer = lambda prompt, **kwargs: {"input_ids": [1]}
        pipe.text_encoder = SimpleNamespace(dtype=torch.float32)
        pipe.processor = None
        self.runtime.adapter.pipe = pipe
        self.enterContext(
            patch.object(
                encoders, "get_qwen3vl_prompt_embeds", return_value=torch.ones(1, 1, 4)
            )
        )

    def test_lock_video_edit_sound_and_lock_sound_edit_video(self):
        rng = torch.Generator().manual_seed(55)
        video_sample = Sample(
            MODELS["minimax-h3"], torch.randn(1, 24, 37, 16, 24, generator=rng)
        )
        audio_sample = AudioSample(
            torch.randn(2, 32, H3_AUDIO_LATENT_FRAMES, generator=rng)
        )

        # 1. Lock-video, edit-sound via audio_release window [50, 100), verifying
        # condition audio prefixes are never mutated by audio_hook.
        from diffusers.modular_pipelines.step_callback import StepCallbackBlock

        callback = StepCallbackBlock.__call__
        prefix_checks = 0

        def with_audio_prefix(block, components, state, i, t):
            nonlocal prefix_checks
            prefix = state.audio_latents.new_full((3, 32), 13.0)
            state.num_condition_audio_rows = len(prefix)
            state.audio_latents = torch.cat((prefix, state.audio_latents))
            components, state = callback(block, components, state, i, t)
            self.assertTrue(torch.equal(state.audio_latents[:3], prefix))
            prefix_checks += 1
            state.audio_latents = state.audio_latents[3:]
            state.num_condition_audio_rows = 0
            return components, state

        rel = audio_release([(50, 100)], total=H3_AUDIO_LATENT_FRAMES)
        with patch.object(StepCallbackBlock, "__call__", with_audio_prefix):
            res_edit_sound = self.runtime.execute(
                self.request,
                hook=lock_video(video_sample, seed=self.request.seed, clean=True),
                audio_hook=audio_sample.guide(rel, seed=99),
                capture=True,
            )
        self.assertEqual(prefix_checks, 2)
        torch.testing.assert_close(res_edit_sound.sample.grid, video_sample.grid)
        self.assertTrue(
            torch.equal(
                res_edit_sound.audio_latents[:, :, :50], audio_sample.grid[:, :, :50]
            )
        )
        self.assertTrue(
            torch.equal(
                res_edit_sound.audio_latents[:, :, 100:], audio_sample.grid[:, :, 100:]
            )
        )
        self.assertFalse(
            torch.equal(
                res_edit_sound.audio_latents[:, :, 50:100],
                audio_sample.grid[:, :, 50:100],
            )
        )
        self.assertEqual(res_edit_sound.audio.shape, (2, 165600))
        self.assertEqual(res_edit_sound.sample_rate, 32000)

        # 2. Lock-sound, edit-video via audio_sample.lock().
        res_lock_sound = self.runtime.execute(
            self.request,
            hook=lambda grid, step, sigma, inputs: grid + 0.1,
            audio_hook=audio_sample.lock(seed=99),
            capture=True,
        )
        self.assertTrue(torch.equal(res_lock_sound.audio_latents, audio_sample.grid))
        expected_wav, _ = decode_audio(
            self.runtime.adapter.pipe.audio_vae, audio_sample
        )
        torch.testing.assert_close(res_lock_sound.audio, expected_wav)

        # 3. Final-step reuse_audio through Runtime.execute.
        donor = AudioSample(
            torch.randn(2, 32, H3_AUDIO_LATENT_FRAMES, generator=rng) + 1.5
        )
        res_reuse = self.runtime.execute(
            self.request,
            hook=lock_video(video_sample, seed=self.request.seed, clean=True),
            audio_hook=reuse_audio(donor, windows=[(22, 69)], strength=1.0),
            capture=True,
        )
        self.assertTrue(
            torch.equal(res_reuse.audio_latents[:, :, 22:69], donor.grid[:, :, 22:69])
        )
        self.assertEqual(res_reuse.metrics["audio_events"][0]["delta"], 0.0)
        self.assertGreater(res_reuse.metrics["audio_events"][1]["delta"], 0.0)


if __name__ == "__main__":
    unittest.main()
