"""Offline unit tests for scripts/verify_h3.py and CI/Mergify regex alignment."""

from __future__ import annotations

import ast
import importlib
import importlib.util
import math
import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import imageio_ffmpeg
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "verify_h3.py"
HARBOR = ROOT / "docs" / "assets" / "harbor.mp4"


def _load_verify_h3():
    spec = importlib.util.spec_from_file_location("lsp_verify_h3_script", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


verify_h3 = _load_verify_h3()


def _write_mp4(
    dest: Path,
    frames: np.ndarray,
    *,
    fps: int = 24,
    audio_pcm: np.ndarray | None = None,
    sample_rate: int = 32000,
) -> Path:
    """Encode an RGB uint8 THWC array with optional stereo float32 audio into an MP4."""
    _t, h, w, c = frames.shape
    assert c == 3 and frames.dtype == np.uint8
    exe = imageio_ffmpeg.get_ffmpeg_exe()
    raw_video = np.ascontiguousarray(frames).tobytes()
    if audio_pcm is None:
        cmd = [
            exe,
            "-y",
            "-nostdin",
            "-loglevel",
            "error",
            "-xerror",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{w}x{h}",
            "-r",
            str(fps),
            "-i",
            "pipe:0",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "14",
            "-pix_fmt",
            "yuv420p",
            str(dest),
        ]
        subprocess.run(cmd, input=raw_video, check=True)
        return dest

    wav_path = dest.with_suffix(".pcm")
    audio_f32 = np.ascontiguousarray(audio_pcm.T, dtype="<f4")
    wav_path.write_bytes(audio_f32.tobytes())
    try:
        cmd = [
            exe,
            "-y",
            "-nostdin",
            "-loglevel",
            "error",
            "-xerror",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{w}x{h}",
            "-r",
            str(fps),
            "-i",
            "pipe:0",
            "-f",
            "f32le",
            "-ar",
            str(sample_rate),
            "-ac",
            str(audio_pcm.shape[0]),
            "-i",
            str(wav_path),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "14",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            str(dest),
        ]
        subprocess.run(cmd, input=raw_video, check=True)
    finally:
        wav_path.unlink(missing_ok=True)
    return dest


def _smooth_video(frames: int = 24, width: int = 384, height: int = 256) -> np.ndarray:
    """Natural-contrast textured scene with smooth camera pan (zero strobe, rich dynamic range)."""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    out = np.empty((frames, height, width, 3), dtype=np.uint8)
    for idx in range(frames):
        shift = idx * 3.0
        x = xx + shift
        r = 120.0 + 70.0 * np.sin(2.0 * math.pi * x / 160.0) * np.cos(
            2.0 * math.pi * yy / 128.0
        )
        g = 115.0 + 60.0 * np.cos(2.0 * math.pi * x / 140.0 + 0.5)
        b = 110.0 + 65.0 * np.sin(2.0 * math.pi * yy / 96.0 + idx * 0.08)
        out[idx, ..., 0] = np.clip(r, 15, 240).astype(np.uint8)
        out[idx, ..., 1] = np.clip(g, 15, 240).astype(np.uint8)
        out[idx, ..., 2] = np.clip(b, 15, 240).astype(np.uint8)
    return out


def _clean_stereo_audio(frames: int = 24, fps: int = 24, sr: int = 32000) -> np.ndarray:
    n = round(frames * sr / fps)
    t = np.arange(n, dtype=np.float32) / sr
    left = 0.25 * np.sin(2.0 * math.pi * 330.0 * t)
    right = 0.20 * np.cos(2.0 * math.pi * 440.0 * t)
    return np.stack([left, right], axis=0)


class VerifyH3QualityGateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_probe_streams_works_without_ffprobe_and_fails_closed_on_corrupt(self):
        clean = _write_mp4(
            self.tmp / "clean.mp4",
            _smooth_video(24),
            audio_pcm=_clean_stereo_audio(24),
        )
        # Even with PATH cleared so system ffprobe cannot be found, _probe_streams works via bundled ffmpeg.
        with patch.dict(os.environ, {"PATH": ""}, clear=False):
            info = verify_h3._probe_streams(clean)
        self.assertTrue(info["probed"])
        self.assertTrue(info["has_audio"])
        self.assertEqual(info["video"]["width"], 384)
        self.assertEqual(info["video"]["height"], 256)
        self.assertEqual(info["video"]["nb_frames"], 24)
        self.assertEqual(info["audio"]["channels"], 2)
        self.assertEqual(info["audio"]["sample_rate"], 32000)

        corrupt = self.tmp / "corrupt.mp4"
        corrupt.write_bytes(b"corrupted bytes")
        with self.assertRaises((ValueError, RuntimeError)):
            verify_h3._probe_streams(corrupt)

    def test_clean_video_with_audio_and_real_harbor_pass_quality_gate(self):
        clean = _write_mp4(
            self.tmp / "clean.mp4",
            _smooth_video(24),
            audio_pcm=_clean_stereo_audio(24),
        )
        gate = verify_h3._media_quality_gate(
            clean, expected_frames=24, expected_size=(384, 256), expect_audio=True
        )
        self.assertTrue(gate["passed"], msg=gate["reasons"])
        self.assertEqual(gate["reasons"], [])
        self.assertTrue(gate["audio"]["passed"])
        self.assertGreater(gate["audio"]["rms"], 0.1)
        self.assertLess(gate["audio"]["clipping_fraction"], 0.01)

        # Real repository H3 clip passes with expect_audio=False.
        harbor_gate = verify_h3._media_quality_gate(
            HARBOR, expected_frames=124, expected_size=(1344, 768), expect_audio=False
        )
        self.assertTrue(harbor_gate["passed"], msg=harbor_gate["reasons"])

    def test_rejects_black_white_luma_strobe(self):
        frames = _smooth_video(24)
        # Pure monochrome (R==G==B) alternating black/white strobe — chroma-only detector would miss this!
        for i in range(len(frames)):
            val = 230 if i % 2 == 0 else 25
            frames[i] = val
            frames[i, :32, :32] = 128  # give non-zero spatial std
        clip = _write_mp4(self.tmp / "luma_strobe.mp4", frames)
        gate = verify_h3._media_quality_gate(
            clip, expected_frames=24, expected_size=(384, 256), expect_audio=False
        )
        self.assertFalse(gate["passed"])
        self.assertTrue(
            any("luma strobe" in reason for reason in gate["reasons"]),
            msg=gate["reasons"],
        )

    def test_rejects_chroma_strobe_blobs(self):
        frames = _smooth_video(24)
        # Alternate green/magenta in a coarse 8x8 patch.
        for i in range(len(frames)):
            if i % 2 == 0:
                frames[i, 0:64, 0:96] = (220, 40, 220)
            else:
                frames[i, 0:64, 0:96] = (40, 220, 40)
        clip = _write_mp4(self.tmp / "chroma_strobe.mp4", frames)
        gate = verify_h3._media_quality_gate(
            clip, expected_frames=24, expected_size=(384, 256), expect_audio=False
        )
        self.assertFalse(gate["passed"])
        self.assertTrue(
            any("chroma strobe" in reason for reason in gate["reasons"]),
            msg=gate["reasons"],
        )

    def test_rejects_frozen_and_black_videos_and_wrong_shape(self):
        base = _smooth_video(24)
        frozen = np.broadcast_to(base[:1], base.shape).copy()
        frozen_mp4 = _write_mp4(self.tmp / "frozen.mp4", frozen)
        gate_frozen = verify_h3._media_quality_gate(
            frozen_mp4, expected_frames=24, expected_size=(384, 256), expect_audio=False
        )
        self.assertFalse(gate_frozen["passed"])
        self.assertTrue(
            any("frozen" in reason for reason in gate_frozen["reasons"]),
            msg=gate_frozen["reasons"],
        )

        black = np.zeros((24, 256, 384, 3), dtype=np.uint8)
        black_mp4 = _write_mp4(self.tmp / "black.mp4", black)
        gate_black = verify_h3._media_quality_gate(
            black_mp4, expected_frames=24, expected_size=(384, 256), expect_audio=False
        )
        self.assertFalse(gate_black["passed"])
        self.assertTrue(
            any(
                "black" in reason or "dynamic range" in reason
                for reason in gate_black["reasons"]
            ),
            msg=gate_black["reasons"],
        )

        # Wrong frame count / size rejected.
        clean = _write_mp4(self.tmp / "size_check.mp4", base)
        wrong_count = verify_h3._media_quality_gate(
            clean, expected_frames=124, expected_size=(384, 256), expect_audio=False
        )
        self.assertFalse(wrong_count["passed"])
        self.assertTrue(any("frame count" in r for r in wrong_count["reasons"]))

        wrong_size = verify_h3._media_quality_gate(
            clean, expected_frames=24, expected_size=(1344, 768), expect_audio=False
        )
        self.assertFalse(wrong_size["passed"])
        self.assertTrue(any("size mismatch" in r for r in wrong_size["reasons"]))

    def test_audio_qa_rejects_missing_silent_clipped_and_short_audio(self):
        vid = _smooth_video(24)

        # 1. Missing audio when expected.
        no_audio = _write_mp4(self.tmp / "no_audio.mp4", vid)
        g_missing = verify_h3._media_quality_gate(
            no_audio, expected_frames=24, expected_size=(384, 256), expect_audio=True
        )
        self.assertFalse(g_missing["passed"])
        self.assertTrue(
            any("audio stream is missing" in r for r in g_missing["reasons"])
        )

        # 2. All-zero silent audio.
        silent_pcm = np.zeros((2, 32000), dtype=np.float32)
        silent_mp4 = _write_mp4(self.tmp / "silent.mp4", vid, audio_pcm=silent_pcm)
        g_silent = verify_h3._media_quality_gate(
            silent_mp4, expected_frames=24, expected_size=(384, 256), expect_audio=True
        )
        self.assertFalse(g_silent["passed"])
        self.assertTrue(any("silence floor" in r for r in g_silent["reasons"]))

        # 3. Heavily clipped audio (>= 1% clipped samples).
        t = np.arange(32000, dtype=np.float32) / 32000
        clipped_pcm = np.stack(
            [np.sign(np.sin(2.0 * math.pi * 220.0 * t)) * 1.0] * 2, axis=0
        ).astype(np.float32)
        clipped_mp4 = _write_mp4(self.tmp / "clipped.mp4", vid, audio_pcm=clipped_pcm)
        g_clipped = verify_h3._media_quality_gate(
            clipped_mp4, expected_frames=24, expected_size=(384, 256), expect_audio=True
        )
        self.assertFalse(g_clipped["passed"])
        self.assertTrue(any("clipping" in r for r in g_clipped["reasons"]))

        # 4. Duration mismatch > 100 ms (0.5s audio for 1.0s video).
        short_pcm = _clean_stereo_audio(12)
        short_mp4 = _write_mp4(self.tmp / "short_audio.mp4", vid, audio_pcm=short_pcm)
        g_short = verify_h3._media_quality_gate(
            short_mp4, expected_frames=24, expected_size=(384, 256), expect_audio=True
        )
        self.assertFalse(g_short["passed"])
        self.assertTrue(any("duration" in r for r in g_short["reasons"]))


class VerifyH3GuardrailsAndComparisonTests(unittest.TestCase):
    def test_steps_cli_guardrail(self):
        # 0 (VAE isolation) and >= 16 (acceptance) are allowed.
        verify_h3._validate_steps_arg(0, allow_smoke=False)
        verify_h3._validate_steps_arg(16, allow_smoke=False)
        verify_h3._validate_steps_arg(30, allow_smoke=False)

        # Under-sampled 1..15 steps rejected unless --allow-smoke is explicitly passed.
        for bad in (1, 4, 8, 15):
            with self.assertRaisesRegex(ValueError, "allow-smoke"):
                verify_h3._validate_steps_arg(bad, allow_smoke=False)
            verify_h3._validate_steps_arg(bad, allow_smoke=True)

        # Negative or > 50 always rejected.
        for invalid in (-1, 51):
            with self.assertRaises(ValueError):
                verify_h3._validate_steps_arg(invalid, allow_smoke=True)

        # Verify main() rejects --steps 4 BEFORE probing media or loading weights.
        with (
            patch.object(
                verify_h3,
                "_probe_streams",
                side_effect=AssertionError("should fail early"),
            ),
            self.assertRaisesRegex(ValueError, "allow-smoke"),
        ):
            verify_h3.main(
                [
                    "--source",
                    str(HARBOR),
                    "--box",
                    "0.1",
                    "0.1",
                    "0.2",
                    "0.2",
                    "--output",
                    "/tmp/unused",
                    "--steps",
                    "4",
                ]
            )

    def test_runtime_integrity_checks_weights_and_event_count(self):
        h = "a" * 64
        ok_zero = SimpleNamespace(
            metrics={"encoder": {"weights_before": h, "weights_after": h}}
        )
        self.assertTrue(verify_h3._check_runtime_integrity(ok_zero, steps=0)["passed"])

        ok_steps = SimpleNamespace(
            metrics={
                "weights_before": h,
                "weights_after": h,
                "encoder": {"weights_before": h, "weights_after": h},
                "events": [{"step": i} for i in range(16)],
            }
        )
        self.assertTrue(
            verify_h3._check_runtime_integrity(ok_steps, steps=16)["passed"]
        )

        # Mismatched weights fail.
        bad_weights = SimpleNamespace(
            metrics={
                "weights_before": h,
                "weights_after": "b" * 64,
                "events": [{"step": i} for i in range(16)],
            }
        )
        self.assertFalse(
            verify_h3._check_runtime_integrity(bad_weights, steps=16)["passed"]
        )

        # Wrong denoising event count fails.
        bad_events = SimpleNamespace(
            metrics={
                "weights_before": h,
                "weights_after": h,
                "events": [{"step": 0}],
            }
        )
        self.assertFalse(
            verify_h3._check_runtime_integrity(bad_events, steps=16)["passed"]
        )

    def test_make_comparison_uses_hardened_flags_and_preserves_single_audio_track(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        src = _write_mp4(
            tmp / "src.mp4", _smooth_video(24), audio_pcm=_clean_stereo_audio(24)
        )
        edt = _write_mp4(
            tmp / "edt.mp4", _smooth_video(24), audio_pcm=_clean_stereo_audio(24)
        )
        out = tmp / "review" / "compare.mp4"

        seen_cmds: list[list[str]] = []
        real_run = subprocess.run

        def spy_run(cmd, *args, **kwargs):
            seen_cmds.append(list(cmd))
            return real_run(cmd, *args, **kwargs)

        with patch.object(subprocess, "run", side_effect=spy_run):
            verify_h3._make_comparison(src, edt, out)
        self.assertTrue(out.is_file())
        cmp_cmd = seen_cmds[-1]
        self.assertIn("-protocol_whitelist", cmp_cmd)
        self.assertIn("-enable_drefs", cmp_cmd)
        self.assertIn("-xerror", cmp_cmd)
        self.assertNotIn("-shortest", cmp_cmd)
        self.assertIn("-frames:v", cmp_cmd)
        self.assertEqual(cmp_cmd[cmp_cmd.index("-frames:v") + 1], "24")
        self.assertEqual(cmp_cmd.count("-f"), 2)
        self.assertEqual(cmp_cmd.count("mov"), 2)
        probed = verify_h3._probe_streams(out)
        self.assertTrue(probed["has_audio"])
        self.assertEqual(probed["video"]["nb_frames"], 24)
        self.assertEqual(probed["video"]["width"], 768)
        self.assertEqual(probed["video"]["height"], 256)

    def test_make_comparison_preserves_exact_124_frames_when_audio_is_slightly_shorter(
        self,
    ):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        vid = _smooth_video(124, width=96, height=64)
        # 124 frames @ 24 fps = 5.166667s (165333.3 samples @ 32 kHz).
        # Make audio slightly shorter (165000 samples = 5.15625s) so legacy -shortest
        # would drop frame 124 and emit 123 frames.
        t = np.arange(165000, dtype=np.float32) / 32000
        short_aac_pcm = np.stack(
            [
                0.2 * np.sin(2.0 * math.pi * 330.0 * t),
                0.2 * np.cos(2.0 * math.pi * 440.0 * t),
            ],
            axis=0,
        )
        src = _write_mp4(tmp / "src124.mp4", vid, audio_pcm=short_aac_pcm)
        edt = _write_mp4(tmp / "edt124.mp4", vid, audio_pcm=short_aac_pcm)
        out = tmp / "review" / "compare124.mp4"
        verify_h3._make_comparison(src, edt, out)
        probed = verify_h3._probe_streams(out)
        self.assertTrue(probed["has_audio"])
        self.assertEqual(probed["video"]["nb_frames"], 124)
        self.assertEqual(probed["video"]["width"], 192)
        self.assertEqual(probed["video"]["height"], 64)

    def test_make_comparison_handles_pts_offset_audioless_source_audio_long_audio_and_missing_nb_frames(
        self,
    ):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        vid = _smooth_video(24, width=96, height=64)
        exe = imageio_ffmpeg.get_ffmpeg_exe()

        # 1. Non-zero source PTS (-itsoffset 1.0) normalizes cleanly and stacks all 24 frames!
        src_base = _write_mp4(
            tmp / "src_base.mp4", vid, audio_pcm=_clean_stereo_audio(24)
        )
        src_offset = tmp / "src_offset.mp4"
        subprocess.run(
            [
                exe,
                "-y",
                "-nostdin",
                "-loglevel",
                "error",
                "-itsoffset",
                "1.0",
                "-i",
                str(src_base),
                "-c",
                "copy",
                str(src_offset),
            ],
            check=True,
        )
        edt_sync = _write_mp4(
            tmp / "edt_sync.mp4", vid, audio_pcm=_clean_stereo_audio(24)
        )
        out_pts = tmp / "cmp_pts.mp4"
        seen_cmds: list[list[str]] = []
        real_run = subprocess.run

        def spy_run(cmd, *args, **kwargs):
            seen_cmds.append(list(cmd))
            return real_run(cmd, *args, **kwargs)

        with patch.object(subprocess, "run", side_effect=spy_run):
            verify_h3._make_comparison(src_offset, edt_sync, out_pts)
        flt = seen_cmds[-1][seen_cmds[-1].index("-filter_complex") + 1]
        self.assertIn("[0:v]setpts=PTS-STARTPTS[v0]", flt)
        self.assertIn("[1:v]setpts=PTS-STARTPTS[v1]", flt)
        probed_pts = verify_h3._probe_streams(out_pts)
        self.assertEqual(probed_pts["video"]["nb_frames"], 24)
        self.assertEqual(probed_pts["video"]["width"], 192)
        self.assertTrue(probed_pts["has_audio"])

        # 2. Audio-less (-an) comparison works cleanly.
        src_silent = _write_mp4(tmp / "src_silent.mp4", vid)
        edt_silent = _write_mp4(tmp / "edt_silent.mp4", vid)
        out_silent = tmp / "cmp_silent.mp4"
        with patch.object(subprocess, "run", side_effect=spy_run):
            verify_h3._make_comparison(src_silent, edt_silent, out_silent)
        self.assertIn("-an", seen_cmds[-1])
        probed_silent = verify_h3._probe_streams(out_silent)
        self.assertFalse(probed_silent["has_audio"])
        self.assertEqual(probed_silent["video"]["nb_frames"], 24)

        # 3. Source-only audio (0:a:0) is preserved when edited clip is silent.
        out_src_audio = tmp / "cmp_src_audio.mp4"
        with patch.object(subprocess, "run", side_effect=spy_run):
            verify_h3._make_comparison(src_base, edt_silent, out_src_audio)
        flt_src = seen_cmds[-1][seen_cmds[-1].index("-filter_complex") + 1]
        self.assertIn("[0:a:0]asetpts=PTS-STARTPTS", flt_src)
        probed_src = verify_h3._probe_streams(out_src_audio)
        self.assertTrue(probed_src["has_audio"])
        self.assertEqual(probed_src["video"]["nb_frames"], 24)

        # 4. Longer audio (2.5s audio on 1.0s video) is trimmed cleanly to video duration!
        edt_long_audio = _write_mp4(
            tmp / "edt_long_audio.mp4", vid, audio_pcm=_clean_stereo_audio(60)
        )
        out_trimmed = tmp / "cmp_trimmed.mp4"
        verify_h3._make_comparison(src_silent, edt_long_audio, out_trimmed)
        probed_trimmed = verify_h3._probe_streams(out_trimmed)
        self.assertTrue(probed_trimmed["has_audio"])
        self.assertEqual(probed_trimmed["video"]["nb_frames"], 24)
        self.assertLessEqual(probed_trimmed["audio"]["duration"], 1.15)

        # 5. Missing nb_frames on either clip falls back to -shortest (never lets audio outrun video).
        real_probe = verify_h3._probe_streams

        def drop_nb_frames(path):
            info = real_probe(path)
            if Path(path).name == "edt_long_audio.mp4":
                info = {
                    **info,
                    "video": {**info["video"], "nb_frames": None, "fps": float("nan")},
                }
            return info

        out_fallback = tmp / "cmp_fallback.mp4"
        with (
            patch.object(verify_h3, "_probe_streams", side_effect=drop_nb_frames),
            patch.object(subprocess, "run", side_effect=spy_run),
        ):
            verify_h3._make_comparison(src_silent, edt_long_audio, out_fallback)
        fb_cmd = seen_cmds[-1]
        self.assertIn("-shortest", fb_cmd)
        self.assertNotIn("-frames:v", fb_cmd)
        self.assertNotIn("atrim=", fb_cmd[fb_cmd.index("-filter_complex") + 1])
        probed_fb = real_probe(out_fallback)
        self.assertLessEqual(probed_fb["audio"]["duration"], 1.2)

        # 6. Audio-only / missing video stream raises ValueError cleanly before ffmpeg.
        with (
            patch.object(
                verify_h3,
                "_probe_streams",
                return_value={"probed": True, "video": None, "has_audio": True},
            ),
            self.assertRaisesRegex(ValueError, "video streams"),
        ):
            verify_h3._make_comparison(src_base, edt_sync, tmp / "cmp_bad.mp4")

    def test_check_border_outpaint_rejects_non_uint8_and_camera_check_gates_border_on_steps(
        self,
    ):
        from PIL import Image

        # 1. _check_border_outpaint validates uint8/finite input cleanly.
        for bad in (
            np.zeros((32, 64, 3), dtype=np.float32),
            np.full((32, 64, 3), np.nan, dtype=np.float32),
            np.full((32, 64, 3), np.inf, dtype=np.float32),
            np.zeros((32, 64, 4), dtype=np.uint8),
        ):
            with self.assertRaises(ValueError):
                verify_h3._check_border_outpaint(bad, 16)

        # 2. _camera_check records border diagnostics at --steps 0 without failing checks_met,
        #    while strictly failing checks_met on the same clamped border when --steps > 0!
        rng = np.random.default_rng(11)
        h, w = 256, 384
        coarse = rng.uniform(35.0, 215.0, (h // 8, w // 8, 3)).astype(np.float32)
        base = np.repeat(np.repeat(coarse, 8, axis=0), 8, axis=1)
        src_frame = np.clip(base, 20, 235).astype(np.uint8)
        frames = np.broadcast_to(src_frame[None], (124, h, w, 3)).copy()

        scene = verify_h3.Scene(frames, subjects={}, device="cpu")
        decoded_imgs = []
        for i in range(124):
            dx_px = round(0.08 * (i / 123.0) * w)
            out_arr = np.empty_like(src_frame)
            if dx_px > 0:
                out_arr[:, dx_px:] = src_frame[:, : w - dx_px]
                # Raw padding_mode="border" horizontal streak!
                out_arr[:, :dx_px] = src_frame[:, :1]
            else:
                out_arr[:] = src_frame
            decoded_imgs.append(Image.fromarray(out_arr))

        sha = "a" * 64

        def fake_render(**kwargs):
            steps_used = kwargs["redraw"].steps if "redraw" in kwargs else 0
            metrics = {
                "encoder": {"weights_before": sha, "weights_after": sha},
                "audio_source": "silent",
                "missing_pixels": 1234,
            }
            if steps_used > 0:
                metrics.update(
                    weights_before=sha,
                    weights_after=sha,
                    events=[{"step": s} for s in range(steps_used)],
                    guided_cells={
                        "editable": 2112,
                        "total": 14208,
                        "locked_unchanged": True,
                    },
                )
            return SimpleNamespace(
                metrics=metrics,
                save=lambda path: path / "video.mp4",
            )

        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (tmp / "cam0").mkdir()
        (tmp / "cam16").mkdir()
        with (
            patch.object(scene, "render", side_effect=fake_render),
            patch.object(verify_h3, "read_clip", return_value=(None, decoded_imgs, {})),
            patch.object(
                verify_h3,
                "_probe_streams",
                return_value={"probed": True, "has_audio": False},
            ),
        ):
            res0 = verify_h3._camera_check(
                scene,
                tmp / "cam0",
                lambda: None,
                lambda: None,
                steps=0,
                prompt="test",
            )
            res16 = verify_h3._camera_check(
                scene,
                tmp / "cam16",
                lambda: None,
                lambda: None,
                steps=16,
                prompt="test",
            )

        # Both record diagnostic metrics on frames with border_width_px >= 8,
        # and BOTH detect border_ok=False on the clamped streak.
        rows0 = [r for r in res0["landmark_patches"] if r["border_width_px"] >= 8]
        rows16 = [r for r in res16["landmark_patches"] if r["border_width_px"] >= 8]
        self.assertTrue(rows0 and rows16)
        self.assertTrue(any(not r["border_ok"] for r in rows0))
        self.assertTrue(any(not r["border_ok"] for r in rows16))
        # steps=0 passes VAE-only isolation; steps=16 fails acceptance on border streaks!
        self.assertTrue(res0["checks_met"])
        self.assertFalse(res16["checks_met"])
        self.assertIsNone(res0["guided_cells"])
        self.assertEqual(
            res16["guided_cells"],
            {"editable": 2112, "total": 14208, "locked_unchanged": True},
        )

    def test_check_border_outpaint_rejects_clamped_streaks_and_passes_textured_borders(
        self,
    ):
        rng = np.random.default_rng(7)
        h, w = 256, 384
        # Smoothly textured isotropic 2D image (rich gx and gy).
        coarse = rng.uniform(40.0, 210.0, (h // 4, w // 4, 3)).astype(np.float32)
        base = np.repeat(np.repeat(coarse, 4, axis=0), 4, axis=1)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        base += (
            20.0 * np.sin(2.0 * math.pi * xx / 23.0) * np.cos(2.0 * math.pi * yy / 19.0)
        )[..., None]
        textured = np.clip(base, 15, 240).astype(np.uint8)

        # 1. Naturally textured border passes for both dx > 0 and dx < 0 (with & without letterbox).
        for dx in (48, -48):
            res_ok = verify_h3._check_border_outpaint(textured, dx)
            self.assertTrue(res_ok["border_ok"], msg=f"dx={dx}: {res_ok}")
            self.assertGreaterEqual(res_ok["border_gx_ratio"], 0.35)
            self.assertLessEqual(
                res_ok["border_anisotropy"],
                max(3.5, res_ok["interior_anisotropy"] * 2.5),
            )

            letterboxed = textured.copy()
            letterboxed[:36, :] = 0
            letterboxed[-36:, :] = 0
            res_lb = verify_h3._check_border_outpaint(letterboxed, dx)
            self.assertTrue(res_lb["border_ok"], msg=f"letterbox dx={dx}: {res_lb}")

        # 2. padding_mode="border" edge-clamped horizontal streaks MUST fail!
        for dx in (48, -48):
            clamped = textured.copy()
            if dx > 0:
                clamped[:, :dx] = clamped[:, dx : dx + 1]
            else:
                clamped[:, w + dx :] = clamped[:, w + dx - 1 : w + dx]
            res_bad = verify_h3._check_border_outpaint(clamped, dx)
            self.assertFalse(res_bad["border_ok"], msg=f"clamped dx={dx}: {res_bad}")
            self.assertGreater(res_bad["border_anisotropy"], 6.0)
            self.assertLess(res_bad["border_gx_ratio"], 0.25)

            # Even with black cinema letterbox bars AND slight compression jitter, streaks MUST fail!
            clamped_lb = clamped.copy()
            jitter = rng.integers(-1, 2, size=clamped_lb.shape, dtype=np.int16)
            clamped_lb = np.clip(clamped_lb.astype(np.int16) + jitter, 0, 255).astype(
                np.uint8
            )
            clamped_lb[:36, :] = 0
            clamped_lb[-36:, :] = 0
            res_bad_lb = verify_h3._check_border_outpaint(clamped_lb, dx)
            self.assertFalse(
                res_bad_lb["border_ok"], msg=f"clamped letterbox dx={dx}: {res_bad_lb}"
            )

        # 3. Solid flat border inside letterboxed frame MUST fail (letterbox cannot inflate std).
        flat_lb = textured.copy()
        flat_lb[:, :48] = 128
        flat_lb[:36, :] = 0
        flat_lb[-36:, :] = 0
        res_flat = verify_h3._check_border_outpaint(flat_lb, 48)
        self.assertFalse(res_flat["border_ok"], msg=res_flat)

    def test_mergify_and_ci_paths_are_aligned_without_deadlock(self):
        mergify_text = (ROOT / ".mergify.yml").read_text(encoding="utf-8")
        ci_text = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")

        m = re.search(r"files ~= (.+)", mergify_text)
        self.assertIsNotNone(m)
        assert m is not None
        pattern = re.compile(m.group(1).strip())

        # Code, tests, scripts, examples (including README), workflows, and pyproject.toml MUST match.
        for path in (
            "pyproject.toml",
            "src/lsp/audio.py",
            "tests/test_audio.py",
            "scripts/verify_h3.py",
            "examples/move_ball.py",
            "examples/move-object/README.md",
            ".github/workflows/ci.yml",
        ):
            self.assertIsNotNone(pattern.search(path), msg=f"expected match: {path}")

        # Root docs and docs/ must NOT trigger required CI gate in Mergify.
        for path in (
            "README.md",
            "AGENTS.md",
            "docs/goals.md",
            "pyproject.toml.bak",
        ):
            self.assertIsNone(pattern.search(path), msg=f"unexpected match: {path}")

        # CI must NOT ignore '**/*.md' (which would deadlock examples/**/*.md) and must lint examples.
        self.assertNotIn("'**/*.md'", ci_text)
        self.assertIn("'*.md'", ci_text)
        self.assertIn("ruff check src tests scripts examples", ci_text)
        self.assertIn("ruff format --check src tests scripts examples", ci_text)

    def test_scripts_and_examples_lsp_exports_resolve(self):
        import lsp

        missing: list[str] = []
        for folder in ("scripts", "examples"):
            for path in sorted((ROOT / folder).rglob("*.py")):
                tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
                for node in ast.walk(tree):
                    if (
                        isinstance(node, ast.Attribute)
                        and isinstance(node.value, ast.Name)
                        and node.value.id == "lsp"
                        and not hasattr(lsp, node.attr)
                    ):
                        missing.append(
                            f"{path.relative_to(ROOT)}:{node.lineno} lsp.{node.attr}"
                        )
                    elif isinstance(node, ast.ImportFrom) and node.module == "lsp":
                        for alias in node.names:
                            if alias.name == "*":
                                continue
                            if hasattr(lsp, alias.name):
                                continue
                            try:
                                importlib.import_module(f"lsp.{alias.name}")
                            except ModuleNotFoundError:
                                missing.append(
                                    f"{path.relative_to(ROOT)}:{node.lineno} from lsp import {alias.name}"
                                )
        self.assertEqual(missing, [])

    def test_along_track_goal_matches_dominant_axis(self):
        horiz_xy = np.stack(
            [np.linspace(0.70, 0.37, 24), np.linspace(0.38, 0.58, 24)], axis=1
        )
        horiz_path = verify_h3._along_track_path(horiz_xy)
        horiz_goal = verify_h3._along_track_goal(horiz_path)
        self.assertEqual(horiz_goal.direction, "left")
        self.assertIsNotNone(horiz_goal.min_span_x)
        self.assertIsNone(horiz_goal.min_span_y)
        horiz_goal.require_path(horiz_path, frames=24, size=(1344, 768))

        vert_xy = np.stack(
            [np.linspace(0.45, 0.41, 24), np.linspace(0.53, 0.69, 24)], axis=1
        )
        vert_path = verify_h3._along_track_path(vert_xy)
        vert_goal = verify_h3._along_track_goal(vert_path)
        self.assertEqual(vert_goal.direction, "down")
        self.assertIsNotNone(vert_goal.min_span_y)
        self.assertIsNone(vert_goal.min_span_x)
        vert_goal.require_path(vert_path, frames=24, size=(1344, 768))

    def test_verify_h3_stamps_acceptance_ready_false_when_checks_met_false_at_hd_16_steps(
        self,
    ):
        import json

        from PIL import Image

        from lsp import MODELS

        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        out_dir = tmp / "out"
        fake_imgs = [Image.new("RGB", (1344, 768), (120, 120, 120)) for _ in range(124)]
        h3 = MODELS["minimax-h3"]
        fake_vae = SimpleNamespace(
            _lsp_weights_source={"repo": h3.id, "revision": h3.revision}
        )

        def fake_camera_check(scene, folder, get_runtime, get_vae, *, steps, prompt):
            render_dir = folder / "render"
            render_dir.mkdir(parents=True, exist_ok=True)
            (render_dir / "video.mp4").write_bytes(b"placeholder")
            return {
                "checks_met": False,
                "steps": steps,
                "integrity": {"passed": True, "event_count": steps},
                "audio_source": "silent",
            }

        with (
            patch.object(
                verify_h3,
                "_probe_streams",
                return_value={"probed": True, "has_audio": False},
            ),
            patch.object(
                verify_h3,
                "read_clip",
                return_value=(None, fake_imgs, {"sha256": "a" * 64}),
            ),
            patch.object(verify_h3, "Scene", return_value=SimpleNamespace()),
            patch.object(verify_h3, "_camera_check", side_effect=fake_camera_check),
            patch.object(
                verify_h3,
                "_media_quality_gate",
                return_value={"passed": True, "reasons": []},
            ),
        ):
            summary = verify_h3.main(
                [
                    "--source",
                    str(HARBOR),
                    "--box",
                    "0.1",
                    "0.1",
                    "0.2",
                    "0.2",
                    "--output",
                    str(out_dir),
                    "--only",
                    "camera",
                    "--steps",
                    "16",
                ],
                vae=fake_vae,
            )

        self.assertEqual(summary["camera"], "failed")
        report = json.loads((out_dir / "camera" / "check.json").read_text())
        self.assertEqual(report["quality_tier"], "smoke")
        self.assertFalse(report["acceptance_ready"])
        self.assertTrue(
            any("verification checks failed" in r for r in report["acceptance_reasons"])
        )

        # Unpinned weights_source at 1344x768, 16 steps MUST also fail acceptance_ready!
        out_dir2 = tmp / "out_unpinned"
        fake_vae_unpinned = SimpleNamespace(
            _lsp_weights_source={"repo": "untrusted/fork", "revision": "0" * 40}
        )

        def fake_camera_ok(scene, folder, get_runtime, get_vae, *, steps, prompt):
            render_dir = folder / "render"
            render_dir.mkdir(parents=True, exist_ok=True)
            (render_dir / "video.mp4").write_bytes(b"placeholder")
            return {
                "checks_met": True,
                "steps": steps,
                "integrity": {"passed": True, "event_count": steps},
                "audio_source": "silent",
            }

        with (
            patch.object(
                verify_h3,
                "_probe_streams",
                return_value={"probed": True, "has_audio": False},
            ),
            patch.object(
                verify_h3,
                "read_clip",
                return_value=(None, fake_imgs, {"sha256": "a" * 64}),
            ),
            patch.object(verify_h3, "Scene", return_value=SimpleNamespace()),
            patch.object(verify_h3, "_camera_check", side_effect=fake_camera_ok),
            patch.object(
                verify_h3,
                "_media_quality_gate",
                return_value={"passed": True, "reasons": []},
            ),
        ):
            summary2 = verify_h3.main(
                [
                    "--source",
                    str(HARBOR),
                    "--box",
                    "0.1",
                    "0.1",
                    "0.2",
                    "0.2",
                    "--output",
                    str(out_dir2),
                    "--only",
                    "camera",
                    "--steps",
                    "16",
                ],
                vae=fake_vae_unpinned,
            )
        self.assertEqual(summary2["camera"], "measured")
        report2 = json.loads((out_dir2 / "camera" / "check.json").read_text())
        self.assertEqual(report2["quality_tier"], "smoke")
        self.assertFalse(report2["acceptance_ready"])
        self.assertTrue(
            any("weights source" in r for r in report2["acceptance_reasons"])
        )

    def test_along_track_path_follows_circular_arc_monotonically_without_chord_shortcut(
        self,
    ):
        # 1. Curved 180-deg highway bend (semicircle radius 0.25 centered at (0.50, 0.60)).
        n = 124
        angles = np.linspace(math.pi, 0.0, n)
        cx, cy, radius = 0.50, 0.60, 0.25
        arc_xy = np.stack(
            [cx + radius * np.cos(angles), cy - radius * np.sin(angles)], axis=1
        )
        path = verify_h3._along_track_path(arc_xy)
        self.assertEqual(len(path), n)
        pts = np.asarray([(x, y) for _, x, y in path], dtype=np.float64)
        # Endpoints match observed start and end exactly (tau(0)=0, tau(1)=1).
        np.testing.assert_allclose(pts[0], arc_xy[0], atol=1e-12)
        np.testing.assert_allclose(pts[-1], arc_xy[-1], atol=1e-12)
        # Every single point lies strictly ON the curved circular arc (NEVER cutting the chord!).
        radii = np.linalg.norm(pts - np.array([cx, cy]), axis=1)
        self.assertLess(float(np.abs(radii - radius).max()), 1e-3)
        # Strictly monotonic forward motion along the arc (angle decreases strictly every frame).
        out_angles = np.arctan2(cy - pts[:, 1], pts[:, 0] - cx)
        self.assertTrue((np.diff(out_angles) < 0).all())
        # Smooth overtaking lead peaks near mid-clip with > 40 px separation at 1344x768.
        sep_px = np.linalg.norm((pts - arc_xy) * np.array([1344.0, 768.0]), axis=1)
        self.assertGreater(float(sep_px.max()), 150.0)
        self.assertAlmostEqual(int(sep_px.argmax()), n // 2, delta=8)
        goal = verify_h3._along_track_goal(path)
        goal.require_path(path, frames=n, size=(1344, 768))

        # 2. Perspective-receding curved highway (strongly front-loaded deceleration):
        #    arc-length-consistent tau = s_norm + max_lead * sin(pi * s_norm) guarantees
        #    zero lagging frames AND a clean forward overtaking lead along the exact curve!
        u_lin = np.linspace(0.0, 1.0, n)
        recede_progress = 1.0 - (1.0 - u_lin) ** 2.5
        recede_angles = math.pi * (1.0 - recede_progress)
        recede_xy = np.stack(
            [
                cx + radius * np.cos(recede_angles),
                cy - radius * np.sin(recede_angles),
            ],
            axis=1,
        )
        recede_path = verify_h3._along_track_path(recede_xy)
        recede_pts = np.asarray([(x, y) for _, x, y in recede_path], dtype=np.float64)
        recede_radii = np.linalg.norm(recede_pts - np.array([cx, cy]), axis=1)
        self.assertLess(float(np.abs(recede_radii - radius).max()), 1e-3)
        # Angle decreases along forward travel: target angle MUST never lag behind observed angle,
        # and stays strictly ahead on every interior frame!
        recede_out_angles = np.arctan2(cy - recede_pts[:, 1], recede_pts[:, 0] - cx)
        self.assertTrue((recede_out_angles <= recede_angles + 1e-12).all())
        self.assertTrue((recede_out_angles[1:-1] < recede_angles[1:-1]).all())
        self.assertGreater(float((recede_angles - recede_out_angles).max()), 0.5)
        self.assertTrue((np.diff(recede_out_angles) < 0).all())
        recede_sep_px = np.linalg.norm(
            (recede_pts - recede_xy) * np.array([1344.0, 768.0]), axis=1
        )
        self.assertGreater(float(recede_sep_px.max()), 150.0)

        # 3. U-turn arc whose endpoints are close (< 0.05 apart) still builds a valid goal.
        # Shift into a horseshoe that leaves and returns near x=0.50, y=0.70.
        t_u = np.linspace(0.0, 1.0, 48)
        u_xy = np.stack(
            [
                0.50 + 0.015 * np.sin(math.pi * t_u) + 0.02 * t_u,
                0.70 - 0.35 * np.sin(math.pi * t_u),
            ],
            axis=1,
        )
        u_path = verify_h3._along_track_path(u_xy)
        u_goal = verify_h3._along_track_goal(u_path)
        u_goal.require_path(u_path, frames=48, size=(1344, 768))

        # 4. Fail-closed validation on invalid inputs.
        stationary = np.tile(np.array([[0.5, 0.5]]), (24, 1))
        with self.assertRaisesRegex(ValueError, "too little travel"):
            verify_h3._along_track_path(stationary)
        for bad_xy in (
            np.zeros((1, 2)),
            np.zeros((10, 3)),
            np.full((10, 2), np.nan),
        ):
            with self.assertRaises(ValueError):
                verify_h3._along_track_path(bad_xy)
        for bad_lead in (0.0, -0.1, 0.25, float("nan"), True):
            with self.assertRaises(ValueError):
                verify_h3._along_track_path(arc_xy, max_lead=bad_lead)

    def test_motion_check_uses_strength_1_five_anchors_and_rejects_mid_clip_spike(self):
        import json

        h, w = 256, 384
        n = 124
        frames = np.full((n, h, w, 3), 90, dtype=np.uint8)
        matte = np.zeros((n, h, w), dtype=np.float32)
        angles = np.linspace(math.pi, 0.0, n)
        for i, ang in enumerate(angles):
            cx = round((0.50 + 0.25 * math.cos(ang)) * w)
            cy = round((0.65 - 0.25 * math.sin(ang)) * h)
            matte[
                i, max(0, cy - 8) : min(h, cy + 8), max(0, cx - 8) : min(w, cx + 8)
            ] = 1.0

        sha = "c" * 64
        captured_redraws = []

        def run_case(offset_fn):
            tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
            folder = tmp / "object"
            folder.mkdir()
            scene = verify_h3.Scene(frames, subjects={"lead": matte}, device="cpu")
            lead = scene.find("lead")
            preview_existed_before_render = []

            def fake_render(**kwargs):
                preview_existed_before_render.append(
                    (folder / "review" / "preview.png").is_file()
                )
                redraw_arg = kwargs.get("redraw")
                captured_redraws.append(redraw_arg)
                metrics = {
                    "weights_before": sha,
                    "weights_after": sha,
                    "encoder": {"weights_before": sha, "weights_after": sha},
                    "events": [{"step": s} for s in range(16)],
                    "audio_source": "silent",
                }
                if redraw_arg is not None:
                    metrics["redraw"] = {
                        "prompt": redraw_arg.prompt,
                        "strength": redraw_arg.strength,
                        "shadow_halo": redraw_arg.shadow_halo,
                        "halo_strength": redraw_arg.halo_strength,
                    }
                    metrics["guided_cells"] = {
                        "editable": 1440,
                        "total": 14208,
                        "locked_unchanged": True,
                    }
                return SimpleNamespace(
                    frames=frames,
                    metrics=metrics,
                    save=lambda path: path / "video.mp4",
                )

            def fake_observe(*args, **kwargs):
                plan_data = json.loads((folder / "plan.json").read_text())
                planned_xy = np.asarray(
                    [(x, y) for _, x, y in plan_data["target"]], dtype=np.float64
                )
                observed = offset_fn(planned_xy)
                return {
                    "complete": True,
                    "observed": observed.tolist(),
                    "plan": {"passed": True},
                    "evaluation": {"passed": True, "reasons": [], "targets": []},
                }

            with (
                patch.object(scene, "render", side_effect=fake_render),
                patch.object(verify_h3, "observe_motion", side_effect=fake_observe),
                patch.object(
                    verify_h3,
                    "_probe_streams",
                    return_value={"probed": True, "has_audio": False},
                ),
            ):
                report = verify_h3._motion_check(
                    scene,
                    lead,
                    folder,
                    lambda: None,
                    lambda: None,
                    rebound=False,
                    path_mode="along-track",
                    contact=None,
                    steps=16,
                    prompt="clean highway",
                )
            plan_json = json.loads((folder / "plan.json").read_text())
            return report, plan_json, preview_existed_before_render

        # 1. Clean tracking on planned path passes, uses structure-preserving strength=0.65 + shadow_halo=1,
        #    records guided_cells & halo_strength telemetry, 5 dense anchors, and writes preview pre-render.
        rep_ok, plan_ok, pre_ok = run_case(lambda p: p.copy())
        self.assertTrue(rep_ok["checks_met"], msg=rep_ok)
        self.assertEqual(pre_ok, [True])
        self.assertEqual(captured_redraws[-1].strength, 0.65)
        self.assertEqual(captured_redraws[-1].shadow_halo, 1)
        self.assertEqual(captured_redraws[-1].halo_strength, 0.65)
        self.assertEqual(rep_ok["shadow_halo"], 1)
        self.assertEqual(rep_ok["halo_strength"], 0.65)
        self.assertEqual(
            rep_ok["guided_cells"],
            {"editable": 1440, "total": 14208, "locked_unchanged": True},
        )
        target_frames = [t["frame"] for t in plan_ok["goal"]["targets"]]
        self.assertEqual(target_frames, [0, n // 4, n // 2, (3 * n) // 4, n - 1])
        self.assertAlmostEqual(rep_ok["max_target_error_px"], 0.0, places=5)
        self.assertAlmostEqual(rep_ok["p95_target_error_px"], 0.0, places=5)
        self.assertAlmostEqual(rep_ok["mean_target_error_px"], 0.0, places=5)

        # 1b. Zero-step VAE isolation omits Redraw and stamps shadow_halo=0, guided_cells=None.
        tmp0 = Path(self.enterContext(tempfile.TemporaryDirectory()))
        folder0 = tmp0 / "object0"
        folder0.mkdir()
        scene0 = verify_h3.Scene(frames, subjects={"lead": matte}, device="cpu")
        with (
            patch.object(
                scene0,
                "render",
                return_value=SimpleNamespace(
                    metrics={
                        "encoder": {"weights_before": sha, "weights_after": sha},
                        "audio_source": "silent",
                    },
                    save=lambda path: path / "video.mp4",
                ),
            ),
            patch.object(
                verify_h3,
                "observe_motion",
                side_effect=lambda *a, **kw: {
                    "complete": True,
                    "observed": [
                        [x, y]
                        for _, x, y in json.loads((folder0 / "plan.json").read_text())[
                            "target"
                        ]
                    ],
                    "plan": {"passed": True},
                    "evaluation": {"passed": True, "reasons": [], "targets": []},
                },
            ),
            patch.object(
                verify_h3,
                "_probe_streams",
                return_value={"probed": True, "has_audio": False},
            ),
        ):
            rep0 = verify_h3._motion_check(
                scene0,
                scene0.find("lead"),
                folder0,
                lambda: None,
                lambda: None,
                rebound=False,
                path_mode="along-track",
                contact=None,
                steps=0,
                prompt="clean highway",
            )
        self.assertTrue(rep0["checks_met"], msg=rep0)
        self.assertEqual(rep0["shadow_halo"], 0)
        self.assertIsNone(rep0["halo_strength"])
        self.assertIsNone(rep0["guided_cells"])

        # 2. Single mid-clip spike (55 px at frame n // 8, off all 5 anchors!) fails dense max_target_error_px > 42.
        def spike_mid(planned):
            obs = planned.copy()
            obs[n // 8, 0] += 55.0 / w
            return obs

        rep_spike, _, _ = run_case(spike_mid)
        self.assertFalse(rep_spike["checks_met"])
        self.assertGreater(rep_spike["max_target_error_px"], 50.0)

        # 3. Uniform 32 px drift (passes 36 px anchors AND 42 px max) fails p95_target_error_px > 28!
        def drift_p95(planned):
            obs = planned.copy()
            obs[:, 0] += 32.0 / w
            return obs

        rep_p95, _, _ = run_case(drift_p95)
        self.assertFalse(rep_p95["checks_met"])
        self.assertLessEqual(rep_p95["max_target_error_px"], 42.0)
        self.assertGreater(rep_p95["p95_target_error_px"], 28.0)

        # 4. Unedited playback (observed == original xy) fails separation gate even at 384x256.
        orig_xy = np.stack(
            [0.50 + 0.25 * np.cos(angles), 0.65 - 0.25 * np.sin(angles)], axis=1
        )
        rep_noop, _, _ = run_case(lambda _planned: orig_xy.copy())
        self.assertFalse(rep_noop["checks_met"])
        self.assertLess(rep_noop["max_original_separation_px"], 5.0)

        # 5. Insufficient planned along-track separation fails fast PRE-GPU inside _plan_motion
        #    (e.g. total_arc=0.08 passes >= 0.05, but 0.22 * 0.08 * 384 = 6.7 px < 12.0 px min)!
        short_matte = np.zeros((n, h, w), dtype=np.float32)
        for i in range(n):
            cx = round((0.46 + 0.08 * i / (n - 1)) * w)
            cy = h // 2
            short_matte[i, cy - 8 : cy + 8, cx - 8 : cx + 8] = 1.0
        tmp_short = Path(self.enterContext(tempfile.TemporaryDirectory()))
        short_folder = tmp_short / "object"
        short_folder.mkdir()
        short_scene = verify_h3.Scene(
            frames, subjects={"lead": short_matte}, device="cpu"
        )
        with self.assertRaisesRegex(ValueError, "planned along-track separation"):
            verify_h3._motion_check(
                short_scene,
                short_scene.find("lead"),
                short_folder,
                lambda: (_ for _ in ()).throw(
                    AssertionError("must not load runtime on insufficient travel")
                ),
                lambda: (_ for _ in ()).throw(
                    AssertionError("must not load VAE on insufficient travel")
                ),
                rebound=False,
                path_mode="along-track",
                contact=None,
                steps=16,
                prompt="clean highway",
            )

    def test_appearance_check_rejects_halo_ring_and_255_clipping_and_passes_clean_grade(
        self,
    ):
        from PIL import Image

        h, w = 256, 384
        n = 124
        base_arr = np.full((h, w, 3), 80, dtype=np.uint8)
        base_arr[100:140, 170:210] = (60, 20, 20)
        frames = np.broadcast_to(base_arr[None], (n, h, w, 3)).copy()
        matte = np.zeros((n, h, w), dtype=np.float32)
        matte[:, 100:140, 170:210] = 1.0
        sha = "d" * 64

        def run_appearance(make_edited_frame):
            tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
            folder = tmp / "appearance"
            folder.mkdir()
            scene = verify_h3.Scene(frames, subjects={"lead": matte}, device="cpu")
            lead = scene.find("lead")
            baseline_imgs = [Image.fromarray(base_arr) for _ in range(n)]
            edited_imgs = [
                Image.fromarray(make_edited_frame(base_arr)) for _ in range(n)
            ]

            def fake_render(**kwargs):
                return SimpleNamespace(
                    metrics={
                        "encoder": {"weights_before": sha, "weights_after": sha},
                        "audio_source": "silent",
                        "grade": {"stage": "vae.encoder.conv_in.causal_features"},
                    },
                    save=lambda path: path / "video.mp4",
                )

            with (
                patch.object(verify_h3, "encode", return_value=None),
                patch.object(verify_h3, "decode", return_value=baseline_imgs),
                patch.object(scene, "render", side_effect=fake_render),
                patch.object(
                    verify_h3, "read_clip", return_value=(None, edited_imgs, {})
                ),
                patch.object(
                    verify_h3,
                    "_probe_streams",
                    return_value={"probed": True, "has_audio": False},
                ),
            ):
                return verify_h3._appearance_check(scene, lead, folder, vae=None)

        # 1. Clean feathered + roll-off grade passes all gates.
        def clean_grade(src):
            out = src.copy()
            out[100:140, 170:210] = (110, 45, 45)
            return out

        res_ok = run_appearance(clean_grade)
        self.assertTrue(res_ok["checks_met"], msg=res_ok)
        self.assertEqual(res_ok["clipped_255_before"], 0.0)
        self.assertEqual(res_ok["clipped_255_after"], 0.0)
        self.assertEqual(res_ok["clipped_255_delta"], 0.0)
        self.assertEqual(res_ok["boundary_ring_mae"], 0.0)

        # 2. Bright 4-px halo ring outside subject fails boundary_ring_mae even though overall outside_mae is tiny.
        def halo_grade(src):
            out = clean_grade(src)
            out[96:144, 166:214] = np.where(
                matte[0, 96:144, 166:214, None] < 0.5,
                115,
                out[96:144, 166:214],
            ).astype(np.uint8)
            return out

        res_halo = run_appearance(halo_grade)
        self.assertFalse(res_halo["checks_met"], msg=res_halo)
        self.assertLess(res_halo["outside_mae"], 2.0)
        self.assertGreater(res_halo["boundary_ring_mae"], 25.0)

        # 3. 255 highlight blowout on 25% of inside pixels fails clipped_255_delta > 0.10.
        def blowout_grade(src):
            out = clean_grade(src)
            out[100:110, 170:210] = 255
            return out

        res_clip = run_appearance(blowout_grade)
        self.assertFalse(res_clip["checks_met"], msg=res_clip)
        self.assertAlmostEqual(res_clip["clipped_255_delta"], 0.25, places=4)

    def test_preview_only_skips_vae_and_dit_writes_preview_grid_and_never_mutates_frames(
        self,
    ):
        import hashlib
        import json

        from PIL import Image

        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        h, w = 256, 384
        n = 124
        frames = _smooth_video(n, width=w, height=h)
        src_mp4 = _write_mp4(tmp / "clip.mp4", frames)
        out_dir = tmp / "preview_out"

        matte = np.zeros((n, h, w), dtype=np.float32)
        for i in range(n):
            cx = round((0.20 + 0.60 * i / (n - 1)) * w)
            cy = round((0.55 - 0.15 * math.sin(math.pi * i / (n - 1))) * h)
            matte[i, cy - 12 : cy + 12, cx - 12 : cx + 12] = 1.0

        def fake_tracker(clip, boxes, *, device):
            return matte.copy()

        # 1. Direct _write_preview_grid check: never mutates source frames, produces crisp 2x2 PNG with overlays.
        before_sha = hashlib.sha256(np.ascontiguousarray(frames)).hexdigest()
        direct_png = verify_h3._write_preview_grid(
            frames,
            tmp / "direct" / "preview.png",
            matte=matte,
            original_path=[(0.2 + 0.6 * i / (n - 1), 0.5) for i in range(n)],
            target_path=[(i / (n - 1), 0.2 + 0.6 * i / (n - 1), 0.4) for i in range(n)],
        )
        after_sha = hashlib.sha256(np.ascontiguousarray(frames)).hexdigest()
        self.assertEqual(before_sha, after_sha)
        self.assertTrue(direct_png.is_file())
        with Image.open(direct_png) as img:
            self.assertEqual(img.mode, "RGB")
            self.assertEqual(img.size, (w * 2, h * 2))
            # Verify overlay pixels differ from raw source frame 0 in top-left quadrant.
            top_left = np.asarray(img)[:h, :w]
            self.assertGreater(
                float(np.abs(top_left.astype(int) - frames[0]).mean()), 0.5
            )

        # 2. Full CLI --preview-only skips ALL VAE/DiT loading and writes review/preview.png + check.json + plan.json.
        with (
            patch.object(
                verify_h3.Runtime,
                "local",
                side_effect=AssertionError(
                    "must not load DiT runtime in --preview-only"
                ),
            ),
            patch.object(
                verify_h3.shot,
                "load_vae",
                side_effect=AssertionError("must not load VAE in --preview-only"),
            ),
            patch.object(
                verify_h3,
                "encode",
                side_effect=AssertionError("must not encode in --preview-only"),
            ),
            patch.object(
                verify_h3,
                "decode",
                side_effect=AssertionError("must not decode in --preview-only"),
            ),
            patch.object(
                verify_h3.Scene,
                "render",
                side_effect=AssertionError("must not render in --preview-only"),
            ),
        ):
            summary = verify_h3.main(
                [
                    "--source",
                    str(src_mp4),
                    "--box",
                    "0.15",
                    "0.45",
                    "0.25",
                    "0.65",
                    "--output",
                    str(out_dir),
                    "--only",
                    *verify_h3.MODULES,
                    "--preview-only",
                ],
                tracker=fake_tracker,
            )

        self.assertEqual(summary, {mod: "preview" for mod in verify_h3.MODULES})
        for mod in verify_h3.MODULES:
            mod_dir = out_dir / mod
            check = json.loads((mod_dir / "check.json").read_text())
            self.assertEqual(check["status"], "preview")
            self.assertEqual(check["preview_image"], "review/preview.png")
            self.assertTrue((mod_dir / "review" / "preview.png").is_file())
            self.assertFalse((mod_dir / "render").exists())
        obj_plan = json.loads((out_dir / "object" / "plan.json").read_text())
        self.assertEqual(obj_plan["path_mode"], "along-track")
        self.assertEqual(len(obj_plan["target"]), n)
        self.assertEqual(len(obj_plan["goal"]["targets"]), 5)
        mot_plan = json.loads((out_dir / "motion" / "plan.json").read_text())
        self.assertEqual(mot_plan["path_mode"], "rebound")
        self.assertEqual(len(mot_plan["target"]), n)
        self.assertTrue((out_dir / "camera" / "plan.json").is_file())

    def test_check_vacated_anomalies_passes_clean_asphalt_and_rejects_glare_plumes(
        self,
    ):
        import json

        from PIL import Image

        # 1. Default object prompt is scene-agnostic (no hardcoded vehicle/asphalt/lampposts).
        obj_prompt = verify_h3._DEFAULT_PROMPTS["object"].lower()
        self.assertIn("surface", obj_prompt)
        self.assertIn("shadow", obj_prompt)
        for forbidden in ("asphalt", "hatchback", "vehicle", "lampposts"):
            self.assertNotIn(forbidden, obj_prompt)

        # 1b. _dilate_mask_2d matches exact 2D square max-dilation bit-identically on random/border/empty masks.
        import torch
        import torch.nn.functional as F

        rng = np.random.default_rng(42)
        for rad in (0, 1, 16, 36):
            empty = np.zeros((64, 96), dtype=bool)
            self.assertFalse(verify_h3._dilate_mask_2d(empty, rad).any())
            pts = np.zeros((64, 96), dtype=bool)
            pts[0, 0] = pts[63, 95] = pts[20, 40] = True
            pts[rng.integers(0, 64, 5), rng.integers(0, 96, 5)] = True
            got = verify_h3._dilate_mask_2d(pts, rad)
            if rad == 0:
                expected = pts
            else:
                k = 2 * rad + 1
                expected = (
                    F.max_pool2d(
                        torch.from_numpy(pts.astype(np.float32))[None, None], k, 1, rad
                    )[0, 0]
                    > 0.5
                ).numpy()
            self.assertTrue(np.array_equal(got, expected), msg=f"radius={rad}")

        # 1c. Pre-validation rejects mismatched shape and non-finite frames EVEN on stationary frames!
        tiny_m = np.ones((2, 32, 32), dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "HWC RGB"):
            verify_h3._check_vacated_anomalies(
                np.zeros((2, 16, 16, 3), dtype=np.uint8),
                np.zeros((2, 32, 32, 3), dtype=np.uint8),
                tiny_m,
                tiny_m,
            )
        nan_frames = np.zeros((2, 32, 32, 3), dtype=np.float32)
        nan_frames[0, 0, 0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            verify_h3._check_vacated_anomalies(
                nan_frames,
                np.zeros((2, 32, 32, 3), dtype=np.uint8),
                tiny_m,
                tiny_m,
            )

        # 2. Sunlit cast-shadow lift PASSES: surrounding sunlit surface (bg_ring) at luma 160,
        #    dark cast shadow (luma 70) in the 36px outer ring lifted cleanly to match 160
        #    (delta=+90 > 70 and edit_luma=160 > 130, yet 160 <= bg_p90 + 40 = 200 -> 0 glare)!
        n, h, w = 24, 192, 256
        orig_matte = np.zeros((n, h, w), dtype=np.float32)
        moved_matte = np.zeros((n, h, w), dtype=np.float32)
        orig_matte[:, 64:88, 32:64] = 1.0
        # Frame 0 stationary; frames 1..23 moved far to the right.
        moved_matte[0] = orig_matte[0]
        moved_matte[1:, 64:88, 192:224] = 1.0

        src_frames = np.full((n, h, w, 3), 160, dtype=np.uint8)  # sunlit background
        src_frames[:, 64:88, 32:64] = 35  # dark original object body
        src_frames[:, 88:120, 32:64] = 70  # dark cast shadow 0..32 px below body

        clean_edit = src_frames.copy()
        clean_edit[1:, 64:88, 32:64] = 160  # sunlit surface inside orig body
        clean_edit[1:, 88:120, 32:64] = 160  # cast shadow cleanly lifted (+90) to bg!
        # Put a bright glare on stationary frame 0 (must be skipped because frame 0 did not move).
        clean_edit[0, 88:120, 32:64] = 250

        res_clean = verify_h3._check_vacated_anomalies(
            src_frames, clean_edit, orig_matte, moved_matte
        )
        self.assertTrue(res_clean["vacated_ok"], msg=res_clean)
        self.assertEqual(res_clean["vacated_glare_frames"], 0)
        self.assertEqual(res_clean["vacated_dark_frames"], 0)
        self.assertEqual(res_clean["vacated_glare_max_delta"], 0.0)
        self.assertEqual(res_clean["vacated_dark_max_delta"], 0.0)
        self.assertEqual(res_clean["vacated_moved_frames"], 23)

        # 3. True white glare plumes (edit_luma=235 > bg_p90+40=200, delta=+165) in the outer
        #    20..34 px band of the 36px halo FAIL closed once bad frames > max_bad_frames!
        #    For moved_frames=23: max_bad_frames = max(3, min(14, int(0.12*23))) = 3.
        glare_3 = clean_edit.copy()
        glare_3[1:4, 110:120, 36:46] = (
            235  # 100 px (>= min_px=16) on 3 frames -> passes
        )
        res_3 = verify_h3._check_vacated_anomalies(
            src_frames, glare_3, orig_matte, moved_matte
        )
        self.assertTrue(res_3["vacated_ok"], msg=res_3)
        self.assertEqual(res_3["vacated_glare_frames"], 3)
        self.assertGreaterEqual(res_3["vacated_glare_max_delta"], 160.0)

        glare_5 = clean_edit.copy()
        glare_5[1:6, 110:120, 36:46] = 235  # 100 px on 5 frames (> 3) -> fails!
        res_5 = verify_h3._check_vacated_anomalies(
            src_frames, glare_5, orig_matte, moved_matte
        )
        self.assertFalse(res_5["vacated_ok"], msg=res_5)
        self.assertEqual(res_5["vacated_glare_frames"], 5)
        self.assertGreaterEqual(res_5["vacated_glare_max_delta"], 160.0)

        # 3b. Spurious dark-blob hallucinations (orig=160 -> edit=15, delta=-145 < -70,
        #     edit_luma=15 < 50 & < bg_p10 - 35 = 125) ALSO fail closed!
        dark_5 = clean_edit.copy()
        dark_5[1:6, 36:46, 36:46] = 15  # 100 px black box above vacated object
        res_dark = verify_h3._check_vacated_anomalies(
            src_frames, dark_5, orig_matte, moved_matte
        )
        self.assertFalse(res_dark["vacated_ok"], msg=res_dark)
        self.assertEqual(res_dark["vacated_dark_frames"], 5)
        self.assertGreaterEqual(res_dark["vacated_dark_max_delta"], 140.0)

        # 4. End-to-end _motion_check:
        #    (a) steps=16 fails checks_met on synthetic vacated glare plumes even at 0.0 px error,
        #    (b) steps=16 fails closed when neither video.mp4 nor result.frames exists,
        #    (c) steps=0 records vacated_ok=False diagnostics while keeping checks_met=True!
        h_m, w_m, n_m = 256, 384, 124
        src_m = np.full((n_m, h_m, w_m, 3), 90, dtype=np.uint8)
        matte_m = np.zeros((n_m, h_m, w_m), dtype=np.float32)
        angles_m = np.linspace(math.pi, 0.0, n_m)
        for i, ang in enumerate(angles_m):
            cx = round((0.50 + 0.25 * math.cos(ang)) * w_m)
            cy = round((0.65 - 0.25 * math.sin(ang)) * h_m)
            matte_m[
                i, max(0, cy - 8) : min(h_m, cy + 8), max(0, cx - 8) : min(w_m, cx + 8)
            ] = 1.0

        glared_frames = src_m.copy()
        for i in range(40, 65):
            cx = round((0.50 + 0.25 * math.cos(angles_m[i])) * w_m)
            cy = round((0.65 - 0.25 * math.sin(angles_m[i])) * h_m)
            # Inject an 8x10 (80px) +130 white glare plume 10..18 px below the vacated matte!
            glared_frames[i, cy + 10 : cy + 18, cx - 5 : cx + 5] = 220

        pil_glared = [Image.fromarray(f) for f in glared_frames]
        sha = "e" * 64

        def run_motion_stub(folder_name, *, steps_arg, frames_attr):
            tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
            folder = tmp / folder_name
            folder.mkdir()
            scene_g = verify_h3.Scene(src_m, subjects={"lead": matte_m}, device="cpu")
            metrics = {
                "encoder": {"weights_before": sha, "weights_after": sha},
                "audio_source": "silent",
            }
            if steps_arg > 0:
                metrics.update(
                    weights_before=sha,
                    weights_after=sha,
                    events=[{"step": s} for s in range(steps_arg)],
                    redraw={
                        "strength": 0.65,
                        "shadow_halo": 1,
                        "halo_strength": 0.65,
                    },
                    guided_cells={"editable": 1440, "total": 14208},
                )
            stub = SimpleNamespace(
                metrics=metrics, save=lambda path: path / "video.mp4"
            )
            if frames_attr is not None:
                stub.frames = frames_attr
            with (
                patch.object(scene_g, "render", return_value=stub),
                patch.object(
                    verify_h3,
                    "observe_motion",
                    side_effect=lambda *a, **kw: {
                        "complete": True,
                        "observed": [
                            [x, y]
                            for _, x, y in json.loads(
                                (folder / "plan.json").read_text()
                            )["target"]
                        ],
                        "plan": {"passed": True},
                        "evaluation": {"passed": True, "reasons": [], "targets": []},
                    },
                ),
                patch.object(
                    verify_h3,
                    "_probe_streams",
                    return_value={"probed": True, "has_audio": False},
                ),
            ):
                return verify_h3._motion_check(
                    scene_g,
                    scene_g.find("lead"),
                    folder,
                    lambda: None,
                    lambda: None,
                    rebound=False,
                    path_mode="along-track",
                    contact=None,
                    steps=steps_arg,
                    prompt=verify_h3._DEFAULT_PROMPTS["object"],
                )

        rep_glare = run_motion_stub(
            "object_glare", steps_arg=16, frames_attr=pil_glared
        )
        self.assertFalse(rep_glare["vacated_ok"], msg=rep_glare)
        self.assertGreaterEqual(rep_glare["vacated_glare_frames"], 15)
        self.assertGreaterEqual(rep_glare["vacated_glare_max_delta"], 120.0)
        self.assertFalse(rep_glare["checks_met"])

        rep_missing = run_motion_stub("object_missing", steps_arg=16, frames_attr=None)
        self.assertFalse(rep_missing["vacated_ok"], msg=rep_missing)
        self.assertFalse(rep_missing["checks_met"])

        rep_zero = run_motion_stub("object_zero", steps_arg=0, frames_attr=pil_glared)
        self.assertFalse(rep_zero["vacated_ok"], msg=rep_zero)
        self.assertTrue(rep_zero["checks_met"], msg=rep_zero)


if __name__ == "__main__":
    unittest.main()
