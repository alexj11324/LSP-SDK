"""Deterministic unit tests for mask-leak guards and model-agnostic lsp.quality gates."""

from __future__ import annotations

import json
import math
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import imageio_ffmpeg
import numpy as np
import torch
from PIL import Image

import lsp
from lsp import MODELS, Capability, Request, Runtime
from lsp.analysis import Track, analyze, detect_mask_leaks
from lsp.contracts import H3_MAX_FRAMES
from lsp.control import Redraw
from lsp.quality import (
    assess_audio_seams,
    assess_media,
    classify_quality_tier,
    is_sha256_hex,
    probe_streams,
    strobe_amplitude,
    verify_runtime_integrity,
)
from lsp.runtime import Result
from lsp.semantic import Appearance
from lsp.shot import _move_object, _tracked


def _write_mp4(
    dest: Path,
    frames: np.ndarray,
    *,
    fps: int = 24,
    audio_pcm: np.ndarray | None = None,
    sample_rate: int = 32000,
) -> Path:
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
            "-shortest",
            str(dest),
        ]
        subprocess.run(cmd, input=raw_video, check=True)
    finally:
        wav_path.unlink(missing_ok=True)
    return dest


def _moving_square_masks(
    frames: int,
    h: int,
    w: int,
    *,
    sizes: list[int],
    centers: list[tuple[int, int] | None],
) -> np.ndarray:
    matte = np.zeros((frames, h, w), dtype=np.float32)
    for t, (s, center) in enumerate(zip(sizes, centers, strict=True)):
        if s <= 0 or center is None:
            continue
        cx, cy = center
        r0 = s // 2
        r1 = s - r0
        y0, y1 = max(0, cy - r0), min(h, cy + r1)
        x0, x1 = max(0, cx - r0), min(w, cx + r1)
        matte[t, y0:y1, x0:x1] = 1.0
    return matte


def _smooth_video(frames: int = 24, h: int = 256, w: int = 384) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    out = np.empty((frames, h, w, 3), dtype=np.uint8)
    for t in range(frames):
        shift = t * 2.5
        r = 60 + 110 * (0.5 + 0.5 * np.sin((xx + shift) / 45.0))
        g = 55 + 105 * (0.5 + 0.5 * np.cos((yy + shift * 0.5) / 40.0))
        b = 70 + 90 * (0.5 + 0.5 * np.sin((xx + yy - shift) / 55.0))
        out[t] = np.stack([r, g, b], axis=-1).clip(0, 255).astype(np.uint8)
    return out


class MaskLeakGuardTests(unittest.TestCase):
    def test_detect_mask_leaks_allows_smooth_perspective_growth_rapid_approach_and_recession(
        self,
    ):
        t = 124
        h, w = 256, 384
        # Smooth 4x area growth over 124 frames.
        grow_sides = [round(20 * (2.0 ** (i / (t - 1)))) for i in range(t)]
        centers = [(60 + int(i * 1.5), 128) for i in range(t)]
        grow_matte = _moving_square_masks(t, h, w, sizes=grow_sides, centers=centers)
        frames = np.zeros((t, h, w, 3), dtype=np.uint8)
        track = Track("approach", grow_matte, frames, False, "cpu")
        self.assertEqual(track.leaked, ())
        self.assertFalse(track.diagnostics["leak_detected"])
        self.assertEqual(track.trusted, ((0, t),))

        # Smooth rapid approach: 2x side (4x area) in 1 second (24 frames, ~+6%/frame).
        rapid_t = 48
        rapid_sides = [round(20 * (2.0 ** (min(i, 24) / 24.0))) for i in range(rapid_t)]
        rapid_centers = [(60 + i * 4, 128) for i in range(rapid_t)]
        rapid_matte = _moving_square_masks(
            rapid_t, h, w, sizes=rapid_sides, centers=rapid_centers
        )
        rapid_track = Track("rapid", rapid_matte, frames[:rapid_t], False, "cpu")
        self.assertEqual(rapid_track.leaked, ())
        self.assertFalse(rapid_track.diagnostics["leak_detected"])

        # Smooth 4x area recession (like highway car driving away).
        shrink_sides = list(reversed(grow_sides))
        shrink_matte = _moving_square_masks(
            t, h, w, sizes=shrink_sides, centers=centers
        )
        shrink_track = Track("recede", shrink_matte, frames, False, "cpu")
        self.assertEqual(shrink_track.leaked, ())
        self.assertFalse(shrink_track.diagnostics["leak_detected"])

    def test_detect_mask_leaks_handles_partial_occlusion_and_full_gap_reappearance(
        self,
    ):
        h, w = 256, 384
        # Brief partial occlusion: 40x40 -> 22x22 for 15 frames -> 40x40.
        sides = [40] * 20 + [22] * 15 + [40] * 20
        centers = [(192, 128)] * len(sides)
        matte = _moving_square_masks(len(sides), h, w, sizes=sides, centers=centers)
        frames = np.zeros((len(sides), h, w, 3), dtype=np.uint8)
        track = Track("partial_occ", matte, frames, False, "cpu")
        self.assertEqual(track.leaked, ())
        self.assertEqual(track.trusted, ((0, len(sides)),))

        # Full None gap across a pillar, reappearing shifted across the frame at normal size.
        gap_sides = [40] * 20 + [0] * 12 + [40] * 20
        gap_centers = [(80, 128)] * 20 + [None] * 12 + [(280, 128)] * 20
        gap_matte = _moving_square_masks(
            len(gap_sides), h, w, sizes=gap_sides, centers=gap_centers
        )
        gap_track = Track("gap_occ", gap_matte, frames[: len(gap_sides)], False, "cpu")
        self.assertEqual(gap_track.leaked, ())
        self.assertEqual(gap_track.trusted, ((0, 20), (32, 52)))

        # Full None gap followed by an exploded canopy leak MUST still be caught.
        gap_leak_sides = [40] * 20 + [0] * 12 + [110] * 20
        gap_leak_matte = _moving_square_masks(
            len(gap_leak_sides), h, w, sizes=gap_leak_sides, centers=gap_centers
        )
        gap_leak_track = Track(
            "gap_leak", gap_leak_matte, frames[: len(gap_leak_sides)], False, "cpu"
        )
        self.assertEqual(gap_leak_track.leaked, ((32, 52),))

    def test_detect_mask_leaks_catches_small_object_and_occlusion_decay_leaks(self):
        h, w = 256, 384
        # Small object (6x6 = 36 px < 64) exploding to 100x100.
        small_sides = [6] * 20 + [100] * 20
        small_centers = [(192, 128)] * 40
        small_matte = _moving_square_masks(
            40, h, w, sizes=small_sides, centers=small_centers
        )
        frames = np.zeros((40, h, w, 3), dtype=np.uint8)
        small_track = Track("small_leak", small_matte, frames, False, "cpu")
        self.assertTrue(small_track.diagnostics["leak_detected"])
        self.assertEqual(small_track.leaked, ((20, 40),))
        self.assertEqual(small_track.trusted, ((0, 20),))

        # Occlusion decay (40x40 -> 6x6 -> 120x120) must be caught even below min_baseline_pixels.
        decay_sides = [40] * 20 + [6] * 25 + [120] * 20
        decay_centers = [(192, 128)] * len(decay_sides)
        decay_matte = _moving_square_masks(
            len(decay_sides), h, w, sizes=decay_sides, centers=decay_centers
        )
        decay_frames = np.zeros((len(decay_sides), h, w, 3), dtype=np.uint8)
        decay_track = Track("decay_leak", decay_matte, decay_frames, False, "cpu")
        self.assertTrue(decay_track.diagnostics["leak_detected"])
        self.assertEqual(decay_track.leaked, ((45, 65),))

    def test_detect_mask_leaks_catches_abrupt_sam2_canopy_bleed(self):
        # Mirrors the exact real train failure: steady ~32x32 (~1024 px) on f0..103,
        # then exploding up to ~120x120 (~14,400 px) on f104..123.
        t = 124
        h, w = 256, 384
        sides = [32] * 104 + [60, 40, 64, 42, 44, 66, 80, 96, 110, 120] + [124] * 10
        centers = [(180, 120)] * 104 + [(140, 130)] * 20
        matte = _moving_square_masks(t, h, w, sizes=sides, centers=centers)

        diag = detect_mask_leaks(
            matte,
            [(c[0] / w, c[1] / h) for c in centers],
            bindings=({"start": 0, "stop": t, "frame": 0, "source": "box"},),
        )
        self.assertTrue(diag["leak_detected"])
        self.assertIn(104, diag["leaked_frames"])
        for leaked_f in range(109, 124):
            self.assertIn(leaked_f, diag["leaked_frames"])
        self.assertGreater(diag["max_area_ratio"], 10.0)
        self.assertEqual(diag["trusted_intervals"][0], (0, 104))

    def test_detect_mask_leaks_bindings_fallback_bool_anchor_clamping_and_cut_split(
        self,
    ):
        t = 40
        h, w = 128, 128
        sides = [24] * 20 + [80] * 20
        centers = [(64, 64)] * t
        matte = _moving_square_masks(t, h, w, sizes=sides, centers=centers)
        norm_centers = [(64 / w, 64 / h)] * t

        # Bindings without start/stop must fall back to full clip instead of skipping.
        diag = detect_mask_leaks(matte, norm_centers, bindings=[{"source": "box"}])
        self.assertTrue(diag["leak_detected"])
        self.assertEqual(diag["leaked_intervals"], ((20, 40),))

        # Bool anchor (True == 1) must be ignored in favor of first visible frame (0).
        diag_bool = detect_mask_leaks(
            matte,
            norm_centers,
            bindings=[{"start": 0, "stop": t, "frame": True}],
        )
        self.assertTrue(diag_bool["leak_detected"])

        # Track.leaked_in must clamp negative indices without Python wrap-around.
        frames = np.zeros((t, h, w, 3), dtype=np.uint8)
        track = Track(
            "clamped", matte, frames, False, "cpu", bindings=[{"source": "box"}]
        )
        self.assertEqual(track.leaked_in(-5, 10), ())
        self.assertEqual(track.leaked_in(-10, -2), ())
        self.assertEqual(track.leaked_in(-5, 25), ((20, 25),))
        self.assertEqual(track.leaked_in(25, 100), ((25, 40),))

        # Track.tracker_sourced_in distinguishes tracker vs manually rebound intervals.
        mixed_track = Track(
            "mixed",
            matte,
            frames,
            False,
            "cpu",
            bindings=[
                {"shot": 0, "start": 0, "stop": 20, "source": "box", "tracker": "sam2"},
                {
                    "shot": 0,
                    "start": 20,
                    "stop": t,
                    "source": "mask",
                    "tracker": None,
                },
            ],
        )
        self.assertTrue(mixed_track.tracker_sourced)
        self.assertTrue(mixed_track.tracker_sourced_in(0, 20))
        self.assertFalse(mixed_track.tracker_sourced_in(20, t))
        self.assertTrue(mixed_track.tracker_sourced_in(15, 25))

        # Trusted intervals must split at hard scene cuts.
        clean_matte = _moving_square_masks(t, h, w, sizes=[24] * t, centers=centers)
        cut_diag = detect_mask_leaks(
            clean_matte,
            norm_centers,
            bindings=[
                {"shot": 0, "start": 0, "stop": 18, "frame": 0, "source": "box"},
                {"shot": 1, "start": 18, "stop": t, "frame": 18, "source": "box"},
            ],
        )
        self.assertEqual(cut_diag["trusted_intervals"], ((0, 18), (18, 40)))

    def test_during_trusted_respects_scene_cuts_and_caps_at_h3_max_frames(self):
        # Multi-shot clip with a hard cut at frame 50 (bright white -> dark black).
        t = 124
        h, w = 256, 384
        frames = np.zeros((t, h, w, 3), dtype=np.uint8)
        frames[:50] = 240
        frames[50:] = 10
        matte = _moving_square_masks(t, h, w, sizes=[32] * t, centers=[(192, 128)] * t)
        scene = lsp.analyze(frames, subjects={"lead": matte}, device="cpu")
        self.assertEqual(scene.analysis.cuts, (50,))
        lead = scene.find("lead")
        self.assertEqual(lead.track.trusted, ((0, 50), (50, 124)))
        lead.during_trusted()
        self.assertEqual((lead.first, lead.stop), (50, 124))
        # Must plan cleanly without hitting "split the object edit at the scene cut"!
        lead.move([(0.0, 0.5, 0.5), (1.0, 0.6, 0.5)])
        self.assertIn("lead", scene.plan())

        # 400-frame clip must cap during_trusted() at H3_MAX_FRAMES (345) cleanly.
        long_t = 400
        long_frames = np.zeros((long_t, 64, 64, 3), dtype=np.uint8)
        long_matte = _moving_square_masks(
            long_t, 64, 64, sizes=[16] * long_t, centers=[(32, 32)] * long_t
        )
        long_scene = lsp.analyze(
            long_frames, subjects={"lead": long_matte}, device="cpu"
        )
        long_lead = long_scene.find("lead").during_trusted()
        self.assertEqual((long_lead.first, long_lead.stop), (0, H3_MAX_FRAMES))

    def test_scene_fails_closed_on_leaked_tracker_mask_across_all_surfaces_before_render(
        self,
    ):
        t = 124
        h, w = 256, 384
        frames = _smooth_video(t, h, w)
        sides = [32] * 104 + [110] * 20
        centers = [(160, 128)] * 104 + [(120, 128)] * 20
        leaked_matte = _moving_square_masks(t, h, w, sizes=sides, centers=centers)

        def fake_tracker(clip, boxes, *, device):
            return leaked_matte.copy()

        scene = lsp.analyze(
            frames,
            subjects={"lead": (144, 112, 176, 144)},
            tracker=fake_tracker,
            device="cpu",
        )
        lead = scene.find("lead")
        self.assertTrue(lead.track.tracker_sourced)
        self.assertTrue(lead.track.tracker_sourced_in(0, t))
        self.assertEqual(lead.track.leaked, ((104, 124),))
        self.assertEqual(lead.track.trusted, ((0, 104),))
        self.assertTrue(lead.track.describe()["leak_detected"])

        stem = torch.nn.Conv3d(3, 2, 3, bias=False)
        with patch("lsp.control._render") as render_mock:
            # Fail closed on grade dict & pair-iterable grade before _render().
            with self.assertRaisesRegex(ValueError, "leaked tracking masks"):
                scene.compile(stem, grade={"mask": lead, "exposure": 1.0})
            with self.assertRaisesRegex(ValueError, "leaked tracking masks"):
                scene.render(grade={"mask": lead, "exposure": 1.0})
            with self.assertRaisesRegex(ValueError, "leaked tracking masks"):
                scene.render(grade=[("exposure", 1.0), ("mask", lead)])
            # Invalid non-iterable grade raises TypeError cleanly (not AttributeError).
            with self.assertRaises(TypeError):
                scene.render(grade=123)
            # Fail closed on Redraw(mask=lead).
            with self.assertRaisesRegex(ValueError, "leaked tracking masks"):
                scene.render(redraw=Redraw("bright roof", mask=lead, steps=16))
            # Fail closed on Appearance region mask & protect mask before _render().
            app_region = Appearance("a bright car", steps=16).region(
                "bright", mask=lead
            )
            with self.assertRaisesRegex(ValueError, "leaked tracking masks"):
                scene.render(appearance=app_region)
            app_protect = (
                Appearance("a bright car", steps=16).region("bright").protect(lead)
            )
            with self.assertRaisesRegex(ValueError, "leaked tracking masks"):
                scene.render(appearance=app_protect)
            render_mock.assert_not_called()

        # Fail closed on lock_identity()-only subject (no mode) in plan() and render() before _render().
        locked_scene = lsp.analyze(
            frames,
            subjects={"lead": (144, 112, 176, 144)},
            tracker=fake_tracker,
            device="cpu",
        )
        locked_scene.find("lead").lock_identity()
        with patch("lsp.control._render") as render_mock:
            with self.assertRaisesRegex(ValueError, "leaked tracking masks"):
                locked_scene.plan()
            with self.assertRaisesRegex(ValueError, "leaked tracking masks"):
                locked_scene.render(grade={"exposure": 0.5})
            render_mock.assert_not_called()

        # Fail closed on object move overlapping leaked frames.
        lead.move([(0.0, 0.4, 0.5), (1.0, 0.6, 0.5)])
        with self.assertRaisesRegex(ValueError, "leaked tracking masks"):
            scene.plan()

        # Explicit opt-in succeeds and records allow_leaked_mask=True in layer metadata.
        plans = scene.plan(allow_leaked_mask=True)
        self.assertIn("lead", plans)
        opted_layers = scene.compile(stem, allow_leaked_mask=True)
        self.assertTrue(opted_layers.report().get("allow_leaked_mask"))

        # Pair-iterable grade succeeds cleanly once trimmed via during_trusted().
        scene2 = lsp.analyze(
            frames,
            subjects={"lead": (144, 112, 176, 144)},
            tracker=fake_tracker,
            device="cpu",
        )
        lead2 = scene2.find("lead").during_trusted()
        self.assertEqual((lead2.first, lead2.stop), (0, 104))
        layers = scene2.compile(stem, grade=[("exposure", 1.0), ("mask", lead2)])
        self.assertTrue(layers.active)
        self.assertNotIn("allow_leaked_mask", layers.report())
        lead2.move([(0.0, 0.4, 0.5), (1.0, 0.6, 0.5)])
        self.assertIn("lead", scene2.plan())

    def test_shot_move_object_and_tracked_fail_closed_on_leaked_masks(self):
        h3 = MODELS["minimax-h3"]
        frames = [Image.new("RGB", (384, 256), "black") for _ in range(124)]
        sides = [28] * 100 + [120] * 24
        centers = [(192, 128)] * 100 + [(140, 128)] * 24
        leaked = _moving_square_masks(124, 256, 384, sizes=sides, centers=centers)
        depth = np.ones_like(leaked)

        examples = Path(__file__).resolve().parents[1] / "examples"
        move_cap = Capability.load(examples / "move-object")
        move_inputs = json.loads((examples / "move-object" / "inputs.json").read_text())
        move_inputs = move_inputs | {
            "resolution": "384x256",
            "goal": None,
            "path": [[0, 0.2, 0.2], [1, 0.6, 0.2]],
        }
        move_req = Request.model_validate_json(
            json.dumps(
                {
                    "capability": move_cap.model_copy(
                        update={
                            "steps": 0,
                            "program": move_cap.program.model_copy(
                                update={"repair": None}
                            ),
                        }
                    ).model_dump(mode="json"),
                    "inputs": move_inputs,
                    "seed": 1,
                    "max_inference_steps": 0,
                }
            )
        )
        rt = Runtime.local(h3.id, h3.revision)
        with (
            patch("lsp.shot.track_group", return_value=leaked.copy()),
            patch("lsp.shot._acquire_vae") as vae_mock,
            self.assertRaisesRegex(ValueError, "mask leaked"),
        ):
            _move_object(rt, move_req, frames)
        vae_mock.assert_not_called()

        reframe_cap = Capability.load(examples / "reframe")
        reframe_inputs = json.loads((examples / "reframe" / "inputs.json").read_text())
        reframe_inputs = reframe_inputs | {"resolution": "384x256"}
        reframe_req = Request.model_validate_json(
            json.dumps(
                {
                    "capability": reframe_cap.model_dump(mode="json"),
                    "inputs": reframe_inputs,
                    "seed": 1,
                    "max_inference_steps": 0,
                }
            )
        )
        with (
            patch("lsp.shot.analyze", return_value=(leaked.copy(), depth)),
            patch("lsp.shot._acquire_vae") as vae_mock,
            self.assertRaisesRegex(ValueError, "mask leaked"),
        ):
            _tracked(rt, reframe_req, None, frames, torch.zeros(124, 2), False)
        vae_mock.assert_not_called()

    def test_analyze_tracks_anchor_backward_from_mid_shot_prompt(self):
        t = 40
        h, w = 128, 128
        frames = np.zeros((t, h, w, 3), dtype=np.uint8)
        sides = [76] * 5 + [24] * 35
        centers = [(64, 64)] * t
        matte = _moving_square_masks(t, h, w, sizes=sides, centers=centers)
        analysis = analyze(
            frames,
            subjects={"obj": [(20, 52, 52, 76, 76)]},
            tracker=lambda clip, boxes, *, device: matte.copy(),
            device="cpu",
        )
        track = analysis.find("obj")
        self.assertEqual(track.leaked, ((0, 5),))
        self.assertEqual(track.trusted, ((5, 40),))


class QualityModuleTests(unittest.TestCase):
    def test_assess_audio_seams_catches_hard_cliff_pure_spectral_and_handles_edge_cases(
        self,
    ):
        sr = 32000
        dur = 4.0
        n = int(sr * dur)
        t = np.arange(n, dtype=np.float32) / sr

        # Smooth continuous stereo signal across seam at 2.0s.
        smooth = np.stack(
            [0.2 * np.sin(2 * math.pi * 440 * t), 0.2 * np.sin(2 * math.pi * 550 * t)],
            axis=1,
        )
        ok = assess_audio_seams(smooth, sample_rate=sr, seam_times_s=[2.0])
        self.assertTrue(ok["passed"])
        self.assertEqual(len(ok["seams"]), 1)
        self.assertLess(ok["seams"][0]["rms_jump_db"], 1.0)

        # NumPy array seam_times_s (multi-element and [0.0]) handled cleanly.
        ok_np = assess_audio_seams(
            smooth, sample_rate=sr, seam_times_s=np.array([1.0, 2.0])
        )
        self.assertTrue(ok_np["passed"])
        self.assertEqual(len(ok_np["seams"]), 2)
        zero_np = assess_audio_seams(
            smooth, sample_rate=sr, seam_times_s=np.array([0.0])
        )
        self.assertFalse(zero_np["passed"])
        self.assertEqual(len(zero_np["seams"]), 1)

        # Hard mid-phrase cut at 2.0s: loud voice-band tone drops 18 dB into low rumble.
        cliff = np.empty_like(smooth)
        mid = n // 2
        cliff[:mid, 0] = 0.35 * np.sin(2 * math.pi * 900 * t[:mid])
        cliff[:mid, 1] = 0.35 * np.sin(2 * math.pi * 1100 * t[:mid])
        cliff[mid:, 0] = 0.04 * np.sin(2 * math.pi * 90 * t[mid:])
        cliff[mid:, 1] = 0.04 * np.sin(2 * math.pi * 110 * t[mid:])
        bad = assess_audio_seams(cliff, sample_rate=sr, seam_times_s=[2.0])
        self.assertFalse(bad["passed"])
        self.assertGreater(bad["seams"][0]["rms_jump_db"], 15.0)
        self.assertTrue(any("discontinuity" in r for r in bad["reasons"]))

        # Pure equal-loudness spectral cliff: 200 Hz -> 8000 Hz at identical amplitude.
        spec_cliff = np.empty_like(smooth)
        spec_cliff[:mid, :] = 0.2 * np.sin(2 * math.pi * 200 * t[:mid])[:, None]
        spec_cliff[mid:, :] = 0.2 * np.sin(2 * math.pi * 8000 * t[mid:])[:, None]
        spec_bad = assess_audio_seams(spec_cliff, sample_rate=sr, seam_times_s=[2.0])
        self.assertFalse(spec_bad["passed"])
        self.assertLess(spec_bad["seams"][0]["rms_jump_db"], 0.5)
        self.assertGreater(spec_bad["seams"][0]["spectral_jump"], 1.3)

        # Silence (0.0) -> inaudible -100 dBFS noise (1e-5) must NOT false-trigger.
        quiet = np.zeros_like(smooth)
        quiet[mid:, :] = 1e-5 * np.sin(2 * math.pi * 500 * t[mid:])[:, None]
        quiet_ok = assess_audio_seams(quiet, sample_rate=sr, seam_times_s=[2.0])
        self.assertTrue(quiet_ok["passed"])
        self.assertEqual(quiet_ok["seams"][0]["rms_jump_db"], 0.0)

        # Non-finite PCM (NaN and Inf) fails closed immediately with ZERO NaN emitted.
        for bad_val in (float("nan"), float("inf")):
            corrupted = smooth.copy()
            corrupted[10, 0] = bad_val
            res = assess_audio_seams(corrupted, sample_rate=sr, seam_times_s=[2.0])
            self.assertFalse(res["passed"])
            self.assertEqual(res["seams"], [])
            self.assertIn("non-finite audio PCM samples", res["reasons"])
            json.dumps(res, allow_nan=False)

        # Zero-channel (N, 0) and invalid parameter types raise ValueError.
        with self.assertRaises(ValueError):
            assess_audio_seams(np.zeros((1000, 0), dtype=np.float32), sample_rate=sr)
        for bad_kwargs in (
            {"sample_rate": True},
            {"sample_rate": 0},
            {"sample_rate": sr, "window_s": True},
            {"sample_rate": sr, "max_rms_jump_db": False},
            {"sample_rate": sr, "max_spectral_jump": float("nan")},
            {"sample_rate": sr, "seam_times_s": [True]},
            {"sample_rate": sr, "seam_times_s": [-0.5]},
            {"sample_rate": sr, "seam_times_s": [float("nan")]},
        ):
            with self.assertRaises(ValueError):
                assess_audio_seams(smooth, **bad_kwargs)

    def test_assess_media_checks_audio_seams_fps_and_strict_args_end_to_end(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        frames = _smooth_video(48)  # 2.0s @ 24fps
        sr = 32000
        n = 2 * sr
        t = np.arange(n, dtype=np.float32) / sr
        mid = n // 2
        cliff = np.zeros((2, n), dtype=np.float32)
        cliff[:, :mid] = 0.35 * np.sin(2 * math.pi * 880 * t[:mid])
        cliff[:, mid:] = 0.03 * np.sin(2 * math.pi * 100 * t[mid:])
        mp4 = _write_mp4(tmp / "spliced.mp4", frames, audio_pcm=cliff, sample_rate=sr)

        probed = probe_streams(mp4)
        self.assertTrue(probed["has_audio"])
        report = assess_media(
            mp4,
            expected_frames=48,
            expected_size=(384, 256),
            expect_audio=True,
            seam_times_s=[1.0],
        )
        self.assertFalse(report["passed"])
        self.assertFalse(report["audio"]["passed"])
        self.assertEqual(len(report["audio"]["seams"]), 1)
        self.assertFalse(report["audio"]["seams"][0]["passed"])

        # FPS mismatch rejected (30 fps clip checked against expected fps=24).
        mp4_30 = _write_mp4(tmp / "fps30.mp4", frames, fps=30)
        fps_report = assess_media(
            mp4_30,
            expected_frames=48,
            expected_size=(384, 256),
            expect_audio=False,
            fps=24,
        )
        self.assertFalse(fps_report["passed"])
        self.assertTrue(any("fps mismatch" in r for r in fps_report["reasons"]))

        # Early-failure schema consistency (missing video stream and size mismatch).
        with patch(
            "lsp.quality.probe_streams",
            return_value={
                "probed": True,
                "has_audio": False,
                "audio": None,
                "video": None,
            },
        ):
            missing_vid = assess_media(
                mp4,
                expected_frames=48,
                expected_size=(384, 256),
                expect_audio=False,
            )
        self.assertFalse(missing_vid["passed"])
        for key in ("passed", "reasons", "streams", "video", "audio"):
            self.assertIn(key, missing_vid)

        size_mismatch = assess_media(
            mp4,
            expected_frames=48,
            expected_size=(1344, 768),
            expect_audio=False,
        )
        self.assertFalse(size_mismatch["passed"])
        self.assertTrue(size_mismatch["video"].get("decode_skipped"))
        for key in ("passed", "reasons", "streams", "video", "audio"):
            self.assertIn(key, size_mismatch)

        # Parameter validation: invalid fps, seam_times_s with expect_audio=False, bool args.
        for bad_kwargs in (
            {
                "expected_frames": 48,
                "expected_size": (384, 256),
                "expect_audio": False,
                "fps": 0,
            },
            {
                "expected_frames": 48,
                "expected_size": (384, 256),
                "expect_audio": False,
                "fps": float("nan"),
            },
            {
                "expected_frames": 48,
                "expected_size": (384, 256),
                "expect_audio": False,
                "seam_times_s": [1.0],
            },
            {
                "expected_frames": True,
                "expected_size": (384, 256),
                "expect_audio": False,
            },
            {
                "expected_frames": 48,
                "expected_size": (True, 256),
                "expect_audio": False,
            },
            {
                "expected_frames": 48,
                "expected_size": (384, 256),
                "expect_audio": 1,
            },
        ):
            with self.assertRaises(ValueError):
                assess_media(mp4, **bad_kwargs)

    def test_classify_quality_tier_fails_closed_by_default_and_validates_types(self):
        # Fail-closed defaults: omitting pass booleans MUST NOT return acceptance!
        default_tier = classify_quality_tier(steps=16, size=(1344, 768))
        self.assertEqual(default_tier["tier"], "smoke")
        self.assertFalse(default_tier["acceptance_ready"])

        # Explicit full pass required for acceptance.
        ok_kwargs = {
            "steps": 16,
            "size": (1344, 768),
            "quality_passed": True,
            "integrity_passed": True,
            "checks_met": True,
            "weights_source_verified": True,
        }
        self.assertEqual(classify_quality_tier(**ok_kwargs)["tier"], "acceptance")
        self.assertTrue(classify_quality_tier(**ok_kwargs)["acceptance_ready"])

        for override in (
            {"steps": 0},
            {"steps": 8},
            {"size": (384, 256)},
            {"quality_passed": False},
            {"integrity_passed": False},
            {"checks_met": False},
            {"weights_source_verified": False},
        ):
            tier = classify_quality_tier(**(ok_kwargs | override))
            self.assertEqual(tier["tier"], "smoke")
            self.assertFalse(tier["acceptance_ready"])
            self.assertTrue(tier["reasons"])

        sub_tier = classify_quality_tier(**(ok_kwargs | {"size": (384, 256)}))
        self.assertTrue(any("non-native resolution" in r for r in sub_tier["reasons"]))

        # Invalid types / NaN rejected.
        for bad_override in (
            {"steps": float("nan")},
            {"steps": -1},
            {"steps": True},
            {"min_acceptance_steps": 0},
            {"quality_passed": 1},
            {"integrity_passed": "yes"},
            {"checks_met": None},
            {"weights_source_verified": 1},
            {"size": (1344, True)},
            {"size": (1344,)},
        ):
            with self.assertRaises(ValueError):
                classify_quality_tier(**(ok_kwargs | bad_override))

    def test_strobe_and_runtime_integrity_helpers(self):
        self.assertTrue(is_sha256_hex("a" * 64))
        self.assertFalse(is_sha256_hex("A" * 64))
        linear = np.linspace(0, 100, 10)
        self.assertEqual(float(strobe_amplitude(linear).max()), 0.0)
        # uint8 input must not underflow wrap-around!
        uint8_ramp = np.array([10, 20, 30, 40, 50], dtype=np.uint8)
        self.assertEqual(float(strobe_amplitude(uint8_ramp).max()), 0.0)

        h = "b" * 64
        res = SimpleNamespace(
            metrics={
                "weights_before": h,
                "weights_after": h,
                "encoder": {"weights_before": h, "weights_after": h},
                "events": [{"step": i} for i in range(16)],
            }
        )
        self.assertTrue(verify_runtime_integrity(res, steps=16)["passed"])

        # steps > 0 MUST require top-level denoiser weights even when encoder digests exist!
        missing_denoiser = SimpleNamespace(
            metrics={
                "encoder": {"weights_before": h, "weights_after": h},
                "events": [{"step": i} for i in range(16)],
            }
        )
        self.assertFalse(verify_runtime_integrity(missing_denoiser, steps=16)["passed"])

        # Empty encoder dict MUST fail closed (steps == 0 and steps > 0).
        empty_enc_zero = SimpleNamespace(metrics={"encoder": {}})
        self.assertFalse(verify_runtime_integrity(empty_enc_zero, steps=0)["passed"])
        empty_enc_steps = SimpleNamespace(
            metrics={
                "weights_before": h,
                "weights_after": h,
                "encoder": {},
                "events": [{"step": i} for i in range(16)],
            }
        )
        self.assertFalse(verify_runtime_integrity(empty_enc_steps, steps=16)["passed"])

        # Fake event entries like [None] * 16 or bool step MUST fail closed.
        none_events = SimpleNamespace(
            metrics={
                "weights_before": h,
                "weights_after": h,
                "events": [None] * 16,
            }
        )
        self.assertFalse(verify_runtime_integrity(none_events, steps=16)["passed"])
        bool_step_events = SimpleNamespace(
            metrics={
                "weights_before": h,
                "weights_after": h,
                "events": [{"step": True}] * 16,
            }
        )
        self.assertFalse(verify_runtime_integrity(bool_step_events, steps=16)["passed"])

        # Legacy RGB pixel-edit markers MUST fail closed.
        for marker in ({"sample_stage": "rgb"}, {"rgb_seam_width": 4}):
            marked = SimpleNamespace(
                metrics={"encoder": {"weights_before": h, "weights_after": h}, **marker}
            )
            self.assertFalse(verify_runtime_integrity(marked, steps=0)["passed"])

        # Mutated decoded frames caught via Result._verify_output().
        img = Image.new("RGB", (8, 8), (10, 20, 30))
        real_res = Result(
            [img],
            {"encoder": {"weights_before": h, "weights_after": h}},
            MODELS["minimax-h3"].revision,
        )
        self.assertTrue(verify_runtime_integrity(real_res, steps=0)["passed"])
        real_res.frames[0] = Image.new("RGB", (8, 8), (200, 200, 200))
        self.assertFalse(verify_runtime_integrity(real_res, steps=0)["passed"])

        # Missing metrics keeps consistent schema.
        missing_metrics = verify_runtime_integrity(SimpleNamespace(), steps=4)
        self.assertFalse(missing_metrics["passed"])
        self.assertIn("event_count", missing_metrics)
        self.assertEqual(missing_metrics["expected_steps"], 4)

        # Invalid steps (< 0 or bool) raise ValueError.
        with self.assertRaises(ValueError):
            verify_runtime_integrity(res, steps=-1)
        with self.assertRaises(ValueError):
            verify_runtime_integrity(res, steps=True)


if __name__ == "__main__":
    unittest.main()
