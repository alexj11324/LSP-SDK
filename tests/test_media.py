"""Offline read-only tests for film media probing, framing, HDR mapping, timebases, and reference planning."""

from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import imageio_ffmpeg
import numpy as np
import torch
from PIL import Image

from lsp.media import (
    HDR_POLICIES,
    REFERENCE_ROLES,
    FramingTransform,
    ReferenceSlot,
    TimeMapping,
    VideoStreamInfo,
    _parse_header_output,
    hdr_ffmpeg_filter,
    ingest_clip,
    plan_references,
    probe_media,
)
from lsp.ops import frame_end

HARBOR_CLIP = Path(__file__).resolve().parents[1] / "docs" / "assets" / "harbor.mp4"


def _run_ffmpeg(*args: str) -> None:
    exe = imageio_ffmpeg.get_ffmpeg_exe()
    run = subprocess.run(
        [exe, "-nostdin", "-hide_banner", "-loglevel", "error", "-y", *args],
        capture_output=True,
        text=True,
        check=False,
    )
    if run.returncode != 0:
        raise RuntimeError(f"fixture ffmpeg failed: {run.stderr.strip()}")


def _make_cinema_mkv(
    dest: Path,
    *,
    width: int = 640,
    height: int = 290,
    duration: float = 6.0,
) -> Path:
    """Create a 24000/1001 cinema MKV (exact 3840:1740 ratio) with 5.1 E-AC-3 audio and SRT subtitles."""
    srt = dest.with_suffix(".srt")
    srt.write_text(
        "1\n00:00:00,500 --> 00:00:02,000\nCinema dialogue line.\n",
        encoding="utf-8",
    )
    _run_ffmpeg(
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=size={width}x{height}:rate=24000/1001:duration={duration}",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=440:sample_rate=48000:duration={duration},aformat=channel_layouts=5.1",
        "-i",
        str(srt),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-map",
        "2:s:0",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "eac3",
        "-ac",
        "6",
        "-c:s",
        "srt",
        "-metadata:s:a:0",
        "language=eng",
        "-metadata:s:a:0",
        "title=Surround 5.1",
        "-metadata:s:s:0",
        "language=chi",
        "-metadata:s:s:0",
        "title=Chinese Subs",
        str(dest),
    )
    return dest


def _make_hdr_mp4(
    dest: Path, *, transfer: str = "smpte2084", duration: float = 0.5
) -> Path:
    _run_ffmpeg(
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=size=320x180:rate=24:duration={duration}",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p10le",
        "-x264-params",
        f"colorprim=bt2020:transfer={transfer}:colormatrix=bt2020nc",
        "-color_primaries",
        "bt2020",
        "-color_trc",
        transfer,
        "-colorspace",
        "bt2020nc",
        "-color_range",
        "tv",
        str(dest),
    )
    return dest


def _make_vfr_mp4(dest: Path) -> Path:
    seg1 = dest.parent / "vfr_seg1.mp4"
    seg2 = dest.parent / "vfr_seg2.mp4"
    concat_list = dest.parent / "vfr_list.txt"
    _run_ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=160x120:rate=15:duration=1.0",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-video_track_timescale",
        "15360",
        str(seg1),
    )
    _run_ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=160x120:rate=30:duration=1.0",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-video_track_timescale",
        "15360",
        str(seg2),
    )
    concat_list.write_text(f"file '{seg1}'\nfile '{seg2}'\n", encoding="utf-8")
    _run_ffmpeg(
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(concat_list),
        "-c",
        "copy",
        str(dest),
    )
    return dest


def _make_box_marker_mp4(
    dest: Path,
    *,
    width: int,
    height: int,
    box_norm: tuple[float, float, float, float],
    frames: int = 8,
    fps: int = 24,
) -> Path:
    """Create a lossless RGB-encoded MP4 with a pure white box on a black background."""
    img = np.zeros((height, width, 3), dtype=np.uint8)
    x0 = round(box_norm[0] * width)
    y0 = round(box_norm[1] * height)
    x1 = round(box_norm[2] * width)
    y1 = round(box_norm[3] * height)
    img[y0:y1, x0:x1] = 255
    raw = np.broadcast_to(img[None], (frames, height, width, 3)).tobytes()
    exe = imageio_ffmpeg.get_ffmpeg_exe()
    run = subprocess.run(
        [
            exe,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(fps),
            "-i",
            "pipe:0",
            "-c:v",
            "libx264rgb",
            "-crf",
            "0",
            str(dest),
        ],
        input=raw,
        capture_output=True,
        check=False,
    )
    if run.returncode != 0:
        raise RuntimeError(
            f"marker fixture failed: {run.stderr.decode(errors='replace')}"
        )
    return dest


class ProbeMediaTests(unittest.TestCase):
    def test_rejects_nonlocal_and_invalid_paths(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        bogus = root / "not_media.txt"
        bogus.write_text("hello world", encoding="utf-8")

        for bad in (
            "https://example.invalid/film.mp4",
            "file:///tmp/film.mp4",
            "//server/share/film.mp4",
            "\\\\server\\share\\film.mp4",
            root,
            root / "missing.mp4",
        ):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "local"):
                probe_media(bad)

        with self.assertRaises(ValueError):
            probe_media(bogus)

    def test_probes_existing_harbor_clip_read_only(self):
        before = hashlib.sha256(HARBOR_CLIP.read_bytes()).hexdigest()
        probe = probe_media(HARBOR_CLIP, sha256=True)
        self.assertEqual(probe.sha256, before)
        self.assertIsNotNone(probe.video)
        assert probe.video is not None
        self.assertEqual((probe.video.width, probe.video.height), (1344, 768))
        self.assertEqual(probe.video.sar, Fraction(1, 1))
        self.assertEqual(probe.video.dar, Fraction(7, 4))
        self.assertEqual(probe.video.avg_fps, Fraction(24, 1))
        self.assertEqual(probe.video.r_fps, Fraction(24, 1))
        self.assertFalse(probe.video.is_hdr)
        self.assertFalse(probe.video.vfr_detected)
        self.assertEqual(probe.video.rotation, 0)
        self.assertEqual(probe.audio_streams, ())
        self.assertEqual(probe.subtitle_streams, ())
        self.assertEqual(hashlib.sha256(HARBOR_CLIP.read_bytes()).hexdigest(), before)
        probe_dict = probe.to_dict()
        self.assertEqual(probe.path, HARBOR_CLIP.resolve())
        self.assertNotIn("path", probe_dict)
        self.assertEqual(probe_dict["source_name"], HARBOR_CLIP.name)
        self.assertNotIn(str(HARBOR_CLIP.parent), json.dumps(probe_dict))

    def test_rejects_playlist_headers_before_ffmpeg_and_blocked_demuxers(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        hls_playlist = root / "evil.m3u8"
        hls_playlist.write_text(
            f"#EXTM3U\n#EXT-X-VERSION:3\n#EXT-X-TARGETDURATION:10\n#EXTINF:5.0,\n{HARBOR_CLIP}\n#EXT-X-ENDLIST\n",
            encoding="utf-8",
        )
        hls_bom = root / "disguised_bom.mp4"
        hls_bom.write_bytes(
            b"\xef\xbb\xbf  \n#EXTM3U\n#EXTINF:1.0,\n"
            + str(HARBOR_CLIP).encode()
            + b"\n"
        )
        hls_comment = root / "disguised_comment.mp4"
        hls_comment.write_text(
            f"# crafted comment\n#EXTM3U\n#EXTINF:1.0,\n{HARBOR_CLIP}\n",
            encoding="utf-8",
        )
        concat_script = root / "disguised_concat.mp4"
        concat_script.write_text(
            f"ffconcat version 1.0\nfile '{HARBOR_CLIP}'\n",
            encoding="utf-8",
        )
        sdp_script = root / "disguised_sdp.mp4"
        sdp_script.write_text(
            "v=0\no=- 0 0 IN IP4 127.0.0.1\ns=Test\nc=IN IP4 127.0.0.1\nm=video 5000 RTP/AVP 96\n",
            encoding="utf-8",
        )

        # Must reject crafted playlist/script headers BEFORE spawning FFmpeg.
        with patch(
            "lsp.media._run_ffmpeg_info",
            side_effect=AssertionError(
                "FFmpeg should not be spawned for playlist/script headers"
            ),
        ):
            for bad_file in (
                hls_playlist,
                hls_bom,
                hls_comment,
                concat_script,
                sdp_script,
            ):
                with self.subTest(bad_file=bad_file.name):
                    with self.assertRaisesRegex(ValueError, "playlist|script"):
                        probe_media(bad_file)
                    with self.assertRaisesRegex(ValueError, "playlist|script"):
                        ingest_clip(bad_file, frames=4)

        # Also reject all forbidden demuxers reported by FFmpeg even without leading text headers.
        dummy_bin = root / "opaque.bin"
        dummy_bin.write_bytes(b"\x00\x01\x02\x03binary-header")
        for demuxer in ("hls", "concat", "sdp", "tty", "hls,applehttp"):
            fake_stderr = (
                f"Input #0, {demuxer}, from '{dummy_bin}':\n"
                "  Duration: 00:00:01.00, start: 0.000000, bitrate: 100 kb/s\n"
                "  Stream #0:0: Video: h264, yuv420p, 320x240, 24 fps, 24 tbr, 1000 tbn\n"
            ).encode()
            fake_run = subprocess.CompletedProcess(
                args=["ffmpeg"], returncode=1, stdout=b"", stderr=fake_stderr
            )
            with (
                self.subTest(demuxer=demuxer),
                patch("lsp.media._run_ffmpeg_info", return_value=fake_run),
                self.assertRaisesRegex(ValueError, "demuxer"),
            ):
                probe_media(dummy_bin)
            with (
                self.subTest(demuxer=f"ingest:{demuxer}"),
                patch("lsp.media._run_ffmpeg_info", return_value=fake_run),
                self.assertRaisesRegex(ValueError, "demuxer"),
            ):
                ingest_clip(dummy_bin, frames=4)

    def test_probes_cinema_mkv_24000_1001_5_1_and_subtitles(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        mkv = _make_cinema_mkv(root / "cinema.mkv", duration=1.5)
        probe = probe_media(mkv, sha256=True)
        assert probe.video is not None
        self.assertEqual((probe.video.width, probe.video.height), (640, 290))
        self.assertEqual(probe.video.dar, Fraction(3840, 1740))
        self.assertEqual(probe.video.avg_fps, Fraction(24000, 1001))
        self.assertEqual(probe.video.r_fps, Fraction(24000, 1001))
        self.assertEqual(probe.video.timebase, Fraction(1, 1000))
        # 1 ms Matroska ticks produce 41/42 ms alternating intervals — must NOT trigger VFR.
        self.assertFalse(probe.video.vfr_detected)
        self.assertFalse(probe.video.is_hdr)

        self.assertEqual(len(probe.audio_streams), 1)
        audio = probe.audio_streams[0]
        self.assertEqual(audio.index, 0)
        self.assertEqual(audio.codec, "eac3")
        self.assertEqual(audio.sample_rate, 48000)
        self.assertEqual(audio.channels, 6)
        self.assertIn("5.1", audio.channel_layout)
        self.assertEqual(audio.language, "eng")
        self.assertEqual(audio.title, "Surround 5.1")

        self.assertEqual(len(probe.subtitle_streams), 1)
        sub = probe.subtitle_streams[0]
        self.assertEqual(sub.index, 0)
        self.assertEqual(sub.codec, "subrip")
        self.assertEqual(sub.timebase, Fraction(1, 1000))
        self.assertEqual(sub.language, "chi")
        self.assertEqual(sub.title, "Chinese Subs")

    def test_probes_hdr_rotation_anamorphic_and_vfr(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))

        pq = _make_hdr_mp4(root / "pq.mp4", transfer="smpte2084")
        p_pq = probe_media(pq)
        assert p_pq.video is not None
        self.assertTrue(p_pq.video.is_hdr)
        self.assertEqual(p_pq.video.color_transfer, "smpte2084")
        self.assertEqual(p_pq.video.color_primaries, "bt2020")
        self.assertEqual(p_pq.video.color_space, "bt2020nc")

        hlg = _make_hdr_mp4(root / "hlg.mp4", transfer="arib-std-b67")
        p_hlg = probe_media(hlg)
        assert p_hlg.video is not None
        self.assertTrue(p_hlg.video.is_hdr)
        self.assertEqual(p_hlg.video.color_transfer, "arib-std-b67")

        rot = root / "rot90.mp4"
        _run_ffmpeg("-display_rotation", "90", "-i", str(pq), "-c", "copy", str(rot))
        p_rot = probe_media(rot)
        assert p_rot.video is not None
        self.assertEqual(p_rot.video.rotation, 90)
        self.assertEqual(
            (p_rot.video.coded_width, p_rot.video.coded_height), (320, 180)
        )
        self.assertEqual((p_rot.video.width, p_rot.video.height), (180, 320))

        ana = root / "anamorphic.mp4"
        _run_ffmpeg(
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=320x240:rate=24:duration=0.25,setsar=4/3",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(ana),
        )
        p_ana = probe_media(ana)
        assert p_ana.video is not None
        self.assertEqual(p_ana.video.sar, Fraction(4, 3))
        self.assertEqual(p_ana.video.dar, Fraction(16, 9))

        vfr = _make_vfr_mp4(root / "vfr.mp4")
        p_vfr = probe_media(vfr)
        assert p_vfr.video is not None
        self.assertTrue(p_vfr.video.vfr_detected)

    def test_probes_audio_only_file_and_ingest_rejects_missing_video(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        wav = root / "tone.wav"
        _run_ffmpeg(
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=0.5,aformat=channel_layouts=stereo",
            str(wav),
        )
        probe = probe_media(wav)
        self.assertIsNone(probe.video)
        self.assertEqual(len(probe.audio_streams), 1)
        self.assertEqual(probe.audio_streams[0].channels, 2)
        self.assertEqual(probe.audio_streams[0].sample_rate, 48000)
        with self.assertRaisesRegex(ValueError, "no video stream"):
            ingest_clip(wav, frames=4)


class FramingTransformTests(unittest.TestCase):
    LOCAL_BOX_A = (0.427, 0.500, 0.467, 0.568)
    LOCAL_BOX_B = (0.675, 0.300, 0.733, 0.400)

    def test_cinema_3840x1740_to_1344x768_letterbox_and_crop_round_trip(self):
        lb = FramingTransform.build((3840, 1740), (1344, 768), fit="letterbox")
        self.assertEqual(lb.crop_px, (0, 0, 3840, 1740))
        self.assertEqual(lb.scaled_size, (1344, 609))
        self.assertEqual(lb.pad_px, (0, 79, 0, 80))
        self.assertAlmostEqual(lb.scale, 0.35, places=12)
        self.assertEqual(lb.content_box_norm, (0.0, 79 / 768, 1.0, 688 / 768))
        self.assertIn("scale=1344:609", lb.ffmpeg_filter())
        self.assertIn("pad=1344:768:0:79:color=black", lb.ffmpeg_filter())

        crop = FramingTransform.build((3840, 1740), (1344, 768), fit="crop")
        self.assertEqual(crop.crop_px, (397, 0, 3045, 1740))
        self.assertEqual(crop.pad_px, (0, 0, 0, 0))
        self.assertEqual(crop.content_box_norm, (0.0, 0.0, 1.0, 1.0))
        self.assertIn("crop=3045:1740:397:0", crop.ffmpeg_filter())
        self.assertIn("scale=1344:768", crop.ffmpeg_filter())

        shifted = FramingTransform.crop_around(
            (3840, 1740), (1344, 768), center=(0.70, 0.35), zoom=1.0
        )
        self.assertEqual(shifted.pad_px, (0, 0, 0, 0))
        self.assertEqual(shifted.crop_px[2], 3045)
        self.assertEqual(shifted.crop_px[3], 1740)

        for transform in (lb, crop, shifted):
            for box in (self.LOCAL_BOX_A, self.LOCAL_BOX_B):
                canvas_box = transform.source_to_canvas_box(box, clip=False)
                restored = transform.canvas_to_source_box(canvas_box, clip=False)
                for a, b in zip(box, restored, strict=True):
                    self.assertAlmostEqual(a, b, places=12)
                cx, cy = transform.source_to_canvas_point((box[0], box[1]))
                sx, sy = transform.canvas_to_source_point((cx, cy))
                self.assertAlmostEqual(sx, box[0], places=12)
                self.assertAlmostEqual(sy, box[1], places=12)

    def test_forbids_silent_stretching_and_invalid_crop_boxes(self):
        with self.assertRaisesRegex(ValueError, "stretch"):
            FramingTransform.build((3840, 1740), (1344, 768), fit="stretch")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            FramingTransform.build(
                (3840, 1740),
                (1344, 768),
                fit="letterbox",
                crop_box=(0.1, 0.0, 0.9, 1.0),
            )
        with self.assertRaisesRegex(ValueError, "stretch"):
            FramingTransform.build(
                (3840, 1740),
                (1344, 768),
                fit="crop",
                crop_box=(0.0, 0.0, 0.5, 1.0),
            )
        with self.assertRaises(ValueError):
            FramingTransform.build(
                (3840, 1740), (1344, 768), fit="letterbox", pad_color="black,evil=1"
            )

        # Box completely outside centered crop fails closed when clip=True.
        crop = FramingTransform.build((3840, 1740), (1344, 768), fit="crop")
        with self.assertRaisesRegex(ValueError, "outside"):
            crop.source_to_canvas_box((0.0, 0.2, 0.05, 0.8), clip=True)
        unclipped = crop.source_to_canvas_box((0.0, 0.2, 0.05, 0.8), clip=False)
        self.assertLess(unclipped[2], 0.0)

        # Small H3 canvas & non-square SAR work without distortion.
        small = FramingTransform.build(
            (320, 240), (384, 256), fit="letterbox", sar=Fraction(4, 3)
        )
        self.assertEqual(small.scaled_size, (384, 216))
        self.assertEqual(small.pad_px, (0, 20, 0, 20))

    def test_ffmpeg_filter_matches_coordinate_math_to_pixel_precision(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for label, box in (("box_a", self.LOCAL_BOX_A), ("box_b", self.LOCAL_BOX_B)):
            mp4 = _make_box_marker_mp4(
                root / f"marker_{label}.mp4",
                width=640,
                height=290,
                box_norm=box,
                frames=4,
                fps=24,
            )
            for fit in ("letterbox", "crop"):
                with self.subTest(label=label, fit=fit):
                    clip = ingest_clip(
                        mp4,
                        frames=4,
                        target_fps=24,
                        size=(1344, 768),
                        fit=fit,
                        rate_policy="exact",
                        audio_track=None,
                    )
                    frame = clip.frames[0]
                    mask = frame.mean(axis=2) > 128
                    ys, xs = np.nonzero(mask)
                    self.assertGreater(len(xs), 0)
                    obs_canvas_box = (
                        xs.min() / 1344.0,
                        ys.min() / 768.0,
                        (xs.max() + 1) / 1344.0,
                        (ys.max() + 1) / 768.0,
                    )
                    expected_canvas_box = clip.framing.source_to_canvas_box(box)
                    for obs, exp in zip(
                        obs_canvas_box, expected_canvas_box, strict=True
                    ):
                        # Source is 640x290 (1/6 of 3840x1740), so 1 source px = ~2.5 canvas px.
                        self.assertAlmostEqual(obs, exp, delta=0.004)
                    mapped_back = clip.framing.canvas_to_source_box(obs_canvas_box)
                    for obs, orig in zip(mapped_back, box, strict=True):
                        self.assertAlmostEqual(obs, orig, delta=0.004)

    def test_rotated_and_anamorphic_ingest_preserve_aspect_without_distortion(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        base = root / "base.mp4"
        _run_ffmpeg(
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=320x180:rate=24:duration=0.25",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(base),
        )
        rot = root / "rot90.mp4"
        _run_ffmpeg("-display_rotation", "90", "-i", str(base), "-c", "copy", str(rot))
        rot_clip = ingest_clip(
            rot,
            frames=4,
            target_fps=24,
            size=(384, 256),
            fit="letterbox",
            audio_track=None,
        )
        self.assertEqual(rot_clip.framing.source_size, (180, 320))
        self.assertEqual(rot_clip.framing.scaled_size, (144, 256))
        self.assertEqual(rot_clip.framing.pad_px, (120, 0, 120, 0))
        self.assertEqual(rot_clip.frames.shape, (4, 256, 384, 3))

        ana = root / "ana.mp4"
        _run_ffmpeg(
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=320x240:rate=24:duration=0.25,setsar=4/3",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(ana),
        )
        ana_clip = ingest_clip(
            ana,
            frames=4,
            target_fps=24,
            size=(384, 256),
            fit="letterbox",
            audio_track=None,
        )
        self.assertEqual(ana_clip.framing.sar, Fraction(4, 3))
        self.assertEqual(ana_clip.framing.scaled_size, (384, 216))
        self.assertEqual(ana_clip.framing.pad_px, (0, 20, 0, 20))


class HDRIngestTests(unittest.TestCase):
    def test_hdr_pq_fails_closed_without_policy_and_succeeds_with_all_explicit_policies(
        self,
    ):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        pq = _make_hdr_mp4(root / "pq.mp4", transfer="smpte2084", duration=0.5)

        with self.assertRaisesRegex(ValueError, "HDR"):
            ingest_clip(pq, frames=4, target_fps=24, size=(384, 256), hdr=None)

        with self.assertRaisesRegex(ValueError, "unsupported hdr policy"):
            ingest_clip(pq, frames=4, target_fps=24, size=(384, 256), hdr="auto_clip")

        for policy in HDR_POLICIES:
            with self.subTest(policy=policy):
                clip = ingest_clip(
                    pq,
                    frames=4,
                    target_fps=24,
                    size=(384, 256),
                    hdr=policy,
                    rate_policy="exact",
                    audio_track=None,
                )
                self.assertEqual(clip.frames.shape, (4, 256, 384, 3))
                self.assertEqual(clip.frames.dtype, np.uint8)
                self.assertFalse(clip.frames.flags.writeable)
                self.assertTrue(clip.provenance["hdr"]["is_hdr"])
                self.assertTrue(clip.provenance["hdr"]["applied"])
                self.assertEqual(clip.provenance["hdr"]["policy"], policy)
                self.assertIn("zscale", clip.provenance["hdr"]["filter_chain"])
                json.dumps(clip.provenance)

    def test_hdr_hlg_fails_closed_and_tonemaps(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        hlg = _make_hdr_mp4(root / "hlg.mp4", transfer="arib-std-b67", duration=0.5)
        with self.assertRaisesRegex(ValueError, "HDR"):
            ingest_clip(hlg, frames=4, target_fps=24, size=(384, 256), hdr=None)
        clip = ingest_clip(
            hlg,
            frames=4,
            target_fps=24,
            size=(384, 256),
            hdr="tonemap_hable",
            rate_policy="exact",
            audio_track=None,
        )
        self.assertEqual(clip.frames.shape, (4, 256, 384, 3))
        self.assertEqual(clip.provenance["hdr"]["input_transfer_used"], "arib-std-b67")

    def test_bt2020_wide_gamut_without_transfer_fails_closed_and_maps_explicitly(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        bt2020 = root / "bt2020_only.mp4"
        _run_ffmpeg(
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=320x180:rate=24:duration=0.25",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p10le",
            "-colorspace",
            "bt2020nc",
            str(bt2020),
        )
        probe = probe_media(bt2020)
        assert probe.video is not None
        self.assertTrue(probe.video.is_hdr)
        with self.assertRaisesRegex(ValueError, "HDR"):
            ingest_clip(bt2020, frames=4, target_fps=24, size=(384, 256), hdr=None)
        clip = ingest_clip(
            bt2020,
            frames=4,
            target_fps=24,
            size=(384, 256),
            hdr="tonemap_hable",
            audio_track=None,
        )
        self.assertEqual(clip.frames.shape, (4, 256, 384, 3))
        self.assertTrue(clip.provenance["hdr"]["applied"])

    def _make_video_info(self, **overrides) -> VideoStreamInfo:
        base = {
            "index": 0,
            "stream_index": 0,
            "codec": "hevc",
            "width": 320,
            "height": 180,
            "coded_width": 320,
            "coded_height": 180,
            "sar": Fraction(1, 1),
            "dar": Fraction(16, 9),
            "avg_fps": Fraction(24, 1),
            "r_fps": Fraction(24, 1),
            "timebase": Fraction(1, 1000),
            "duration": 1.0,
            "pix_fmt": "yuv420p10le",
            "color_primaries": "bt2020",
            "color_transfer": "smpte2084",
            "color_space": "bt2020nc",
            "color_range": "tv",
            "is_hdr": True,
            "rotation": 0,
            "vfr_detected": False,
            "start_time": 0.0,
            "has_dolby_vision": False,
            "dolby_vision_profile": None,
        }
        base.update(overrides)
        return VideoStreamInfo(**base)

    def test_hdr_color_token_validation_rejects_unsafe_tokens(self):
        for field, bad_val in (
            ("color_primaries", "bt2020:evil=1"),
            ("color_transfer", "smpte2084,movie=/etc/passwd"),
            ("color_space", "bt2020nc;inject"),
            ("color_primaries", "bt2020 space"),
            ("color_transfer", "smpte2084'quote"),
        ):
            with self.subTest(field=field, bad_val=bad_val):
                video = self._make_video_info(**{field: bad_val})
                with self.assertRaisesRegex(ValueError, "unsafe"):
                    hdr_ffmpeg_filter(video, "tonemap_hable")

        # Valid tokens containing hyphens/underscores pass cleanly.
        valid_hlg = self._make_video_info(
            color_primaries="bt2020",
            color_transfer="arib-std-b67",
            color_space="bt2020nc",
        )
        chain, info = hdr_ffmpeg_filter(valid_hlg, "tonemap_hable")
        self.assertIsNotNone(chain)
        assert chain is not None
        self.assertIn(
            "setparams=color_primaries=bt2020:color_trc=arib-std-b67:colorspace=bt2020nc",
            chain,
        )
        self.assertTrue(info["applied"])

    def test_dolby_vision_profile_5_fails_closed_while_profile_8_1_and_hlg_allowed(
        self,
    ):
        # Parse realistic FFmpeg DOVI side data for Profile 5, Profile 8.1, and non-DoVi metadata title.
        dovi_p5_stderr = (
            "Input #0, mov,mp4,m4a,3gp,3g2,mj2, from 'p5.mp4':\n"
            "  Duration: 00:00:02.00, start: 0.000000, bitrate: 1000 kb/s\n"
            "  Stream #0:0(und): Video: hevc (Main 10) (dvh1 / 0x31687664), yuv420p10le(tv), 320x180, 24 fps, 24 tbr, 24000 tbn\n"
            "    Side data:\n"
            "      DOVI configuration record: version: 1.0, profile: 5, level: 6, rpu flag: 1, el flag: 0, bl flag: 1, compatibility id: 0\n"
        )
        parsed_p5 = _parse_header_output(dovi_p5_stderr)
        self.assertTrue(parsed_p5["streams"][0]["has_dolby_vision"])
        self.assertEqual(parsed_p5["streams"][0]["dolby_vision_profile"], 5)

        dovi_p81_stderr = (
            "Input #0, matroska,webm, from 'p81.mkv':\n"
            "  Duration: 00:00:02.00, start: 0.000000, bitrate: 1000 kb/s\n"
            "  Stream #0:0: Video: hevc (Main 10), yuv420p10le(tv, bt2020nc/bt2020/smpte2084), 320x180, 24 fps, 24 tbr, 1000 tbn\n"
            "    Side data:\n"
            "      DOVI configuration record: version: 1.0, profile: 8, level: 6, rpu flag: 1, el flag: 0, bl flag: 1, compatibility id: 1\n"
        )
        parsed_p81 = _parse_header_output(dovi_p81_stderr)
        self.assertTrue(parsed_p81["streams"][0]["has_dolby_vision"])
        self.assertEqual(parsed_p81["streams"][0]["dolby_vision_profile"], 8)

        # Ordinary SDR clip with "Dolby Vision" only in a title metadata tag must NOT trigger DoVi detection.
        sdr_title_stderr = (
            "Input #0, matroska,webm, from 'sdr.mkv':\n"
            "  Duration: 00:00:02.00, start: 0.000000, bitrate: 1000 kb/s\n"
            "  Stream #0:0: Video: h264, yuv420p(tv, bt709), 320x180, 24 fps, 24 tbr, 1000 tbn\n"
            "    Metadata:\n"
            "      title           : Test clip about Dolby Vision\n"
        )
        parsed_sdr = _parse_header_output(sdr_title_stderr)
        self.assertFalse(parsed_sdr["streams"][0]["has_dolby_vision"])
        self.assertIsNone(parsed_sdr["streams"][0]["dolby_vision_profile"])

        # Profile 5 fails closed under BOTH hdr=None and explicit hdr policies.
        p5_video = self._make_video_info(
            color_primaries="unknown",
            color_transfer="unknown",
            color_space="unknown",
            is_hdr=True,
            has_dolby_vision=True,
            dolby_vision_profile=5,
        )
        for policy in (None, "tonemap_hable", "linear_bt709"):
            with (
                self.subTest(case="p5", policy=policy),
                self.assertRaisesRegex(ValueError, "Profile 5.*IPTPQc2.*RPU"),
            ):
                hdr_ffmpeg_filter(p5_video, policy)

        # Generic DoVi side data without HDR10/HLG base layer also fails closed.
        dovi_no_base = self._make_video_info(
            color_primaries="bt709",
            color_transfer="bt709",
            color_space="bt709",
            is_hdr=True,
            has_dolby_vision=True,
            dolby_vision_profile=None,
        )
        with self.assertRaisesRegex(ValueError, "IPTPQc2.*RPU"):
            hdr_ffmpeg_filter(dovi_no_base, "tonemap_hable")

        # Profile 8.1 (HDR10 base layer) and Profile 8.4 (HLG base layer) remain supported with explicit hdr=.
        p81_video = self._make_video_info(
            color_primaries="bt2020",
            color_transfer="smpte2084",
            color_space="bt2020nc",
            is_hdr=True,
            has_dolby_vision=True,
            dolby_vision_profile=8,
        )
        with self.assertRaisesRegex(ValueError, "HDR"):
            hdr_ffmpeg_filter(p81_video, None)
        chain81, info81 = hdr_ffmpeg_filter(p81_video, "tonemap_hable")
        self.assertIsNotNone(chain81)
        self.assertTrue(info81["has_dolby_vision"])
        self.assertEqual(info81["dolby_vision_profile"], 8)

        p84_video = self._make_video_info(
            color_primaries="bt2020",
            color_transfer="arib-std-b67",
            color_space="bt2020nc",
            is_hdr=True,
            has_dolby_vision=True,
            dolby_vision_profile=8,
        )
        chain84, info84 = hdr_ffmpeg_filter(p84_video, "tonemap_hable")
        self.assertIsNotNone(chain84)
        self.assertEqual(info84["input_transfer_used"], "arib-std-b67")

        # End-to-end ingest_clip check: Profile 5 rejected, Profile 8.1 allowed with hdr='tonemap_hable'.
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        pq = _make_hdr_mp4(root / "dovi_base.mp4", transfer="smpte2084", duration=0.5)
        real_probe = probe_media(pq, sha256=True)
        assert real_probe.video is not None

        p5_probe = type(real_probe)(
            path=real_probe.path,
            format_name=real_probe.format_name,
            duration=real_probe.duration,
            start_time=real_probe.start_time,
            video=self._make_video_info(
                color_primaries="unknown",
                color_transfer="unknown",
                color_space="unknown",
                is_hdr=True,
                has_dolby_vision=True,
                dolby_vision_profile=5,
            ),
            audio_streams=real_probe.audio_streams,
            subtitle_streams=real_probe.subtitle_streams,
            sha256=real_probe.sha256,
        )
        with (
            patch("lsp.media.probe_media", return_value=p5_probe),
            self.assertRaisesRegex(ValueError, "Profile 5"),
        ):
            ingest_clip(
                pq,
                frames=4,
                target_fps=24,
                size=(384, 256),
                hdr="tonemap_hable",
                audio_track=None,
            )

        p81_probe = type(real_probe)(
            path=real_probe.path,
            format_name=real_probe.format_name,
            duration=real_probe.duration,
            start_time=real_probe.start_time,
            video=self._make_video_info(
                width=real_probe.video.width,
                height=real_probe.video.height,
                coded_width=real_probe.video.coded_width,
                coded_height=real_probe.video.coded_height,
                color_primaries="bt2020",
                color_transfer="smpte2084",
                color_space="bt2020nc",
                is_hdr=True,
                has_dolby_vision=True,
                dolby_vision_profile=8,
            ),
            audio_streams=real_probe.audio_streams,
            subtitle_streams=real_probe.subtitle_streams,
            sha256=real_probe.sha256,
        )
        with patch("lsp.media.probe_media", return_value=p81_probe):
            clip81 = ingest_clip(
                pq,
                frames=4,
                target_fps=24,
                size=(384, 256),
                hdr="tonemap_hable",
                audio_track=None,
            )
        self.assertEqual(clip81.frames.shape, (4, 256, 384, 3))
        self.assertTrue(clip81.provenance["hdr"]["has_dolby_vision"])
        self.assertEqual(clip81.provenance["hdr"]["dolby_vision_profile"], 8)


class RatePolicyAudioAndTimeMapTests(unittest.TestCase):
    def test_cinema_24000_1001_5_1_conform_sync_and_fail_closed_checks(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        mkv = _make_cinema_mkv(root / "cinema_full.mkv", duration=6.0)
        before_sha = hashlib.sha256(mkv.read_bytes()).hexdigest()

        # Exact policy must reject 24000/1001 when target_fps=24.
        with self.assertRaisesRegex(ValueError, "exact"):
            ingest_clip(
                mkv,
                frames=24,
                target_fps=24,
                size=(384, 256),
                rate_policy="exact",
                downmix="stereo",
            )

        # Conform with 5.1 audio and downmix=None must fail closed.
        with self.assertRaisesRegex(ValueError, "downmix"):
            ingest_clip(
                mkv,
                frames=24,
                target_fps=24,
                size=(384, 256),
                rate_policy="conform",
                audio_track="auto",
                downmix=None,
            )

        # Full H3 124-frame conform with 5.1 -> stereo downmix and exact tempo ratio 1001/1000.
        clip = ingest_clip(
            mkv,
            start=0.25,
            frames=124,
            target_fps=24,
            size=(1344, 768),
            fit="letterbox",
            rate_policy="conform",
            audio_track="auto",
            downmix="stereo",
            sample_rate=32000,
        )
        self.assertEqual(clip.frames.shape, (124, 768, 1344, 3))
        self.assertEqual(clip.frames.dtype, np.uint8)
        self.assertFalse(clip.frames.flags.writeable)
        self.assertEqual(clip.fps, 24)
        self.assertEqual(clip.size, (1344, 768))
        self.assertEqual(clip.time_map.speed_ratio, Fraction(1001, 1000))
        self.assertEqual(clip.time_map.video_latent_slices, 37)
        self.assertEqual(clip.time_map.audio_latent_frames, 207)
        self.assertGreaterEqual(clip.time_map.source_pts[0], 0.25)

        pcm, sr = clip.audio
        assert isinstance(pcm, torch.Tensor)
        self.assertEqual(sr, 32000)
        self.assertEqual(pcm.dtype, torch.float32)
        self.assertEqual(pcm.shape[0], 2)
        self.assertTrue(torch.isfinite(pcm).all())
        expected_dur = 124 / 24
        actual_dur = pcm.shape[1] / sr
        self.assertLess(abs(actual_dur - expected_dur), 0.05)

        # Provenance must be fully JSON-serializable, omit full host path, and preserve subtitles + source SHA-256.
        serialized = json.dumps(clip.provenance)
        parsed = json.loads(serialized)
        self.assertNotIn("source_path", parsed)
        self.assertEqual(parsed["source_name"], mkv.name)
        self.assertNotIn(str(mkv.parent), serialized)
        self.assertEqual(parsed["source_sha256"], before_sha)
        self.assertEqual(parsed["cut"]["speed_ratio"], "1001/1000")
        self.assertEqual(parsed["audio"]["status"], "downmixed")
        self.assertEqual(parsed["audio"]["source_channels"], 6)
        self.assertEqual(parsed["audio"]["output_channels"], 2)
        self.assertEqual(parsed["audio"]["tempo_ratio"], "1001/1000")
        self.assertEqual(len(parsed["subtitles"]), 1)
        self.assertEqual(parsed["subtitles"][0]["language"], "chi")

        # Explicit mute and mono downmix paths.
        muted = ingest_clip(
            mkv,
            frames=12,
            target_fps=24,
            size=(384, 256),
            rate_policy="conform",
            audio_track=None,
        )
        self.assertEqual(muted.audio, (None, None))
        self.assertEqual(muted.provenance["audio"]["status"], "muted")

        mono = ingest_clip(
            mkv,
            frames=12,
            target_fps=24,
            size=(384, 256),
            rate_policy="conform",
            audio_track=0,
            downmix="mono",
        )
        assert isinstance(mono.audio[0], torch.Tensor)
        self.assertEqual(mono.audio[0].shape[0], 1)

        # Source file must remain completely untouched.
        self.assertEqual(hashlib.sha256(mkv.read_bytes()).hexdigest(), before_sha)

    def test_30fps_and_vfr_rate_policies(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))

        fps30 = root / "clip30.mp4"
        _run_ffmpeg(
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=160x120:rate=30:duration=2.0",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(fps30),
        )
        with self.assertRaisesRegex(ValueError, "exact"):
            ingest_clip(
                fps30, frames=24, target_fps=24, size=(384, 256), rate_policy="exact"
            )
        with self.assertRaisesRegex(ValueError, "5%"):
            ingest_clip(
                fps30, frames=24, target_fps=24, size=(384, 256), rate_policy="conform"
            )
        resampled30 = ingest_clip(
            fps30,
            start=0.2,
            frames=24,
            target_fps=24,
            size=(384, 256),
            rate_policy="resample",
            audio_track=None,
        )
        self.assertEqual(resampled30.frames.shape, (24, 256, 384, 3))
        self.assertEqual(len(resampled30.time_map.source_pts), 24)
        self.assertGreaterEqual(resampled30.time_map.source_pts[0], 0.16)

        vfr = _make_vfr_mp4(root / "vfr.mp4")
        for bad_policy in ("exact", "conform"):
            with (
                self.subTest(bad_policy=bad_policy),
                self.assertRaisesRegex(ValueError, "VFR"),
            ):
                ingest_clip(
                    vfr,
                    frames=24,
                    target_fps=24,
                    size=(384, 256),
                    rate_policy=bad_policy,
                    audio_track=None,
                )
        resampled_vfr = ingest_clip(
            vfr,
            start=0.1,
            frames=24,
            target_fps=24,
            size=(384, 256),
            rate_policy="resample",
            audio_track=None,
        )
        self.assertEqual(resampled_vfr.frames.shape, (24, 256, 384, 3))
        self.assertTrue(resampled_vfr.provenance["cut"]["vfr_detected"])
        self.assertEqual(len(resampled_vfr.time_map.source_pts), 24)

    def test_preseek_late_cut_short_clip_and_harbor_scene_compatibility(self):
        import lsp

        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        long_mp4 = root / "long_15s.mp4"
        _run_ffmpeg(
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=160x120:rate=24:duration=15.0",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=330:sample_rate=48000:duration=15.0,aformat=channel_layouts=stereo",
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(long_mp4),
        )
        # Exercises the fast pre-seek branch (start > 12.0) while preserving true source PTS and A/V sync.
        late = ingest_clip(
            long_mp4,
            start=13.0,
            frames=24,
            target_fps=24,
            size=(384, 256),
            rate_policy="exact",
            audio_track="auto",
        )
        self.assertEqual(late.frames.shape, (24, 256, 384, 3))
        self.assertGreaterEqual(late.time_map.source_pts[0], 13.0)
        self.assertLess(late.time_map.source_pts[0], 13.05)
        assert isinstance(late.audio[0], torch.Tensor)
        self.assertEqual(late.audio[0].shape[0], 2)
        self.assertLess(abs(late.audio[0].shape[1] / 32000 - 1.0), 0.05)

        # Too few remaining frames fails closed.
        with self.assertRaisesRegex(ValueError, "fewer than requested"):
            ingest_clip(
                long_mp4,
                start=14.5,
                frames=24,
                target_fps=24,
                size=(384, 256),
                rate_policy="exact",
                audio_track=None,
            )

        # Out-of-range audio track fails closed before decode.
        with self.assertRaisesRegex(ValueError, "out of range"):
            ingest_clip(
                HARBOR_CLIP,
                frames=12,
                target_fps=24,
                size=(1344, 768),
                audio_track=0,
            )

        # Full 124-frame read-only ingest of harbor.mp4 integrates cleanly with lsp.analyze().
        harbor_clip = ingest_clip(
            HARBOR_CLIP,
            frames=124,
            target_fps=24,
            size=(1344, 768),
            rate_policy="exact",
            audio_track="auto",
        )
        self.assertEqual(harbor_clip.audio, (None, None))
        self.assertEqual(harbor_clip.provenance["audio"]["status"], "no_audio")
        scene = lsp.analyze(harbor_clip.frames, fps=harbor_clip.fps)
        self.assertEqual(scene.size, (1344, 768))
        self.assertEqual(len(scene.frames), 124)

    def test_time_mapping_covers_h3_video_slices_and_audio_latents_bidirectionally(
        self,
    ):
        src_pts = tuple(10.0 + i * (1001.0 / 24000.0) for i in range(124))
        tm = TimeMapping(
            frames=124,
            fps=24,
            source_fps=Fraction(24000, 1001),
            rate_policy="conform",
            speed_ratio=Fraction(1001, 1000),
            source_pts=src_pts,
            cut_start_s=src_pts[0],
            cut_end_s=src_pts[0] + 124 * (1001.0 / 24000.0),
            sample_rate=32000,
        )
        self.assertEqual(tm.video_latent_slices, 37)
        self.assertEqual(tm.audio_latent_frames, 207)

        # Verify exact H3 causal 1-4-4-4-4 slice windows across all 37 slices and 124 frames.
        covered: list[int] = []
        for s in range(37):
            lo, hi = tm.video_slice_to_frames(s)
            self.assertEqual(hi - 1, frame_end(s))
            covered.extend(range(lo, hi))
            for f in range(lo, hi):
                self.assertEqual(tm.frame_to_video_slice(f), s)
        self.assertEqual(covered, list(range(124)))

        # Verify source PTS round-trip and out-of-range rejection.
        for f in range(124):
            self.assertEqual(tm.source_pts_to_frame(tm.frame_to_source_pts(f)), f)
            t_out = tm.frame_to_output_time(f)
            self.assertEqual(tm.output_time_to_frame(t_out), f)
            sample_lo, sample_hi = tm.frame_to_audio_sample_span(f)
            self.assertEqual(sample_lo, tm.frame_to_audio_sample(f))
            self.assertLess(sample_lo, sample_hi)
            self.assertEqual(tm.audio_sample_to_frame(sample_lo), f)
        with self.assertRaises(ValueError):
            tm.source_pts_to_frame(0.0)
        with self.assertRaises(ValueError):
            tm.video_slice_to_frames(37)

        # Verify all 207 audio latents cover exact 800-sample windows at 32 kHz.
        for a in range(207):
            s0, s1 = tm.audio_latent_to_sample_span(a)
            self.assertEqual((s0, s1), (a * 800, (a + 1) * 800))
            self.assertEqual(tm.sample_to_audio_latent(s0), a)
            self.assertEqual(tm.sample_to_audio_latent(s1 - 1), a)
            f = tm.audio_latent_to_frame(a)
            self.assertTrue(0 <= f < 124)
        with self.assertRaises(ValueError):
            tm.audio_latent_to_sample_span(207)

        # Reconcile TimeMapping.frame_to_audio_latent / audio_latent_to_frame with lsp.sound across all 14 H3 durations.
        from lsp.contracts import h3_audio_latents
        from lsp.sound import frame_to_slot, slot_to_frame

        for frames in (17 * n + 5 for n in range(7, 21)):
            pts = tuple(i / 24.0 for i in range(frames))
            mapping = TimeMapping(
                frames=frames,
                fps=24,
                source_fps=Fraction(24, 1),
                rate_policy="exact",
                speed_ratio=Fraction(1, 1),
                source_pts=pts,
                cut_start_s=0.0,
                cut_end_s=frames / 24.0,
                sample_rate=32000,
            )
            self.assertEqual(mapping.audio_latent_frames, h3_audio_latents(frames))
            for frame_idx in range(frames):
                slot = mapping.frame_to_audio_latent(frame_idx)
                self.assertEqual(
                    slot,
                    min(
                        mapping.audio_latent_frames - 1,
                        frame_to_slot(frame_idx, fps=24),
                    ),
                )
                self.assertEqual(mapping.audio_latent_to_frame(slot), frame_idx)
            for slot_idx in range(mapping.audio_latent_frames):
                self.assertEqual(
                    mapping.audio_latent_to_frame(slot_idx),
                    min(frames - 1, slot_to_frame(slot_idx, fps=24)),
                )


class ReferencePlanningTests(unittest.TestCase):
    def _rgb_slot(
        self,
        slot_id: str,
        role: str,
        seed_val: int,
        *,
        size: tuple[int, int] = (64, 48),
        **kwargs,
    ) -> ReferenceSlot:
        w, h = size
        arr = np.full((h, w, 3), seed_val % 256, dtype=np.uint8)
        arr[0, 0, 0] = (seed_val * 7) % 256
        arr[0, 1, 1] = (seed_val * 13) % 256
        return ReferenceSlot.from_array(slot_id, role, arr, **kwargs)  # type: ignore[arg-type]

    def test_distinguishes_all_roles_and_enforces_model_limits_and_incompatibilities(
        self,
    ):
        self.assertEqual(
            set(REFERENCE_ROLES),
            {
                "first_frame",
                "last_frame",
                "temporal_anchor",
                "semantic_picture",
                "calibrated_view",
                "native_reference",
                "reference_video",
                "reference_audio",
            },
        )

        # Valid H3 FL2VA combination: 1 first + 1 last + semantic picture via PIL Image.
        pil_img = Image.fromarray(np.full((32, 32, 3), 99, dtype=np.uint8))
        fl_plan = plan_references(
            [
                self._rgb_slot("first", "first_frame", 1),
                self._rgb_slot("last", "last_frame", 2),
                ReferenceSlot.from_image("pic1", "semantic_picture", pil_img),
            ],
            model="minimax-h3",
        )
        self.assertEqual(fl_plan.workflow, "fl2va")
        self.assertEqual(fl_plan.project_total, 3)
        self.assertEqual(fl_plan.consumed_per_call, (3,))
        self.assertEqual(fl_plan.deferred, ())

        # Reject >1 first_frame.
        with self.assertRaisesRegex(ValueError, "first_frame"):
            plan_references(
                [
                    self._rgb_slot("f1", "first_frame", 1),
                    self._rgb_slot("f2", "first_frame", 2),
                ]
            )

        # Ref2VA rejects mixing native_reference with keyframes or semantic_pictures.
        for bad_role in (
            "first_frame",
            "last_frame",
            "semantic_picture",
            "calibrated_view",
        ):
            with (
                self.subTest(bad_role=bad_role),
                self.assertRaisesRegex(ValueError, "incompatible"),
            ):
                plan_references(
                    [
                        self._rgb_slot("ref1", "native_reference", 10),
                        self._rgb_slot("other", bad_role, 11),
                    ]
                )

        # Ref2VA rejects native references outside 1:4 .. 4:1 aspect ratio bounds.
        with self.assertRaisesRegex(ValueError, "aspect ratio"):
            plan_references(
                [self._rgb_slot("skinny", "native_reference", 1, size=(10, 50))]
            )

        # Reject unsupported reference_video and reference_audio roles fail-closed.
        for unsupported_role in ("reference_video", "reference_audio"):
            slot = ReferenceSlot.from_bytes("u1", unsupported_role, b"media-bytes")  # type: ignore[arg-type]
            with (
                self.subTest(role=unsupported_role),
                self.assertRaisesRegex(ValueError, "unsupported"),
            ):
                plan_references([slot], model="minimax-h3")

        # RunPod backend rejects semantic pictures and native references.
        with self.assertRaisesRegex(ValueError, "unsupported"):
            plan_references(
                [self._rgb_slot("p1", "semantic_picture", 1)],
                model="minimax-h3",
                backend="runpod",
            )

        # Models without reference support fail closed.
        with self.assertRaisesRegex(ValueError, "unsupported"):
            plan_references(
                [self._rgb_slot("f1", "first_frame", 1)],
                model="wan",
            )

    def test_detects_and_rejects_duplicate_repeated_frames(self):
        same_pixels = np.full((32, 32, 3), 42, dtype=np.uint8)
        s1 = ReferenceSlot.from_array("view_a", "calibrated_view", same_pixels)
        s2 = ReferenceSlot.from_array("view_b", "calibrated_view", same_pixels.copy())
        with self.assertRaisesRegex(ValueError, "duplicate reference content"):
            plan_references([s1, s2], model="minimax-h3")

        # Loop endpoints fail closed by default, allowed only on explicit opt-in.
        loop_first = ReferenceSlot.from_array("f0", "first_frame", same_pixels)
        loop_last = ReferenceSlot.from_array("f1", "last_frame", same_pixels.copy())
        with self.assertRaisesRegex(ValueError, "duplicate reference content"):
            plan_references([loop_first, loop_last], model="minimax-h3")
        loop_plan = plan_references(
            [loop_first, loop_last],
            model="minimax-h3",
            allow_loop_endpoints=True,
        )
        self.assertEqual(loop_plan.project_total, 2)
        self.assertEqual(loop_plan.unique_digests, 1)

    def test_16_view_scene_walk_deterministic_coverage_batching(self):
        # 16 distinct camera views along a scene walk for Ref2VA (capacity 9 per call).
        views = [
            self._rgb_slot(
                f"cam_{i:02d}",
                "native_reference",
                seed_val=i + 1,
                timestamp_s=float(i) * 0.5,
                view_id=f"v{i:02d}",
                camera_position=(float(i), 0.0, 0.0),
                coverage_weight=1.0,
            )
            for i in range(16)
        ]

        # Strict single-call mode fails closed.
        with self.assertRaisesRegex(ValueError, "strict per-call limit"):
            plan_references(views, model="minimax-h3", strict_capacity=True)

        # Full deterministic batching across 2 calls: 9 + 7 = 16.
        plan = plan_references(views, model="minimax-h3")
        self.assertEqual(plan.workflow, "ref2va")
        self.assertEqual(plan.project_total, 16)
        self.assertEqual(plan.consumed_per_call, (9, 7))
        self.assertEqual(plan.consumed_total, 16)
        self.assertEqual(plan.deferred, ())
        self.assertEqual(plan.unique_digests, 16)

        # Batch 0 must maximize spatial/temporal spread (includes both endpoints and interior views).
        batch0_ids = [s.slot_id for s in plan.batches[0]]
        batch1_ids = [s.slot_id for s in plan.batches[1]]
        self.assertIn("cam_00", batch0_ids)
        self.assertIn("cam_15", batch0_ids)
        self.assertNotEqual(batch0_ids, [f"cam_{i:02d}" for i in range(9)])
        self.assertEqual(
            set(batch0_ids) | set(batch1_ids), {f"cam_{i:02d}" for i in range(16)}
        )
        self.assertEqual(set(batch0_ids) & set(batch1_ids), set())

        # Deterministic across repeated calls.
        plan_again = plan_references(views, model="minimax-h3")
        self.assertEqual(plan, plan_again)

        # Capping at max_calls=1 explicitly reports the 7 deferred items without silent drops.
        capped = plan_references(views, model="minimax-h3", max_calls=1)
        self.assertEqual(capped.project_total, 16)
        self.assertEqual(capped.consumed_per_call, (9,))
        self.assertEqual(capped.consumed_total, 9)
        self.assertEqual(len(capped.deferred), 7)
        self.assertEqual(
            {s.slot_id for s in capped.batches[0]}
            | {s.slot_id for s in capped.deferred},
            {f"cam_{i:02d}" for i in range(16)},
        )

        # 16 calibrated views + 1 first_frame on FL2VA (capacity 8 views/call -> 2 batches: 9 + 8).
        cal_slots = [self._rgb_slot("anchor_first", "first_frame", 200)] + [
            self._rgb_slot(
                f"cal_{i:02d}",
                "calibrated_view",
                seed_val=100 + i,
                view_angle_deg=i * 22.5,
                coverage_weight=1.0,
            )
            for i in range(16)
        ]
        cal_plan = plan_references(cal_slots, model="minimax-h3")
        self.assertEqual(cal_plan.workflow, "fl2va")
        self.assertEqual(cal_plan.project_total, 17)
        self.assertEqual(cal_plan.consumed_per_call, (9, 8))
        self.assertEqual(cal_plan.consumed_total, 17)
        self.assertEqual(cal_plan.deferred, ())
        json.dumps(cal_plan.to_dict())

        # Empty input and tightened role_limits.
        empty = plan_references([], model="minimax-h3")
        self.assertEqual(empty.project_total, 0)
        self.assertEqual(empty.batches, ())
        self.assertEqual(empty.consumed_per_call, ())

        tight = plan_references(
            views, model="minimax-h3", role_limits={"native_reference": 4}
        )
        self.assertEqual(tight.consumed_per_call, (4, 4, 4, 4))
        self.assertEqual(tight.consumed_total, 16)
        with self.assertRaisesRegex(ValueError, "exceeds model capacity"):
            plan_references(
                views, model="minimax-h3", role_limits={"native_reference": 12}
            )


if __name__ == "__main__":
    unittest.main()
