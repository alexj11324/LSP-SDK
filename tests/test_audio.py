"""Container checks on existing HD clips, plus optional real soundtrack round trips."""

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import imageio_ffmpeg
from PIL import Image

from lsp import MODELS
from lsp.audio import (
    _ffmpeg,
    _input,
    _inspect,
    join_audio,
    load_audio_latents,
    mux_audio,
    read_audio,
    read_regular_bytes,
    save_audio_latents,
    write_private_exclusive,
)
from lsp.contracts import h3_audio_latents, h3_audio_samples
from lsp.runtime import Result

CLIP = Path(__file__).resolve().parents[1] / "docs" / "assets" / "harbor.mp4"


def _make_clip_with_audio(
    path: Path, *, frames: int = 124, fps: int = 24, freq: int = 440
):
    duration = frames / fps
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
            f"color=black:s=384x256:r={fps}:d={duration:.6f}",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency={freq}:sample_rate=32000:duration={duration:.6f}",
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
            str(path),
        ],
        check=True,
    )


class AudioTests(unittest.TestCase):
    def test_silent_source_leaves_the_original_untouched(self):
        packets, track = _inspect(CLIP)
        self.assertIsNone(track)
        self.assertEqual(
            [p[0] for p in sorted(packets)], [Fraction(i, 24) for i in range(124)]
        )
        before = hashlib.sha256(CLIP.read_bytes()).digest()
        self.assertEqual(
            mux_audio(CLIP, CLIP, frames=124, fps=24), {"status": "no_audio"}
        )
        self.assertEqual(hashlib.sha256(CLIP.read_bytes()).digest(), before)

    def test_invalid_clock_or_nonlocal_source_is_rejected(self):
        for options in (
            {"frames": 0},
            {"fps": float("nan")},
            {"offset": -1},
            {"sample_rate": 32000},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                mux_audio(CLIP, CLIP, **({"frames": 124, "fps": 24} | options))
        with self.assertRaisesRegex(ValueError, "local"):
            mux_audio(CLIP, "https://example.invalid/video.mp4", frames=124, fps=24)

    def test_save_and_load_audio_latents_round_trip_and_exclusive_security(self):
        import torch
        from safetensors.torch import save

        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        h3 = MODELS["minimax-h3"]
        tensor = torch.linspace(-1.0, 1.0, 2 * 32 * 207, dtype=torch.float32).reshape(
            2, 32, 207
        )
        path = root / "audio_latents.safetensors"
        digest = save_audio_latents(tensor, path, model=h3)
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest)

        loaded, meta = load_audio_latents(path, expected_digest=digest, model=h3)
        self.assertTrue(torch.equal(loaded, tensor))
        self.assertEqual(loaded.device.type, "cpu")
        self.assertTrue(loaded.is_contiguous())
        self.assertEqual(
            meta,
            {
                "schema_id": "lsp.h3-audio/v1",
                "model": h3.id,
                "revision": h3.revision,
                "frames": "124",
                "fps": "24",
                "sample_rate": "32000",
                "latent_rate": "40",
                "channels": "2",
                "latent_channels": "32",
            },
        )

        # Exclusive creation: never overwrite existing file or follow symlink.
        with self.assertRaises(FileExistsError):
            save_audio_latents(tensor, path, model=h3)
        dangling = root / "dangling.safetensors"
        dangling.symlink_to(root / "target.safetensors")
        with self.assertRaises(FileExistsError):
            save_audio_latents(tensor, dangling, model=h3)

        # Reject symlink and directory on load.
        link = root / "link.safetensors"
        link.symlink_to(path)
        with self.assertRaisesRegex(ValueError, "regular"):
            load_audio_latents(link)
        with self.assertRaisesRegex(ValueError, "regular"):
            load_audio_latents(root)

        # Digest mismatch fails BEFORE safetensors parsing.
        with (
            patch("safetensors.torch.load", side_effect=AssertionError),
            self.assertRaisesRegex(ValueError, "digest"),
        ):
            load_audio_latents(path, expected_digest="0" * 64)

        # Generic (model=None) supports arbitrary T > 0, and records default H3 metadata.
        short = torch.randn(2, 32, 12, dtype=torch.float32)
        short_path = root / "short.safetensors"
        short_digest = save_audio_latents(short, short_path)
        loaded_short, short_meta = load_audio_latents(
            short_path, expected_digest=short_digest
        )
        self.assertTrue(torch.equal(loaded_short, short))
        self.assertEqual(short_meta["revision"], "")
        self.assertEqual(short_meta["model"], "MiniMaxAI/MiniMax-H3")
        with self.assertRaisesRegex(ValueError, "207"):
            load_audio_latents(short_path, model=h3)

        # Reject invalid tensors and options on save.
        with self.assertRaises(TypeError):
            save_audio_latents([[[0.0]]], root / "non_tensor.safetensors")
        for bad_tensor, kwargs in (
            (torch.zeros(2, 32, 207, dtype=torch.float64), {}),
            (torch.zeros(2, 32, 207, dtype=torch.bfloat16), {}),
            (torch.zeros(1, 32, 207, dtype=torch.float32), {}),
            (torch.zeros(2, 16, 207, dtype=torch.float32), {}),
            (torch.zeros(2, 32, 0, dtype=torch.float32), {}),
            (torch.full((2, 32, 4), float("nan"), dtype=torch.float32), {}),
            (torch.full((2, 32, 4), float("inf"), dtype=torch.float32), {}),
            (torch.zeros(2, 32, 10, dtype=torch.float32), {"model": h3}),
            (torch.zeros(2, 32, 207, dtype=torch.float32), {"model": MODELS["wan"]}),
            (torch.zeros(2, 32, 4, dtype=torch.float32), {"fps": 0}),
            (torch.zeros(2, 32, 4, dtype=torch.float32), {"sample_rate": True}),
            (torch.zeros(2, 32, 4, dtype=torch.float32), {"latent_rate": -1}),
        ):
            with (
                self.subTest(
                    shape=bad_tensor.shape, dtype=bad_tensor.dtype, kwargs=kwargs
                ),
                self.assertRaises(ValueError),
            ):
                save_audio_latents(bad_tensor, root / "bad.safetensors", **kwargs)

        # Reject tampered/invalid safetensors payloads on load.
        bad_cases = [
            (b"not safetensors", {}),
            (save({"audio_latents": tensor}, metadata={"schema_id": "other/v1"}), {}),
            (
                save(
                    {"audio_latents": tensor, "extra": torch.zeros(1)},
                    metadata=meta,
                ),
                {},
            ),
            (save({"audio_latents": tensor.double()}, metadata=meta), {}),
            (
                save(
                    {"audio_latents": torch.full((2, 32, 4), float("nan"))},
                    metadata=meta,
                ),
                {},
            ),
            (
                save(
                    {"audio_latents": tensor},
                    metadata={**meta, "model": "Other/Model"},
                ),
                {"model": h3},
            ),
            (
                save(
                    {"audio_latents": tensor},
                    metadata={**meta, "revision": "deadbeef"},
                ),
                {"model": h3},
            ),
            (save({"audio_latents": tensor}, metadata=meta), {"model": MODELS["wan"]}),
        ]
        for idx, (blob, kwargs) in enumerate(bad_cases):
            bad_path = root / f"tampered-{idx}.safetensors"
            bad_path.write_bytes(blob)
            with self.subTest(case=idx), self.assertRaises(ValueError):
                load_audio_latents(bad_path, **kwargs)

    def test_result_save_persists_audio_latents_and_hardened_release(self):
        import torch

        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        dest = root / "run"
        h3 = MODELS["minimax-h3"]
        latents = torch.randn(2, 32, 207, dtype=torch.float32)
        release = torch.ones(37, 16, 24, dtype=torch.float32)
        result = Result(
            [Image.new("RGB", (16, 16), "black")],
            {"fps": 24},
            h3.revision,
            release=release,
            audio_latents=latents,
            sample_rate=32000,
        )
        result.save(dest)
        report = json.loads((dest / "run.json").read_text())
        self.assertEqual(report["audio_latents"], "audio_latents.safetensors")
        self.assertEqual(report["release"], "release.safetensors")
        audio_path = dest / "audio_latents.safetensors"
        release_path = dest / "release.safetensors"
        self.assertEqual(audio_path.stat().st_mode & 0o777, 0o600)
        self.assertEqual(release_path.stat().st_mode & 0o777, 0o600)
        loaded, meta = load_audio_latents(
            audio_path, expected_digest=report["audio_latents_sha256"], model=h3
        )
        self.assertTrue(torch.equal(loaded, latents))
        self.assertEqual(meta["revision"], h3.revision)

    def test_read_audio_and_join_audio_on_synthetic_clip(self):
        import torch

        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        clip = root / "tone.mp4"
        _make_clip_with_audio(clip, frames=124, fps=24)
        pcm, rate = read_audio(clip, frames=124, fps=24)
        self.assertEqual(rate, 32000)
        self.assertEqual(pcm.dtype, torch.float32)
        self.assertEqual(pcm.shape[0], 1)
        self.assertGreater(pcm.shape[1], 32000 * 4)

        tail = torch.full((2, round(124 * 32000 / 24)), 0.25, dtype=torch.float32)
        joined, joined_rate = join_audio(
            (pcm, rate), (tail, 32000), cut=124, overlap=22, fps=24
        )
        self.assertEqual(joined_rate, 32000)
        self.assertEqual(joined.shape[0], 2)
        expected_tail = tail.shape[1] - round(22 * 32000 / 24)
        expected_prefix = round(124 * 32000 / 24)
        self.assertEqual(joined.shape[1], expected_prefix + expected_tail)
        self.assertTrue(torch.allclose(joined[:, expected_prefix:], torch.tensor(0.25)))

        silent_prefix, r2 = join_audio(
            (None, None), (tail, 32000), cut=24, overlap=12, fps=24
        )
        self.assertEqual(r2, 32000)
        self.assertEqual(silent_prefix[:, :32000].abs().max().item(), 0.0)
        self.assertEqual(
            join_audio((None, None), (None, None), cut=24, overlap=12, fps=24),
            (None, None),
        )

    def test_h3_audio_samples_contract_and_join_audio_smooth_short_tail(self):
        import torch

        valid_frames = [17 * n + 5 for n in range(7, 21)]
        self.assertEqual(len(valid_frames), 14)
        for frames in valid_frames:
            self.assertEqual(h3_audio_samples(frames), h3_audio_latents(frames) * 800)
        self.assertEqual(h3_audio_samples(124), 165600)
        self.assertEqual(h3_audio_samples(158), 210400)
        with self.assertRaises(ValueError):
            h3_audio_samples(125)

        # F=158 (F % 3 == 2): H3 audio decode has 210,400 samples while cut=158 wants 210,667
        # (267-sample = 8.34 ms gap < 15 ms). join_audio must smoothly bridge without dropping to 0.
        prefix = torch.full((2, 210400), 0.5, dtype=torch.float32)
        tail = torch.full((2, 210400), 0.25, dtype=torch.float32)
        joined, rate = join_audio(
            (prefix, 32000), (tail, 32000), cut=158, overlap=22, fps=24
        )
        self.assertEqual(rate, 32000)
        stop = round(158 * 32000 / 24)
        bridge = joined[:, 210400:stop]
        self.assertEqual(bridge.shape, (2, 267))
        # Must NOT drop to 0.0 (hard silence click); stays smoothly between 0.25 and 0.5.
        self.assertGreaterEqual(float(bridge.min().item()), 0.249)
        self.assertLessEqual(float(bridge.max().item()), 0.501)
        seam = joined[:, 210398 : stop + 2]
        max_step_jump = float((seam[:, 1:] - seam[:, :-1]).abs().max().item())
        self.assertLess(max_step_jump, 0.01)

        # Long shortfalls (>= 15 ms) still zero-pad genuine silence spans.
        short_prefix = torch.full((2, 32000), 0.5, dtype=torch.float32)
        long_joined, _ = join_audio(
            (short_prefix, 32000), (tail, 32000), cut=48, overlap=0, fps=24
        )
        self.assertEqual(float(long_joined[:, 32000:64000].abs().max().item()), 0.0)

    def test_write_private_exclusive_is_atomic_and_read_regular_bytes_enforces_cap(
        self,
    ):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        target = root / "artifact.bin"
        digest = write_private_exclusive(target, b"hello world")
        self.assertEqual(digest, hashlib.sha256(b"hello world").hexdigest())
        self.assertEqual(target.stat().st_mode & 0o777, 0o600)
        self.assertEqual(read_regular_bytes(target, max_bytes=11), b"hello world")
        with self.assertRaisesRegex(ValueError, "maximum size"):
            read_regular_bytes(target, max_bytes=10)
        with self.assertRaises(ValueError):
            read_regular_bytes(target, max_bytes=0)

        # Reject existing file, existing symlink, and dangling symlink without leaving temp files.
        with self.assertRaises(FileExistsError):
            write_private_exclusive(target, b"overwrite")
        self.assertEqual(target.read_bytes(), b"hello world")

        existing_link = root / "existing_link.bin"
        existing_link.symlink_to(target)
        with self.assertRaises(FileExistsError):
            write_private_exclusive(existing_link, b"via-link")
        self.assertEqual(target.read_bytes(), b"hello world")

        dangling = root / "dangling_link.bin"
        dangling.symlink_to(root / "never_created.bin")
        with self.assertRaises(FileExistsError):
            write_private_exclusive(dangling, b"via-dangling")
        self.assertFalse((root / "never_created.bin").exists())

        # No leaked .lsp-tmp-* files remain after success or failure.
        leftovers = [p.name for p in root.iterdir() if p.name.startswith(".lsp-tmp-")]
        self.assertEqual(leftovers, [])

    @unittest.skipUnless(
        os.getenv("LSP_AUDIO_TEST_FILE"), "requires a local recording with audio"
    )
    def test_recording_and_short_channel_first_tensor_preserve_every_video_packet(self):
        import torch

        source = Path(os.environ["LSP_AUDIO_TEST_FILE"]).resolve(strict=True)
        original, _ = _inspect(CLIP)
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        video = root / "output.mp4"
        shutil.copyfile(CLIP, video)
        report = mux_audio(video, source, frames=124, fps=24)
        self.assertEqual(report["status"], "muxed")
        packets, audio = _inspect(video)
        self.assertEqual(packets, original)
        self.assertGreater(audio.samples, 0)

        # Feed a real excerpt through the same channel-first path as native H3 audio.
        data = _ffmpeg(
            _input(video, 1)
            + ["-map", "0:a:0", "-ac", "2", "-ar", "32000", "-f", "f32le", "pipe:1"]
        )
        samples = (
            torch.frombuffer(bytearray(data), dtype=torch.float32).reshape(-1, 2).T
        )
        shutil.copyfile(CLIP, video)
        with self.assertRaisesRegex(ValueError, "overlaps"):
            mux_audio(video, samples, frames=124, fps=24, sample_rate=32000, offset=8)
        self.assertEqual(video.read_bytes(), CLIP.read_bytes())
        report = mux_audio(video, samples, frames=124, fps=24, sample_rate=32000)
        packets, audio = _inspect(video)
        self.assertEqual(packets, original)
        self.assertEqual((audio.channels, audio.rate), (2, 32000))
        self.assertGreater(report["shortfall"], 4)
