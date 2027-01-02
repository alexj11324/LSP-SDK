"""Tests for variable native MiniMax-H3 duration (5-15s, 124..345 frames) and Round-1 P0/P1 consolidation."""

import hashlib
import json
import os
import stat
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import imageio_ffmpeg
import numpy as np
import torch
from PIL import Image

import lsp
from lsp.audio import (
    _check_demuxer,
    load_audio_latents,
    mux_audio,
    read_audio,
    read_regular_bytes,
    save_audio_latents,
    write_private_exclusive,
)
from lsp.checkpoint import fork_checkpoint, pause, resume
from lsp.cli import main
from lsp.community import community_source
from lsp.contracts import (
    H3_FPS,
    H3_MAX_FRAMES,
    H3_MIN_FRAMES,
    MODELS,
    Capability,
    Inputs,
    Request,
    h3_audio_latents,
    h3_frames,
    h3_model,
    h3_video_latents,
    is_h3,
    is_valid_h3_frames,
)
from lsp.control import Redraw
from lsp.dynamics import Body, plan_dynamics
from lsp.keyframes import parse_request
from lsp.motion import plan_path, plan_rebound
from lsp.runtime import Result, Runtime
from lsp.scene import Sample, decode, encode
from lsp.semantic import Appearance
from lsp.shot import _tracked, read_clip
from lsp.sound import AudioSample
from lsp.worker import handler
from lsp_client import RunPod

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
HAS_H3 = find_spec("diffusers.modular_pipelines.minimax_h3") is not None


def _example_request(name, *, model=None, **input_overrides):
    cap = Capability.load(EXAMPLES / name)
    if model is not None:
        cap = Capability.model_validate(cap.model_dump() | {"model": model})
    data = json.loads((EXAMPLES / name / "inputs.json").read_text()) | input_overrides
    return Request.model_validate_json(
        json.dumps(
            {
                "capability": cap.model_dump(mode="json"),
                "inputs": data,
                "seed": 42,
                "max_inference_steps": cap.steps,
            }
        )
    )


def _make_video(path: Path, *, frames: int, width: int = 384, height: int = 256):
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
            f"color=black:s={width}x{height}:r=24",
            "-frames:v",
            str(frames),
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            str(path),
        ],
        check=True,
    )


class VariableDurationContractsTests(unittest.TestCase):
    def test_h3_frames_latents_and_diffusers_parity(self):
        self.assertEqual((H3_FPS, H3_MIN_FRAMES, H3_MAX_FRAMES), (24, 124, 345))
        valid = [17 * n + 5 for n in range(7, 21)]
        self.assertEqual(valid[0], 124)
        self.assertEqual(valid[-1], 345)
        for n in valid:
            self.assertTrue(is_valid_h3_frames(n))
        for bad in (107, 120, 123, 125, 240, 344, 346, 362, True, 124.0):
            self.assertFalse(is_valid_h3_frames(bad))

        self.assertEqual(h3_frames(), 124)
        self.assertEqual(h3_frames(5), 124)
        self.assertEqual(h3_frames(8), 192)
        self.assertEqual(h3_frames(10), 243)
        self.assertEqual(h3_frames(12), 294)
        self.assertEqual(h3_frames(14), 345)
        self.assertEqual(h3_frames(14.375), 345)
        self.assertEqual(h3_frames(15), 345)
        self.assertEqual(h3_frames(frames=120), 124)
        self.assertEqual(h3_frames(frames=124), 124)
        self.assertEqual(h3_frames(frames=125), 141)
        self.assertEqual(h3_frames(frames=240), 243)
        self.assertEqual(h3_frames(frames=243, exact=True), 243)
        self.assertEqual(h3_frames(frames=345), 345)

        self.assertEqual(h3_video_latents(124), 37)
        self.assertEqual(h3_video_latents(243), 72)
        self.assertEqual(h3_video_latents(345), 102)
        self.assertEqual(h3_audio_latents(124), 207)
        self.assertEqual(h3_audio_latents(243), 405)
        self.assertEqual(h3_audio_latents(345), 575)

        if HAS_H3:
            from diffusers.modular_pipelines.minimax_h3.modular_pipeline import (
                audio_latent_num_frames,
                video_latent_num_frames,
            )

            for n in valid:
                self.assertEqual(h3_video_latents(n), video_latent_num_frames(n, 17, 5))
                self.assertEqual(h3_audio_latents(n), audio_latent_num_frames(n))

        for bad_call in (
            lambda: h3_frames(10, frames=243),
            lambda: h3_frames(4.99),
            lambda: h3_frames(15.01),
            lambda: h3_frames(float("nan")),
            lambda: h3_frames(float("inf")),
            lambda: h3_frames(True),
            lambda: h3_frames(frames=119),
            lambda: h3_frames(frames=346),
            lambda: h3_frames(frames=True),
            lambda: h3_frames(frames=240, exact=True),
            lambda: h3_frames(10, exact=True),
            lambda: h3_video_latents(120),
            lambda: h3_audio_latents(346),
        ):
            with self.assertRaises(ValueError):
                bad_call()
        with self.assertRaises(TypeError):
            h3_frames(frames=124, exact=1)

    def test_h3_model_grid_shape_and_capability_bounds(self):
        self.assertEqual(h3_model(), MODELS["minimax-h3"])
        m10 = h3_model(seconds=10)
        m14 = h3_model(seconds=14.375)
        self.assertEqual(m10.frames, 243)
        self.assertEqual(m14.frames, 345)
        self.assertTrue(is_h3(m10))
        self.assertTrue(is_h3(m14))
        self.assertFalse(is_h3(MODELS["wan"]))
        self.assertFalse(is_h3(m10.model_copy(update={"revision": "deadbeef"})))
        self.assertFalse(is_h3(m10.model_copy(update={"frames": 240})))

        self.assertEqual(m10.grid_shape((1344, 768)), (1, 24, 72, 48, 84))
        self.assertEqual(m10.grid_shape((384, 256)), (1, 24, 72, 16, 24))
        self.assertEqual(m14.grid_shape((1344, 768)), (1, 24, 102, 48, 84))

        # 243-frame capabilities validate extended bounds cleanly.
        cap_243 = Capability(
            schema_id="lsp.capability/v1",
            id="long-h3",
            version="0.1.0",
            sdk="0.1.0",
            model=m10,
            steps=6,
            program={"op": "renoise", "start": 0, "stop": 6, "strength": 0.5},
            attention={
                "layers": (0,),
                "start": 0,
                "stop": 2,
                "mask_xyxy": (0, 0, 4, 4),
                "bias": 1.5,
                "history": 71,
            },
            cues=(
                {
                    "phrase": "red",
                    "frames": (200, 243),
                    "mask_xyxy": (0, 0, 4, 4),
                    "start": 2,
                    "stop": 4,
                    "layers": (0,),
                    "bias": 1.5,
                },
            ),
        )
        req_243 = Request(
            capability=cap_243,
            inputs=Inputs(prompt="a red ball", target_region=(0, 0, 0.5, 0.5)),
            seed=7,
            max_inference_steps=6,
        )
        self.assertEqual(req_243.latent_shape, (1, 24, 72, 16, 24))
        self.assertEqual(lsp.preflight(req_243)["workflow"], "t2va")

        # Default H3 runtime (124f) can plan a 243f request without reloading weights.
        rt_default = Runtime.local(m10.id, m10.revision)
        self.assertEqual(rt_default.plan(req_243)["workflow"], "t2va")
        rt_243 = Runtime.local(m10.id, m10.revision, seconds=10)
        self.assertEqual(rt_243.adapter.model.frames, 243)
        with self.assertRaisesRegex(ValueError, "MiniMax H3"):
            Runtime.local(MODELS["wan"].id, MODELS["wan"].revision, seconds=10)

        # Model-specific bounds still fail closed on 124-frame models.
        for bad_cap in (
            cap_243.model_dump() | {"model": MODELS["minimax-h3"].model_dump()},
            {
                **cap_243.model_dump(),
                "attention": {**cap_243.attention.model_dump(), "history": 72},
            },
            {
                **cap_243.model_dump(),
                "cues": [{**cap_243.cues[0].model_dump(), "frames": [200, 244]}],
            },
            {
                "schema_id": "lsp.capability/v1",
                "id": "bad-move",
                "version": "0.1.0",
                "sdk": "0.1.0",
                "model": MODELS["minimax-h3"].model_dump(),
                "steps": 0,
                "program": {"op": "move-object", "motion_frames": [0, 125]},
            },
            {
                "schema_id": "lsp.capability/v1",
                "id": "bad-continue",
                "version": "0.1.0",
                "sdk": "0.1.0",
                "model": MODELS["minimax-h3"].model_dump(),
                "steps": 4,
                "program": {"op": "continue", "overlap": 22, "after_frames": 125},
            },
        ):
            with self.assertRaises(ValueError):
                Capability.model_validate(bad_cap)

        # Track indices beyond model.frames fail closed on Request.
        reframe_243 = _example_request(
            "reframe", model=m10, protect=[[242, 0.1, 0.1, 0.4, 0.4]]
        )
        self.assertEqual(reframe_243.latent_shape, (1, 24, 72, 48, 84))
        with self.assertRaisesRegex(ValueError, "frame count"):
            _example_request("reframe", model=m10, protect=[[243, 0.1, 0.1, 0.4, 0.4]])

    def test_audio_sample_and_result_save_for_10s_and_14s_clips(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for sec, expected_frames, expected_audio in (
            (10, 243, 405),
            (14.375, 345, 575),
        ):
            model = h3_model(seconds=sec)
            self.assertEqual(model.frames, expected_frames)
            grid = torch.randn(2, 32, expected_audio, dtype=torch.float32)
            sample = AudioSample(grid, model=model)
            path = root / f"audio-{expected_frames}.safetensors"
            digest = sample.save(path)
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)

            loaded_explicit = AudioSample.load(
                path, expected_digest=digest, model=model
            )
            self.assertTrue(torch.equal(loaded_explicit.grid, grid))
            self.assertEqual(loaded_explicit.model, model)

            loaded_inferred = AudioSample.load(path, expected_digest=digest)
            self.assertEqual(loaded_inferred.model, model)
            self.assertTrue(torch.equal(loaded_inferred.grid, grid))

            # Reject mismatched duration model.
            with self.assertRaisesRegex(ValueError, "207"):
                load_audio_latents(path, model=MODELS["minimax-h3"])
            with self.assertRaisesRegex(ValueError, str(expected_audio)):
                save_audio_latents(
                    torch.zeros(2, 32, 207, dtype=torch.float32),
                    root / f"bad-{expected_frames}.safetensors",
                    model=model,
                )

        # Result.save persists 243-frame video Sample + 405-slot audio latents cleanly.
        m10 = h3_model(seconds=10)
        video_sample = Sample(m10, torch.zeros(m10.grid_shape((384, 256))))
        audio_latents = torch.randn(2, 32, 405, dtype=torch.float32)
        res = Result(
            [Image.new("RGB", (384, 256), "black")],
            {"fps": 24},
            m10.revision,
            sample=video_sample,
            audio_latents=audio_latents,
            sample_rate=32000,
        )
        out_dir = root / "run-243"
        res.save(out_dir)
        report = json.loads((out_dir / "run.json").read_text())
        reloaded_sample = Sample.load(
            out_dir / "sample.safetensors", expected_digest=report["sample_sha256"]
        )
        self.assertEqual(reloaded_sample.model, m10)
        reloaded_audio, meta = load_audio_latents(
            out_dir / "audio_latents.safetensors",
            expected_digest=report["audio_latents_sha256"],
            model=m10,
        )
        self.assertEqual(meta["frames"], "243")
        self.assertTrue(torch.equal(reloaded_audio, audio_latents))

    def test_scene_appearance_motion_and_read_clip_variable_duration(self):
        # Scene 243-frame render planning works without loading VAE.
        frames_243 = np.zeros((243, 256, 384, 3), dtype=np.uint8)
        matte = np.zeros((243, 256, 384), dtype=np.float32)
        matte[:, 12:16, 6:10] = 1
        scene = lsp.analyze(frames_243, subjects={"actor": matte}, device="cpu")
        scene.find("actor").move([(0, 0.1, 0.1), (1, 0.6, 0.1)])
        m10 = h3_model(seconds=10)
        sample_243 = Sample(m10, torch.zeros(m10.grid_shape((384, 256))))
        decoded_243 = [Image.new("RGB", (384, 256), "black") for _ in range(243)]
        vae = torch.nn.Module()
        vae.encoder = torch.nn.Module()
        vae.encoder.conv_in = torch.nn.Conv3d(3, 1, 3)
        with (
            patch("lsp.control.encode", return_value=sample_243) as enc,
            patch("lsp.control.decode", return_value=decoded_243),
        ):
            res = scene.render(vae=vae)
        self.assertEqual(enc.call_args.args[1], m10)
        self.assertEqual(len(res.frames), 243)

        # Redraw request on 243-frame scene targets 72 video latents.
        req_redraw = Redraw("sunlight", mask=matte > 0, steps=4).request(
            (384, 256), 42, 4, model=m10
        )
        self.assertEqual(req_redraw.latent_shape, (1, 24, 72, 16, 24))

        # Invalid frame count (e.g. 200) rejected before loading VAE.
        bad_frames = np.zeros((200, 256, 384, 3), dtype=np.uint8)
        with (
            patch("lsp.shot.load_vae") as load_vae,
            self.assertRaisesRegex(ValueError, "valid H3 frame count"),
        ):
            lsp.analyze(bad_frames, device="cpu").render(
                redraw=Redraw("x", mask=np.ones((200, 256, 384), bool), steps=2),
                max_steps=2,
            )
        load_vae.assert_not_called()

        # Appearance compiles on 243-frame clips across all 72 latent windows.
        plan = Appearance("A red ball.", steps=3).region("red").compile((243, 64, 64))
        self.assertEqual(plan.release.shape, (72, 4, 4))
        windows = plan.report()["regions"][0]["windows"]
        self.assertEqual(windows[0]["frames"], [0, 1])
        self.assertEqual(windows[-1]["frames"][1], 243)

        # Motion & dynamics helpers support up to 345 frames.
        self.assertEqual(len(plan_path((0.1, 0.5), (0.9, 0.5), 243)), 243)
        self.assertEqual(
            len(plan_rebound((0.1, 0.5), (0.5, 0.5), contact_frame=120, frames=243)),
            243,
        )
        dyn = plan_dynamics(
            {"disc": Body(position=(1.0, 1.0), radius=0.1, velocity=(0.1, 0.0))},
            size=(10.0, 10.0),
            frames=243,
        )
        self.assertEqual(len(dyn.positions["disc"]), 243)

        # read_clip reads a 243-frame constant-24fps MP4 and rejects wrong frame counts.
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        clip_243 = root / "clip243.mp4"
        clip_130 = root / "clip130.mp4"
        _make_video(clip_243, frames=243)
        _make_video(clip_130, frames=130)
        _, decoded, _ = read_clip(clip_243)
        self.assertEqual(len(decoded), 243)
        with self.assertRaisesRegex(ValueError, "124"):
            read_clip(clip_243, frames=124)
        with self.assertRaisesRegex(ValueError, "24 fps"):
            read_clip(clip_130)


class CLIDurationAndAudioEnforcementTests(unittest.TestCase):
    def test_cli_duration_flags_plan_run_and_rejections(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        h3_inputs = EXAMPLES / "minimax-h3" / "inputs.json"
        wan_inputs = EXAMPLES / "wan" / "inputs.json"

        # `lsp plan --seconds 10` succeeds without loading weights.
        cmd_plan = [
            "lsp",
            "plan",
            str(EXAMPLES / "minimax-h3"),
            "--inputs",
            str(h3_inputs),
            "--max-steps",
            "30",
            "--seconds",
            "10",
        ]
        with (
            patch("sys.argv", cmd_plan),
            patch.object(Runtime, "local") as local,
            redirect_stdout(StringIO()) as out,
        ):
            main()
        local.assert_not_called()
        self.assertEqual(json.loads(out.getvalue())["workflow"], "t2va")

        # `lsp run --frames 240` snaps to 243 on capability and runtime.
        cmd_run = [
            "lsp",
            "run",
            str(EXAMPLES / "minimax-h3"),
            "--inputs",
            str(h3_inputs),
            "--max-steps",
            "30",
            "--frames",
            "240",
            "--output",
            str(root / "out"),
        ]
        with (
            patch("sys.argv", cmd_run),
            patch.object(Runtime, "execute", autospec=True) as execute,
            patch("builtins.print"),
        ):
            main()
        rt, req = execute.call_args.args
        self.assertEqual(req.capability.model.frames, 243)
        self.assertEqual(rt.adapter.model.frames, 243)

        # Reject invalid combinations and non-H3 models.
        for bad_cmd in (
            [*cmd_plan, "--frames", "243"],
            [
                "lsp",
                "plan",
                str(EXAMPLES / "minimax-h3"),
                "--inputs",
                str(h3_inputs),
                "--max-steps",
                "30",
                "--seconds",
                "20",
            ],
            [
                "lsp",
                "plan",
                str(EXAMPLES / "minimax-h3"),
                "--inputs",
                str(h3_inputs),
                "--max-steps",
                "30",
                "--frames",
                "346",
            ],
            [
                "lsp",
                "plan",
                str(EXAMPLES / "wan"),
                "--inputs",
                str(wan_inputs),
                "--max-steps",
                "30",
                "--seconds",
                "10",
            ],
        ):
            with (
                self.subTest(cmd=bad_cmd),
                patch("sys.argv", bad_cmd),
                patch("sys.stderr"),
                self.assertRaises(SystemExit),
            ):
                main()

    def test_no_audio_rejected_fail_closed_on_non_h3_models(self):
        for name in ("wan", "qwen-image"):
            req = _example_request(name)
            model = req.capability.model
            payload = req.model_dump(mode="json")

            with self.assertRaisesRegex(ValueError, "audio control.*MiniMax H3"):
                lsp.preflight(req, audio=False)
            with self.assertRaisesRegex(ValueError, "audio control.*MiniMax H3"):
                Runtime.local(model.id, model.revision, audio=False)
            with self.assertRaisesRegex(ValueError, "audio control.*MiniMax H3"):
                parse_request(payload, with_frames=False, audio=False)
            with self.assertRaisesRegex(ValueError, "audio control.*MiniMax H3"):
                RunPod("endpoint", "key").submit(payload, 5_000, audio=False)
            with (
                patch("lsp.worker.Runtime.local", side_effect=AssertionError),
                self.assertRaisesRegex(ValueError, "audio control.*MiniMax H3"),
            ):
                handler({"input": {**payload, "audio": False}})

            for cmd in (
                [
                    "lsp",
                    "plan",
                    str(EXAMPLES / name),
                    "--inputs",
                    str(EXAMPLES / name / "inputs.json"),
                    "--max-steps",
                    str(req.capability.steps),
                    "--no-audio",
                ],
                [
                    "lsp",
                    "submit",
                    str(EXAMPLES / name),
                    "--inputs",
                    str(EXAMPLES / name / "inputs.json"),
                    "--max-steps",
                    str(req.capability.steps),
                    "--timeout-ms",
                    "10000",
                    "--no-audio",
                ],
            ):
                with (
                    self.subTest(model=name, cmd=cmd[1]),
                    patch("sys.argv", cmd),
                    self.assertRaisesRegex(ValueError, "audio control.*MiniMax H3"),
                ):
                    main()


class PersistenceAndFFmpegHardeningTests(unittest.TestCase):
    def test_symlink_and_toctou_rejection_across_sample_and_checkpoint(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        m = MODELS["minimax-h3"]
        sample = Sample(m, torch.zeros(m.grid_shape((384, 256))))
        path = root / "sample.safetensors"
        digest = sample.save(path)
        self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest)

        # Single-read digest check passes and tampered digest fails before safetensors parsing.
        loaded = Sample.load(path, expected_digest=digest)
        self.assertTrue(torch.equal(loaded.grid, sample.grid))
        with (
            patch("safetensors.torch.load", side_effect=AssertionError),
            self.assertRaisesRegex(ValueError, "digest"),
        ):
            Sample.load(path, expected_digest="0" * 64)

        # Symlinks and directories rejected on read_regular_bytes & Sample.load.
        link = root / "sample-link.safetensors"
        link.symlink_to(path)
        with self.assertRaisesRegex(ValueError, "regular"):
            read_regular_bytes(link)
        with self.assertRaisesRegex(ValueError, "regular"):
            read_regular_bytes(root)
        with self.assertRaisesRegex(ValueError, "regular"):
            Sample.load(link)

        # Dangling symlink rejected by write_private_exclusive and Sample.save.
        dangling = root / "dangling.safetensors"
        dangling.symlink_to(root / "target.safetensors")
        with self.assertRaises(FileExistsError):
            write_private_exclusive(dangling, b"secret")
        with self.assertRaises(FileExistsError):
            sample.save(dangling)

        # checkpoint.pause rejects dangling symlink BEFORE touching the runtime/GPU.
        req = _example_request("minimax-h3")
        rt = Runtime.local(m.id, m.revision)
        with (
            patch.object(rt.adapter, "load", side_effect=AssertionError),
            self.assertRaises(FileExistsError),
        ):
            pause(rt, req, dangling, after_step=0)

        # checkpoint.resume and fork_checkpoint reject symlinked checkpoint files.
        fake_ckpt = root / "ckpt.safetensors"
        fake_ckpt.write_bytes(b"payload")
        ckpt_link = root / "ckpt-link.safetensors"
        ckpt_link.symlink_to(fake_ckpt)
        ckpt_sha = hashlib.sha256(b"payload").hexdigest()
        with self.assertRaisesRegex(ValueError, "regular"):
            resume(rt, req, ckpt_link, expected_digest=ckpt_sha)
        with self.assertRaisesRegex(ValueError, "regular"):
            fork_checkpoint(
                ckpt_link, root / "fork.safetensors", expected_digest=ckpt_sha
            )

    def test_ffmpeg_playlist_and_script_inputs_fail_closed(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        clip = root / "valid.mp4"
        _make_video(clip, frames=124)

        hls_disguised = root / "disguised.mp4"
        hls_disguised.write_text("#EXTM3U\n#EXT-X-VERSION:3\nfile:///etc/passwd\n")
        concat_disguised = root / "concat.wav"
        concat_disguised.write_text("ffconcat version 1.0\nfile 'other.wav'\n")
        sdp_disguised = root / "stream.aac"
        sdp_disguised.write_text("v=0\no=- 0 0 IN IP4 127.0.0.1\ns=Test\n")
        m3u8 = root / "list.m3u8"
        m3u8.write_bytes(b"not even m3u header")

        for bad in (hls_disguised, concat_disguised, sdp_disguised, m3u8):
            with (
                self.subTest(bad=bad.name),
                patch("lsp.audio._ffmpeg", side_effect=AssertionError),
                self.assertRaisesRegex(ValueError, "playlist|script"),
            ):
                read_audio(bad, frames=124)
            with (
                self.subTest(mux=bad.name),
                patch("lsp.audio._ffmpeg", side_effect=AssertionError),
                self.assertRaisesRegex(ValueError, "playlist|script"),
            ):
                mux_audio(clip, bad, frames=124, fps=24)

        for demuxer in ("hls", "concat", "sdp", "tty", "applehttp"):
            with self.assertRaisesRegex(ValueError, "demuxer"):
                _check_demuxer(f"Input #0, {demuxer}, from 'x':\n".encode())
        _check_demuxer(b"Input #0, mov,mp4,m4a,3gp,3g2,mj2, from 'ok.mp4':\n")

        # shot.read_clip passes -protocol_whitelist file -f mov -enable_drefs 0 and rejects playlists.
        with self.assertRaisesRegex(ValueError, "playlist|script"):
            read_clip(hls_disguised)

        real_check_output = subprocess.check_output
        seen_cmds = []

        def spy_check_output(cmd, *args, **kwargs):
            seen_cmds.append(list(cmd))
            return real_check_output(cmd, *args, **kwargs)

        with patch("lsp.shot.subprocess.check_output", side_effect=spy_check_output):
            read_clip(clip)
        self.assertTrue(seen_cmds)
        cmd = seen_cmds[0]
        self.assertIn("-protocol_whitelist", cmd)
        self.assertEqual(cmd[cmd.index("-protocol_whitelist") + 1], "file")
        self.assertIn("-f", cmd)
        self.assertEqual(cmd[cmd.index("-f") + 1], "mov")
        self.assertIn("-enable_drefs", cmd)
        self.assertEqual(cmd[cmd.index("-enable_drefs") + 1], "0")


class ReplayWorkerCheckpointAndOffloadTests(unittest.TestCase):
    def test_preflight_and_replay_reconciliation_for_repair_skipped_and_nulls(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        # 0-step VAE workflow reports int8_offload=False even when --int8-offload is set.
        vae_req = _example_request("reframe")
        self.assertIs(
            lsp.preflight(vae_req, source=True, int8_offload=True)["int8_offload"],
            False,
        )

        # Replay of a 0-step VAE shot with --int8-offload succeeds cleanly.
        source_file = root / "source.mp4"
        source_file.write_bytes(b"source-video")
        source_sha = hashlib.sha256(b"source-video").hexdigest()
        vae_report = {
            "request": vae_req.model_dump(mode="json"),
            "custom_hook": False,
            "capability_digest": vae_req.capability.digest,
            "source_sha256": source_sha,
            "source_sample_sha256": None,
            "weights_source": {
                "repo": vae_req.capability.model.id,
                "revision": vae_req.capability.model.revision,
            },
            "int8_offload": False,
            "execution_plan": {
                "audio": True,
                "int8_offload": False,
                "weights_source": {
                    "repo": vae_req.capability.model.id,
                    "revision": vae_req.capability.model.revision,
                },
            },
        }
        recipe = root / "vae.json"
        recipe.write_text(json.dumps(vae_report))
        with (
            patch(
                "sys.argv",
                [
                    "lsp",
                    "replay",
                    str(recipe),
                    "--max-steps",
                    "0",
                    "--source",
                    str(source_file),
                    "--int8-offload",
                    "--output",
                    str(root / "vae-out"),
                ],
            ),
            patch.object(Runtime, "execute", autospec=True) as execute,
            patch("builtins.print"),
        ):
            main()
        execute.assert_called_once()

        # Replay of a skipped-repair community run succeeds under community_only and fails without it.
        reframe_cap = Capability.load(EXAMPLES / "reframe")
        repair_cap = Capability.model_validate(
            reframe_cap.model_dump()
            | {
                "steps": 4,
                "program": {"op": "reframe", "repair": 0.5},
            }
        )
        repair_req = Request.model_validate_json(
            json.dumps(
                {
                    "capability": repair_cap.model_dump(mode="json"),
                    "inputs": json.loads(
                        (EXAMPLES / "reframe" / "inputs.json").read_text()
                    ),
                    "seed": 42,
                    "max_inference_steps": 4,
                }
            )
        )
        skipped_report = {
            "request": repair_req.model_dump(mode="json"),
            "custom_hook": False,
            "capability_digest": repair_cap.digest,
            "source_sha256": source_sha,
            "source_sample_sha256": None,
            "repair_skipped": "no exposed unprotected cells",
            "weights_source": community_source(),
            "int8_offload": False,
            "execution_plan": {
                "audio": True,
                "int8_offload": True,
                "weights_source": community_source(),
            },
        }
        skipped_recipe = root / "skipped.json"
        skipped_recipe.write_text(json.dumps(skipped_report))
        cmd = [
            "lsp",
            "replay",
            str(skipped_recipe),
            "--max-steps",
            "4",
            "--source",
            str(source_file),
            "--output",
            str(root / "skipped-out"),
        ]
        with (
            patch.dict(os.environ, {"LSP_H3_COMMUNITY_ONLY": "1"}),
            patch("sys.argv", cmd),
            patch.object(Runtime, "execute", autospec=True) as execute,
            patch("builtins.print"),
        ):
            main()
        execute.assert_called_once()

        with (
            patch.dict(os.environ, {"LSP_H3_COMMUNITY_ONLY": "0"}),
            patch("sys.argv", cmd),
            patch.object(Runtime, "execute", side_effect=AssertionError),
            patch("sys.stderr"),
            self.assertRaises(SystemExit),
        ):
            main()

        # Contradictions and explicit nulls MUST fail closed.
        h3_req = _example_request("minimax-h3")
        upstream = {
            "repo": h3_req.capability.model.id,
            "revision": h3_req.capability.model.revision,
        }
        base = {
            "request": h3_req.model_dump(mode="json"),
            "custom_hook": False,
            "capability_digest": h3_req.capability.digest,
            "weights_source": upstream,
            "int8_offload": False,
            "execution_plan": {
                "audio": True,
                "int8_offload": False,
                "weights_source": upstream,
            },
            "audio_source": "generated",
        }
        for idx, tampered in enumerate(
            (
                {**base, "weights_source": None},
                {**base, "int8_offload": None},
                {**base, "audio": None},
                {**base, "audio": False},
                {**base, "audio_source": None},
                {**base, "execution_plan": None},
                {
                    **base,
                    "execution_plan": {**base["execution_plan"], "int8_offload": True},
                },
                {
                    **base,
                    "weights_source": community_source(),
                },
                {
                    **base,
                    "execution_plan": {**base["execution_plan"], "audio": False},
                    "audio_source": "silent",
                    "audio": {"status": "muxed"},
                },
            )
        ):
            bad_file = root / f"tampered-{idx}.json"
            bad_file.write_text(json.dumps(tampered))
            with (
                self.subTest(case=idx),
                patch(
                    "sys.argv",
                    [
                        "lsp",
                        "replay",
                        str(bad_file),
                        "--max-steps",
                        str(h3_req.capability.steps),
                        "--output",
                        str(root / f"bad-out-{idx}"),
                    ],
                ),
                patch.object(Runtime, "execute", side_effect=AssertionError),
                patch("sys.stderr"),
                self.assertRaises(SystemExit),
            ):
                main()

    def test_worker_rejects_community_only_on_h3(self):
        payload = _example_request("minimax-h3").model_dump(mode="json")
        with (
            patch.dict(os.environ, {"LSP_H3_COMMUNITY_ONLY": "1"}),
            patch("lsp.worker.Runtime.local", side_effect=AssertionError),
            self.assertRaisesRegex(ValueError, "LSP_H3_COMMUNITY_ONLY"),
        ):
            handler({"input": payload})

    @unittest.skipUnless(HAS_H3, "requires Diffusers with MiniMax-H3")
    def test_checkpoint_resume_records_weights_source_and_int8_offload(self):
        if __package__:
            from . import test_h3_checkpoint as ckpt_test
        else:
            import test_h3_checkpoint as ckpt_test

        case = ckpt_test.H3CheckpointTests()
        case.setUp()
        try:
            case.fresh_runtime()
            digest = pause(case.runtime, case.request, case.path, after_step=1)
            case.fresh_runtime()
            res = resume(case.runtime, case.request, case.path, expected_digest=digest)
            self.assertEqual(
                res.metrics["weights_source"],
                {
                    "repo": case.cap.model.id,
                    "revision": case.cap.model.revision,
                },
            )
            self.assertIs(res.metrics["int8_offload"], False)
        finally:
            case.doCleanups()

    def test_scene_and_shot_invoke_lsp_ensure_onloaded_before_vae_device(self):
        # scene.encode and scene.decode call _lsp_ensure_onloaded BEFORE reading vae.device.
        events = []

        class ParkedVAE(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self._onloaded = False
                self.config = SimpleNamespace(
                    latents_mean=[0.0] * 24,
                    latents_std=[1.0] * 24,
                    clip_length=17,
                )
                self.dtype = torch.float32
                self.encoder = SimpleNamespace(
                    conv_in=torch.nn.Conv3d(3, 1, 3, padding=1)
                )
                self.use_tiling = False

            def _lsp_ensure_onloaded(self):
                events.append("ensure")
                self._onloaded = True

            @property
            def device(self):
                events.append(f"device:{self._onloaded}")
                if not self._onloaded:
                    raise AssertionError("read vae.device before _lsp_ensure_onloaded")
                return torch.device("cpu")

            def encode(self, pixels):
                return SimpleNamespace(
                    latent_dist=SimpleNamespace(
                        mode=lambda: torch.zeros(1, 24, 37, 16, 24)
                    )
                )

            def decode(self, z, return_dict=False):
                return (torch.zeros(1, 3, 124, 256, 384),)

        m = MODELS["minimax-h3"]
        frames = [Image.new("RGB", (384, 256), "black") for _ in range(124)]
        vae = ParkedVAE()
        sample = encode(vae, m, frames)
        self.assertEqual(events[:2], ["ensure", "device:True"])

        events.clear()
        vae._onloaded = False
        out_frames = decode(vae, sample)
        self.assertEqual(len(out_frames), 124)
        self.assertEqual(events[:2], ["ensure", "device:True"])

        # shot._tracked refine_return calls _lsp_ensure_onloaded and NEVER moves offloaded transformer/text_encoder.
        reframe_cap = Capability.load(EXAMPLES / "reframe")
        cap = Capability.model_validate(
            reframe_cap.model_dump()
            | {
                "steps": 4,
                "program": {"op": "reframe", "repair": 0.5, "refine_return": True},
            }
        )
        reframe_inputs = json.loads(
            (EXAMPLES / "reframe" / "inputs.json").read_text()
        ) | {
            "resolution": "384x256",
            "path": [[0, 0.5, 0.5], [0.5, 0.6, 0.5], [1, 0.5, 0.5]],
        }
        req = Request.model_validate_json(
            json.dumps(
                {
                    "capability": cap.model_dump(mode="json"),
                    "inputs": reframe_inputs,
                    "seed": 1,
                    "max_inference_steps": 4,
                }
            )
        )
        ensure_calls = []

        class NoMove(torch.nn.Module):
            def to(self, *args, **kwargs):
                raise AssertionError("must not call raw .to() on offloaded component")

        pipe_vae = torch.nn.Conv3d(3, 1, 3).eval().requires_grad_(False)
        pipe_vae._lsp_ensure_onloaded = lambda: ensure_calls.append(True)
        pipe = SimpleNamespace(
            _lsp_offload_plan={"mode": "hybrid"},
            transformer=NoMove(),
            text_encoder=NoMove(),
            vae=pipe_vae,
        )
        rt = Runtime.local(m.id, m.revision)
        rt.adapter.pipe = pipe
        fg = np.zeros((124, 256, 384), dtype=np.float32)
        depth = np.ones_like(fg)
        release = torch.ones(37, 16, 24)
        guided_result = Result(frames, {}, m.revision, sample)
        with (
            patch("lsp.shot.analyze", return_value=(fg, depth)),
            patch("lsp.shot.load_vae") as load_vae,
            patch("lsp.shot._camera", return_value=(sample, {"edit": "cam"}, release)),
            patch("lsp.shot._guided", return_value=guided_result),
            patch("lsp.refine.refine_return", return_value=(sample, {"steps": 1})),
            patch("lsp.shot.decode", return_value=frames),
            patch.object(rt.adapter, "load", return_value=pipe),
        ):
            res = _tracked(rt, req, sample, frames, torch.zeros(124, 2), False)
        load_vae.assert_not_called()
        self.assertEqual(ensure_calls, [True, True])
        self.assertEqual(res.metrics["return_refinement"], {"steps": 1})

    def test_acquire_vae_reuses_warm_pipe_and_falls_back_on_cold_start(self):
        from lsp.shot import _acquire_vae

        calls = []
        warm_vae = SimpleNamespace(
            _lsp_ensure_onloaded=lambda: calls.append("onloaded")
        )
        warm_rt = SimpleNamespace(
            adapter=SimpleNamespace(pipe=SimpleNamespace(vae=warm_vae))
        )
        cold_rt = SimpleNamespace(adapter=SimpleNamespace(pipe=None))
        cold_vae = SimpleNamespace(tag="standalone")

        with patch("lsp.shot.load_vae", return_value=cold_vae) as load_vae:
            got_warm, reused_warm = _acquire_vae(warm_rt)
            load_vae.assert_not_called()
            self.assertIs(got_warm, warm_vae)
            self.assertTrue(reused_warm)
            self.assertEqual(calls, ["onloaded"])

            got_cold, reused_cold = _acquire_vae(cold_rt)
            load_vae.assert_called_once()
            self.assertIs(got_cold, cold_vae)
            self.assertFalse(reused_cold)

    def test_scene_chunked_non_separate_stem_and_tiles_cleanup_on_error(self):
        from lsp.scene import _edit_stem_chunked

        # 1. Chunked separate_time=False stem edit matches full stem.forward bit-for-bit
        #    and stages bank on host CPU when per_frame > _STEM_CHUNK_ELEMENTS.
        if HAS_H3:
            from diffusers import AutoencoderKLMiniMaxH3

            vae = (
                AutoencoderKLMiniMaxH3(
                    block_out_channels=(2,) * 4,
                    layers_per_block=1,
                    spatial_downsample_factors=(2,) * 4,
                    temporal_downsample_factors=(1, 2, 2, 1),
                    norm_num_groups=1,
                    decoder_num_layers=1,
                    decoder_num_attention_heads=1,
                    decoder_attention_head_dim=8,
                    decoder_ffn_mult=1,
                )
                .eval()
                .requires_grad_(False)
            )
            stem = vae.encoder.conv_in
            clip = torch.randn(1, 3, 7, 16, 16)
            seen_spans = []

            def edit(x, offset):
                seen_spans.append((offset, x.shape[2]))
                return x * 2.0 + 0.5

            expected = edit(stem.forward(clip).clone(), 10) - stem.forward(clip)
            seen_spans.clear()
            with patch("lsp.scene._STEM_CHUNK_ELEMENTS", 100):
                chunked = _edit_stem_chunked(stem, clip, edit, offset=10)
            self.assertEqual(chunked.device.type, "cpu")
            self.assertEqual(seen_spans, [(10 + i, 1) for i in range(7)])
            torch.testing.assert_close(chunked, expected, atol=1e-5, rtol=1e-5)

        # 2. encode closes the tiles generator in finally when vae.encode raises mid-way.
        closed = []

        def fake_tiles(*args, **kwargs):
            try:
                yield torch.zeros(1, 1, 17, 256, 384), 17
                yield torch.zeros(1, 1, 17, 256, 384), 34
            finally:
                closed.append(True)

        class _FailingVAE(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.dtype = torch.float32
                self.device = torch.device("cpu")
                self.config = SimpleNamespace(
                    clip_length=17, latents_mean=[0.0] * 24, latents_std=[1.0] * 24
                )
                self.encoder = SimpleNamespace(
                    conv_in=torch.nn.Conv3d(3, 1, 3, padding=1)
                )

            def encode(self, pixels):
                # Trigger one conv_in call to start the tiles generator, then fail!
                self.encoder.conv_in(pixels[:, :, :17])
                raise RuntimeError("mid-encode OOM")

        frames = [Image.new("RGB", (384, 256), "black") for _ in range(124)]
        with (
            patch("lsp.scene._h3_stem_tiles", side_effect=fake_tiles),
            self.assertRaisesRegex(RuntimeError, "mid-encode OOM"),
        ):
            encode(
                _FailingVAE(),
                MODELS["minimax-h3"],
                frames,
                edit_features=lambda x, o: x,
            )
        self.assertEqual(closed, [True])


if __name__ == "__main__":
    unittest.main()
