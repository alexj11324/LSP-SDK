"""Portable H3 edits, budget checks and replay without model downloads."""

import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import imageio_ffmpeg
import torch
from PIL import Image

from lsp import MODELS, Capability, Request, Runtime
from lsp.camera import background_taps, encoder_camera
from lsp.cli import main
from lsp.iteration import Candidate, Evaluation, iterate
from lsp.ops import frame_end
from lsp.runtime import Result
from lsp.scene import Sample
from lsp.shot import _guided, _setting, read_clip, source_digests

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def shot(name):
    root = EXAMPLES / name
    return Capability.load(root), json.loads((root / "inputs.json").read_text())


class ShotTests(unittest.TestCase):
    def test_camera_call_requires_a_source_and_rejects_incompatible_options(self):
        cap, inputs = shot("reframe")
        runtime = Runtime.local(cap.model.id, cap.model.revision)
        budget = {"max_inference_steps": 0}
        with patch.object(runtime.adapter, "load") as load:
            with self.assertRaisesRegex(ValueError, "source"):
                runtime.run(cap, inputs=inputs, seed=42, budget=budget)
            for change in (
                {"path": []},
                {"path": [[0, 0.1, 0.2], [1, 0.1, 0.2]]},
                {
                    "path": [
                        [0, 0.5, 0.5],
                        [0.001, 0.6, 0.5],
                        [0.002, 0.5, 0.5],
                        [1, 0.5, 0.5],
                    ]
                },
                {"protect": [[124, 0, 0, 1, 1]]},
                {"protect": [[20, 0.1, 0.4, 0.1, 0.8]]},
            ):
                with self.assertRaises(ValueError):
                    runtime.run(
                        cap,
                        inputs=inputs | change,
                        seed=42,
                        budget=budget,
                        source="missing",
                    )
            load.assert_not_called()
        for change in (
            {"steps": 30},
            {"model": MODELS["wan"]},
            {"program": {"op": "reframe", "change": {"frame": 0, "ramp": 10}}},
        ):
            with self.assertRaises(ValueError):
                Capability.model_validate(cap.model_dump() | change)

    def test_variable_frame_times_cannot_silently_drop_the_tail(self):
        with tempfile.TemporaryDirectory() as folder:
            for mode in ("fixed", "variable"):
                video = Path(folder) / f"{mode}.mp4"
                change = (
                    r"settb=1/48,setpts=2*N+lt(N\,62)*mod(N\,2)"
                    if mode == "variable"
                    else "null"
                )
                subprocess.run(
                    [
                        imageio_ffmpeg.get_ffmpeg_exe(),
                        "-loglevel",
                        "error",
                        "-f",
                        "lavfi",
                        "-i",
                        "color=black:s=384x256:r=24",
                        "-frames:v",
                        "124",
                        "-vf",
                        change,
                        "-enc_time_base",
                        "1:48",
                        "-fps_mode",
                        "passthrough",
                        "-c:v",
                        "libx264",
                        "-preset",
                        "ultrafast",
                        str(video),
                    ],
                    check=True,
                )
                if mode == "variable":
                    with self.assertRaisesRegex(ValueError, "24 fps"):
                        read_clip(video)
                else:
                    self.assertEqual(len(read_clip(video)[1]), 124)

    def test_protects_strokes_and_moves_the_background_at_encoder_resolution(self):
        masks = torch.zeros(3, 64, 256)
        masks[:, 16:48, 161:181] = 1
        depth = torch.ones_like(masks)
        edit = encoder_camera(masks, depth, [(0, 0), (2 / 256, 0), (4 / 256, 0)])
        x = torch.zeros(1, 1, 3, 64, 256)
        x[..., 16:48, 165] = 1
        x[..., :, 128] = 1
        out = torch.cat([edit(x[:, :, :1], 0), edit(x[:, :, 1:], 1)], dim=2)
        self.assertFalse(((out - x) * masks).any())
        self.assertEqual(out[0, 0, :, 32, :150].argmax(-1).tolist(), [128, 130, 132])
        self.assertFalse((out[..., 166:180] > 0.01).any())
        # Vertical geometry outside the mask should remain straight under projection.
        peaks = out[0, 0, :, :, :150].argmax(-1)
        self.assertTrue(torch.equal(peaks, peaks[:, :1].expand_as(peaks)))

    def test_foreground_crossing_a_post_does_not_pull_it_sideways(self):
        mask = torch.zeros(2, 96, 256)
        mask[0, 10:80, 110:130] = 1
        mask[1, 10:80, 90:110] = 1
        source = torch.zeros(1, 1, 2, 96, 256)
        source[..., 140] = 1
        edit = encoder_camera(mask, torch.ones_like(mask), [(12 / 256, 0)] * 2)
        projected = edit(source, 0)
        self.assertTrue(
            torch.equal(projected[0, 0, :, 32].argmax(-1), torch.tensor([153, 153]))
        )

    def test_hidden_post_returns_from_other_frames_with_its_own_time_taps(self):
        frames = [Image.new("RGB", (128, 32), "black") for _ in range(6)]
        mask = torch.zeros(6, 32, 128)
        for i, frame in enumerate(frames):
            if i < 4:
                frame.paste("white", (64, 0, 67, 32))
            else:
                frame.paste("red", (57, 0, 69, 32))
                mask[i, :, 57:69] = 1
        mask[:, :, 95:100] = 1
        stem = torch.nn.Conv3d(3, 1, 3, bias=False)
        with torch.no_grad():
            stem.weight.zero_()
            stem.weight[0, 1, :, 1, 1] = torch.tensor([1.0, 3.0, 7.0])
        plate = background_taps(frames, mask, stem)
        self.assertFalse(plate[0][0, 16, 97])
        edits = encoder_camera(
            mask, torch.ones_like(mask), [(8 / 128, 0)] * 6, background=plate
        )
        x = torch.zeros(1, 1, 1, 32, 128)
        restored = [edit(x, 5)[0, 0, 0, 16, 73] for edit in edits]
        expected = torch.tensor([7.0, 3.0, 1.0]) * ((1 - 0.456) / 0.224)
        torch.testing.assert_close(torch.stack(restored), expected)

    def test_group_projection_and_unseen_mask_follow_the_rendered_view(self):
        actor = torch.zeros(1, 64, 256)
        actor[:, :, 45:83] = 1
        group = torch.zeros_like(actor)
        group[:, :, 139:144] = 1
        group[:, :, 189:194] = 1
        x = torch.zeros(1, 1, 1, 64, 256)
        x[0, 0] = group + 2 * actor
        unseen = torch.zeros(2, *actor.shape, dtype=torch.bool)
        project = encoder_camera(
            actor,
            torch.zeros_like(actor),
            [(16 / 256, 0)],
            rigid_layers=[(1.0, group)],
            exposure=unseen,
        )
        frame = project(x, 0)[0, 0, 0, 32]
        self.assertTrue((frame[45:83] == 2).all())
        self.assertTrue((frame[[159, 215]] > 0.95).all())
        self.assertFalse(frame[[141, 191]].any())
        self.assertFalse(unseen[0, 0, 32, [64, 159, 215]].any())
        self.assertTrue(unseen[0, 0, 32, 87])
        self.assertTrue(unseen[1, 0, 32, [64, 159, 215]].all())

    def test_repair_requires_budget_and_return_requires_closed_path(self):
        cap, inputs = shot("reframe")
        prog = {"op": "reframe", "repair": 0.8, "refine_return": True}
        for other in (prog, dict(prog, op="reframe-fast"), dict(prog, repair=0)):
            with self.assertRaises(ValueError):
                Capability.model_validate(cap.model_dump() | {"program": other})
        repaired = Capability.model_validate(
            cap.model_dump() | {"program": prog, "steps": 18}
        )
        with self.assertRaisesRegex(ValueError, "original camera"):
            Runtime.local(cap.model.id, cap.model.revision).run(
                repaired,
                inputs=inputs,
                seed=1,
                budget={"max_inference_steps": 18},
                source="missing",
            )

    def test_named_releases_hold_water_actor_and_opening_frames(self):
        cap, inputs = shot("change-setting")
        cap = cap.model_copy(
            update={"program": cap.program.model_copy(update={"clean": None})}
        )
        req = Request.model_validate_json(
            json.dumps(
                {
                    "capability": cap.model_dump(mode="json"),
                    "inputs": inputs,
                    "seed": 42,
                    "max_inference_steps": 30,
                }
            )
        )
        src = Sample(cap.model, torch.zeros(1, 24, 37, 16, 24))
        mask = torch.zeros(124, 256, 384)
        mask[:, 60:96, 40:80] = 1

        class Sampler:
            def execute(self, req, hook, capture):
                grid = torch.ones_like(src.grid)
                final = hook(grid, req.capability.steps - 1, 0, req.inputs)
                return Result([], {}, src.model.revision, Sample(src.model, final))

        result = _setting(Sampler(), req, src, mask)
        out = result.sample.grid
        self.assertFalse(out[:, :, :, 4, 3].any())
        self.assertEqual(frame_end(5), 17)
        self.assertFalse(out[:, :, :6].any())
        self.assertTrue(out[:, :, 6:, 2, 0].all())
        self.assertFalse(out[:, :, :, 9:].any())
        self.assertFalse(out[:, :, :, :, 11].any())
        self.assertTrue(result.metrics["guided_cells"]["locked_unchanged"])

        class BadSampler:
            def execute(self, req, hook, capture):
                return Result(
                    [],
                    {},
                    src.model.revision,
                    Sample(src.model, torch.ones_like(src.grid)),
                )

        with self.assertRaisesRegex(RuntimeError, "protected"):
            _guided(BadSampler(), req, src, result.release)

    def test_external_attention_is_not_an_automatically_replayable_edit(self):
        from lsp.shot import edit

        cap, inputs = shot("reframe")
        req = Request.model_validate_json(
            json.dumps(
                {
                    "capability": cap.model_dump(mode="json"),
                    "inputs": inputs,
                    "seed": 2,
                    "max_inference_steps": 0,
                }
            )
        )
        raw = {
            "sha256": "a" * 64,
            "sample_sha256": "b" * 64,
            "source_report_sha256": "c" * 64,
        }
        result = Result([], {"external_attention": True}, cap.model.revision)
        with (
            patch("lsp.shot.read_clip", return_value=(None, [], raw)),
            patch("lsp.shot._tracked", return_value=result),
        ):
            actual = edit(None, req, "ephemeral", capture=False)
        self.assertTrue(actual.metrics["custom_hook"])
        self.assertEqual(actual.metrics["source_report_sha256"], "c" * 64)
        self.assertNotIn("sample_stage", actual.metrics)

    def test_edit_and_replay_use_stored_identity_without_loading_a_path_from_json(self):
        cap, inputs = shot("reframe")
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            source = path / "draft.mp4"
            source.write_bytes(b"original")
            report = {
                "request": {
                    "capability": cap.model_dump(mode="json"),
                    "inputs": inputs,
                    "seed": 2,
                    "max_inference_steps": 0,
                },
                "custom_hook": False,
                "capability_digest": cap.digest,
                **source_digests(source),
            }
            recipe = path / "run.json"
            recipe.write_text(json.dumps(report))
            cmd = [
                "lsp",
                "replay",
                str(recipe),
                "--max-steps",
                "0",
                "--output",
                str(path / "out"),
                "--source",
                str(source),
            ]
            with (
                patch("sys.argv", cmd),
                patch("lsp.shot.edit") as edit,
                patch("sys.stderr"),
                patch("builtins.print"),
            ):
                main()
                self.assertEqual(edit.call_args.args[2], source)
                source.write_bytes(b"other")
                with self.assertRaises(SystemExit):
                    main()
                edit.assert_called_once()

    def test_iterate_can_run_zero_denoising_camera_candidates_with_an_attempt_budget(
        self,
    ):
        cap, inputs = shot("reframe")
        runtime = Runtime.local(cap.model.id, cap.model.revision)
        result = Result([Image.new("RGB", (10, 10))], {}, cap.model.revision)
        with patch("lsp.shot.edit", return_value=result) as edit:
            out = iterate(
                runtime,
                goal="keep the actor",
                inputs=inputs,
                seed=7,
                author=lambda *_: Candidate(cap),
                evaluator=lambda *_: Evaluation(score=1, feedback="check motion"),
                max_attempts=2,
                max_total_steps=0,
                source="take",
                capture=True,
            )
            self.assertEqual(edit.call_count, 2)
            self.assertEqual(edit.call_args.args[2], "take")
            self.assertTrue(edit.call_args.kwargs["capture"])
            self.assertEqual(len(out.trace), 2)

    def test_shot_audio_preservation_mute_and_continuation_join(self):
        from lsp.shot import edit

        h3 = MODELS["minimax-h3"]
        source_pcm = torch.full((2, 32000), 0.3, dtype=torch.float32)
        gen_pcm = torch.full((2, round(124 * 32000 / 24)), -0.2, dtype=torch.float32)
        gen_latents = torch.zeros(2, 32, 207, dtype=torch.float32)
        frames = [Image.new("RGB", (384, 256), "black") for _ in range(124)]
        raw = {"sha256": "a" * 64, "sample_sha256": None}

        # Non-continuation shot (change-setting) preserves source audio by default, mutes on audio=False.
        cap, inputs = shot("change-setting")
        req = Request.model_validate_json(
            json.dumps(
                {
                    "capability": cap.model_dump(mode="json"),
                    "inputs": inputs,
                    "seed": 42,
                    "max_inference_steps": cap.steps,
                }
            )
        )
        rt_audio = Runtime.local(h3.id, h3.revision, audio=True)
        rt_muted = Runtime.local(h3.id, h3.revision, audio=False)
        for runtime, expected_source, expect_audio in (
            (rt_audio, "source", True),
            (rt_muted, "silent", False),
        ):
            stub = Result(
                frames,
                {"audio_source": "generated"},
                h3.revision,
                audio=gen_pcm.clone(),
                sample_rate=32000,
                audio_latents=gen_latents.clone(),
            )
            with (
                patch("lsp.shot.read_clip", return_value=(None, frames, raw)),
                patch("lsp.shot._read_source_audio", return_value=(source_pcm, 32000)),
                patch("lsp.shot._tracked", return_value=stub),
            ):
                out = edit(runtime, req, "clip.mp4", capture=False)
            self.assertEqual(out.metrics["audio_source"], expected_source)
            self.assertIsNone(out.audio_latents)
            if expect_audio:
                self.assertTrue(torch.equal(out.audio, source_pcm))
                self.assertEqual(out.sample_rate, 32000)
            else:
                self.assertIsNone(out.audio)

        # Continuation op splices source + generated tail via join_audio, and mutes when audio=False.
        cont_cap, cont_inputs = shot("continue-shot")
        cont_req = Request.model_validate_json(
            json.dumps(
                {
                    "capability": cont_cap.model_dump(mode="json"),
                    "inputs": cont_inputs,
                    "seed": 42,
                    "max_inference_steps": cont_cap.steps,
                }
            )
        )
        sample = Sample(h3, torch.zeros(cont_req.latent_shape))
        long_source = torch.full((2, round(124 * 32000 / 24)), 0.5, dtype=torch.float32)

        def fake_guided(runtime, inner_req, src, release):
            has_audio = getattr(runtime.adapter, "audio", True)
            return Result(
                frames,
                {"audio_source": "generated" if has_audio else "silent"},
                h3.revision,
                sample,
                audio=gen_pcm.clone() if has_audio else None,
                sample_rate=32000 if has_audio else None,
                audio_latents=gen_latents.clone() if has_audio else None,
            )

        with (
            patch("lsp.shot.read_clip", return_value=(sample, frames, raw)),
            patch("lsp.shot._read_source_audio", return_value=(long_source, 32000)),
            patch("lsp.shot._guided", side_effect=fake_guided),
        ):
            cont_on = edit(rt_audio, cont_req, "clip.mp4", capture=False)
            self.assertIsNone(cont_on.audio_latents)
            self.assertTrue(torch.equal(cont_on.audio, gen_pcm))
            self.assertIsNotNone(cont_on.sequence_audio)
            self.assertEqual(cont_on.sequence_sample_rate, 32000)
            cut = cont_cap.program.after_frames or 124
            overlap = cont_cap.program.overlap
            expected_len = round(cut * 32000 / 24) + (
                gen_pcm.shape[1] - round(overlap * 32000 / 24)
            )
            self.assertEqual(cont_on.sequence_audio.shape, (2, expected_len))
            self.assertAlmostEqual(cont_on.sequence_audio[0, 0].item(), 0.5, places=5)
            self.assertAlmostEqual(cont_on.sequence_audio[0, -1].item(), -0.2, places=5)

            cont_off = edit(rt_muted, cont_req, "clip.mp4", capture=False)
            self.assertIsNone(cont_off.audio)
            self.assertIsNone(cont_off.sequence_audio)
            self.assertEqual(cont_off.metrics["audio_source"], "silent")

    def test_empty_repair_records_attention_notice_and_rejects_pictures_in_tracked(
        self,
    ):
        import numpy as np

        from lsp.shot import _move_object, _tracked

        h3 = MODELS["minimax-h3"]
        vae = torch.nn.Module()
        vae.encoder = torch.nn.Module()
        vae.encoder.conv_in = torch.nn.Conv3d(3, 1, 3)
        frames = [Image.new("RGB", (384, 256), "black") for _ in range(124)]
        sample = Sample(h3, torch.zeros(h3.grid_shape((384, 256))))
        cue = {
            "phrase": "red",
            "frames": (0, 24),
            "mask_xyxy": (0, 0, 4, 4),
            "start": 0,
            "stop": 2,
            "layers": (0,),
            "bias": 1.5,
        }

        # _tracked with empty repair release: with & without cues, plus picture rejection before decode.
        reframe_cap, reframe_inputs = shot("reframe")
        reframe_inputs = reframe_inputs | {
            "resolution": "384x256",
            "prompt": "a red boat",
        }
        for with_cue in (False, True):
            cap_dict = reframe_cap.model_dump() | {
                "steps": 4,
                "program": {"op": "reframe", "repair": 0.5},
            }
            if with_cue:
                cap_dict["cues"] = (cue,)
            cap = Capability.model_validate(cap_dict)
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
            rt = Runtime.local(h3.id, h3.revision)
            fg = np.zeros((124, 256, 384), dtype=np.float32)
            depth = np.ones_like(fg)
            zero_release = torch.zeros(37, 16, 24)
            with (
                patch("lsp.shot.analyze", return_value=(fg, depth)),
                patch("lsp.shot.load_vae", return_value=vae),
                patch(
                    "lsp.shot._camera",
                    return_value=(sample, {"edit": "cam"}, zero_release),
                ),
                patch("lsp.shot.decode", return_value=frames),
            ):
                res = _tracked(rt, req, sample, frames, torch.zeros(124, 2), False)
            self.assertEqual(res.metrics["attention_events"], [])
            self.assertIs(res.metrics["attention_executed"], False)
            if with_cue:
                self.assertEqual(
                    res.metrics["attention_skipped"],
                    {
                        "reason": "repair_skipped",
                        "selections": 1,
                        "detail": "no editable repair cells; denoising and attention selections did not run",
                    },
                )
            else:
                self.assertNotIn("attention_skipped", res.metrics)

        # Picture references must be rejected in _tracked before decode when repair is skipped.
        rt_pic = Runtime.local(
            h3.id, h3.revision, pictures=[Image.new("RGB", (64, 64), "red")]
        )
        with (
            patch("lsp.shot.analyze", return_value=(fg, depth)),
            patch("lsp.shot.load_vae", return_value=vae),
            patch(
                "lsp.shot._camera",
                return_value=(sample, {"edit": "cam"}, zero_release),
            ),
            patch("lsp.shot.decode") as dec,
            self.assertRaisesRegex(ValueError, "picture references"),
        ):
            _tracked(rt_pic, req, sample, frames, torch.zeros(124, 2), False)
        dec.assert_not_called()

        # _move_object with empty repair release records attention notice & attention_skipped.
        move_cap, move_inputs = shot("move-object")
        move_inputs = move_inputs | {
            "resolution": "384x256",
            "prompt": "a red ball",
            "goal": None,
            "path": [[0, 0.2, 0.2], [1, 0.6, 0.2]],
        }
        for with_cue in (False, True):
            cap_dict = move_cap.model_dump() | {
                "steps": 4,
                "program": {"op": "move-object", "repair": 0.5},
            }
            if with_cue:
                cap_dict["cues"] = (cue,)
            cap = Capability.model_validate(cap_dict)
            req = Request.model_validate_json(
                json.dumps(
                    {
                        "capability": cap.model_dump(mode="json"),
                        "inputs": move_inputs,
                        "seed": 1,
                        "max_inference_steps": 4,
                    }
                )
            )
            rt = Runtime.local(h3.id, h3.revision)
            mask = np.zeros((124, 256, 384), dtype=np.float32)
            mask[:, 40:50, 40:50] = 1
            support = torch.zeros((124, 256, 384), dtype=torch.bool)
            support[0, 40, 40] = True
            with (
                patch("lsp.shot.track_group", return_value=mask),
                patch("lsp.shot.load_vae", return_value=vae),
                patch("lsp.shot.background_taps", return_value=None),
                patch(
                    "lsp.shot._object_layer",
                    return_value=(
                        (lambda x, o: x,) * 3,
                        torch.zeros_like(support).float(),
                        support,
                        {},
                    ),
                ),
                patch("lsp.shot.encode", return_value=sample),
                patch("lsp.object_motion.motion_release", return_value=zero_release),
                patch("lsp.shot.decode", return_value=frames),
            ):
                res = _move_object(rt, req, frames)
            self.assertEqual(res.metrics["attention_events"], [])
            self.assertIs(res.metrics["attention_executed"], False)
            if with_cue:
                self.assertEqual(
                    res.metrics["attention_skipped"],
                    {
                        "reason": "repair_skipped",
                        "selections": 1,
                        "detail": "no editable repair cells; denoising and attention selections did not run",
                    },
                )
            else:
                self.assertNotIn("attention_skipped", res.metrics)

    def test_cli_replay_enforces_weights_source_int8_and_audio_bindings(self):
        import os

        from lsp.community import community_source

        cap, inputs = shot("minimax-h3")
        h3 = cap.model
        upstream = {"repo": h3.id, "revision": h3.revision}
        req_dict = {
            "capability": cap.model_dump(mode="json"),
            "inputs": inputs,
            "seed": 42,
            "max_inference_steps": cap.steps,
        }
        base_report = {
            "request": req_dict,
            "custom_hook": False,
            "capability_digest": cap.digest,
            "weights_source": upstream,
            "int8_offload": False,
            "execution_plan": {
                "audio": True,
                "int8_offload": False,
                "weights_source": upstream,
            },
            "audio_source": "generated",
        }
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            recipe = root / "run.json"

            def run_replay(report, extra_flags=(), env=None):
                recipe.write_text(json.dumps(report))
                cmd = [
                    "lsp",
                    "replay",
                    str(recipe),
                    "--max-steps",
                    str(cap.steps),
                    "--output",
                    str(root / f"out-{len(list(root.iterdir()))}"),
                    *extra_flags,
                ]
                ctx_env = patch.dict(os.environ, env or {}, clear=False)
                with (
                    ctx_env,
                    patch("sys.argv", cmd),
                    patch.object(Runtime, "execute", autospec=True) as execute,
                    patch("sys.stderr"),
                    patch("builtins.print"),
                ):
                    main()
                    return execute

            # Exact match succeeds.
            ex = run_replay(base_report)
            ex.assert_called_once()
            self.assertTrue(ex.call_args.args[0].adapter.audio)
            self.assertFalse(ex.call_args.args[0].adapter.int8_offload)

            # Audio mismatch rejected before execute.
            with self.assertRaises(SystemExit):
                run_replay(base_report, extra_flags=("--no-audio",))
            muted_report = {
                **base_report,
                "execution_plan": {**base_report["execution_plan"], "audio": False},
                "audio_source": "silent",
            }
            with self.assertRaises(SystemExit):
                run_replay(muted_report)
            ex_muted = run_replay(muted_report, extra_flags=("--no-audio",))
            self.assertFalse(ex_muted.call_args.args[0].adapter.audio)

            # INT8 mismatch rejected before execute.
            with self.assertRaises(SystemExit):
                run_replay(base_report, extra_flags=("--int8-offload",))
            int8_report = {
                **base_report,
                "int8_offload": True,
                "execution_plan": {
                    **base_report["execution_plan"],
                    "int8_offload": True,
                },
            }
            with self.assertRaises(SystemExit):
                run_replay(int8_report)
            ex_int8 = run_replay(int8_report, extra_flags=("--int8-offload",))
            self.assertTrue(ex_int8.call_args.args[0].adapter.int8_offload)

            # Weights source mismatch rejected before execute (upstream vs community & bad revision).
            with self.assertRaises(SystemExit):
                run_replay(base_report, env={"LSP_H3_COMMUNITY_ONLY": "1"})
            comm_report = {
                **base_report,
                "weights_source": community_source(),
                "int8_offload": True,
                "execution_plan": {
                    **base_report["execution_plan"],
                    "weights_source": community_source(),
                    "int8_offload": True,
                },
            }
            with self.assertRaises(SystemExit):
                run_replay(comm_report, env={"LSP_H3_COMMUNITY_ONLY": "0"})
            ex_comm = run_replay(comm_report, env={"LSP_H3_COMMUNITY_ONLY": "1"})
            ex_comm.assert_called_once()

            # Contradictory audio metadata rejected.
            bad_audio = {
                **muted_report,
                "audio_source": "generated",
            }
            with self.assertRaises(SystemExit):
                run_replay(bad_audio, extra_flags=("--no-audio",))

    def test_cli_registry_run_wires_no_audio_and_int8_without_image_flags(self):
        from lsp.registry import Registry

        cap, inputs = shot("minimax-h3")
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            reg_dir = root / "reg"
            digest = Registry(reg_dir).export(cap)
            inp = root / "inputs.json"
            inp.write_text(json.dumps(inputs))
            cmd = [
                "lsp",
                "registry",
                "run",
                cap.id,
                cap.version,
                "--directory",
                str(reg_dir),
                "--sha256",
                digest,
                "--inputs",
                str(inp),
                "--max-steps",
                str(cap.steps),
                "--output",
                str(root / "out"),
                "--no-audio",
                "--int8-offload",
            ]
            with (
                patch("sys.argv", cmd),
                patch.object(Registry, "run") as run,
                patch("builtins.print"),
            ):
                main()
            rt = run.call_args.kwargs["runtime"]
            self.assertIsNotNone(rt)
            self.assertFalse(rt.adapter.audio)
            self.assertTrue(rt.adapter.int8_offload)

    def test_execute_records_weights_source_and_effective_int8_for_vae_and_denoised(
        self,
    ):
        import os

        from lsp.community import community_source

        reframe_cap, reframe_inputs = shot("reframe")
        h3 = reframe_cap.model
        frames = [Image.new("RGB", (384, 256), "black") for _ in range(124)]

        # VAE-only shot under community_only records community weights_source and int8_offload=False.
        rt_vae = Runtime.local(h3.id, h3.revision, int8_offload=True)
        vae_stub = Result(frames, {}, h3.revision)
        with (
            patch.dict(os.environ, {"LSP_H3_COMMUNITY_ONLY": "1"}),
            patch("lsp.shot.edit", return_value=vae_stub),
        ):
            res_vae = rt_vae.run(
                reframe_cap,
                inputs=reframe_inputs,
                seed=1,
                budget={"max_inference_steps": 0},
                source="clip.mp4",
            )
        self.assertEqual(res_vae.metrics["weights_source"], community_source())
        self.assertIs(res_vae.metrics["int8_offload"], False)

        # Denoised shot (events non-empty) under community_only records int8_offload=True even when adapter.int8_offload=False.
        setting_cap, setting_inputs = shot("change-setting")
        rt_comm = Runtime.local(h3.id, h3.revision, int8_offload=False)
        denoised_stub = Result(
            frames, {"events": [{"step": 0, "sigma": 0.5, "delta": 1.0}]}, h3.revision
        )
        with (
            patch.dict(os.environ, {"LSP_H3_COMMUNITY_ONLY": "1"}),
            patch("lsp.shot.edit", return_value=denoised_stub),
        ):
            res_comm = rt_comm.run(
                setting_cap,
                inputs=setting_inputs,
                seed=1,
                budget={"max_inference_steps": setting_cap.steps},
                source="clip.mp4",
            )
        self.assertEqual(res_comm.metrics["weights_source"], community_source())
        self.assertIs(res_comm.metrics["int8_offload"], True)

        # Denoised shot with upstream weights and explicit int8_offload=True records upstream + int8_offload=True.
        rt_int8 = Runtime.local(h3.id, h3.revision, int8_offload=True)
        denoised_stub2 = Result(
            frames, {"events": [{"step": 0, "sigma": 0.5, "delta": 1.0}]}, h3.revision
        )
        with (
            patch.dict(os.environ, {"LSP_H3_COMMUNITY_ONLY": "0"}),
            patch("lsp.shot.edit", return_value=denoised_stub2),
        ):
            res_int8 = rt_int8.run(
                setting_cap,
                inputs=setting_inputs,
                seed=1,
                budget={"max_inference_steps": setting_cap.steps},
                source="clip.mp4",
            )
        self.assertEqual(
            res_int8.metrics["weights_source"],
            {"repo": h3.id, "revision": h3.revision},
        )
        self.assertIs(res_int8.metrics["int8_offload"], True)

    def test_tracked_refine_return_preserves_components_manager_and_restores_devices(
        self,
    ):
        from types import SimpleNamespace

        import numpy as np

        from lsp.shot import _tracked

        reframe_cap, reframe_inputs = shot("reframe")
        cap = Capability.model_validate(
            reframe_cap.model_dump()
            | {
                "steps": 4,
                "program": {"op": "reframe", "repair": 0.5, "refine_return": True},
            }
        )
        req = Request.model_validate_json(
            json.dumps(
                {
                    "capability": cap.model_dump(mode="json"),
                    "inputs": reframe_inputs
                    | {
                        "resolution": "384x256",
                        "path": [[0, 0.5, 0.5], [0.5, 0.6, 0.5], [1, 0.5, 0.5]],
                    },
                    "seed": 1,
                    "max_inference_steps": 4,
                }
            )
        )
        h3 = cap.model
        frames = [Image.new("RGB", (384, 256), "black") for _ in range(124)]
        sample = Sample(h3, torch.zeros(h3.grid_shape((384, 256))))
        fg = np.zeros((124, 256, 384), dtype=np.float32)
        depth = np.ones_like(fg)
        release = torch.ones(37, 16, 24)
        guided_result = Result(frames, {}, h3.revision, sample)

        # 1. ComponentsManager auto-offload pipe MUST NOT receive raw .to("cpu") calls.
        class _NoMove(torch.nn.Module):
            def to(self, *args, **kwargs):
                raise AssertionError("must not bypass ComponentsManager with raw .to()")

        managed_vae = torch.nn.Conv3d(3, 1, 3).eval().requires_grad_(False)
        managed_pipe = SimpleNamespace(
            _components_manager=SimpleNamespace(_auto_offload_enabled=True),
            transformer=_NoMove(),
            text_encoder=_NoMove(),
            vae=managed_vae,
        )
        rt_managed = Runtime.local(h3.id, h3.revision)
        rt_managed.adapter.pipe = managed_pipe
        with (
            patch("lsp.shot.analyze", return_value=(fg, depth)),
            patch("lsp.shot._camera", return_value=(sample, {"edit": "cam"}, release)),
            patch("lsp.shot._guided", return_value=guided_result),
            patch("lsp.refine.refine_return", return_value=(sample, {"steps": 1})),
            patch("lsp.shot.decode", return_value=frames),
            patch.object(rt_managed.adapter, "load", return_value=managed_pipe),
        ):
            res = _tracked(rt_managed, req, sample, frames, torch.zeros(124, 2), False)
        self.assertEqual(res.metrics["return_refinement"], {"steps": 1})

        # 2. Unmanaged pipe that moves components MUST restore their original devices in finally.
        moves = []

        class _TrackedMod(torch.nn.Module):
            def __init__(self, label, initial):
                super().__init__()
                self.label = label
                self._dev = torch.device(initial)
                self.w = torch.nn.Parameter(torch.zeros(1), requires_grad=False)

            @property
            def device(self):
                return self._dev

            def to(self, dev, *args, **kwargs):
                self._dev = torch.device(dev)
                moves.append((self.label, self._dev.type))
                return self

        tr = _TrackedMod("tr", "cuda:0")
        te = _TrackedMod("te", "cuda:0")
        plain_vae = _TrackedMod("vae", "cpu")
        plain_pipe = SimpleNamespace(transformer=tr, text_encoder=te, vae=plain_vae)
        rt_plain = Runtime.local(h3.id, h3.revision)
        rt_plain.adapter.pipe = plain_pipe

        def fake_module_device(mod):
            return getattr(mod, "_dev", torch.device("cpu"))

        with (
            patch("lsp.shot.analyze", return_value=(fg, depth)),
            patch("lsp.shot._camera", return_value=(sample, {"edit": "cam"}, release)),
            patch("lsp.shot._guided", return_value=guided_result),
            patch("lsp.refine.refine_return", side_effect=RuntimeError("boom")),
            patch("lsp.shot._module_device", side_effect=fake_module_device),
            patch("lsp.shot._vae_device", side_effect=fake_module_device),
            patch.object(rt_plain.adapter, "load", return_value=plain_pipe),
            self.assertRaisesRegex(RuntimeError, "boom"),
        ):
            _tracked(rt_plain, req, sample, frames, torch.zeros(124, 2), False)

        # Even on exception, transformer, text_encoder, and vae are restored to their original devices!
        self.assertEqual(tr.device.type, "cuda")
        self.assertEqual(te.device.type, "cuda")
        self.assertEqual(plain_vae.device.type, "cpu")
        self.assertEqual(
            moves,
            [
                ("tr", "cpu"),
                ("te", "cpu"),
                ("vae", "cuda"),
                ("vae", "cpu"),
                ("te", "cuda"),
                ("tr", "cuda"),
            ],
        )

    def test_camera_expands_odd_disocclusion_to_2x2_patches_with_repair_strength_and_vetoes_locked(
        self,
    ):
        import numpy as np

        from lsp.ops import _align_release_to_patches
        from lsp.shot import _camera

        reframe_cap, reframe_inputs = shot("reframe")
        cap = Capability.model_validate(
            reframe_cap.model_dump()
            | {
                "steps": 16,
                "program": {"op": "reframe", "repair": 0.65, "clean": True},
            }
        )
        req = Request.model_validate_json(
            json.dumps(
                {
                    "capability": cap.model_dump(mode="json"),
                    "inputs": reframe_inputs | {"resolution": "384x256"},
                    "seed": 7,
                    "max_inference_steps": 16,
                }
            )
        )
        h3 = cap.model
        frames = [Image.new("RGB", (384, 256), "black") for _ in range(124)]
        sample = Sample(h3, torch.zeros(h3.grid_shape((384, 256))))
        fg = np.zeros((124, 256, 384), dtype=np.float32)
        # Foreground occupies cell (4, 20), sharing 2x2 patch (4:6, 20:22) with missing col 21.
        fg[:, 64:80, 320:336] = 1.0
        depth = np.ones_like(fg)
        vae = torch.nn.Module()
        vae.encoder = torch.nn.Module()
        vae.encoder.conv_in = torch.nn.Conv3d(3, 1, 3)

        def fake_encoder_camera(
            foreground,
            disparity,
            offsets,
            *,
            background=None,
            rigid_layers=(),
            exposure=None,
        ):
            assert exposure is not None
            # Odd 1-cell strip on left (col 0) and odd 3-cell strip on right (cols 21..23).
            exposure[0, :, :, 0:16] = True
            exposure[0, :, :, 336:384] = True
            # Fixed layer occupies cell (0, 1), sharing 2x2 patch (0:2, 0:2) with missing col 0.
            exposure[1, :, 0:16, 16:32] = True
            return (lambda x, o: x,) * 3

        with (
            patch("lsp.shot.background_taps", return_value=None),
            patch("lsp.shot.encoder_camera", side_effect=fake_encoder_camera),
            patch("lsp.shot.encode", return_value=sample),
        ):
            _, camera, release = _camera(
                req, sample, frames, fg, depth, vae, torch.zeros(124, 2), capture=True
            )

        self.assertIsNotNone(release)
        self.assertTrue(torch.equal(_align_release_to_patches(release), release))
        # Unprotected odd strips expand outward to full 2x2 patches honoring program.repair (0.65)!
        self.assertTrue((release[:, 2:16, 0:2] == 0.65).all())
        self.assertTrue((release[:, 0:4, 20:24] == 0.65).all())
        self.assertTrue((release[:, 6:16, 20:24] == 0.65).all())
        self.assertTrue((release[:, 4:6, 22:24] == 0.65).all())
        # Shared patches with fixed (0, 1) and foreground (4, 20), plus unexposed cells, stay at 0.0!
        self.assertFalse(release[:, 0:2, 0:2].any())
        self.assertFalse(release[:, 4:6, 20:22].any())
        self.assertFalse(release[:, :, 2:20].any())
        self.assertEqual(camera["disocclusion"]["cells"], int((release > 0).sum()))

    def test_guided_clean_aligns_release_before_gpu_and_matches_metrics(self):
        from lsp.ops import _align_release_to_patches

        cap, inputs = shot("change-setting")
        cap = cap.model_copy(
            update={"program": cap.program.model_copy(update={"clean": True})}
        )
        req = Request.model_validate_json(
            json.dumps(
                {
                    "capability": cap.model_dump(mode="json"),
                    "inputs": inputs,
                    "seed": 42,
                    "max_inference_steps": cap.steps,
                }
            )
        )
        src = Sample(cap.model, torch.zeros(1, 24, 37, 16, 24))

        # 1. Single 16x16 cell under clean=True MUST fail closed BEFORE runtime.execute!
        sub_patch = torch.zeros(37, 16, 24)
        sub_patch[0, 0, 0] = 0.8

        class FailIfCalled:
            def execute(self, *args, **kwargs):
                raise AssertionError(
                    "runtime.execute must not run on empty aligned release"
                )

        with self.assertRaisesRegex(ValueError, "no editable latent cells"):
            _guided(FailIfCalled(), req, src, sub_patch)

        # 2. One aligned 2x2 patch + one stray single cell: _guided aligns before execute,
        #    so guided_cells["editable"] and result.release reflect ONLY the 4 surviving cells!
        mixed = torch.zeros(37, 16, 24)
        mixed[0, 0:2, 0:2] = 0.8
        mixed[0, 2, 2] = 0.8
        expected_aligned = _align_release_to_patches(mixed)

        class AlignedSampler:
            def execute(self, inner_req, hook, capture):
                out = src.grid.clone()
                out[:, :, expected_aligned > 0] = 1.0
                return Result([], {}, src.model.revision, Sample(src.model, out))

        res = _guided(AlignedSampler(), req, src, mixed)
        self.assertTrue(torch.equal(res.release, expected_aligned))
        self.assertEqual(res.metrics["guided_cells"]["editable"], 4)
        self.assertTrue(res.metrics["guided_cells"]["locked_unchanged"])

    def test_move_object_propagates_shadow_halo_to_motion_release_and_guided(self):
        import numpy as np

        from lsp.ops import _align_release_to_patches
        from lsp.shot import _move_object

        move_cap, move_inputs = shot("move-object")
        cap = Capability.model_validate(
            move_cap.model_dump()
            | {
                "steps": 4,
                "program": {"op": "move-object", "repair": 0.65, "clean": True},
            }
        )
        req = Request.model_validate_json(
            json.dumps(
                {
                    "capability": cap.model_dump(mode="json"),
                    "inputs": move_inputs
                    | {
                        "resolution": "384x256",
                        "prompt": "sunlit street",
                        "goal": None,
                        "path": [[0, 272 / 384, 112 / 256], [1, 272 / 384, 112 / 256]],
                    },
                    "seed": 3,
                    "max_inference_steps": 4,
                }
            )
        )
        h3 = cap.model
        frames = [Image.new("RGB", (384, 256), "black") for _ in range(124)]
        sample = Sample(h3, torch.zeros(h3.grid_shape((384, 256))))
        vae = torch.nn.Module()
        vae.encoder = torch.nn.Module()
        vae.encoder.conv_in = torch.nn.Conv3d(3, 1, 3)
        rt = Runtime.local(h3.id, h3.revision)

        matte = np.zeros((124, 256, 384), dtype=np.float32)
        matte[:, 96:112, 64:80] = 1.0  # cell (6, 4) -> patch (6:8, 4:6)
        target = torch.zeros((124, 256, 384), dtype=torch.float32)
        target[:, 96:112, 256:272] = 1.0  # cell (6, 16) -> patch (6:8, 16:18)
        support = (torch.from_numpy(matte) > 0) | (target > 0)
        captured_release = []

        def fake_guided(_rt, _req, _draft, release):
            captured_release.append(release.clone())
            return Result(
                frames,
                {"guided_cells": {"editable": int((release > 0).sum())}},
                h3.revision,
                sample,
            )

        with (
            patch("lsp.shot.track_group", return_value=matte),
            patch("lsp.shot.load_vae", return_value=vae),
            patch("lsp.shot.background_taps", return_value=None),
            patch(
                "lsp.shot._object_layer",
                return_value=((lambda x, o: x,) * 3, target, support, {}),
            ),
            patch("lsp.shot.encode", return_value=sample),
            patch("lsp.shot._guided", side_effect=fake_guided),
        ):
            res = _move_object(rt, req, frames)

        self.assertEqual(res.metrics["shadow_halo"], 1)
        self.assertEqual(res.metrics["halo_strength"], 0.65)
        self.assertEqual(len(captured_release), 1)
        rel = captured_release[0]
        self.assertTrue(torch.equal(_align_release_to_patches(rel), rel))
        # Vacated patch + 1-patch cast-shadow ring unlocked at repair=0.65.
        self.assertTrue((rel[:, 4:10, 2:8] == 0.65).all())
        # Destination core patch (6:8, 16:18) stays strictly locked while its contact-shadow ring is unlocked!
        self.assertFalse(rel[:, 6:8, 16:18].any())
        self.assertTrue((rel[:, 4:6, 14:20] == 0.65).all())
        self.assertTrue((rel[:, 8:10, 14:20] == 0.65).all())
        self.assertTrue((rel[:, 6:8, 14:16] == 0.65).all())
        self.assertTrue((rel[:, 6:8, 18:20] == 0.65).all())

        # With repair=1.0, core vacated patch (6:8, 4:6) gets 1.0 while outer shadow/contact halos stay capped at 0.65!
        cap_full = Capability.model_validate(
            move_cap.model_dump()
            | {
                "steps": 4,
                "program": {"op": "move-object", "repair": 1.0, "clean": True},
            }
        )
        req_full = Request.model_validate_json(
            json.dumps(
                {
                    "capability": cap_full.model_dump(mode="json"),
                    "inputs": move_inputs
                    | {
                        "resolution": "384x256",
                        "prompt": "sunlit street",
                        "goal": None,
                        "path": [[0, 272 / 384, 112 / 256], [1, 272 / 384, 112 / 256]],
                    },
                    "seed": 3,
                    "max_inference_steps": 4,
                }
            )
        )
        captured_release.clear()
        with (
            patch("lsp.shot.track_group", return_value=matte),
            patch("lsp.shot.load_vae", return_value=vae),
            patch("lsp.shot.background_taps", return_value=None),
            patch(
                "lsp.shot._object_layer",
                return_value=((lambda x, o: x,) * 3, target, support, {}),
            ),
            patch("lsp.shot.encode", return_value=sample),
            patch("lsp.shot._guided", side_effect=fake_guided),
        ):
            res_full = _move_object(rt, req_full, frames)
        self.assertEqual(res_full.metrics["shadow_halo"], 1)
        self.assertEqual(res_full.metrics["halo_strength"], 0.65)
        rel_full = captured_release[0]
        self.assertTrue((rel_full[:, 6:8, 4:6] == 1.0).all())
        self.assertTrue(torch.allclose(rel_full[:, 4:6, 2:8], torch.tensor(0.65)))
        self.assertTrue(torch.allclose(rel_full[:, 8:10, 14:20], torch.tensor(0.65)))
        self.assertFalse(rel_full[:, 6:8, 16:18].any())

        # Fail closed when release is all 1.0 in BOTH _guided (before runtime.execute)
        # AND _move_object (pre-GPU before encode and _guided on a full-frame remove at repair=1.0)!
        class FailIfCalled:
            def execute(self, *args, **kwargs):
                raise AssertionError("runtime.execute must not run on all-1 release")

        with self.assertRaisesRegex(ValueError, "leaves no reference context"):
            _guided(FailIfCalled(), req, sample, torch.ones(37, 16, 24))

        rm_cap = Capability.model_validate(
            move_cap.model_dump()
            | {
                "steps": 4,
                "program": {
                    "op": "move-object",
                    "mode": "remove",
                    "repair": 1.0,
                    "clean": True,
                },
            }
        )
        rm_req = Request.model_validate_json(
            json.dumps(
                {
                    "capability": rm_cap.model_dump(mode="json"),
                    "inputs": move_inputs
                    | {
                        "resolution": "384x256",
                        "prompt": "empty street",
                        "goal": None,
                        "path": [],
                    },
                    "seed": 3,
                    "max_inference_steps": 4,
                }
            )
        )
        giant_matte = np.zeros((124, 256, 384), dtype=np.float32)
        giant_matte[:, 16:240, 16:368] = 1.0
        giant_support = torch.from_numpy(giant_matte) > 0
        with (
            patch("lsp.shot.track_group", return_value=giant_matte),
            patch("lsp.shot.load_vae", return_value=vae),
            patch("lsp.shot.background_taps", return_value=None),
            patch(
                "lsp.shot._object_layer",
                return_value=(
                    (lambda x, o: x,) * 3,
                    torch.zeros_like(giant_support, dtype=torch.float32),
                    giant_support,
                    {},
                ),
            ),
            patch(
                "lsp.shot.encode",
                side_effect=AssertionError("must fail before encode on all-1 release"),
            ),
            patch(
                "lsp.shot._guided",
                side_effect=AssertionError("must fail before _guided on all-1 release"),
            ),
            self.assertRaisesRegex(ValueError, "leaves no reference context"),
        ):
            _move_object(rt, rm_req, frames)
