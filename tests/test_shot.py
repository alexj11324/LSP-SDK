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
