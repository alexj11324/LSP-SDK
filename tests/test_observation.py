import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from lsp.observation import observe_motion


class ObservationTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.source = self.root / "source.mp4"
        self.video = self.root / "video.mp4"
        self.source.write_bytes(b"source bytes")
        self.video.write_bytes(b"export bytes")
        self.output = self.root / "measurements.json"
        self.run = {
            "media": "video.mp4",
            "fps": 24,
            "sha256": hashlib.sha256(self.video.read_bytes()).hexdigest(),
            "source_sha256": hashlib.sha256(self.source.read_bytes()).hexdigest(),
            "motion": {
                "frames": [14, 17],
                "source": [[t, 0.1, 0.1] for t in (0, 0.5, 1)],
                "target": [[t, 0.5, 0.5] for t in (0, 0.5, 1)],
            },
            "request": {
                "inputs": {"target_region": [0.25, 0, 0.75, 0.5]},
                "capability": {"program": {"motion_frames": [14, 17]}},
            },
        }
        self.write_run()
        self.frames = np.zeros((124, 4, 8, 3), np.uint8)
        for i in range(3):
            self.frames[14 + i, 1, 5 - i, 0] = 255
        self.decode = self.enterContext(
            patch(
                "lsp.observation.read_clip",
                return_value=(None, self.frames, {"sha256": self.run["sha256"]}),
            )
        )

    def write_run(self):
        (self.root / "run.json").write_text(json.dumps(self.run))

    def test_only_output_pixels_and_one_seed_reach_tracker(self):
        def tracker(frames, boxes, *, device):
            self.assertEqual(device, "cpu")
            self.assertEqual(boxes, [(0, 2, 0, 6, 2)])
            self.assertEqual(frames.shape, (3, 4, 8, 3))
            return (frames[..., 0] == 255).astype(np.float32)

        report = observe_motion(
            self.source, self.root, tracker=tracker, device="cpu", save=True
        )
        self.decode.assert_called_once_with(self.video)
        self.assertEqual(report, json.loads(self.output.read_text()))
        self.assertEqual(
            report["observed"],
            [[5.5 / 8, 1.5 / 4], [4.5 / 8, 1.5 / 4], [3.5 / 8, 1.5 / 4]],
        )
        self.assertTrue(report["complete"])
        self.assertEqual(report["motion_frames"], [14, 17])
        self.assertEqual((report["frames"], report["fps"]), (124, 24))
        for key in ("sha256", "source_sha256"):
            self.assertEqual(report[key], self.run[key])
        self.run["motion"]["target"] = self.run["motion"]["source"]
        self.write_run()
        self.assertEqual(
            observe_motion(self.source, self.root, tracker=tracker, device="cpu"),
            report,
        )
        with self.assertRaises(FileExistsError):
            observe_motion(
                self.source, self.root, tracker=tracker, device="cpu", save=True
            )

    def test_missing_detection_stays_missing_and_blocks_export(self):
        masks = self.frames[14:17, ..., 0] > 0
        masks[1] = False
        with patch("lsp.vision.track_group") as sam:
            report = observe_motion(self.source, self.root, masks=masks)
            self.assertEqual(
                report["observed"], [[5.5 / 8, 1.5 / 4], None, [3.5 / 8, 1.5 / 4]]
            )
            self.assertFalse(report["complete"])
            with self.assertRaisesRegex(ValueError, "missing"):
                observe_motion(self.source, self.root, masks=masks, save=True)
            self.assertFalse(self.output.exists())
            sam.assert_not_called()

    def test_default_tracker_and_explicit_normalized_box(self):
        masks = np.zeros((3, 4, 8), dtype=np.float32)
        masks[0, 0, 0] = 0.5
        masks[1] = 0.49
        with patch("lsp.vision.track_group", return_value=masks) as sam:
            report = observe_motion(self.source, self.root, box=(0, 0, 0.25, 1))
            self.assertEqual(sam.call_args.args[1], [(0, 0, 0, 2, 4)])
            self.assertEqual(report["observed"], [[0.5 / 8, 0.5 / 4], None, None])

    def test_digests_and_manifest_checked_before_decode(self):
        for path in (self.source, self.video):
            original = path.read_bytes()
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "sha256"):
                observe_motion(self.source, self.root)
            path.write_bytes(original)
        self.run["motion"]["target"][1][0] = 1
        self.write_run()
        with self.assertRaisesRegex(ValueError, "target"):
            observe_motion(self.source, self.root)
        self.decode.assert_not_called()

    def test_bad_tracker_outputs_rejected(self):
        for bad in (np.zeros((2, 4, 8), bool), np.full((3, 4, 8), np.nan, np.float32)):
            with self.assertRaises(ValueError):
                observe_motion(self.source, self.root, masks=bad)

    def test_visible_target_errors_are_measured_even_if_the_plan_hits(self):
        motion = self.run.pop("motion")
        motion["goal"] = {
            "targets": [{"frame": 15, "xy": [0.5, 0.5], "tolerance_px": 0.6}]
        }
        self.run["objects"] = {"actor": motion}
        self.write_run()
        masks = self.frames[14:17, ..., 0] > 0
        report = observe_motion(self.source, self.root, masks=masks, subject="actor")
        self.assertTrue(report["plan"]["passed"])
        self.assertFalse(report["evaluation"]["passed"])
        self.assertEqual(report["evaluation"]["targets"][0]["offset_px"], [0.5, -0.5])
        masks[1] = False
        missing = observe_motion(self.source, self.root, masks=masks, subject="actor")
        self.assertEqual(missing["missing_in_view"], [15])
        self.assertIsNone(missing["evaluation"]["targets"][0]["offset_px"])
        self.assertFalse(missing["evaluation"]["passed"])

    def test_sequence_uses_the_persistent_origin_not_the_deleted_intermediate(self):
        original = self.run["source_sha256"]
        self.run["source_sha256"] = "f" * 64
        self.run["shot_sequence"] = {"origin": {"source_sha256": original}}
        self.write_run()
        masks = self.frames[14:17, ..., 0] > 0
        report = observe_motion(self.source, self.root, masks=masks)
        self.assertEqual(report["source_sha256"], original)
        self.assertEqual(report["last_step_source_sha256"], "f" * 64)
        with self.assertRaisesRegex(ValueError, "OpenFilm"):
            observe_motion(self.source, self.root, masks=masks, save=True)
        self.source.write_bytes(b"wrong")
        with self.assertRaisesRegex(ValueError, "source_sha256"):
            observe_motion(self.source, self.root, masks=masks)

    def test_a_missing_middle_frame_requires_explicit_visibility_evidence(self):
        motion = self.run["motion"]
        motion["target"] = [[0, 0.1, 0.5], [0.5, 0.5, 0.5], [1, 0.9, 0.5]]
        motion["goal"] = {"min_span_x": 0.5, "direction": "right"}
        self.write_run()
        masks = np.zeros((3, 4, 8), bool)
        masks[0, 2, 0] = masks[2, 2, 7] = True
        report = observe_motion(self.source, self.root, masks=masks)
        self.assertFalse(report["evaluation"]["passed"])
        self.assertEqual(report["missing_in_view"], [15])
        self.assertEqual(report["evaluation"]["travel_px"], 0)
        motion["occluded"] = [False, True, False]
        self.write_run()
        covered = observe_motion(self.source, self.root, masks=masks)
        self.assertTrue(covered["evaluation"]["passed"])
        self.assertEqual(covered["missing_in_view"], [])
        del motion["occluded"]
        motion["framing"] = "clip"
        motion["target"][1][2] = -1
        self.write_run()
        self.assertTrue(
            observe_motion(self.source, self.root, masks=masks)["evaluation"]["passed"]
        )

    def test_copy_uses_projected_output_seed_or_requires_an_observation(self):
        motion = self.run["motion"]
        motion.update(mode="copy", output_seed=[0.75, 0.0, 1.0, 0.5])
        self.write_run()
        with patch(
            "lsp.vision.track_group", return_value=self.frames[14:17, ..., 0] > 0
        ) as track:
            observe_motion(self.source, self.root)
            self.assertEqual(track.call_args.args[1], [(0, 6, 0, 8, 2)])
            motion["output_seed"] = None
            self.write_run()
            with self.assertRaisesRegex(ValueError, "no visible output seed"):
                observe_motion(self.source, self.root)
            track.assert_called_once()

    def test_hardened_run_json_anti_cheat_resolution_goal_and_null_guards(self):
        # 1. Symlinked run.json is refused.
        real_run = self.root / "real_run.json"
        real_run.write_text(json.dumps(self.run))
        (self.root / "run.json").unlink()
        (self.root / "run.json").symlink_to(real_run)
        with self.assertRaisesRegex(ValueError, "regular"):
            observe_motion(self.source, self.root)
        (self.root / "run.json").unlink()
        self.write_run()

        # 2. Pixel-edit markers and weight mismatches fail closed before decode.
        for bad_fields, pattern in (
            ({"sample_stage": "pre_rgb"}, "pixel-edited"),
            ({"rgb_seam_width": 12}, "pixel-edited"),
            ({"weights_before": "a" * 64, "weights_after": "b" * 64}, "weights"),
            (
                {"encoder": {"weights_before": "a" * 64, "weights_after": "b" * 64}},
                "weights",
            ),
        ):
            with self.subTest(bad_fields=bad_fields):
                (self.root / "run.json").write_text(json.dumps(self.run | bad_fields))
                with self.assertRaisesRegex(ValueError, pattern):
                    observe_motion(self.source, self.root)
        self.decode.assert_not_called()
        self.write_run()

        # 3. Goal cross-check: request goal cannot be dropped or weakened in motion.
        strict_goal = {"min_span_x": 0.5, "direction": "right"}
        weak_goal = {"min_span_x": 0.1, "direction": "right"}
        self.run["request"]["inputs"]["goal"] = strict_goal
        self.write_run()
        with self.assertRaisesRegex(ValueError, "dropped"):
            observe_motion(self.source, self.root)
        self.run["motion"]["goal"] = weak_goal
        self.write_run()
        with self.assertRaisesRegex(ValueError, "does not match"):
            observe_motion(self.source, self.root)
        self.run["request"]["inputs"].pop("goal")
        self.run["motion"].pop("goal")

        # 4. Resolution passed into read_clip and checked against decoded frames.
        self.run["request"]["inputs"]["resolution"] = "384x256"
        self.write_run()
        masks_384 = np.zeros((3, 256, 384), dtype=np.float32)
        masks_384[:, 10:20, 10:20] = 1.0
        frames_384 = np.zeros((124, 256, 384, 3), dtype=np.uint8)
        with patch(
            "lsp.observation.read_clip",
            return_value=(None, frames_384, {"sha256": self.run["sha256"]}),
        ) as rc:
            observe_motion(self.source, self.root, masks=masks_384)
            rc.assert_called_once_with(self.video, (384, 256))
        # Mismatched decoded size fails closed even if read_clip returned wrong dims.
        with self.assertRaisesRegex(ValueError, "resolution"):
            observe_motion(self.source, self.root, masks=self.frames[14:17, ..., 0] > 0)
        self.run["request"]["inputs"].pop("resolution")

        # 5. Explicit JSON nulls are handled cleanly without AttributeError.
        null_run = dict(self.run, request=None, shot_sequence=None, encoder=None)
        (self.root / "run.json").write_text(json.dumps(null_run))
        report = observe_motion(
            self.source, self.root, masks=self.frames[14:17, ..., 0] > 0
        )
        self.assertTrue(report["complete"])

    def test_subject_plan_fails_closed_on_invalid_h3_resolution(self):
        from lsp.analysis import Track
        from lsp.subject import Subject

        frames = np.zeros((5, 360, 640, 3), dtype=np.uint8)
        matte = np.zeros((5, 360, 640), dtype=np.float32)
        matte[:, 100:140, 200:240] = 1.0
        track = Track("actor", matte, frames, False, "cpu")
        subject = Subject(track, 24)
        subject.move([(0, 0.3, 0.3), (1, 0.6, 0.3)])
        with self.assertRaisesRegex(ValueError, "unsupported H3 resolution"):
            subject.plan()

        removed = Subject(track, 24)
        removed.remove()
        with self.assertRaisesRegex(ValueError, "unsupported H3 resolution"):
            removed.plan()

        # Valid H3 resolutions succeed and preserve exact resolution.
        for width, height in ((384, 256), (1344, 768)):
            h3_frames = np.zeros((2, height, width, 3), dtype=np.uint8)
            h3_matte = np.zeros((2, height, width), dtype=np.float32)
            h3_matte[:, 20:40, 20:40] = 1.0
            h3_subj = Subject(Track("ok", h3_matte, h3_frames, False, "cpu"), 24)
            h3_subj.move([(0, 0.2, 0.2), (1, 0.5, 0.2)])
            planned = h3_subj.plan()
            self.assertEqual(planned.resolution, f"{width}x{height}")
