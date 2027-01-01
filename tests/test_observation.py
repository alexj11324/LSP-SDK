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
