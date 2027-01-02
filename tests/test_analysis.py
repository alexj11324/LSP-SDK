import json
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import torch

from lsp.analysis import Analysis, Track, analyze


class AnalysisTests(TestCase):
    def setUp(self):
        self.frames = np.zeros((5, 16, 32, 3), dtype=np.uint8)
        self.mask = np.zeros(self.frames.shape[:3], np.float32)
        self.mask[:, 4:12, 4:12] = 1

    def test_callbacks_receive_readonly_snapshots_without_freezing_the_source(self):
        source = np.arange(self.frames.size, dtype=np.uint8).reshape(self.frames.shape)[
            :, :, ::-1
        ]
        original = source.copy()
        calls = []

        def check(name, pixels):
            calls.append(name)
            self.assertTrue(source.flags.writeable)
            self.assertFalse(pixels.flags.writeable)
            self.assertTrue(pixels.flags.c_contiguous)
            self.assertFalse(np.shares_memory(source, pixels))
            np.testing.assert_array_equal(
                pixels, original[0] if pixels.ndim == 3 else original
            )
            with self.assertRaises(ValueError):
                pixels[...] = 255
            with self.assertRaises(ValueError):
                pixels.setflags(write=True)

        def tracker(frames, parts, *, device):
            check("tracker", frames)
            return self.mask

        scene = analyze(
            source,
            device="cpu",
            depth=lambda frames: check("depth", frames) or self.mask,
            detector=lambda frame, name: check("detector", frame) or (4, 4, 12, 12),
            tracker=tracker,
            pose=lambda frames, matte: (
                check("pose", frames) or np.zeros((5, 17, 3), np.float32)
            ),
        )
        self.assertEqual(scene.find("subject").pose.shape, (5, 17, 3))
        self.assertEqual(calls, ["depth", "detector", "tracker", "pose"])
        self.assertTrue(source.flags.writeable)
        np.testing.assert_array_equal(source, original)

    def test_builtin_tracker_can_convert_readonly_input_to_tensor(self):
        self.frames.flags.writeable = False

        def logits(frames, box, device):
            self.assertTrue(frames.flags.writeable)
            self.assertFalse(np.shares_memory(frames, self.frames))
            tensor = torch.from_numpy(frames)
            return torch.full((len(tensor), 1, 1, 16, 32), 2.0)

        with patch("lsp.vision._track_masks", side_effect=logits):
            analyze(self.frames, subjects={"subject": (4, 4, 12, 12)}, device="cpu")
        self.assertFalse(self.frames.flags.writeable)

    def test_masks_without_models_and_partial_visibility(self):
        self.mask[1:3] = 0.01
        with (
            patch("lsp.vision.track_group") as sam,
            patch("lsp.vision._disparity") as depth,
            patch("lsp.analysis._detector") as detect,
        ):
            scene = analyze(self.frames, subjects={"lead": self.mask}, fps=30)
            self.assertIsInstance(scene, Analysis)
            track = scene.find("lead")
            self.assertIsInstance(track, Track)
            self.assertIs(track, scene.tracks["lead"])
            self.assertEqual(scene.fps, 30)
            self.assertEqual(track.visible, ((0, 1), (3, 5)))
            self.assertEqual(track.lost, ((1, 3),))
            self.assertEqual(
                track.centers, ((0.25, 0.5), None, None, (0.25, 0.5), (0.25, 0.5))
            )
            self.assertIsNone(track.pose)
            self.assertIsNone(scene.occlusions)
            self.assertIsNone(scene.depth)
            np.testing.assert_array_equal(scene.camera_offsets, 0)
            for loader in (sam, depth, detect):
                loader.assert_not_called()

    def test_camera_direction_accumulation_and_reset(self):
        first = np.random.default_rng(12).integers(
            0, 125, size=(32, 48, 3), dtype=np.uint8
        )
        frames = np.stack(
            [
                first,
                np.roll(first, (3, -4), (0, 1)),
                np.roll(first, (6, -8), (0, 1)),
                first + 130,
                np.roll(first + 130, 2, 1),
            ]
        )
        scene = analyze(frames)
        self.assertEqual(scene.cuts, (3,))
        np.testing.assert_allclose(
            scene.camera_offsets,
            [(0, 0), (-4 / 48, 3 / 32), (-8 / 48, 6 / 32), (0, 0), (2 / 48, 0)],
        )

    def test_overlaps_with_depth_and_ambiguous_order(self):
        other = np.roll(self.mask, 4, axis=2)
        d = np.zeros_like(other)
        d[0, :, :8] = 1
        d[1, :, 12:] = 1
        scene = analyze(
            self.frames, subjects={"left": self.mask, "right": other}, depth=lambda _: d
        )
        self.assertEqual(
            scene.occlusions[:3], ((("left", "right"),), (("right", "left"),), ())
        )
        self.assertTrue(np.array_equal(scene.find("left").matte, self.mask))

    def test_text_query_detects_late_entry_once_per_shot(self):
        self.frames[3:] = 255
        boxes = Mock(
            side_effect=[
                None,
                (1, 1, 3, 3),
                {"box": (10, 2, 14, 4), "confidence": np.float32(0.75)},
            ]
        )
        calls = []

        def track(frames, parts, *, device):
            calls.append((len(frames), parts, device))
            out = np.zeros(frames.shape[:3], dtype=np.float32)
            for i, l, t, r, b in parts:
                out[i:, t:b, l:r] = 1
            return out

        scene = analyze(
            self.frames,
            subjects={"rig": [(2, 1, 5, 6), (1, 6, 1, 9, 3)]},
            detector=boxes,
            tracker=track,
            device="cpu",
        )
        self.assertEqual(scene.find("rig").lost, ((3, 5),))
        self.assertEqual(scene.find("rig").matte[1].sum(), 21)
        boxes.assert_not_called()
        before = scene.camera_offsets
        with self.assertWarnsRegex(UserWarning, "identity is unverified"):
            track = scene.find("person")
        report = json.loads(json.dumps(track.describe(), allow_nan=False))
        self.assertFalse(report["cross_shot_verified"])
        self.assertEqual([b["frame"] for b in report["bindings"]], [1, 3])
        self.assertEqual([b["confidence"] for b in report["bindings"]], [None, 0.75])
        self.assertTrue(
            all(
                b["identity"] == "unverified" and b["source"] == "external_detector"
                for b in track.bindings
            )
        )
        self.assertEqual(scene.find("rig").bindings[0]["source"], "box")
        self.assertEqual(scene.find("rig").bindings[0]["tracker"], "external")
        self.assertEqual(scene.find("rig").bindings[1]["identity"], "unobserved")
        self.assertIs(track, scene.find("person"))
        self.assertIsNot(before, scene.camera_offsets)
        self.assertEqual(track.visible, ((1, 5),))
        self.assertEqual(
            calls[1:], [(3, [(1, 1, 1, 3, 3)], "cpu"), (2, [(0, 10, 2, 14, 4)], "cpu")]
        )
        self.assertEqual(boxes.call_count, 3)
        self.assertEqual(boxes.call_args.args[1], "person")
        self.assertEqual(scene.find("rig").matte[1].sum(), 21)
        corrected = scene.rebind(
            "person", (4, 4, 10, 10), shot=1, description="lead actor"
        )
        self.assertIs(scene.find("person"), corrected)
        self.assertEqual(boxes.call_count, 3)
        self.assertEqual(corrected.bindings[0], track.bindings[0])
        binding = corrected.bindings[1]
        self.assertEqual(
            (binding["description"], binding["identity"], binding["frame"]),
            ("lead actor", "manual", 3),
        )
        self.assertIsNone(binding["confidence"])
        self.assertEqual(binding["prompts"], [[3, 4, 4, 10, 10]])
        self.assertEqual(corrected.matte[3, 4, 4], 1)
        self.assertEqual(track.matte[3, 4, 4], 0)

    def test_mask_rebinding_splits_records_atomically_without_inference(self):
        self.frames[3:] = 255
        detector, tracker = Mock(), Mock()
        scene = analyze(
            self.frames,
            subjects={"actor": self.mask},
            detector=detector,
            tracker=tracker,
        )
        original = scene.find("actor")
        self.assertEqual([b["frame"] for b in original.bindings], [0, 3])
        self.assertEqual(original.bindings[0]["source"], "mask")
        before = scene.camera_offsets
        changed = scene.rebind("actor", np.roll(self.mask[1:2], 8, axis=2), span=(1, 2))
        self.assertIsNot(before, scene.camera_offsets)
        self.assertEqual(
            [(b["start"], b["stop"]) for b in changed.bindings],
            [(0, 1), (1, 2), (2, 3), (3, 5)],
        )
        self.assertEqual(changed.centers[1], (0.5, 0.5))
        self.assertEqual(changed.centers[2:], original.centers[2:])
        for bad in (
            {"span": (2, 4)},
            {"shot": 2},
            {"shot": 0, "span": (0, 1)},
            {"span": (0, 1)},
        ):
            with self.assertRaises(ValueError):
                scene.rebind("actor", np.zeros_like(self.mask[:1]), **bad)
        self.assertIs(scene.find("actor"), changed)
        detector.assert_not_called()
        tracker.assert_not_called()

    def test_invalid_confidence_never_starts_tracking(self):
        tracker = Mock()
        for score in (True, float("nan"), -1, 1.1):
            scene = analyze(
                self.frames,
                tracker=tracker,
                detector=Mock(return_value={"box": (1, 1, 3, 3), "confidence": score}),
            )
            with self.assertRaisesRegex(ValueError, "confidence"):
                scene.find("lamp")
            self.assertFalse(scene.tracks)
        tracker.assert_not_called()

    def test_queries_seed_real_sam_group_and_depth_isolated_at_cut(self):
        self.frames[3:] = 255

        def logits(frames, box, device):
            out = torch.full((len(frames), 1, 1, 16, 32), -10.0)
            l, t, r, b = box
            out[..., t:b, l:r] = 10
            return out

        raw = self.mask.copy()
        raw[3:] = 1 - raw[3:]
        with (
            self.assertWarnsRegex(UserWarning, "identity is unverified"),
            patch("lsp.vision._track_masks", side_effect=logits),
            patch("lsp.vision._disparity", return_value=raw),
        ):
            scene = analyze(
                self.frames,
                queries=["lamp"],
                subjects={"pair": [(0, 1, 1, 4, 4), (2, 5, 5, 7, 7)]},
                detector=lambda *_: (1, 1, 3, 3),
                device="cpu",
                depth=True,
            )
        self.assertEqual(scene.find("lamp").visible, ((0, 5),))
        self.assertEqual(
            (scene.find("pair").matte >= 0.5).sum((1, 2)).tolist(), [9, 9, 13, 0, 0]
        )
        self.assertEqual(scene.depth[:, 6, 6].tolist(), [1, 1, 1, 0, 0])

    def test_owl_padded_boxes_are_clipped_before_sam(self):
        from transformers import (
            Owlv2ForObjectDetection,
            Owlv2ImageProcessor,
            Owlv2Processor,
        )

        # The top prediction lies in padding on the long side of the square model input.
        output = SimpleNamespace(
            logits=torch.tensor([[[8.0], [4.0]]]),
            pred_boxes=torch.tensor(
                [[[0.5, 0.8, 0.25, 0.125], [0.5, 0.375, 0.5, 0.5]]]
            ),
        )
        processor = Mock()
        processor.return_value.to.return_value = {}
        processor.image_processor = Owlv2ImageProcessor()
        processor.post_process_grounded_object_detection = (
            Owlv2Processor.post_process_grounded_object_detection.__get__(processor)
        )
        track = Mock(return_value=self.mask)
        with (
            patch.object(Owlv2Processor, "from_pretrained", return_value=processor),
            patch.object(Owlv2ForObjectDetection, "from_pretrained") as load,
        ):
            load.return_value.to.return_value.eval.return_value.return_value = output
            scene = analyze(self.frames, tracker=track, device="cpu")
            load.assert_not_called()
            chair = scene.find("chair")
        self.assertEqual(chair.bindings[0]["source"], "text")
        self.assertAlmostEqual(
            chair.bindings[0]["confidence"], float(torch.tensor(4.0).sigmoid())
        )
        self.assertEqual(track.call_args.args[1], [(0, 8, 4, 24, 16)])
        self.assertEqual(processor.call_args.kwargs["text"], [["chair"]])

    def test_pose_lazy_cached_and_matching_person_selected(self):
        predictions = {
            "boxes": torch.tensor([[20.0, 0.0, 32.0, 16.0], [4.0, 4.0, 12.0, 12.0]]),
            "scores": torch.tensor([0.99, 0.85]),
            "keypoints": torch.full((2, 17, 3), 8.0),
            "keypoints_scores": torch.zeros(2, 17),
        }
        predictions["keypoints"][0] = 0
        with patch("torchvision.models.detection.keypointrcnn_resnet50_fpn") as load:
            load.return_value.to.return_value.eval.return_value.return_value = [
                predictions
            ]
            person = analyze(
                self.frames, subjects={"person": self.mask}, pose=True, device="cpu"
            ).find("person")
            load.assert_not_called()
            pose = person.pose
            self.assertIs(pose, person.pose)
            load.assert_called_once()
            np.testing.assert_array_equal(pose[0, 0], [0.25, 0.5, 0.5])
        fn = Mock(return_value=pose)
        custom = analyze(self.frames, subjects={"person": self.mask}, pose=fn)
        self.assertIs(custom.find("person").pose, pose)
        fn.assert_called_once()

    def test_empty_masks_and_missing_parts_do_not_become_tracks(self):
        with self.assertRaises(ValueError):
            analyze(self.frames, subjects={"nothing": self.mask * 0.1})
        with self.assertRaisesRegex(ValueError, "frame 2"):
            analyze(
                self.frames,
                subjects={"pair": [(4, 4, 12, 12), (2, 20, 4, 30, 12)]},
                tracker=Mock(return_value=self.mask),
            )
        late = self.mask.copy()
        late[0] = 0
        scene = analyze(
            self.frames,
            detector=lambda *_: (4, 4, 12, 12),
            tracker=Mock(return_value=late),
        )
        with self.assertRaisesRegex(ValueError, "frame 0"):
            scene.find("missing")
        self.assertFalse(scene.tracks)
        self.assertEqual(
            analyze(self.frames, subjects={"late": late}).find("late").lost, ((0, 1),)
        )

    def test_failed_queries_and_invalid_inputs_never_start_tracking(self):
        tracker = Mock()
        scene = analyze(self.frames, detector=lambda *_: None, tracker=tracker)
        with self.assertRaises(LookupError):
            scene.find("missing")
        self.assertFalse(scene.tracks)
        for value in [
            self.mask[:-1],
            self.mask.astype(float),
            self.mask * np.nan,
            self.mask * 2,
            [(5, 0, 0, 10, 10)],
            (0, 0, 40, 16),
        ]:
            with self.assertRaises(ValueError):
                analyze(
                    self.frames,
                    subjects={"a": (1, 1, 3, 3), "b": value},
                    tracker=tracker,
                )
        with self.assertRaises(ValueError):
            analyze(
                self.frames,
                queries="thing",
                detector=lambda *_: (1, 1, 50, 50),
                tracker=tracker,
            )
        tracker.assert_not_called()

    def test_vision_and_analysis_models_release_vram_and_hoist_single_sam2_load(self):
        from transformers import (
            DepthAnythingForDepthEstimation,
            DPTImageProcessor,
            Owlv2ForObjectDetection,
            Owlv2ImageProcessor,
            Owlv2Processor,
            Sam2Model,
            Sam2Processor,
            Sam2VideoModel,
            Sam2VideoProcessor,
        )

        from lsp import vision

        # 1. track_group & vision.analyze load Sam2VideoModel ONCE across multiple tracks
        #    and move it to CPU + empty CUDA cache on exit (and on error).
        video_moves = []

        class _FakeSam2Video:
            def to(self, dev):
                video_moves.append(str(dev))
                return self

            def eval(self):
                return self

            def propagate_in_video_iterator(self, session, start_frame_idx=0):
                for i in range(len(session)):
                    yield SimpleNamespace(
                        frame_idx=i,
                        pred_masks=torch.full((1, 1, 16, 32), 2.0),
                    )

        fake_video_proc = Mock()
        fake_video_proc.init_video_session.side_effect = lambda video, **kw: video
        fake_video_proc.post_process_masks.side_effect = lambda masks, sizes, **kw: (
            masks
        )
        cache_clears = []
        with (
            patch.object(
                Sam2VideoProcessor, "from_pretrained", return_value=fake_video_proc
            ),
            patch.object(
                Sam2VideoModel, "from_pretrained", return_value=_FakeSam2Video()
            ) as load_sam_vid,
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.empty_cache", side_effect=lambda: cache_clears.append(1)),
        ):
            out = vision.track_group(
                self.frames,
                [(0, 4, 4, 12, 12), (1, 4, 4, 12, 12), (2, 4, 4, 12, 12)],
                device="cpu",
            )
        self.assertEqual(out.shape, (5, 16, 32))
        self.assertEqual(load_sam_vid.call_count, 1)
        self.assertEqual(video_moves[-1], "cpu")
        self.assertGreaterEqual(len(cache_clears), 1)

        # 2. _prompt_masks closes generator & moves Sam2Model to CPU even when _segment raises mid-clip.
        prompt_moves = []

        class _FakeSam2Prompt:
            def to(self, dev):
                prompt_moves.append(str(dev))
                return self

            def eval(self):
                return self

            def __call__(self, **kw):
                # Return all-negative logits so _segment raises on frame 0!
                return SimpleNamespace(pred_masks=torch.full((1, 1, 16, 32), -5.0))

        fake_prompt_proc = Mock()
        fake_prompt_proc.return_value = {
            "original_sizes": [(16, 32)],
            "to": lambda d: {},
        }
        fake_prompt_inputs = Mock()
        fake_prompt_inputs.pop.return_value = [(16, 32)]
        fake_prompt_inputs.to.return_value = {}
        fake_prompt_proc.return_value = fake_prompt_inputs
        fake_prompt_proc.post_process_masks.side_effect = lambda m, s, **kw: [m]
        with (
            patch.object(
                Sam2Processor, "from_pretrained", return_value=fake_prompt_proc
            ),
            patch.object(Sam2Model, "from_pretrained", return_value=_FakeSam2Prompt()),
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.empty_cache", side_effect=lambda: cache_clears.append(1)),
            self.assertRaisesRegex(ValueError, "foreground and background"),
        ):
            vision._segment(self.frames, np.array([[4, 4, 12, 12]] * 5), "cpu")
        self.assertEqual(prompt_moves[-1], "cpu")

        # 3. _disparity moves DepthAnything to CPU + empties cache even on error.
        depth_moves = []

        class _FakeDepth:
            def to(self, dev):
                depth_moves.append(str(dev))
                return self

            def eval(self):
                return self

            def __call__(self, **kw):
                raise RuntimeError("depth failure")

        fake_dpt_proc = Mock()
        fake_dpt_proc.return_value.to.return_value = {}
        with (
            patch.object(
                DPTImageProcessor, "from_pretrained", return_value=fake_dpt_proc
            ),
            patch.object(
                DepthAnythingForDepthEstimation,
                "from_pretrained",
                return_value=_FakeDepth(),
            ),
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.empty_cache", side_effect=lambda: cache_clears.append(1)),
            self.assertRaisesRegex(RuntimeError, "depth failure"),
        ):
            vision._disparity(self.frames, "cpu")
        self.assertEqual(depth_moves[-1], "cpu")

        # 4. OWLv2 detector moves model to CPU & empties cache when Analysis.find finishes or fails.
        owl_moves = []

        class _FakeOwl:
            def to(self, dev):
                owl_moves.append(str(dev))
                return self

            def eval(self):
                return self

            def __call__(self, **kw):
                return SimpleNamespace(
                    logits=torch.tensor([[[-5.0]]]),
                    pred_boxes=torch.tensor([[[0.5, 0.5, 0.2, 0.2]]]),
                )

        owl_proc = Mock()
        owl_proc.return_value.to.return_value = {}
        owl_proc.image_processor = Owlv2ImageProcessor()
        owl_proc.post_process_grounded_object_detection = (
            Owlv2Processor.post_process_grounded_object_detection.__get__(owl_proc)
        )
        with (
            patch.object(Owlv2Processor, "from_pretrained", return_value=owl_proc),
            patch.object(
                Owlv2ForObjectDetection, "from_pretrained", return_value=_FakeOwl()
            ),
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.empty_cache", side_effect=lambda: cache_clears.append(1)),
            self.assertRaises(LookupError),
        ):
            analyze(self.frames, device="cpu").find("missing-object")
        self.assertEqual(owl_moves[-1], "cpu")

        # 5. KeypointRCNN moves model to CPU & empties cache on exit / error.
        pose_moves = []

        class _FakePose:
            def to(self, dev):
                pose_moves.append(str(dev))
                return self

            def eval(self):
                return self

            def __call__(self, images):
                raise RuntimeError("pose failure")

        with (
            patch(
                "torchvision.models.detection.keypointrcnn_resnet50_fpn",
                return_value=_FakePose(),
            ),
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.empty_cache", side_effect=lambda: cache_clears.append(1)),
            self.assertRaisesRegex(RuntimeError, "pose failure"),
        ):
            _ = (
                analyze(
                    self.frames, subjects={"person": self.mask}, pose=True, device="cpu"
                )
                .find("person")
                .pose
            )
        self.assertEqual(pose_moves[-1], "cpu")
