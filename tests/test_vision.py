from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from lsp.vision import (
    _relative_disparity,
    _smooth,
    analyze,
    resolve_overlap,
    track_group,
)


class VisionTests(TestCase):
    def test_competing_tracks_keep_the_occluder_and_remove_a_false_highlight(self):
        subject = np.full((2, 32, 32), 0.64, dtype=np.float32)
        structure = np.zeros_like(subject)
        structure[:, 4:28, 4:28] = 0.99
        subject[1, 14:19, 14:19] = 0.97
        resolve_overlap(subject, structure)
        self.assertEqual(subject[0, 16, 16], 0)
        self.assertGreater(subject[1, 16, 16], 0.95)
        self.assertGreater(subject[0, 2, 2], 0.6)

    def test_rejects_invalid_frames_and_prompts_before_loading_models(self):
        clip = np.zeros((1, 4, 8, 3), dtype=np.uint8)
        for frames in (clip[:0], clip[0], clip[..., :1], clip.astype(float)):
            with self.assertRaises(ValueError):
                analyze(frames, [[0, 0, 8, 4]])
        for boxes in (
            [],
            [0, 0, 9, 4],
            [0, 0, 8, np.nan],
            [[0, 0, 8, 4]] * 2,
            [[0, 0, 8]],
            [[-1, 0, 8, 4]],
            [[0, 0, 8, 5]],
            [[1, 0, 1, 3]],
            [[0, 2, 8, 1]],
            [[0, 0, np.nan, 4]],
        ):
            with self.subTest(boxes=boxes), self.assertRaises(ValueError):
                analyze(clip, boxes)

    def test_one_box_tracks_every_frame_and_rejects_incomplete_results(self):
        clip = np.zeros((3, 4, 8, 3), dtype=np.uint8)
        logits = torch.full((3, 1, 1, 4, 8), -4.0)
        for i in range(3):
            logits[i, 0, 0, :, i] = 4.0
        with (
            patch("lsp.vision._track_masks", return_value=logits) as track,
            patch("lsp.vision._prompt_masks", return_value=logits.flip(0)),
            patch("lsp.vision._disparity", return_value=np.zeros(clip.shape[:3])),
        ):
            box = [0, 0, 1, 4]
            masks, _ = analyze(clip, box, device="cpu")
            np.testing.assert_array_equal(track.call_args.args[1], box)
            np.testing.assert_allclose(masks, logits[:, 0, 0].sigmoid().numpy())
            prompted, _ = analyze(clip, [box] * 3, device="cpu")
            np.testing.assert_array_equal(prompted, masks[::-1])
            track.return_value = logits[:-1]
            with self.assertRaises(ValueError):
                analyze(clip, box, device="cpu")
            with self.assertRaises(ValueError):
                analyze(clip, [box], device="cpu")

    def test_protected_subject_must_initialize_even_with_visible_foreground(self):
        clip = np.zeros((3, 2, 6, 3), dtype=np.uint8)
        primary = torch.full((3, 1, 1, 2, 6), -5.0)
        primary[..., :2] = 5
        extra = torch.full_like(primary[1:], -5.0)
        extra[1, ..., 3:5] = 5
        with (
            patch("lsp.vision._track_masks", side_effect=[primary, extra]),
            patch(
                "lsp.vision._disparity", return_value=np.zeros(clip.shape[:3])
            ) as depth,
        ):
            with self.assertRaisesRegex(ValueError, "frame 1"):
                analyze(clip, (0, 0, 2, 2), protect=[(1, 3, 0, 5, 2)], device="cpu")
            depth.assert_not_called()

    def test_protection_cannot_hide_all_background_needed_for_depth(self):
        clip = np.zeros((1, 2, 6, 3), dtype=np.uint8)
        primary = torch.full((1, 1, 1, 2, 6), -5.0)
        primary[..., :3] = 5
        with (
            patch("lsp.vision._track_masks", side_effect=[primary, -primary]),
            patch("lsp.vision._disparity") as depth,
            self.assertRaisesRegex(ValueError, "background"),
        ):
            analyze(clip, (0, 0, 3, 2), protect=[(0, 3, 0, 6, 2)], device="cpu")
        depth.assert_not_called()

    def test_protected_tracks_merge_only_while_visible_and_share_depth(self):
        clip = np.zeros((4, 2, 6, 3), dtype=np.uint8)
        primary = torch.full((4, 1, 1, 2, 6), -5.0)
        primary[..., :2] = 4
        extra = torch.full_like(primary[1:], -5.0)
        extra[0, ..., 1:4] = 2
        extra[1] = -0.2  # The object is absent. No pixels should be added.
        extra[2, ..., 2:4] = 2
        last = torch.full_like(primary[-1:], -5.0)
        last[..., 3:5] = 3
        with (
            patch(
                "lsp.vision._track_masks", side_effect=[primary, extra, last]
            ) as track,
            patch(
                "lsp.vision._disparity", return_value=np.zeros(clip.shape[:3])
            ) as depth,
        ):
            masks, _ = analyze(
                clip,
                [0, 0, 2, 2],
                device="cpu",
                protect=[(1, 1, 0, 4, 2), (3, 3, 0, 5, 2)],
            )
        self.assertEqual(
            [len(call.args[0]) for call in track.call_args_list], [4, 3, 1]
        )
        np.testing.assert_array_equal(track.call_args_list[1].args[1], [1, 0, 4, 2])
        depth.assert_called_once()
        expected = primary[:, 0, 0].clone()
        expected[1, :, 2:4] = 2
        expected[3, :, 2] = 2
        expected[3, :, 3:5] = 3
        np.testing.assert_allclose(masks, expected.sigmoid().numpy())

    def test_group_unions_parts_at_absolute_frames_and_allows_absence(self):
        clip = [Image.new("RGB", (6, 2), (i, 0, 0)) for i in range(5)]
        left = torch.full((4, 1, 1, 2, 6), -5.0)
        left[..., :3] = 2
        right = torch.full_like(left[1:], -6.0)
        right[..., 2:5] = 4
        left[2] = right[1] = -0.2
        with patch("lsp.vision._track_masks", side_effect=[left, right]) as track:
            group = track_group(clip, [(1, 0, 0, 3, 2), (2, 2, 0, 5, 2)], device="cpu")
        self.assertEqual(
            [call.args[0][0, 0, 0, 0] for call in track.call_args_list], [1, 2]
        )
        expected = np.zeros((5, 2, 6), dtype=np.float32)
        expected[1:] = left[:, 0, 0].sigmoid().numpy()
        expected[2:] = np.maximum(expected[2:], right[:, 0, 0].sigmoid().numpy())
        expected[3] = 0
        self.assertEqual(group.dtype, np.float32)
        np.testing.assert_allclose(group, expected)

    def test_group_checks_each_part_even_when_another_is_visible(self):
        clip = np.zeros((2, 2, 6, 3), dtype=np.uint8)
        box = (0, 0, 0, 3, 2)
        part = torch.full((2, 1, 1, 2, 6), -4.0)
        part[..., :3] = 2
        with patch(
            "lsp.vision._track_masks", side_effect=[part, part, part[1:] - 5]
        ) as track:
            for boxes in ([], [box, (2, 0, 0, 1, 2)], [box, (0, 0, 0, 7, 2)]):
                with self.assertRaises(ValueError):
                    track_group(clip, boxes, device="cpu")
            track.assert_not_called()
            np.testing.assert_allclose(
                track_group(clip, box, device="cpu"), part[:, 0, 0].sigmoid().numpy()
            )
            with self.assertRaisesRegex(ValueError, "frame 1"):
                track_group(clip, [box, (1, 3, 0, 6, 2)], device="cpu")

    def test_invalid_protection_fails_before_inference(self):
        clip = np.zeros((2, 4, 8, 3), dtype=np.uint8)
        with patch("lsp.vision._segment") as segment:
            for prompt in (
                (-1, 0, 0, 8, 4),
                (2, 0, 0, 8, 4),
                (0.5, 0, 0, 8, 4),
                (True, 0, 0, 8, 4),
                (0, 0, 0, 9, 4),
                (1, 0, 0, 8),
            ):
                with self.subTest(prompt=prompt), self.assertRaises(ValueError):
                    analyze(clip, [0, 0, 8, 4], protect=[prompt])
            segment.assert_not_called()

    def test_moving_mask_keeps_each_silhouette_and_depth_suppresses_flicker(self):
        frames = [Image.new("RGB", (8, 4)) for _ in range(3)]
        masks = np.zeros((3, 4, 8), dtype=np.float32)
        for i in range(3):
            masks[i, :, i] = 0.95
        raw = np.zeros_like(masks)
        raw[:, :, 6:] = 4
        raw[1, :, 4] = 4
        with (
            patch("lsp.vision._segment", return_value=masks.copy()),
            patch("lsp.vision._disparity", return_value=raw),
        ):
            foreground, disparity = analyze(frames, [[0, 0, 8, 4]] * 3, device="cpu")
        np.testing.assert_array_equal(foreground, masks)
        self.assertEqual(disparity.dtype, np.float32)
        np.testing.assert_array_equal(disparity[:, :, :6], 0)
        np.testing.assert_array_equal(disparity[:, :, 6:], 1)

    def test_normalization_ignores_foreground_and_handles_a_flat_background(self):
        raw = np.array([[[1, 1, 100], [3, 3, 100]]], dtype=np.float32)
        mask = (raw == 100).astype(np.float32)
        depth = _relative_disparity(raw, mask)
        np.testing.assert_array_equal(depth, [[[0, 0, 1], [1, 1, 1]]])
        np.testing.assert_array_equal(_relative_disparity(raw * 0, mask), 0)

    def test_temporal_filter_has_no_preferred_direction(self):
        seq = np.array([0, 1, 2, 3, 4], dtype=np.float32)
        smoothed = _smooth(seq, 0.5)
        np.testing.assert_allclose(smoothed, _smooth(seq[::-1], 0.5)[::-1])
        self.assertGreater(smoothed[0], 0)
        self.assertLess(smoothed[-1], 4)
