import unittest

import numpy as np

from lsp.pose import transfer_pose


def pose(xy, size):
    points = np.asarray(xy, dtype=float)
    return np.concatenate((points / size, np.ones_like(points[..., :1])), axis=2)


class PoseTransferTests(unittest.TestCase):
    def setUp(self):
        self.source = pose(
            [
                [(60, 65), (80, 65), (90, 65), (45, 40)],
                [(65, 65), (85, 65), (95, 65), (50, 40)],
                [(70, 65), (94, 65), (106, 65), (55, 40)],
            ],
            (200, 100),
        )
        self.reference = pose(
            [
                [(5, 90), (35, 90), (45, 90)],
                [(65, 140), (65, 80), (95, 80)],
            ],
            (100, 200),
        )
        self.options = {
            "size": (200, 100),
            "reference_size": (100, 200),
            "chains": ((0, 1, 2),),
            "pins": (3,),
        }

    def test_pose_moves_the_wrist_around_a_moving_root_with_source_bone_lengths(self):
        self.source.flags.writeable = self.reference.flags.writeable = False
        original, target = transfer_pose(self.source, self.reference, **self.options)
        np.testing.assert_array_equal(original, self.source[..., :2])
        np.testing.assert_array_equal(target[:, (0, 3)], original[:, (0, 3)])
        actual = target * self.options["size"]
        diagonal = 20 / np.sqrt(2)
        np.testing.assert_allclose(
            actual[:, 2], [(90, 65), (75 + diagonal, 65 - diagonal), (82, 41)]
        )
        lengths = np.linalg.norm(np.diff(actual[:, :3], axis=1), axis=2)
        np.testing.assert_allclose(lengths, [(20, 10), (20, 10), (24, 12)])
        other = self.reference.copy()
        other[..., :2] = other[..., :2] * 0.6 + [0.08, 0.2]
        np.testing.assert_allclose(
            transfer_pose(self.source, other, **self.options)[1], target
        )

    def test_coco_default_holds_one_pose_and_ignores_unused_face_scores(self):
        actor = np.zeros((2, 17, 3), dtype=np.float32)
        for root in (5, 6, 11, 12):
            actor[:, [root, root + 2, root + 4]] = [
                [0.1 + root / 25, 0.5, 1],
                [0.1 + root / 25, 0.6, 1],
                [0.1 + root / 25, 0.7, 1],
            ]
        actor[1, 5:, 0] += 0.05
        still = actor[:1].copy()
        still[:, 9] = (0.5, 0.6, 1)
        original, target = transfer_pose(actor, still, size=(200, 100))
        self.assertEqual(target.shape, (2, 12, 2))
        np.testing.assert_allclose(target[:, 2], [(0.35, 0.6), (0.40, 0.6)])
        np.testing.assert_allclose(target[:, 3:], original[:, 3:])

    def test_retime_and_partial_transfer_follow_angles_across_the_wrap(self):
        directions = np.radians([170, -170])
        reference = np.full((2, 2, 3), (0.5, 0.5, 1.0))
        reference[:, 1, :2] += 0.1 * np.stack(
            (np.cos(directions), np.sin(directions)), axis=1
        )
        actor = pose([[(50, 50), (60, 50)]] * 4, (100, 100))
        options = {"size": (100, 100), "chains": ((0, 1),), "times": [1, 0.5, 0.5, 0]}
        _, target = transfer_pose(actor, reference, **options)
        np.testing.assert_allclose(target[1:3, 1], [(0.4, 0.5)] * 2)
        self.assertLess(target[0, 1, 1], target[-1, 1, 1])
        _, partial = transfer_pose(actor, reference, strength=0.5, **options)
        np.testing.assert_allclose(partial[1:3, 1], [(0.5, 0.4)] * 2)
        original, kept = transfer_pose(actor, reference, strength=0, **options)
        np.testing.assert_array_equal(kept, original)

    def test_shared_roots_are_emitted_once_and_pins_need_no_reference(self):
        actor = pose([[(22, 20), (30, 20), (22, 24), (2, 5)]] * 2, (64, 48))
        reference = pose([[(12, 30), (12, 20), (40, 30)]], (64, 48))
        original, target = transfer_pose(
            actor, reference, size=(64, 48), chains=((0, 1), (0, 2)), pins=(0, 3)
        )
        np.testing.assert_array_equal(original, actor[..., :2])
        np.testing.assert_allclose(
            target[0] * (64, 48), [(22, 20), (22, 12), (26, 20), (2, 5)]
        )

    def test_only_bridge_short_bounded_confidence_gaps(self):
        ref = self.reference[[0, 0, 1]]
        ref[1, 1] = (0, 0, 0.49)
        dropped = self.source.copy()
        dropped[1, 3] = 0
        with self.assertRaisesRegex(ValueError, "reference"):
            transfer_pose(self.source, ref, **self.options)
        with self.assertRaisesRegex(ValueError, "source"):
            transfer_pose(dropped, self.reference, **self.options)
        source, target = transfer_pose(dropped, ref, max_gap=1, **self.options)
        expected = transfer_pose(self.source, self.reference, **self.options)
        np.testing.assert_allclose(source, expected[0])
        np.testing.assert_allclose(target, expected[1])
        for indices in ([1, 2], [0, 1], [0, 1, 1, 2], [1, 1]):
            with self.subTest(indices=indices), self.assertRaises(ValueError):
                transfer_pose(self.source, ref[indices], max_gap=1, **self.options)

    def test_invalid_or_conflicting_constraints_are_rejected(self):
        for update in (
            {"times": [1, 0]},
            {"times": [0, 1.01, 1]},
            {"times": [0, np.nan, 1]},
            {"strength": -1},
            {"min_confidence": 0},
            {"max_gap": True},
            {"reference_size": (100, 0)},
            {"chains": ()},
            {"chains": (0, 1, 2)},
            {"chains": ((0, 1), (2, 1))},
            {"chains": ((0, 1, 0),)},
            {"chains": ((0, 3),)},
            {"pins": (2,)},
            {"pins": (-1,)},
        ):
            with self.subTest(update=update), self.assertRaises(ValueError):
                transfer_pose(self.source, self.reference, **(self.options | update))
        for bad in (None, self.reference[:, :, :2], self.reference * np.nan):
            with self.assertRaises(ValueError):
                transfer_pose(self.source, bad, **self.options)

    def test_degenerate_bones_and_unreachable_targets_fail_without_shortening(self):
        for i in (0, 1):
            streams = [self.source.copy(), self.reference.copy()]
            streams[i][0, 1] = streams[i][0, 0]
            with self.assertRaisesRegex(ValueError, "bone"):
                transfer_pose(*streams, **self.options)
        self.source[-1, :, 1] = 0.1
        with self.assertRaisesRegex(ValueError, "outside"):
            transfer_pose(self.source, self.reference, **self.options)
