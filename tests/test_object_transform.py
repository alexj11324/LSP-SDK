"""CPU-only checks on synthetic encoder responses, before temporal mixing."""

import unittest
from importlib.util import find_spec

if find_spec("torch") is None:
    raise unittest.SkipTest("object transforms require PyTorch")

import torch

from lsp import Inputs
from lsp.object_motion import motion_support, object_transport, within_window


class ObjectTransformTests(unittest.TestCase):
    def setUp(self):
        self.inputs = Inputs(prompt="transform", target_region=(0, 0, 1, 1))
        self.mask = torch.zeros(5, 16, 32)
        self.mask[:, 7, 4:9] = 1
        self.base = torch.zeros(1, 1, 5, 16, 32)
        self.base[..., 7, 4:9] = torch.arange(1, 6)
        self.bg = (
            torch.ones(1, 16, 32, dtype=torch.bool),
            tuple(torch.full((1, 1, 16, 32), float(i)) for i in range(3)),
        )

    def transport(self, xs=None, **kwargs):
        inputs = self.inputs
        if xs is not None:
            path = tuple(
                (i / (len(xs) - 1), x / 32, 7.5 / 16) for i, x in enumerate(xs)
            )
            inputs = inputs.model_copy(update={"path": path})
        return object_transport(inputs, self.mask, self.bg, **kwargs)

    def test_rotate_about_centroid_in_pixels_and_keep_symmetric_support(self):
        angles = [0, 90, 180, -90, 360]
        editors, alpha, path = self.transport(angles=angles)
        self.assertEqual(path[1], (0.25, 6.5 / 32, 7.5 / 16))
        actual = editors[0](self.base, 0)
        expected = self.base.clone()
        expected[0, 0, 1:4] = 0
        expected[0, 0, 1, 5:10, 6] = torch.arange(1, 6)
        expected[0, 0, 2, 7, 4:9] = torch.arange(5, 0, -1)
        expected[0, 0, 3, 5:10, 6] = torch.arange(5, 0, -1)
        torch.testing.assert_close(actual, expected)
        self.assertTrue(torch.equal(alpha, (expected[0, 0] > 0).float()))
        support = motion_support(self.mask, alpha, None, angles=angles)
        self.assertEqual(support.sum((1, 2)).tolist(), [0, 9, 5, 9, 0])

    def test_scale_and_rotate_at_translated_center_across_chunks(self):
        editors, alpha, _ = self.transport([20.5] * 2, angles=[90] * 5, scales=[2] * 5)
        torch.testing.assert_close(alpha.sum((1, 2)), torch.full((5,), 20.0))
        for delay, edit in enumerate(editors):
            out = torch.cat(
                (edit(self.base[:, :, :1], 0), edit(self.base[:, :, 1:], 1)), 2
            )
            torch.testing.assert_close(out, edit(self.base, 0))
            torch.testing.assert_close(out[0, 0, 2, 3:12:2, 20], torch.arange(1.0, 6))
            self.assertTrue((out[..., 7, 4:9] == delay).all())

    def test_copy_uses_original_residual_and_pastes_only_on_canvas(self):
        self.base[..., 6, 6] = 0.25
        lock = torch.zeros_like(self.mask)
        lock[:, 8, 20] = 1
        editors, alpha, _ = self.transport(
            [20.5] * 2, mode="copy", margin=1, protected=lock, angles=[90] * 5
        )
        self.assertFalse(alpha[:, 8, 20].any())
        self.assertTrue(
            torch.equal(motion_support(self.mask, alpha, lock, mode="copy"), alpha > 0)
        )
        out = editors[0](self.base, 0)
        self.assertTrue(torch.equal(out[..., :15], self.base[..., :15]))
        canvas = torch.full_like(self.base, 10)
        out = editors[0](self.base, 0, canvas=canvas)
        self.assertEqual(float(out[0, 0, 2, 8, 20]), 10)
        self.assertAlmostEqual(float(out[0, 0, 2, 7, 21]), 10.25, places=5)
        self.assertAlmostEqual(float(out[0, 0, 2, 7, 20]), 3, places=5)
        self.assertTrue((out[..., :15] == 10).all())
        self.assertTrue((canvas == 10).all())

    def test_remove_and_replace_with_same_frame_donor(self):
        recipient = self.mask.roll(14, -1)
        features = self.base.clone()
        features[..., 7, 18:23] = 99
        features[..., 7, 6] = torch.arange(10, 15)
        remove, alpha, _ = object_transport(
            self.inputs, recipient, self.bg, mode="remove"
        )
        self.assertFalse(alpha.any())
        support = motion_support(recipient, alpha, None, mode="remove")
        self.assertTrue(torch.equal(support, recipient.bool()))
        copy, _, _ = self.transport([20.5] * 2, mode="copy")
        for delay, (erase, paste) in enumerate(zip(remove, copy)):
            canvas = erase(features, 0)
            self.assertTrue((canvas[..., 7, 18:23] == delay).all())
            out = paste(features, 0, canvas=canvas)
            self.assertTrue(torch.equal(out[..., 7, 18:23], features[..., 7, 4:9]))
            self.assertTrue(torch.equal(out[..., 7, 4:9], features[..., 7, 4:9]))

    def test_identity_copy_repopulates_cleared_canvas_in_window(self):
        copy, _, _ = self.transport(mode="copy")
        edit = within_window(copy, 2, 7)[1]
        canvas = torch.full_like(self.base, -1)
        out = edit(self.base, 0, canvas=canvas)
        self.assertTrue((out[:, :, :2] == -1).all())
        self.assertTrue(torch.equal(out[:, :, 2:, 7, 4:9], self.base[:, :, 2:, 7, 4:9]))
        for bad in [
            canvas.double(),
            canvas[:, :, :-1],
            canvas.to("meta"),
            [],
            canvas + torch.nan,
        ]:
            with self.assertRaises(ValueError):
                copy[0](self.base, 0, canvas=bad)
        with self.assertRaisesRegex(ValueError, "canvas"):
            self.transport()[0][0](self.base, 0, canvas=canvas)

    def test_clip_allows_exit_and_reentry_without_repeating_edge_pixels(self):
        xs = [6.5, 0.5, -8.5, 31.5, 6.5]
        with self.assertRaisesRegex(ValueError, "clips"):
            self.transport(xs)
        editors, alpha, _ = self.transport(xs, framing="clip")
        self.assertEqual(alpha.sum((1, 2)).tolist(), [5, 3, 0, 3, 5])
        out = editors[0](self.base, 0)
        self.assertEqual(out[0, 0, 1, 7, :4].tolist(), [3, 4, 5, 0])
        self.assertFalse(out[:, :, 2].any())
        self.assertEqual(out[0, 0, 3, 7, -4:].tolist(), [0, 1, 2, 3])
        self.assertTrue(torch.equal(out[:, :, 4], self.base[:, :, 4]))
        rotated, alpha, _ = self.transport(xs, angles=[90] * 5, framing="clip")
        self.assertFalse(rotated[0](self.base, 0)[:, :, 2].any())
        self.assertFalse(alpha[2].any())

    def test_warp_uses_local_offset_before_rotation_on_both_alpha_and_taps(self):
        def warp(grid, offset):
            x = torch.arange(offset, offset + len(grid), device=grid.device)
            grid[..., 0] -= x[:, None, None] / 32
            return grid

        editors, alpha, _ = self.transport(
            [20.5] * 2, angles=[90] * 5, warp=warp, mode="copy"
        )
        chunk = editors[0](self.base[:, :, 3:], 3)
        for i in (3, 4):
            start = 5 + i
            self.assertTrue((alpha[i, start : start + 5, 20] == 1).all())
            torch.testing.assert_close(
                chunk[0, 0, i - 3, start : start + 5, 20], torch.arange(1.0, 6)
            )

    def test_local_bend_and_exit_respect_locks_and_chunk_offsets(self):
        # Offset just one side of the subject, in the donor's coordinates.
        def bend(grid, offset):
            grid[..., 1] -= (grid[..., 0] > 7 / 32).float() / 16
            return grid

        locked = torch.zeros_like(self.mask)
        locked[0, 8, 22] = 1
        self.base[0, 0, 0, 8, 22] = 13
        edits, target, _ = self.transport(
            [20.5, 31.5, 42.5, -3.5, 20.5],
            warp=bend,
            protected=locked,
            framing="clip",
        )
        out = edits[0](self.base, 0)
        self.assertEqual(out[0, 0, 0, 8, 22], 13)
        self.assertFalse(target[0, 8, 22])
        self.assertFalse(target[2:4].any())
        self.assertTrue((out[:, :, 2:4] == 0).all())
        self.assertEqual(out[0, 0, 4, 7, 18:21].tolist(), [1, 2, 3])
        self.assertEqual(out[0, 0, 4, 8, 21:23].tolist(), [4, 5])
        torch.testing.assert_close(edits[0](self.base[:, :, 1:], 1), out[:, :, 1:])

    def test_remove_recovers_missing_background_without_touching_locks(self):
        self.bg[0].zero_()
        locked = torch.zeros_like(self.mask)
        locked[:, 6, 6] = 1
        self.base[..., 6, 6] = 17
        edits, _, _ = self.transport(mode="remove", protected=locked, margin=1)
        out = edits[2](self.base + 1, 0)
        self.assertTrue((out[..., 6, 6] == 18).all())
        self.assertTrue((out[0, 0][~locked.bool()] == 1).all())

    def test_rejects_invalid_or_clipped_transforms(self):
        for params in [
            {"mode": "flip"},
            {"framing": "pad"},
            {"scales": [0] * 5},
            {"scales": [float("inf")] * 5},
            {"scales": [-1] * 5},
            {"angles": [0] * 4},
            {"angles": [True] * 5},
            {"angles": [float("nan")] * 5},
            {"angles": [90] * 5, "scales": [4] * 5},
            {"warp": True},
        ]:
            with self.subTest(params=params), self.assertRaises(ValueError):
                self.transport(**params)
        for bad in (
            lambda g, i: None,
            lambda g, i: g.double(),
            lambda g, i: g[:, :-1],
            lambda g, i: g + torch.nan,
            lambda g, i: g + 3,
            lambda g, i: g + g.new_tensor([5 / 32, 0]),
        ):
            with self.assertRaises(ValueError):
                self.transport(warp=bad)
