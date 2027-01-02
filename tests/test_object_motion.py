import unittest
from importlib.util import find_spec

if find_spec("torch") is None:
    raise unittest.SkipTest("object motion requires PyTorch")

import torch
import torch.nn.functional as F

from lsp import Inputs
from lsp.camera import background_taps
from lsp.object_motion import object_transport
from lsp.scene import _edit_temporal_taps, _pixel_stats


class ObjectMotionTests(unittest.TestCase):
    def setUp(self):
        self.mask = torch.zeros(5, 16, 16)
        self.mask[:, 7:9, 3:5] = 1
        self.inputs = Inputs(
            prompt="move",
            target_region=(0, 0, 1, 1),
            path=((0, 0.25, 0.5), (0.5, 0.5, 0.25), (1, 0.75, 0.5)),
        )
        self.reliable = torch.ones(1, 16, 16, dtype=torch.bool)
        self.background = (
            self.reliable,
            tuple(torch.full((1, 1, 16, 16), i + 0.5) for i in range(3)),
        )

    def test_absolute_centers_erase_origin_and_respect_protection_and_chunks(self):
        protected = torch.zeros_like(self.mask)
        protected[-1, 7, 11] = 1
        edit, target, path = object_transport(
            self.inputs, self.mask.numpy(), self.background, protected=protected
        )
        self.assertEqual(path, tuple((i / 4, 0.25, 0.5) for i in range(5)))
        expected = torch.zeros_like(self.mask)
        for i, (x, y) in enumerate([(4, 8), (6, 6), (8, 4), (10, 6), (12, 8)]):
            expected[i, y - 1 : y + 1, x - 1 : x + 1] = 1
        expected[protected.bool()] = 0
        self.assertTrue(torch.equal(target, expected))
        features = torch.randn(1, 1, 5, 16, 16)
        features[0, 0][self.mask.bool()] = 7
        for delay, project in enumerate(edit):
            actual = torch.cat(
                (project(features[:, :, :2], 0), project(features[:, :, 2:], 2)), 2
            )
            wanted = features.clone()
            wanted[0, 0][self.mask.bool()] = delay + 0.5
            wanted[0, 0][expected.bool()] = 7
            self.assertTrue(torch.equal(actual, wanted))
            self.assertTrue(torch.equal(actual, project(features, 0)))

    def test_real_causal_kernel_follows_each_source_frame_before_temporal_mixing(self):
        mask = torch.zeros(8, 32, 32)
        mask[::2, 15:17, 7:9] = 1
        mask[1::2, 15:17, 23:25] = 1
        frames = torch.full((8, 32, 32, 3), 100, dtype=torch.uint8)
        frames[mask.bool()] = 220
        stem = torch.nn.Conv3d(3, 1, 3, padding=(0, 1, 1))
        with torch.no_grad():
            stem.weight.zero_()
            stem.weight[0, 0, :, 1, 1] = torch.tensor([1.0, -3.0, 2.0])
            # A spatial tap sees the subject even outside its segmentation.
            stem.weight[0, 1, :, 0, 2] = torch.tensor([0.75, 0.5, -0.25])
        background = background_taps(frames.numpy(), mask, stem)
        self.assertTrue(background[0][0, 15, 7])
        inputs = self.inputs.model_copy(update={"path": ((0, 0.5, 0.5), (1, 0.5, 0.5))})
        edit, target, path = object_transport(inputs, mask, background, margin=2)
        self.assertEqual([p[1] for p in path], [0.25, 0.75] * 4)
        self.assertTrue(target[:, 15:17, 15:17].all())
        pixels = frames.permute(3, 0, 1, 2)[None].float()
        mean, std = _pixel_stats(pixels)
        actual = _edit_temporal_taps(stem, (pixels / 255 - mean) / std, edit)
        expected = torch.full_like(pixels, 100)
        expected[..., 15:17, 15:17] = 220
        wanted = stem(F.pad((expected / 255 - mean) / std, (0, 0, 0, 0, 2, 0)))
        torch.testing.assert_close(actual, wanted)

    def test_missing_plate_fills_only_holes_and_identity_is_exact(self):
        self.reliable.zero_()
        source = (self.mask * 3 + 1)[None, None]
        edit, target, path = object_transport(self.inputs, self.mask, self.background)
        torch.testing.assert_close(edit[0](source, 0), (target * 3 + 1)[None, None])
        inputs = self.inputs.model_copy(update={"path": path})
        editors, stationary, _ = object_transport(inputs, self.mask, self.background)
        features = torch.randn_like(source, dtype=torch.bfloat16)
        self.assertTrue(torch.equal(stationary, self.mask))
        for project in editors:
            self.assertTrue(torch.equal(features, project(features, 0)))

    def test_margin_moves_only_residuals_and_never_copies_a_neighbor_or_lock(self):
        plate = torch.arange(16).float().expand(1, 1, 16, 16)
        src = plate[:, :, None].expand(1, 1, 5, 16, 16).clone()
        src[..., 7:9, 3:5] = 40
        src[..., 7, 2] += 0.5
        src[..., 7, 5] = 99
        protected = torch.zeros_like(self.mask)
        protected[..., 7, 5] = 1
        protected[..., 7, 9] = 1
        edit, target, path = object_transport(
            self.inputs,
            self.mask,
            (self.reliable, (plate,) * 3),
            protected=protected,
            margin=2,
        )
        actual = edit[0](src, 0)
        self.assertEqual(path[-1], (1, 0.25, 0.5))
        self.assertEqual(target[-1].sum(), 4)
        self.assertTrue(torch.equal(actual[:, :, 0], src[:, :, 0]))
        self.assertEqual(actual[0, 0, -1, 7, 2], 2)
        self.assertEqual(actual[0, 0, -1, 7, 10], 10.5)
        self.assertEqual(actual[0, 0, -1, 7, 5], 99)
        self.assertEqual(actual[0, 0, -1, 7, 13], 13)
        self.assertEqual(actual[0, 0, -1, 7, 9], 9)
        for invalid in (True, -1, 1.5, 16):
            with self.assertRaisesRegex(ValueError, "margin"):
                object_transport(
                    self.inputs, self.mask, self.background, margin=invalid
                )

    def test_native_width_has_no_rounding_halo_outside_support(self):
        mask = torch.zeros(2, 48, 1344)
        mask[:, 20:24, 8:12] = 1
        background = (
            torch.ones(1, 48, 1344, dtype=torch.bool),
            (torch.zeros(1, 1, 48, 1344),) * 3,
        )
        inputs = self.inputs.model_copy(update={"path": ((0, 0.5, 0.5), (1, 0.5, 0.5))})
        editors, target, _ = object_transport(inputs, mask, background)
        expected = torch.zeros_like(mask)
        expected[:, 22:26, 670:674] = 1
        self.assertTrue(torch.equal(target, expected))
        outside = (mask + expected) == 0
        features = torch.randn(1, 1, *mask.shape)
        actual = editors[0](features, 0)
        self.assertTrue(torch.equal(actual[0, 0][outside], features[0, 0][outside]))

    def test_rejects_lost_track_and_clipped_object(self):
        lost = self.mask.clone()
        lost[2] = 0.001
        with self.assertRaisesRegex(ValueError, "visible object"):
            object_transport(self.inputs, lost, self.background)
        inputs = self.inputs.model_copy(
            update={"path": ((0, 0.5, 0.5), (1, 0.97, 0.5))}
        )
        with self.assertRaisesRegex(ValueError, "clips"):
            object_transport(inputs, self.mask, self.background)
