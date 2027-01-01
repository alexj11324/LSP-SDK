import unittest
from importlib.util import find_spec

if find_spec("torch") is None:
    raise unittest.SkipTest("feature transport requires PyTorch")

import torch

from lsp import Inputs
from lsp.transport import FeatureTransport


class TransportTests(unittest.TestCase):
    def test_independent_keyframes(self):
        inputs = Inputs(
            prompt="ball",
            target_region=(0, 0, 0.25, 0.25),
            path=((0, 0.25, 0.5), (0.25, 1, 0), (1, 0.25, 0.75)),
        )
        hook = FeatureTransport(source_path=((0, 0, 1), (1, 1, 0)))
        self.assertEqual(
            hook.plan(inputs, 5),
            (
                ((0, 1), (0.25, 0.5)),
                ((0.25, 0.75), (1, 0)),
                ((0.5, 0.5), (0.75, 0.25)),
                ((0.75, 0.25), (0.5, 0.5)),
                ((1, 0), (0.25, 0.75)),
            ),
        )

    def test_fractional_xy_and_batch_isolation(self):
        inputs = Inputs(prompt="mug", target_region=(0.5, 0.5, 0.75, 0.75))
        # The source center lies halfway between four cells, the target on one cell.
        x = torch.arange(64, dtype=torch.bfloat16).reshape(2, 2, 1, 4, 4)
        before = x.clone()
        actual = FeatureTransport()(x, 0, 0.5, inputs)
        expected = before.clone()
        expected[..., 2, 2] = before[..., 1:3, 1:3].float().mean((-2, -1))
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertTrue(torch.equal(x, before))

    def test_anchor_survives_occlusion_and_refreshes_each_step(self):
        inputs = Inputs(
            prompt="ball",
            target_region=(0, 0, 0.25, 1),
            path=((0, 0.125, 0.5), (1, 0.625, 0.5)),
        )
        source = ((0, 0.125, 0.5), (1, 0.625, 0.5))
        x = torch.zeros(1, 1, 3, 1, 4)
        x[0, 0, 1, 0, 1] = 3
        hook = FeatureTransport(source_path=source, reference_frame=1)
        expected = torch.eye(3, 4).reshape_as(x) * 3
        torch.testing.assert_close(hook(x, 0, 0.5, inputs), expected)
        torch.testing.assert_close(hook(x * 2, 1, 0.3, inputs), expected * 2)
        self.assertTrue(
            torch.equal(FeatureTransport(source_path=source)(x, 0, 0.5, inputs), x)
        )

    def test_smooth_falloff_and_strength(self):
        inputs = Inputs(prompt="ball", target_region=(0.25, 0, 0.75, 1))
        x = torch.full((1, 1, 2, 1, 8), -0.0)
        x[:, :, 0] = 1
        hook = FeatureTransport(reference_frame=0, strength=0.5, feather=0.5)
        y = hook(x, 0, 0.5, inputs)
        self.assertTrue(y[0, 0, 1, 0, :2].signbit().all())
        self.assertEqual(y[0, 0, 1, 0].tolist(), [0, 0, 0.25, 0.5, 0.5, 0.25, 0, 0])

    def test_clipped_source_does_not_wrap_or_repeat(self):
        inputs = Inputs(prompt="ball", target_region=(0, 0, 1, 1))
        hook = FeatureTransport(source_path=((0, 0, 0.5), (1, 0, 0.5)))
        x = torch.arange(4.0).reshape(1, 1, 1, 1, 4)
        self.assertEqual(hook(x, 0, 0.5, inputs).flatten().tolist(), [0, 1, 0, 1])

    def test_invalid_motion_and_grid(self):
        for kwargs in (
            {"source_path": ((0.1, 0, 0), (1, 1, 1))},
            {"source_path": ((0, 0, 0), (0, 0, 1), (1, 1, 1))},
            {"source_path": ((0, 0, 0), (1, 1, 1.1))},
            {"reference_frame": -1},
            {"feather": 0},
            {"strength": float("nan")},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                FeatureTransport(**kwargs)
        inputs = Inputs(prompt="ball", target_region=(0, 0, 1, 1))
        with self.assertRaises(ValueError):
            FeatureTransport(reference_frame=5).plan(inputs, 5)
        for x in (torch.zeros(2, 3), torch.full((1, 1, 1, 1, 1), float("inf"))):
            with self.assertRaises(ValueError):
                FeatureTransport()(x, 0, 0.5, inputs)
