from unittest import TestCase

import torch
from diffusers import AutoencoderKLQwenImage
from PIL import Image

from lsp import MODELS, Capability, Inputs
from lsp.scene import Sample, compose, decode, encode


class SceneTests(TestCase):
    def test_vae_feature_edit_and_cleanup(self):
        vae = AutoencoderKLQwenImage(
            base_dim=4, dim_mult=[1, 2, 4, 4], num_res_blocks=1
        )
        model = MODELS["qwen-image"]
        frames = [Image.new("RGB", (384, 256), "blue")]
        a = encode(vae, model, frames)
        b = encode(vae, model, frames, edit_features=lambda x, offset: x * 0)
        self.assertFalse(torch.equal(a.grid, b.grid))
        self.assertEqual(decode(vae, b)[0].size, (384, 256))
        with self.assertRaises(ValueError):
            encode(vae, model, frames, edit_features=lambda x, offset: x[..., 0])
        self.assertFalse(vae.encoder.conv_in._forward_hooks)

    def test_local_repair_and_reuse(self):
        model = MODELS["wan"]
        cap = Capability(
            schema_id="lsp.capability/v1",
            id="test",
            version="0.1.0",
            sdk="0.1.0",
            model=model,
            steps=4,
            program={"op": "renoise", "start": 1, "stop": 4, "strength": 1.0},
        )
        raw = torch.ones(1, 16, 5, 32, 48)
        raw[:, :, 0] = 2
        sample = Sample(model, raw)
        raw.zero_()
        inputs = Inputs(prompt="edit", target_region=(0.25, 0.25, 0.75, 0.75))
        repair = sample.repair(cap, seed=42, frames=(1, 3))
        with self.assertRaises(ValueError):
            sample.repair(cap, seed=1, frames=(0, 2.5))
        noised = repair(raw, 1, 0.5, inputs)
        self.assertTrue(torch.equal(noised, repair(raw, 1, 0.5, inputs)))
        self.assertFalse(torch.equal(noised, sample.grid))
        y = compose(repair, sample.reuse(0, 4))(raw, 3, 0, inputs)
        self.assertEqual(y[0, 0, 4, 15, 20], 2)
        self.assertEqual(y[0, 0, 4, 0, 0], 1)
        self.assertEqual(y[0, 0, 2, 15, 20], 0)
        self.assertEqual(y[0, 0, 3, 15, 20], 1)
        with self.assertRaises(ValueError):
            sample.reuse(0, 1)(raw, 2, 0.1, inputs)

    def test_encoder_motion_across_chunks(self):
        from lsp.transport import FeatureTransport, move_features

        inputs = Inputs(
            prompt="move",
            target_region=(0.4, 0.4, 0.6, 0.6),
            path=((0, 0.25, 0.5), (1, 0.75, 0.5)),
        )
        edit = move_features(FeatureTransport(), inputs, 3)
        features = torch.zeros(1, 1, 3, 8, 16)
        features[..., 7:9] = 1
        moved = torch.cat(
            [edit(features[:, :, :1], 0), edit(features[:, :, 1:], 1)], dim=2
        )
        self.assertTrue(torch.equal(moved, edit(features, 0)))
        self.assertEqual(moved[0, 0, :, 4].argmax(-1).tolist(), [3, 7, 11])
        self.assertTrue((moved.sum(-1) > 0).all())

    def test_masked_move_leaves_stationary_detail_and_erases_origin(self):
        from lsp.transport import FeatureTransport, move_features

        inputs = Inputs(prompt="move", target_region=(0.65, 0.3, 0.85, 0.7))
        plate = torch.arange(16.0).repeat(1, 1, 1, 8, 1)
        x = plate.clone()
        x[..., 2:6, 7:9] = 99
        mask = x[0, 0] == 99
        shift = move_features(
            FeatureTransport(), inputs, 1, matte=mask, background=lambda *_: plate
        )
        expected = plate.clone()
        expected[..., 2:6, 11:13] = 99
        torch.testing.assert_close(shift(x, 0), expected)
        with self.assertRaises(ValueError):
            move_features(FeatureTransport(), inputs, 1, matte=mask)

    def test_time_taps_match_causal_conv_and_preserve_prior_displacements(self):
        from lsp.scene import _edit_temporal_taps

        layer = torch.nn.Conv3d(1, 2, 3, padding=(0, 1, 1))
        x = torch.randn(1, 1, 5, 8, 8)

        def motion(t, offset):
            return torch.stack(
                [frame.roll(i, -1) for i, frame in enumerate(t.unbind(2))], 2
            )

        actual = _edit_temporal_taps(layer, x, motion)
        expected = layer(torch.nn.functional.pad(motion(x, 0), (0, 0, 0, 0, 2, 0)))
        # Ignore padding differences from rolling the convolution boundary.
        torch.testing.assert_close(actual[..., 5:7], expected[..., 5:7])

    def test_parallax_respects_depth_and_locks_subject(self):
        from lsp.transport import parallax

        depth = torch.ones(2, 4, 8)
        depth[:, 2:] = 2
        subject = torch.zeros_like(depth, dtype=torch.bool)
        subject[:, :, 3] = True
        x = torch.arange(8.0).expand(1, 1, 2, 4, 8).clone()
        x[..., 3] = 90
        edit = parallax(depth, [(0, 0), (1 / 8, 0)], subject)
        y = edit(x, 0)
        torch.testing.assert_close(y[:, :, 0], x[:, :, 0])
        self.assertEqual(y[0, 0, 1, 0, 7], 6)
        self.assertEqual(y[0, 0, 1, 3, 7], 5)
        self.assertEqual(y[0, 0, 1, 0, 3], 90)
        self.assertEqual(y[0, 0, 1, 0, 4], 4)
        torch.testing.assert_close(y[:, :, 1:], edit(x[:, :, 1:], 1))
