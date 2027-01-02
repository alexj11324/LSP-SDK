"""H3 scene round trips and reference controls, without pretrained weights."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import diffusers
import torch
from PIL import Image

from lsp import MODELS, Capability, Inputs, Request, Runtime
from lsp.camera import subject_mask
from lsp.cli import main
from lsp.scene import Sample, decode, encode
from lsp.transport import FeatureTransport

ROOT = Path(__file__).resolve().parents[1] / "examples"


class H3SceneTests(unittest.TestCase):
    def setUp(self):
        self.model = MODELS["minimax-h3"]

    @torch.no_grad()
    def test_staged_stem_matches_full_canvas_across_overlaps_and_short_tail(self):
        from lsp.scene import _edit_temporal_taps, _h3_stem_tiles

        stem = torch.nn.Conv3d(1, 2, 3)
        stem.spatial_padding_mode = "reflect"
        pixels = torch.randn(1, 1, 7, 8, 12)
        vae = SimpleNamespace(
            encoder=SimpleNamespace(conv_in=stem),
            config=SimpleNamespace(clip_length=4),
            use_tiling=True,
            tile_sample_min_height=6,
            tile_sample_min_width=6,
            tile_sample_min_overlap_height=2,
            tile_sample_min_overlap_width=2,
            spatial_compression_ratio=1,
        )
        vae._split_tiles = diffusers.AutoencoderKLMiniMaxH3._split_tiles.__get__(vae)
        spans = []

        def project(x, offset):
            spans.append(x.shape[2])
            times = torch.arange(offset, offset + x.shape[2])
            return x.roll(3, -1) + times[:, None, None]

        expected = []
        for start in (0, 4):
            clip = pixels[:, :, start : start + 4]
            delta = _edit_temporal_taps(
                stem, clip, project, offset=start, delta_only=True
            )
            if start:
                delta = torch.cat((delta, delta[:, :, -1:]), 2)
            for y in (0, 2):
                for x in (0, 3, 6):
                    expected.append(
                        (delta[..., y : y + 6, x : x + 6], start + clip.shape[2])
                    )

        spans.clear()
        banks = []
        allocate = torch.Tensor.new_zeros

        def record(tensor, *shape, **kwargs):
            banks.append((shape, kwargs.get("device")))
            return allocate(tensor, *shape, **kwargs)

        with (
            patch("lsp.scene._STEM_CHUNK_ELEMENTS", 100),
            patch.object(torch.Tensor, "new_zeros", record),
        ):
            actual = list(_h3_stem_tiles(vae, pixels, project, True))
        self.assertEqual(banks, [((1, 2, t, 8, 12), "cpu") for t in (4, 3)])
        self.assertEqual(max(spans), 1)
        for (tile, end), (reference, stop) in zip(actual, expected, strict=True):
            self.assertEqual(end, stop)
            torch.testing.assert_close(tile, reference)

    def test_capture_file_and_model_binding(self):
        for size in [(384, 256), (1344, 768)]:
            x = torch.randn(self.model.grid_shape(size), dtype=torch.bfloat16)
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "shot.safetensors"
                sample = Sample(self.model, x)
                sample.save(path)
                reloaded = Sample.load(path)
                self.assertTrue(torch.equal(x, reloaded.grid))
                self.assertEqual(reloaded.model, self.model)
                self.assertEqual(reloaded.size, size)
                with self.assertRaises(FileExistsError):
                    sample.save(path)
        with self.assertRaises(ValueError):
            Sample(self.model, torch.zeros(1, 24, 37, 16, 48))

    def test_reference_release_uses_noise_not_an_integer_step(self):
        sample = Sample(self.model, torch.ones(self.model.grid_shape((384, 256))))
        x = torch.zeros_like(sample.grid)
        levels = torch.ones_like(x[0, 0])
        levels[:, :, :10] = 0
        levels[:, :, 10:15] = 0.6
        guide = sample.guide(levels, seed=123)
        levels.fill_(1)
        high = guide(x, 1, 0.75, None)
        low = guide(x, 2, 0.5, None)
        last = guide(x, 3, 0, None)
        self.assertTrue(high[..., 10:15].any())
        self.assertFalse(low[..., 10:].any())
        self.assertFalse(high[..., 15:].any())
        self.assertTrue((last[..., :10] == 1).all())
        self.assertFalse(last[..., 10:].any())
        torch.testing.assert_close(
            (high[..., :10] - 0.25) / 0.75, (low[..., :10] - 0.5) / 0.5
        )
        self.assertFalse(x.any())
        with self.assertRaises(ValueError):
            sample.guide(levels.fill_(torch.nan), seed=123)

    def test_temporal_alignment_and_native_layout(self):
        cap = Capability.load(ROOT / "night-mail")
        params = Inputs.model_validate_json(
            (ROOT / "night-mail/inputs.json").read_text()
        )
        req = Request(capability=cap, inputs=params, seed=0, max_inference_steps=30)
        self.assertEqual(req.latent_shape, (1, 24, 37, 48, 84))
        with self.assertRaisesRegex(ValueError, "resolution"):
            Request(
                capability=Capability.load(ROOT / "wan"),
                inputs=params,
                seed=0,
                max_inference_steps=30,
            )
        path = ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
        program = FeatureTransport(source_path=path)
        plan = program.plan(params, 37)
        self.assertEqual(
            [round(plan[i][0][0] * 123) for i in [4, 5, 6, 36]], [16, 17, 21, 123]
        )
        mask = torch.zeros(124, 16, 32)
        mask[18, 0, 1] = 1
        mask[123, 3, 20] = 1
        for i in range(4):
            mask[i + 1, :, 4 * i : 4 * (i + 1)] = 0.3
        self.assertEqual(
            subject_mask(mask).nonzero().tolist(), [[1, 0, 0], [6, 0, 0], [36, 0, 1]]
        )
        with self.assertRaises(ValueError):
            subject_mask(mask[:-1])

    def test_replay_requires_original_images_before_loading_weights(self):
        cap = Capability.load(ROOT / "night-mail")
        im = Image.new("RGB", (24, 16), "blue")
        r = Runtime.local(self.model.id, self.model.revision, first_frame=im)
        digest = r.adapter.keyframe_digests
        im.putpixel((0, 0), (0, 0, 0))
        self.assertEqual(r.adapter.keyframe_digests, digest)
        with self.assertRaises(ValueError):
            Runtime.local(MODELS["wan"].id, MODELS["wan"].revision, first_frame=im)
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            report = d / "run.json"
            report.write_text(
                json.dumps(
                    {
                        "custom_hook": False,
                        "keyframes": digest,
                        "capability_digest": cap.digest,
                        "request": {
                            "capability": cap.model_dump(mode="json"),
                            "inputs": {
                                "prompt": "test",
                                "target_region": [0, 0, 1, 1],
                                "resolution": "1344x768",
                            },
                            "seed": 123,
                        },
                    }
                )
            )
            args = [
                "lsp",
                "replay",
                str(report),
                "--max-steps",
                "30",
                "--output",
                str(d / "out"),
                "--first-frame",
                str(d / "in.png"),
            ]
            with (
                patch("sys.argv", args),
                patch.object(Runtime, "execute") as run,
                patch("sys.stderr"),
                patch("builtins.print"),
            ):
                im.save(d / "in.png")
                with self.assertRaises(SystemExit):
                    main()
                run.assert_not_called()
                Image.new("RGB", (24, 16), "blue").save(d / "in.png")
                main()
                run.assert_called_once()

    @unittest.skipUnless(
        hasattr(diffusers, "AutoencoderKLMiniMaxH3"), "requires H3-capable Diffusers"
    )
    def test_encoder_stem_and_pixel_normalization(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(894)
        vae = (
            diffusers.AutoencoderKLMiniMaxH3(
                block_out_channels=(2, 2, 2, 2),
                layers_per_block=1,
                spatial_downsample_factors=(2, 2, 2, 2),
                temporal_downsample_factors=(1, 2, 2, 1),
                norm_num_groups=1,
                decoder_num_layers=1,
                decoder_num_attention_heads=1,
                decoder_attention_head_dim=8,
                decoder_ffn_mult=1,
                latents_mean=(0.0,) * 24,
                latents_std=(1.0,) * 24,
            )
            .eval()
            .requires_grad_(False)
        )
        frames = [Image.new("RGB", (384, 256), (i, 20, 160)) for i in range(124)]
        offsets = []

        def editor(x, offset):
            offsets.append(offset)
            return x

        with torch.no_grad():
            vae.disable_tiling()
            sample = encode(vae, self.model, frames)
            edited = encode(
                vae, self.model, frames, edit_features=editor, separate_time=True
            )
            torch.testing.assert_close(edited.grid, sample.grid, rtol=2e-3, atol=2e-4)
            self.assertEqual(sorted(set(offsets)), list(range(0, 124, 17)))
            vae.enable_tiling()
            tiled = encode(vae, self.model, frames)
            for separate in (True, False):
                identity = encode(
                    vae,
                    self.model,
                    frames,
                    edit_features=editor,
                    separate_time=separate,
                )
                self.assertTrue(torch.equal(identity.grid, tiled.grid))
            framed = encode(
                vae, self.model, frames, edit_features=lambda x, offset: x * 0
            )
            self.assertFalse(torch.equal(sample.grid, framed.grid))
            self.assertFalse(vae.encoder.conv_in._forward_hooks)
            with patch.object(
                vae, "decode", return_value=(torch.zeros(1, 3, 124, 256, 384),)
            ):
                self.assertEqual(
                    decode(vae, sample)[-1].getpixel((0, 0)), (124, 116, 104)
                )
