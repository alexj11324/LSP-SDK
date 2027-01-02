"""Joint H3 phrase routing, source anchoring and moving regions without downloads."""

import json
import unittest

if __package__:
    from . import test_h3_anchor as anchor
    from . import test_h3_text as text
else:
    import test_h3_anchor as anchor
    import test_h3_text as text

if text.fixture.HAS_H3:
    import torch
    from PIL import Image

    from lsp.semantic import Appearance


@unittest.skipUnless(text.fixture.HAS_H3, "requires Diffusers with MiniMax-H3")
class SemanticTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(7)
        self.shape = (124, 64, 64)

    def test_causal_windows_precedence_and_protection(self):
        moving = torch.zeros(self.shape, dtype=torch.bool)
        moving[0, 0, 0] = moving[1, 0, 0] = moving[3, 40, 40] = True
        moving[5, 40, 0] = moving[17, 0, 0] = moving[18, 0, 40] = True
        moving[19, 40, 0] = True
        saved = moving.clone()
        detail = torch.zeros_like(moving)
        detail[2, 63, 63] = detail[123, 0, 0] = True
        fixed = torch.zeros_like(moving)
        fixed[4, 31, 31] = True
        locked = torch.zeros_like(moving)
        locked[8, 60, 0] = True

        edit = (
            Appearance("A red ball.", steps=3)
            .region("red", moving, strength=0.25, frames=(1, 19))
            .region("ball", detail, strength=0.75)
            .protect(fixed)
        )
        plan = edit.compile(self.shape, protect=locked)
        expected = torch.zeros(37, 4, 4)
        expected[1, 2:, 2:] = expected[-1, :2, :2] = 0.75
        expected[5, :2, :2] = expected[6, :2, 2:] = 0.25
        self.assertTrue(torch.equal(expected, plan.release))
        self.assertTrue(torch.equal(saved, moving))
        regions = json.loads(json.dumps(plan.report()))["regions"]
        self.assertEqual(
            regions[0]["windows"],
            [{"frames": [17, 18], "patches": 1}, {"frames": [18, 22], "patches": 1}],
        )
        self.assertIsNone(regions[1]["prompt_tokens"])

    def test_invalid_and_entirely_excluded_regions_fail_before_inference(self):
        for opts in (
            {"steps": 1},
            {"steps": 3, "stop": 4},
            {"steps": 3, "layers": (0, 0)},
        ):
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                Appearance("A red ball.", **opts)
        for opts in (
            {"strength": 0},
            {"strength": 1e-100},
            {"bias": float("nan")},
            {"frames": (10, 10)},
            {"mask": torch.ones(self.shape)},
            {"mask": torch.ones((123, 64, 64), dtype=torch.bool)},
        ):
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                Appearance("A red ball.", steps=3).region("red", **opts).compile(
                    self.shape
                )
        with self.assertRaisesRegex(ValueError, "exactly once"):
            Appearance("red and red", steps=3).region("red")
        with self.assertRaisesRegex(ValueError, "overlap"):
            Appearance("A red ball.", steps=3).region("red").region("red ball")
        edit = Appearance("A red ball.", steps=3).region("red")
        with self.assertRaisesRegex(ValueError, "no editable"):
            edit.compile(self.shape, protect=torch.ones(self.shape, dtype=torch.bool))
        with self.assertRaisesRegex(ValueError, "no editable"):
            edit.region("ball").compile(self.shape)

    def test_full_view_change_and_partial_token_rejection(self):
        transition = (
            Appearance("A red ball.", steps=3)
            .region("red", frames=(0, 17), strength=0.5)
            .region("ball", frames=(17, 124), strength=1)
            .compile(self.shape)
        )
        self.assertTrue((transition.release[:5] == 0.5).all())
        self.assertTrue((transition.release[5:] == 1).all())
        partial = Appearance("A red ball.", steps=3).region("all").compile(self.shape)
        pipe = text.H3TextTests.pipeline(self)
        with (
            self.assertRaisesRegex(ValueError, "complete prompt tokens"),
            partial.attention(pipe),
        ):
            self.fail("invalid token span reached inference")
        self.assertFalse(hasattr(pipe, "_lsp_attention_slots"))

    def test_same_layer_regions_match_dense_attention_with_vision_prefix(self):
        pipe = text.H3TextTests.pipeline(self, "fl2va")
        moving = torch.zeros(self.shape, dtype=torch.bool)
        moving[0, 0, 0] = moving[2, 0, 40] = True
        detail = torch.zeros_like(moving)
        detail[0, 0, 40] = detail[5, 0, 0] = True
        plan = (
            Appearance("A red ball.", steps=3, layers=(1,), start=1, stop=2)
            .region("red", moving, bias=1.5)
            .region("ball", detail, bias=2)
            .compile(self.shape)
        )
        keys = []

        def capture(module, args, kwargs):
            ids = kwargs["input_ids"][0].tolist()
            for token in ("Ġred", "Ġball"):
                keys.append(ids.index(pipe.tokenizer.convert_tokens_to_ids(token)))

        def check(attn, args, output):
            x, rotary, _ = args
            original = attn.processor(attn, x, rotary)
            if pipe.scheduler.step_index != 1:
                self.assertTrue(torch.equal(output, original))
                return
            length = x.size(1)
            base = length - 37 * 4
            dense = x.new_zeros(length, length)
            dense[base:, keys] = -torch.inf
            dense[[base, base + 5], keys[0]] = 1.5
            dense[[base + 1, base + 8], keys[1]] = 2
            torch.testing.assert_close(output, attn.processor(attn, x, rotary, dense))
            self.assertTrue(torch.equal(output[:, :base], original[:, :base]))

        with (
            pipe.text_encoder.register_forward_pre_hook(capture, with_kwargs=True),
            pipe.transformer.transformer_blocks[1].attn.register_forward_hook(check),
            plan.attention(pipe) as events,
        ):
            text.H3TextTests.sample(
                self,
                pipe,
                image=Image.new("RGB", (64, 64)),
                condition_latents=[torch.zeros(1, 24, 1, 4, 4)],
            )
        self.assertEqual(events, [(1, 1)])
        self.assertEqual(plan.report()["attention_events"], [[1, 1]])
        self.assertEqual(plan.report()["stages"], ["h3.video_to_text_attention"])
        self.assertEqual([r["prompt_tokens"] for r in plan.report()["regions"]], [1, 1])
        with self.assertRaisesRegex(RuntimeError, "missing"), plan.attention(pipe):
            pass
        self.assertEqual(plan.report()["attention_events"], [])
        self.assertEqual(plan.report()["stages"], [])
        self.assertFalse(hasattr(pipe, "_lsp_attention_slots"))

    def test_clean_anchor_locks_source_and_decoder_receives_guided_latents(self):
        anchor.H3AnchorTests.setUp(self)
        anchor.H3AnchorTests.setup_pipe(self)
        mask = torch.zeros((124, 256, 384), dtype=torch.bool)
        mask[:, :32, :32] = True
        plan = (
            Appearance("A red ball.", steps=3, layers=(0, 1), start=2)
            .region("red", mask, strength=0.25)
            .region("ball", mask.flip(2), strength=1)
            .compile(mask.shape)
        )
        source = self.source.grid.clone()
        guide = self.source.guide(plan.release, seed=42, clean=True)
        baseline = anchor.H3AnchorTests.generate(self, guide)
        with plan.attention(self.pipe):
            result = anchor.H3AnchorTests.generate(self, guide)
        self.assertTrue(torch.equal(source, self.source.grid))
        locked = plan.release == 0
        self.assertTrue(
            torch.equal(result.sample.grid[:, :, locked], source[:, :, locked])
        )
        for strength in (0.25, 1.0):
            active = plan.release == strength
            self.assertFalse(
                torch.equal(
                    result.sample.grid[:, :, active], baseline.sample.grid[:, :, active]
                )
            )
        self.assertEqual(result.metrics["attention_events"], [(2, 0), (2, 1)])
        self.assertIn("h3.clean_latent_release", plan.report()["stages"])
        self.assertEqual(
            result.metrics["weights_before"], result.metrics["weights_after"]
        )
        self.assertTrue(torch.equal(self.pipe.vae.latents, result.sample.grid))
        self.assertFalse(hasattr(self.pipe, "_lsp_clean_rows"))
