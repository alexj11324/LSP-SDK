import math
import unittest
from importlib.util import find_spec

HAS_WAN = all(find_spec(name) for name in ("torch", "diffusers", "transformers"))

if HAS_WAN:
    import torch
    from diffusers import UniPCMultistepScheduler, WanPipeline, WanTransformer3DModel

    from lsp.attention import temporal_attention


@unittest.skipUnless(HAS_WAN, "requires the gpu extra")
class AttentionTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(7)
        model = WanTransformer3DModel(
            num_attention_heads=1,
            attention_head_dim=8,
            in_channels=2,
            out_channels=2,
            text_dim=4,
            freq_dim=8,
            ffn_dim=16,
            num_layers=2,
        ).eval()
        self.pipe = WanPipeline(
            tokenizer=None,
            text_encoder=None,
            vae=None,
            transformer=model,
            scheduler=UniPCMultistepScheduler(
                use_flow_sigmas=True, prediction_type="flow_prediction"
            ),
        )
        self.pipe.set_progress_bar_config(disable=True)
        self.embeds = torch.randn(1, 3, 4)
        mask = torch.zeros(3, 2, 2, dtype=torch.bool)
        mask[0, 1, 0] = mask[1, 0, 1] = mask[2, 1, 1] = True
        self.options = {
            "layers": (1,),
            "start": 1,
            "stop": 2,
            "mask": mask,
            "bias": math.log(13),
        }

    def sample(self, **kwargs):
        return self.pipe(
            prompt_embeds=self.embeds,
            negative_prompt_embeds=-self.embeds,
            height=32,
            width=32,
            num_frames=9,
            num_inference_steps=3,
            output_type="latent",
            generator=torch.Generator().manual_seed(42),
            **kwargs,
        ).frames

    def test_moving_queries_attend_to_first_frame_in_both_cfg_passes(self):
        blocks = self.pipe.transformer.blocks
        attn = blocks[1].attn1
        with torch.no_grad():
            for projection in (attn.to_q, attn.to_k):
                projection.weight.zero_()
                projection.bias.zero_()

        observed = []

        def check(module, args, output):
            if args[2] is not None:
                observed.append(module)
                # Uniform attention over 12 keys plus 12 extra copies of key 2.
                x = args[0]
                mean = x.mean(dim=1, keepdim=True)
                expected = mean.expand_as(x).clone()
                expected[:, [5, 11]] = (mean + x[:, 2:3]) / 2
                torch.testing.assert_close(
                    output, module.to_out[0](module.to_v(expected))
                )

        baseline = self.sample()
        for block in blocks:
            for module in (block.attn1, block.attn2):
                self.enterContext(module.register_forward_hook(check))
        with temporal_attention(self.pipe, **self.options) as events:
            guided = self.sample()
            self.assertIs(self.pipe._lsp_attention_events, events)
        self.assertEqual(events, [(1, 1), (1, 1)])
        self.assertEqual(observed, [attn, attn])
        self.assertFalse(torch.equal(baseline, guided))
        torch.testing.assert_close(self.sample(), baseline)

    def test_bias_matches_bf16_queries(self):
        self.pipe.transformer.to(dtype=torch.bfloat16)
        self.embeds = self.embeds.bfloat16()
        dtypes = []

        def capture(module, args):
            if args[2] is not None:
                dtypes.append(args[2].dtype)

        with (
            temporal_attention(self.pipe, **self.options),
            self.pipe.transformer.blocks[1].attn1.register_forward_pre_hook(capture),
        ):
            self.sample()
        self.assertEqual(dtypes, [torch.bfloat16] * 2)

    def test_exception_restores_pipeline(self):
        baseline = self.sample()

        def abort(*args):
            raise RuntimeError("sampling interrupted")

        options = self.options | {"layers": (0, 1), "start": 0}
        with (
            self.assertRaisesRegex(RuntimeError, "sampling interrupted"),
            temporal_attention(self.pipe, **options) as events,
        ):
            self.sample(callback_on_step_end=abort)
        self.assertFalse(hasattr(self.pipe, "_lsp_attention_events"))
        self.assertEqual(events, [(0, 0), (0, 1)] * 2)
        torch.testing.assert_close(self.sample(), baseline)

    def test_rejects_unsupported_or_unused_targets(self):
        for changes in (
            {"layers": ()},
            {"layers": (2,)},
            {"layers": (0, 0)},
            {"start": -1},
            {"bias": float("nan")},
            {"bias": 0},
            {"mask": torch.ones(3, 2, 2)},
            {"mask": torch.zeros(3, 2, 2, dtype=torch.bool)},
            {"mask": torch.ones(2, 64, 64, dtype=torch.bool)},
            {"mask": torch.ones(3, 1, 4, dtype=torch.bool)},
            {"stop": 4},
        ):
            with (
                self.subTest(changes=changes),
                self.assertRaises(ValueError),
                temporal_attention(self.pipe, **(self.options | changes)),
            ):
                self.sample()
        with (
            self.assertRaisesRegex(RuntimeError, "missing"),
            temporal_attention(self.pipe, **self.options),
        ):
            pass
