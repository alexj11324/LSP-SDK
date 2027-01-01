"""Offline Qwen3-VL and H3 prompt encoding, packing and joint denoising."""

import unittest

if __package__:
    from . import test_h3_attention as fixture
else:
    import test_h3_attention as fixture

if fixture.HAS_H3:
    import torch
    from diffusers import (
        MiniMaxH3ModularPipeline,
        MiniMaxH3Scheduler,
        MiniMaxH3Transformer3DModel,
    )
    from diffusers.modular_pipelines.minimax_h3.modular_blocks_minimax_h3 import (
        MiniMaxH3Blocks,
    )
    from PIL import Image
    from tokenizers.pre_tokenizers import ByteLevel
    from transformers import (
        Qwen2TokenizerFast,
        Qwen2VLImageProcessor,
        Qwen3VLConfig,
        Qwen3VLForConditionalGeneration,
        Qwen3VLProcessor,
        Qwen3VLVideoProcessor,
    )

    from lsp.h3_attention import temporal_attention, text_attention


def tokenizer():
    # Use Qwen's byte-level tokenizer with a tiny vocabulary and real leading-space merges.
    merged = ["Ġr", "Ġre", "Ġred", "Ġb", "Ġba", "Ġbal", "Ġball"]
    media = ["<|image_pad|>", "<|video_pad|>", "<|vision_start|>", "<|vision_end|>"]
    vocab = sorted(ByteLevel.alphabet()) + media + merged
    return Qwen2TokenizerFast(
        vocab={s: i for i, s in enumerate(vocab)},
        merges=[(s[:-1], s[-1]) for s in merged],
    )


@unittest.skipUnless(fixture.HAS_H3, "requires Diffusers with MiniMax-H3")
class H3TextTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(7)
        self.mask = torch.zeros(37, 2, 2, dtype=torch.bool)
        self.mask[0, 1, 0] = True
        self.options = {
            "prompt": "A red ball.",
            "phrase": "red ball",
            "layers": (1,),
            "start": 1,
            "stop": 2,
            "mask": self.mask,
            "bias": 1.5,
        }

    def pipeline(self, workflow="t2va"):
        blocks = MiniMaxH3Blocks().get_workflow(workflow)
        for name in ("decode.audio", "decode.video", "vae_encoder"):
            blocks.sub_blocks.pop(name, None)
        pipe = MiniMaxH3ModularPipeline(blocks=blocks)
        pipe.set_progress_bar_config(disable=True)
        pipe.scheduler = MiniMaxH3Scheduler()
        pipe.audio_scheduler = MiniMaxH3Scheduler(shift=3)
        pipe.transformer = MiniMaxH3Transformer3DModel(
            num_attention_heads=1,
            attention_head_dim=8,
            hidden_size=8,
            num_layers=2,
            num_refiner_layers=1,
            ffn_dim=16,
            text_dim=8,
            freq_dim=8,
            time_embed_hidden_dim=8,
            time_embed_dim=8,
            rope_freq_dim=1,
        ).eval()
        pipe.tokenizer = tokenizer()
        pipe.processor = Qwen3VLProcessor(
            Qwen2VLImageProcessor(patch_size=16, merge_size=2, do_resize=False),
            pipe.tokenizer,
            Qwen3VLVideoProcessor(),
        )
        # H3 reads hidden_states[50] before the final norm.
        config = Qwen3VLConfig(
            text_config={
                "vocab_size": len(pipe.tokenizer),
                "hidden_size": 8,
                "intermediate_size": 16,
                "num_hidden_layers": 51,
                "num_attention_heads": 1,
                "num_key_value_heads": 1,
                "head_dim": 8,
                "rope_parameters": {
                    "rope_type": "default",
                    "rope_theta": 10000.0,
                    "mrope_section": [2, 1, 1],
                },
            },
            vision_config={
                "depth": 1,
                "hidden_size": 8,
                "intermediate_size": 16,
                "num_heads": 1,
                "out_hidden_size": 8,
                "num_position_embeddings": 16,
                "deepstack_visual_indexes": [],
            },
            image_token_id=pipe.processor.image_token_id,
            video_token_id=pipe.processor.video_token_id,
            vision_start_token_id=pipe.processor.vision_start_token_id,
            vision_end_token_id=pipe.processor.vision_end_token_id,
        )
        pipe.text_encoder = Qwen3VLForConditionalGeneration(config).eval()
        return pipe

    def sample(self, pipe, prompt="A red ball.", **kwargs):
        return pipe(
            prompt=prompt,
            height=64,
            width=64,
            num_frames=124,
            num_inference_steps=3,
            generator=torch.Generator().manual_seed(42),
            output="latents",
            **kwargs,
        )

    def test_t2va_first_frame(self):
        self.check_selected(self.pipeline())

    def test_fl2va_later_frames_with_vision_prefix(self):
        self.mask.zero_()
        self.mask[17, 0, 1] = self.mask[-1, 1, 1] = True
        self.check_selected(
            self.pipeline("fl2va"),
            image=Image.new("RGB", (64, 64)),
            last_image=Image.new("RGB", (64, 64)),
            condition_latents=[torch.zeros(1, 24, 1, 4, 4) for _ in range(2)],
        )

    def check_selected(self, pipe, **images):
        keys = []
        observed = []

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
            # Only the suffix of the packed sequence is generated video.
            rows = (
                self.mask.flatten().nonzero().flatten() + x.size(1) - self.mask.numel()
            )
            scores = x.new_zeros(x.size(1), x.size(1))
            scores[rows[:, None], keys] = 1.5
            torch.testing.assert_close(output, attn.processor(attn, x, rotary, scores))
            changed = (output != original).any(-1)[0].nonzero().flatten()
            self.assertTrue(torch.equal(changed, rows))
            observed.append(keys.copy())

        attn = pipe.transformer.transformer_blocks[1].attn
        baseline = self.sample(pipe, **images)
        with (
            pipe.text_encoder.register_forward_pre_hook(capture, with_kwargs=True),
            attn.register_forward_hook(check),
            text_attention(pipe, **self.options) as events,
        ):
            guided = self.sample(pipe, **images)
        self.assertEqual(events, [(1, 1)])
        self.assertEqual(observed, [keys])
        self.assertFalse(torch.equal(baseline, guided))
        torch.testing.assert_close(
            self.sample(pipe, **images), baseline, atol=0, rtol=0
        )

    def test_composition_checks_step_layer_conflicts_and_cleanup(self):
        pipe = self.pipeline()
        self.mask[20, 0, 1] = True
        with (
            text_attention(pipe, **self.options) as text_events,
            temporal_attention(
                pipe, layers=(0, 1), start=0, stop=1, mask=self.mask, bias=2
            ) as events,
        ):
            self.assertIs(text_events, events)
            with (
                self.assertRaisesRegex(RuntimeError, "step and layer"),
                text_attention(pipe, **(self.options | {"layers": (0,), "start": 0})),
            ):
                pass
            self.sample(pipe)
        self.assertEqual(events, [(0, 0), (0, 1), (1, 1)])
        self.assertFalse(hasattr(pipe, "_lsp_attention_events"))
        self.assertFalse(hasattr(pipe, "_lsp_attention_slots"))

    def test_rejects_missing_ambiguous_partial_and_mismatched_prompts(self):
        pipe = self.pipeline()
        for changes in (
            {"phrase": "blue"},
            {"phrase": " "},
            {"phrase": "all"},
            {"prompt": "A red ball and a red ball."},
            {"prompt": "aaa", "phrase": "aa"},
            {"mask": torch.zeros_like(self.mask)},
        ):
            with (
                self.subTest(changes=changes),
                self.assertRaises(ValueError),
                text_attention(pipe, **(self.options | changes)),
            ):
                pass
        baseline = self.sample(pipe)
        with (
            self.assertLogs("diffusers.modular_pipelines.modular_pipeline", "ERROR"),
            self.assertRaisesRegex(ValueError, "specified prompt"),
            text_attention(pipe, **self.options),
        ):
            self.sample(pipe, prompt="B red ball.")
        self.assertFalse(hasattr(pipe, "_lsp_attention_events"))
        self.assertFalse(hasattr(pipe, "_lsp_attention_slots"))
        torch.testing.assert_close(self.sample(pipe), baseline, atol=0, rtol=0)
