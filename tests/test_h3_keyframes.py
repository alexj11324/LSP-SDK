"""Offline FL2VA with Diffusers' joint transformer, packed layout and schedulers."""

import unittest
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import Mock, patch

HAS_H3 = all(find_spec(name) for name in ("torch", "diffusers", "transformers")) and (
    find_spec("diffusers.models.transformers.transformer_minimax_h3") is not None
)

if HAS_H3:
    import torch
    from diffusers import (
        MiniMaxH3ModularPipeline,
        MiniMaxH3Scheduler,
        MiniMaxH3Transformer3DModel,
    )
    from diffusers.modular_pipelines import insert_step_callback
    from diffusers.modular_pipelines.minimax_h3 import encoders
    from diffusers.modular_pipelines.minimax_h3.before_denoise import (
        patchify_video_latents,
    )
    from diffusers.modular_pipelines.minimax_h3.modular_blocks_minimax_h3 import (
        MiniMaxH3Blocks,
    )
    from PIL import Image

    from lsp.h3 import generate
    from lsp.h3_attention import temporal_attention


@unittest.skipUnless(HAS_H3, "requires Diffusers with MiniMax-H3")
class H3KeyframeTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(7)
        blocks = MiniMaxH3Blocks().get_workflow("fl2va")
        blocks.sub_blocks.pop("decode.audio")
        self.pipe = pipe = MiniMaxH3ModularPipeline(blocks=blocks)
        insert_step_callback(pipe)
        pipe.transformer = MiniMaxH3Transformer3DModel(
            num_attention_heads=1,
            attention_head_dim=8,
            hidden_size=8,
            num_layers=1,
            num_refiner_layers=1,
            ffn_dim=16,
            text_dim=4,
            freq_dim=8,
            time_embed_hidden_dim=8,
            time_embed_dim=8,
            rope_freq_dim=1,
        ).eval()
        pipe.scheduler = MiniMaxH3Scheduler()
        pipe.audio_scheduler = MiniMaxH3Scheduler(shift=3)
        pipe.tokenizer = Mock(return_value={"input_ids": [1]})
        pipe.tokenizer.convert_tokens_to_ids.return_value = 1
        pipe.text_encoder = SimpleNamespace(dtype=torch.float32)
        pipe.processor = SimpleNamespace(
            image_processor=Mock(
                merge_size=1,
                side_effect=lambda images, **kw: {
                    "image_grid_thw": torch.ones(len(images), 3, dtype=torch.long),
                    "pixel_values": torch.ones(len(images), 3),
                },
            )
        )
        self.enterContext(
            patch.object(
                encoders,
                "get_qwen3vl_prompt_embeds",
                side_effect=lambda model, processor, ids, *a, **kw: torch.ones(
                    1, len(ids), 4
                ),
            )
        )
        pipe.vae = SimpleNamespace(
            spatial_compression_ratio=16,
            tokens_chunk_size=5,
            config=SimpleNamespace(
                clip_length=17,
                latent_channels=24,
                latents_mean=[0.0] * 24,
                latents_std=[1.0] * 24,
            ),
            encode=lambda x, **kw: (
                SimpleNamespace(
                    sample=lambda generator: x[:, :1, :, ::16, ::16].repeat(
                        1, 24, 1, 1, 1
                    )
                ),
            ),
            decode=Mock(return_value=(torch.zeros(1, 3, 124, 4, 4),)),
        )
        self.request = SimpleNamespace(
            capability=SimpleNamespace(model=SimpleNamespace(frames=124), steps=2),
            inputs=SimpleNamespace(size=(384, 256), prompt="test"),
            latent_shape=(1, 24, 37, 16, 24),
            seed=42,
        )

    def test_first(self):
        self.check_frames(None)

    def test_first_and_last(self):
        self.check_frames(Image.new("RGB", (384, 256), "white"))

    def check_frames(self, last):
        pipe = self.pipe
        count = 96 if last is None else 192
        prefix, edits = [], []
        mask = torch.zeros(37, 8, 12, dtype=torch.bool)
        mask[0, 0, 2] = mask[1, 0, 3] = True

        def inspect(model, args, kwargs):
            rows = kwargs["hidden_states"][0]
            prefix.append(rows[:count].clone())
            if edits:
                torch.testing.assert_close(
                    rows[count:], patchify_video_latents(edits[-1], pipe.patch_size)
                )
            self.reference = kwargs["video_indices"][2]
            self.query = kwargs["video_indices"][count + 96 + 3]

        def check(attn, args, output):
            x, rotary, _ = args
            baseline = attn.processor(attn, x, rotary)
            changed = (baseline != output).any(-1)[0].nonzero().flatten()
            self.assertEqual(changed.tolist(), [self.query.item()])
            scores = x.new_zeros(1, x.size(1))
            scores[0, self.reference] = 2
            expected = attn.processor(attn, x, rotary, scores)
            torch.testing.assert_close(output[:, self.query], expected[:, self.query])

        def edit(pipe, i, t, values):
            self.assertEqual(pipe.scheduler.step_index, i + 1)
            self.assertEqual(pipe.audio_scheduler.step_index, i + 1)
            self.assertEqual(values["latents"].shape, self.request.latent_shape)
            edits.append(values["latents"] + 1)
            return {"latents": edits[-1]}

        with (
            pipe.transformer.register_forward_pre_hook(inspect, with_kwargs=True),
            pipe.transformer.transformer_blocks[0].attn.register_forward_hook(check),
            temporal_attention(
                pipe, layers=(0,), start=0, stop=2, mask=mask, bias=2
            ) as events,
        ):
            generate(
                pipe,
                self.request,
                edit,
                first_frame=Image.new("RGB", (384, 256)),
                last_frame=last,
            )
        self.assertEqual(events, [(0, 0), (1, 0)])
        self.assertTrue(torch.equal(prefix[0], prefix[1]))
        torch.testing.assert_close(pipe.vae.decode.call_args.args[0], edits[-1])
