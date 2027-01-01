import unittest
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import patch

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
    from diffusers.modular_pipelines.minimax_h3.before_denoise import (
        MiniMaxH3PrepareLayoutStep,
        MiniMaxH3SetTimestepsStep,
    )
    from diffusers.modular_pipelines.minimax_h3.denoise import MiniMaxH3DenoiseStep

    from lsp.h3_attention import steer_request, temporal_attention


@unittest.skipUnless(HAS_H3, "requires Diffusers with MiniMax-H3")
class H3AttentionTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(7)
        blocks = MiniMaxH3DenoiseStep()
        blocks.set_progress_bar_config(disable=True)
        self.pipe = MiniMaxH3ModularPipeline(blocks=blocks)
        self.pipe.transformer = MiniMaxH3Transformer3DModel(
            num_attention_heads=2,
            attention_head_dim=8,
            hidden_size=16,
            num_layers=2,
            num_refiner_layers=1,
            ffn_dim=24,
            in_channels=2,
            audio_in_channels=3,
            text_dim=4,
            freq_dim=8,
            time_embed_hidden_dim=16,
            time_embed_dim=8,
            rope_freq_dim=1,
        ).eval()
        self.pipe.scheduler = MiniMaxH3Scheduler()
        self.pipe.audio_scheduler = MiniMaxH3Scheduler(shift=3)
        mask = torch.zeros(3, 2, 2, dtype=torch.bool)
        mask[0, 1, 0] = mask[1, 0, 1] = mask[2, 1, 1] = True
        self.options = {
            "layers": (1,),
            "start": 1,
            "stop": 2,
            "mask": mask,
            "bias": 1.5,
        }

    def sample(self, grid=(3, 2, 2), audio_frames=2, steps=3):
        frames, height, width = grid
        p, tags, video, audio, text, _, _ = (
            MiniMaxH3PrepareLayoutStep.build_packed_sequence(
                torch.ones(3, dtype=torch.long),
                frames,
                height * 2,
                width * 2,
                audio_frames,
                (1, 2, 2),
                2,
                2,
                0,
            )
        )
        for scheduler in (self.pipe.scheduler, self.pipe.audio_scheduler):
            scheduler.set_timesteps(steps + 1)
        ts = self.pipe.scheduler.timesteps
        audio_ts = self.pipe.audio_scheduler.timesteps
        plan = [
            MiniMaxH3SetTimestepsStep.build_row_timesteps(
                video, audio, 0, 0, len(text), float(t), float(a), 1, 1
            )
            for t, a in zip(ts, audio_ts)
        ]
        rng = torch.Generator().manual_seed(42)
        return self.pipe(
            timesteps=ts,
            audio_timesteps=audio_ts,
            latents=torch.randn(len(video), 8, generator=rng),
            audio_latents=torch.randn(len(audio), 3, generator=rng),
            prompt_embeds=torch.randn(1, len(text), 4, generator=rng),
            row_timestep_plan=plan,
            denoiser_input_fields={
                "position_ids": p,
                "token_tags": tags,
                "video_indices": video,
                "audio_indices": audio,
                "text_indices": text,
            },
            output="latents",
        )

    def test_matches_dense_logit_bias_and_preserves_unselected_rows(self):
        baseline = self.sample()
        observed = []

        def check(attn, args, output):
            x, rotary, _ = args
            original = attn.processor(attn, x, rotary)
            if self.pipe.scheduler.step_index != 1:
                self.assertTrue(torch.equal(output, original))
                return
            # The layout prefixes the 12 video rows with 3 text and 4 stereo audio rows.
            scores = x.new_zeros(19, 19)
            scores[[12, 18], 9] = 1.5
            expected = attn.processor(attn, x, rotary, scores)
            torch.testing.assert_close(output, expected)
            changed = (output != original).any(dim=-1)[0].nonzero().flatten()
            observed.append(changed.tolist())

        attn = self.pipe.transformer.transformer_blocks[1].attn
        with (
            attn.register_forward_hook(check),
            temporal_attention(self.pipe, **self.options) as events,
        ):
            guided = self.sample()
            self.assertIs(self.pipe._lsp_attention_events, events)
        self.assertEqual(events, [(1, 1)])
        self.assertEqual(observed, [[12, 18]])
        self.assertFalse(torch.equal(baseline, guided))
        torch.testing.assert_close(self.sample(), baseline, rtol=0, atol=0)

    def test_multiple_history_frames_supply_keys_only(self):
        observed = []

        def check(attn, args, output):
            if self.pipe.scheduler.step_index != 1:
                return
            x, rotary, _ = args
            scores = x.new_zeros(19, 19)
            scores[18, [9, 12]] = 1.5
            torch.testing.assert_close(output, attn.processor(attn, x, rotary, scores))
            baseline = attn.processor(attn, x, rotary)
            observed.append(
                (output != baseline).any(-1)[0].nonzero().flatten().tolist()
            )

        with (
            self.pipe.transformer.transformer_blocks[1].attn.register_forward_hook(
                check
            ),
            temporal_attention(self.pipe, **self.options, history=2) as events,
        ):
            self.sample()
        self.assertEqual(events, [(1, 1)])
        self.assertEqual(observed, [[18]])

    def test_portable_history_and_default(self):
        selection = SimpleNamespace(
            mask_xyxy=(1, 0, 2, 1), layers=(1,), start=1, stop=2, bias=1.5, history=2
        )
        request = SimpleNamespace(
            latent_shape=(1, 2, 3, 4, 4),
            capability=SimpleNamespace(selections=(selection,)),
        )
        mask = torch.zeros_like(self.options["mask"])
        mask[:, 0, 1] = True
        for history in (2, None):
            selection.history = history
            with steer_request(self.pipe, request):
                portable = self.sample()
            with temporal_attention(
                self.pipe, **(self.options | {"mask": mask}), history=history or 1
            ):
                direct = self.sample()
            torch.testing.assert_close(portable, direct, rtol=0, atol=0)

    def test_full_video_grid_uses_bounded_queries_and_shared_bf16_key_bias(self):
        model = self.pipe.transformer
        for name, module in model.named_children():
            if name not in model._keep_in_fp32_modules:
                module.bfloat16()
        mask = torch.ones(37, 8, 12, dtype=torch.bool)
        sizes = []
        sdpa = torch.nn.functional.scaled_dot_product_attention

        def observe(query, key, value, *, attn_mask=None, **kwargs):
            if attn_mask is not None:
                self.assertEqual(attn_mask.dtype, torch.bfloat16)
                self.assertEqual(attn_mask.shape, (1, mask.numel() + 3 + 414))
                sizes.append(query.shape[2])
            return sdpa(query, key, value, attn_mask=attn_mask, **kwargs)

        with (
            patch.object(torch.nn.functional, "scaled_dot_product_attention", observe),
            temporal_attention(
                self.pipe, layers=(0,), start=0, stop=1, mask=mask, bias=1.5
            ),
        ):
            result = self.sample(grid=mask.shape, audio_frames=207, steps=1)
        self.assertTrue(result.isfinite().all())
        self.assertEqual(sum(sizes), mask[1:].numel())
        self.assertLessEqual(max(sizes), 64)

    def test_interruption_restores_hooks(self):
        baseline = self.sample()

        def abort(*args):
            raise RuntimeError("sampling interrupted")

        attn = self.pipe.transformer.transformer_blocks[1].attn
        with (
            self.assertLogs("diffusers.modular_pipelines.modular_pipeline", "ERROR"),
            self.assertRaisesRegex(RuntimeError, "sampling interrupted"),
            attn.register_forward_hook(abort),
            temporal_attention(
                self.pipe, **(self.options | {"layers": (0, 1), "start": 0})
            ) as events,
        ):
            self.sample()
        self.assertEqual(events, [(0, 0), (0, 1)])
        self.assertFalse(hasattr(self.pipe, "_lsp_attention_events"))
        torch.testing.assert_close(self.sample(), baseline, rtol=0, atol=0)

    def test_rejects_invalid_or_unused_targets(self):
        self.enterContext(
            self.assertLogs("diffusers.modular_pipelines.modular_pipeline", "ERROR")
        )
        for changes in (
            {"history": True},
            {"history": 0},
            {"history": 3},
            {"history": 37, "mask": torch.ones(38, 1, 1, dtype=torch.bool)},
            {"history": 2, "mask": torch.tensor([True, True, False]).view(3, 1, 1)},
            {"layers": (2,)},
            {"layers": (0, 0)},
            {"start": -1},
            {"stop": 4},
            {"bias": float("nan")},
            {"bias": 0},
            {"mask": torch.ones(3, 2, 2)},
            {"mask": torch.zeros(3, 2, 2, dtype=torch.bool)},
            {"mask": torch.ones(3, 1, 4, dtype=torch.bool)},
        ):
            with (
                self.subTest(changes=changes),
                self.assertRaises(ValueError),
                temporal_attention(self.pipe, **(self.options | changes)),
            ):
                self.sample()
            self.assertFalse(hasattr(self.pipe, "_lsp_attention_events"))
        with (
            self.assertRaisesRegex(RuntimeError, "missing"),
            temporal_attention(self.pipe, **self.options),
        ):
            pass
