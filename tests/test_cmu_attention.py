"""Offline verification of CMU-style trajectory Gaussian bias and text K/V amplification."""

import math
import unittest
from importlib.util import find_spec
from pathlib import Path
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

    from lsp.h3_attention import (
        AttentionEvent,
        boost_text_kv,
        temporal_attention,
        trajectory_attention,
    )


def _lighting_tokenizer():
    merged = [
        "Ġs",
        "Ġsk",
        "Ġska",
        "Ġskat",
        "Ġskate",
        "Ġskater",
        "Ġw",
        "Ġwa",
        "Ġwar",
        "Ġwarm",
        "Ġl",
        "Ġla",
        "Ġlam",
        "Ġlamp",
    ]
    media = ["<|image_pad|>", "<|video_pad|>", "<|vision_start|>", "<|vision_end|>"]
    vocab = sorted(ByteLevel.alphabet()) + media + merged
    return Qwen2TokenizerFast(
        vocab={s: i for i, s in enumerate(vocab)},
        merges=[(s[:-1], s[-1]) for s in merged],
    )


def _make_denoise_pipe(*, num_layers=2, heads=2, head_dim=8):
    blocks = MiniMaxH3DenoiseStep()
    blocks.set_progress_bar_config(disable=True)
    pipe = MiniMaxH3ModularPipeline(blocks=blocks)
    pipe.transformer = MiniMaxH3Transformer3DModel(
        num_attention_heads=heads,
        attention_head_dim=head_dim,
        hidden_size=heads * head_dim,
        num_layers=num_layers,
        num_refiner_layers=1,
        ffn_dim=heads * head_dim + 8,
        in_channels=2,
        audio_in_channels=3,
        text_dim=4,
        freq_dim=8,
        time_embed_hidden_dim=16,
        time_embed_dim=8,
        rope_freq_dim=1,
    ).eval()
    pipe.scheduler = MiniMaxH3Scheduler()
    pipe.audio_scheduler = MiniMaxH3Scheduler(shift=3)
    return pipe


def _run_denoise(
    pipe,
    *,
    grid=(4, 4, 5),
    audio_frames=2,
    steps=4,
    keyframe_anchors=(),
    seed=42,
):
    frames, height, width = grid
    p, tags, video, audio, text, cond_video_rows, _ = (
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
            keyframe_anchors=keyframe_anchors,
        )
    )
    for scheduler in (pipe.scheduler, pipe.audio_scheduler):
        scheduler.set_timesteps(steps + 1)
    ts = pipe.scheduler.timesteps
    audio_ts = pipe.audio_scheduler.timesteps
    plan = [
        MiniMaxH3SetTimestepsStep.build_row_timesteps(
            video, audio, cond_video_rows, 0, len(text), float(t), float(a), 1, 1
        )
        for t, a in zip(ts, audio_ts, strict=True)
    ]
    rng = torch.Generator().manual_seed(seed)
    return pipe(
        timesteps=ts,
        audio_timesteps=audio_ts,
        latents=torch.randn(len(video), 8, generator=rng),
        audio_latents=torch.randn(len(audio), 3, generator=rng),
        prompt_embeds=torch.randn(1, len(text), 4, generator=rng),
        row_timestep_plan=plan,
        num_condition_video_rows=cond_video_rows,
        denoiser_input_fields={
            "position_ids": p,
            "token_tags": tags,
            "video_indices": video,
            "audio_indices": audio,
            "text_indices": text,
        },
        output="latents",
    )


def _make_text_pipe(workflow="t2va"):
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
    pipe.tokenizer = _lighting_tokenizer()
    pipe.processor = Qwen3VLProcessor(
        Qwen2VLImageProcessor(patch_size=16, merge_size=2, do_resize=False),
        pipe.tokenizer,
        Qwen3VLVideoProcessor(),
    )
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


@unittest.skipUnless(HAS_H3, "requires Diffusers with MiniMax-H3")
class TrajectoryAttentionTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(11)
        self.pipe = _make_denoise_pipe()

    def test_gaussian_bias_peaks_at_path_and_decays_smoothly_across_frames(self):
        grid = (4, 4, 5)
        frames, height, width = grid
        frame_size = height * width
        keys = [(0, 1, 1), (0, 1, 2)]
        path = [(0.0, 0.0), (1.0, 1.0)]
        sigma_patch = 1.25
        strength = 2.4
        baseline = _run_denoise(self.pipe, grid=grid, steps=3)
        checked = []

        def verify_dense(attn, args, output):
            x, rotary, _ = args
            original = attn.processor(attn, x, rotary)
            step = self.pipe.scheduler.step_index or 0
            if step != 1:
                self.assertTrue(torch.equal(output, original))
                return
            # Layout: 3 text + 4 audio + 80 video rows.
            video_start = x.size(1) - frames * frame_size
            key_rows = [video_start + y * width + x_c for _, y, x_c in keys]
            scores = x.new_zeros(x.size(1), x.size(1))
            for t in range(1, frames):
                frac = t / (frames - 1)
                tx, ty = frac * width - 0.5, frac * height - 0.5
                for py in range(height):
                    for px in range(width):
                        d2 = (px - tx) ** 2 + (py - ty) ** 2
                        b = strength * math.exp(-d2 / (2.0 * sigma_patch**2))
                        q_row = video_start + t * frame_size + py * width + px
                        scores[q_row, key_rows] = b
            expected = attn.processor(attn, x, rotary, scores)
            torch.testing.assert_close(output, expected, rtol=1e-5, atol=1e-5)
            # Text, audio, and frame-0 history rows must be bit-for-bit untouched.
            self.assertTrue(
                torch.equal(
                    output[:, : video_start + frame_size],
                    original[:, : video_start + frame_size],
                )
            )
            checked.append(step)

        attn = self.pipe.transformer.transformer_blocks[1].attn
        with (
            attn.register_forward_hook(verify_dense),
            trajectory_attention(
                self.pipe,
                layers=(1,),
                start=1,
                stop=2,
                keys=keys,
                path=path,
                sigma_patch=sigma_patch,
                strength=strength,
            ) as events,
        ):
            guided = _run_denoise(self.pipe, grid=grid, steps=3)
        self.assertEqual(checked, [1])
        self.assertEqual(len(events), 1)
        ev = events[0]
        self.assertIsInstance(ev, AttentionEvent)
        step, layer, active_queries, max_bias, sigma = ev
        self.assertEqual((step, layer), (1, 1))
        self.assertEqual(active_queries, (frames - 1) * frame_size)
        # Nearest cell-center distance across frames 1..3 is at frame 1 (1/6, -1/6) -> d^2 = 1/18.
        expected_peak = strength * math.exp(-(1.0 / 18.0) / (2.0 * sigma_patch**2))
        self.assertAlmostEqual(max_bias, expected_peak, places=5)
        self.assertAlmostEqual(sigma, float(self.pipe.scheduler.sigmas[1]), places=6)
        self.assertFalse(torch.equal(baseline, guided))
        torch.testing.assert_close(
            _run_denoise(self.pipe, grid=grid, steps=3), baseline, rtol=0, atol=0
        )

        # Verify monotonic peak & smooth spatial decay analytically with zero Q/K.
        pipe_zero = _make_denoise_pipe(num_layers=1, heads=1, head_dim=8)
        attn0 = pipe_zero.transformer.transformer_blocks[0].attn
        with torch.no_grad():
            for proj in (attn0.to_q, attn0.to_k):
                proj.weight.zero_()
                if proj.bias is not None:
                    proj.bias.zero_()
        observed_shifts = []

        def verify_decay(attn_mod, args, output):
            x, rotary, _ = args
            original = attn_mod.processor(attn_mod, x, rotary)
            video_start = x.size(1) - frames * frame_size
            # Frame 1 target is exact patch (1, 1); Frame 2 target is (2, 1); Frame 3 is (3, 1).
            for t, center_x in ((1, 1), (2, 2), (3, 3)):
                diffs = []
                for px in range(width):
                    row = video_start + t * frame_size + 1 * width + px
                    diffs.append(float((output[0, row] - original[0, row]).norm()))
                # Peak strictly at center_x and strictly decaying with distance!
                self.assertEqual(diffs.index(max(diffs)), center_x)
                for px in range(width):
                    for other_px in range(width):
                        if abs(px - center_x) < abs(other_px - center_x):
                            self.assertGreater(diffs[px], diffs[other_px])
                observed_shifts.append((t, center_x, diffs[center_x]))

        with (
            attn0.register_forward_hook(verify_decay),
            trajectory_attention(
                pipe_zero,
                layers=(0,),
                start=0,
                stop=1,
                keys=[(0, 0, 0)],
                path=[(0, 1), (1, 1), (2, 1), (3, 1)],
                sigma_patch=1.0,
                strength=3.0,
                coord_space="patch",
            ),
        ):
            _run_denoise(pipe_zero, grid=grid, steps=1)
        self.assertEqual([t for t, _, _ in observed_shifts], [1, 2, 3])

    def test_min_sigma_noise_gating_on_above_and_off_below_threshold(self):
        # Use 8 steps so sigmas cleanly straddle CMU's 0.48 threshold.
        probe = MiniMaxH3Scheduler()
        probe.set_timesteps(9)
        sigmas = [float(s) for s in probe.sigmas[:-1]]
        threshold = 0.65
        above = [i for i, s in enumerate(sigmas) if s >= threshold]
        below = [i for i, s in enumerate(sigmas) if s < threshold]
        self.assertTrue(above and below)

        changed_steps = []
        unchanged_steps = []

        def inspect(attn, args, output):
            x, rotary, _ = args
            original = attn.processor(attn, x, rotary)
            s = self.pipe.scheduler.step_index or 0
            if torch.equal(output, original):
                unchanged_steps.append(s)
            else:
                changed_steps.append(s)

        attn = self.pipe.transformer.transformer_blocks[0].attn
        with (
            attn.register_forward_hook(inspect),
            trajectory_attention(
                self.pipe,
                layers=(0,),
                start=0,
                stop=8,
                keys=[(0, 0, 0)],
                path=[(0.1, 0.2), (0.9, 0.8)],
                sigma_patch=1.0,
                strength=2.0,
                min_sigma=threshold,
            ) as events,
        ):
            _run_denoise(self.pipe, grid=(3, 2, 3), steps=8)

        self.assertEqual(changed_steps, above)
        self.assertEqual(unchanged_steps, below)
        self.assertEqual(len(events), 8)
        for ev in events:
            self.assertAlmostEqual(ev.sigma, sigmas[ev.step], places=6)
            if ev.step in above:
                self.assertGreater(ev.active_queries, 0)
                self.assertGreater(ev.max_bias, 0.0)
            else:
                self.assertEqual(ev.active_queries, 0)
                self.assertEqual(ev.max_bias, 0.0)

        # Gating off every step in [start, stop) still exits cleanly with zero edits.
        baseline = _run_denoise(self.pipe, grid=(3, 2, 3), steps=3)
        with trajectory_attention(
            self.pipe,
            layers=(0,),
            start=0,
            stop=3,
            keys=[(0, 0, 0)],
            path=[(0.2, 0.2), (0.8, 0.8)],
            sigma_patch=1.0,
            strength=2.0,
            min_sigma=1.5,
        ) as gated_all:
            result = _run_denoise(self.pipe, grid=(3, 2, 3), steps=3)
        torch.testing.assert_close(result, baseline, rtol=0, atol=0)
        self.assertEqual(len(gated_all), 3)
        self.assertTrue(
            all(e.active_queries == 0 and e.max_bias == 0.0 for e in gated_all)
        )

    def test_multi_frame_history_works_with_and_without_fl2va_keyframes(self):
        grid = (4, 2, 3)
        frames, height, width = grid
        frame_size = height * width
        # Keys span frame 0 (t=0) and frame 1 (t=1).
        key_mask = torch.zeros(grid, dtype=torch.bool)
        key_mask[0, 0, 1] = True
        key_mask[1, 1, 2] = True
        path = [(0, 0), (1, 0), (2, 1), (1, 1)]
        sigma_patch = 1.0
        strength = 1.8

        for anchors in ((), ("first",), ("first", "last")):
            with self.subTest(anchors=anchors):
                cond_rows = len(anchors) * frame_size
                verified = []

                def verify(attn, args, output, cond_rows=cond_rows, verified=verified):
                    x, rotary, _ = args
                    original = attn.processor(attn, x, rotary)
                    if (self.pipe.scheduler.step_index or 0) != 1:
                        self.assertTrue(torch.equal(output, original))
                        return
                    video_start = x.size(1) - frames * frame_size
                    # Text has 3 rows, conditions immediately follow text.
                    cond_start = 3
                    key0 = (
                        cond_start + 0 * width + 1
                        if cond_rows > 0
                        else video_start + 0 * width + 1
                    )
                    # Frame 1 key always comes from generated rows, never last-frame condition.
                    key1 = video_start + frame_size + 1 * width + 2
                    scores = x.new_zeros(x.size(1), x.size(1))
                    for t in range(2, frames):
                        tx, ty = path[t]
                        for py in range(height):
                            for px in range(width):
                                d2 = (px - tx) ** 2 + (py - ty) ** 2
                                b = strength * math.exp(-d2 / (2.0 * sigma_patch**2))
                                q_row = video_start + t * frame_size + py * width + px
                                scores[q_row, [key0, key1]] = b
                    expected = attn.processor(attn, x, rotary, scores)
                    torch.testing.assert_close(output, expected, rtol=1e-5, atol=1e-5)
                    # Text, conditions, audio, and generated history frames 0..1 are untouched.
                    self.assertTrue(
                        torch.equal(
                            output[:, : video_start + 2 * frame_size],
                            original[:, : video_start + 2 * frame_size],
                        )
                    )
                    verified.append((key0, key1))

                attn = self.pipe.transformer.transformer_blocks[1].attn
                with (
                    attn.register_forward_hook(verify),
                    trajectory_attention(
                        self.pipe,
                        layers=(1,),
                        start=1,
                        stop=2,
                        keys=key_mask,
                        path=path,
                        sigma_patch=sigma_patch,
                        strength=strength,
                        history=2,
                        coord_space="patch",
                    ) as events,
                ):
                    _run_denoise(
                        self.pipe, grid=grid, steps=2, keyframe_anchors=anchors
                    )
                self.assertEqual(len(verified), 1)
                self.assertEqual(events[0].active_queries, (frames - 2) * frame_size)

        # Fail closed when FL2VA condition rows do not anchor frame 0 (e.g. last-only).
        with (
            self.assertLogs("diffusers.modular_pipelines.modular_pipeline", "ERROR"),
            self.assertRaisesRegex(ValueError, "patch grid"),
            trajectory_attention(
                self.pipe,
                layers=(0,),
                start=0,
                stop=1,
                keys=key_mask,
                path=path,
                sigma_patch=1.0,
                strength=1.5,
                history=2,
                coord_space="patch",
            ),
        ):
            _run_denoise(self.pipe, grid=grid, steps=1, keyframe_anchors=("last",))

    def test_multi_group_paths_schedules_and_zero_bias_skipping(self):
        grid = (4, 3, 4)
        frames, height, width = grid
        frame_size = height * width
        keys = {
            "knight": [(0, 0, 0)],
            "pawn": torch.tensor(
                [[False, False, False, True], [False] * 4, [False] * 4]
            ),
        }
        paths = {
            "knight": {0: (0.0, 0.0), 3: (1.0, 1.0)},
            "pawn": [(0.0, 1.0, 0.0), (1.0, 0.0, 1.0)],
        }
        strengths = {
            "knight": [0.0, 0.0, 2.0, 1.5],  # Frame 1 strength == 0!
            "pawn": lambda t: 0.0 if t == 1 else 1.2,
        }
        verified = []

        def verify(attn, args, output):
            x, rotary, _ = args
            original = attn.processor(attn, x, rotary)
            video_start = x.size(1) - frames * frame_size
            # Frame 0 (history) and frame 1 (strength == 0 for both groups) untouched!
            self.assertTrue(
                torch.equal(
                    output[:, : video_start + 2 * frame_size],
                    original[:, : video_start + 2 * frame_size],
                )
            )
            scores = x.new_zeros(x.size(1), x.size(1))
            k_knight = video_start + 0
            k_pawn = video_start + 3
            for t, sk in ((2, 2.0), (3, 1.5)):
                frac = t / (frames - 1)
                kx, ky = frac * width - 0.5, frac * height - 0.5
                px_t, py_t = (1.0 - frac) * width - 0.5, frac * height - 0.5
                for py in range(height):
                    for px in range(width):
                        q = video_start + t * frame_size + py * width + px
                        scores[q, k_knight] = sk * math.exp(
                            -((px - kx) ** 2 + (py - ky) ** 2) / 2.0
                        )
                        scores[q, k_pawn] = 1.2 * math.exp(
                            -((px - px_t) ** 2 + (py - py_t) ** 2) / 2.0
                        )
            expected = attn.processor(attn, x, rotary, scores)
            torch.testing.assert_close(output, expected, rtol=1e-5, atol=1e-5)
            verified.append(True)

        attn = self.pipe.transformer.transformer_blocks[0].attn
        with (
            attn.register_forward_hook(verify),
            trajectory_attention(
                self.pipe,
                layers=(0,),
                start=0,
                stop=1,
                keys=keys,
                path=paths,
                sigma_patch=1.0,
                strength=strengths,
                shape=grid,
            ) as events,
        ):
            _run_denoise(self.pipe, grid=grid, steps=1)
        self.assertEqual(verified, [True])
        # Only frames 2 and 3 had nonzero strength.
        self.assertEqual(events[0].active_queries, 2 * frame_size)

        # Very tight sigma_patch causes far patches to underflow to exact 0 and skip SDPA.
        sdpa = torch.nn.functional.scaled_dot_product_attention
        recomputed = []

        def count_sdpa(query, key, value, *, attn_mask=None, **kwargs):
            if attn_mask is not None:
                recomputed.append(query.shape[2])
            return sdpa(query, key, value, attn_mask=attn_mask, **kwargs)

        with (
            patch.object(
                torch.nn.functional, "scaled_dot_product_attention", count_sdpa
            ),
            trajectory_attention(
                self.pipe,
                layers=(0,),
                start=0,
                stop=1,
                keys=[(0, 0, 0)],
                path=[(0, 0), (0, 0)],
                sigma_patch=0.1,
                strength=2.0,
                coord_space="patch",
            ) as tight_events,
        ):
            _run_denoise(self.pipe, grid=(2, 4, 4), steps=1)
        self.assertEqual(sum(recomputed), tight_events[0].active_queries)
        self.assertLess(tight_events[0].active_queries, 16)

    def test_chunking_bf16_and_locked_clean_rows(self):
        model = self.pipe.transformer
        for name, module in model.named_children():
            if name not in model._keep_in_fp32_modules:
                module.bfloat16()
        grid = (4, 6, 6)  # 3 * 36 = 108 target queries (> 64 chunk size)
        sdpa = torch.nn.functional.scaled_dot_product_attention
        chunks = []

        def observe(query, key, value, *, attn_mask=None, **kwargs):
            if attn_mask is not None:
                self.assertEqual(attn_mask.dtype, torch.bfloat16)
                self.assertLessEqual(attn_mask.shape[2], 64)
                chunks.append(query.shape[2])
            return sdpa(query, key, value, attn_mask=attn_mask, **kwargs)

        with (
            patch.object(torch.nn.functional, "scaled_dot_product_attention", observe),
            trajectory_attention(
                self.pipe,
                layers=(0,),
                start=0,
                stop=1,
                keys=[(0, 0, 0)],
                path=lambda t: (t / 3.0, 0.5),
                sigma_patch=1.5,
                strength=1.5,
            ) as events,
        ):
            result = _run_denoise(self.pipe, grid=grid, steps=1)
        self.assertTrue(result.isfinite().all())
        self.assertEqual(sum(chunks), 108)
        self.assertEqual(chunks, [64, 44])
        self.assertEqual(events[0].active_queries, 108)

        # Locked clean rows are skipped cleanly and left bit-for-bit untouched.
        pipe_fp32 = _make_denoise_pipe()
        small_grid = (3, 2, 2)
        locked = torch.zeros(12, dtype=torch.bool)
        locked[4:8] = True  # Lock entire frame 1!
        pipe_fp32._lsp_clean_rows = locked

        def fix_locked_times(module, args, kwargs):
            times = kwargs["timestep"][kwargs["timestep_indices"]].clone()
            video = kwargs["video_indices"]
            current_locked = pipe_fp32._lsp_clean_rows
            times[video[current_locked]] = times[video[current_locked]].clamp_min(
                pipe_fp32.keyframe_noise_aug
            )
            kwargs["timestep"], kwargs["timestep_indices"] = torch.unique(
                times, return_inverse=True
            )

        def check_locked(attn, args, output):
            x, rotary, _ = args
            original = attn.processor(attn, x, rotary)
            video_start = x.size(1) - 12
            # Frame 0 (history) and frame 1 (locked) are bit-for-bit untouched.
            self.assertTrue(
                torch.equal(
                    output[:, : video_start + 8], original[:, : video_start + 8]
                )
            )
            # Frame 2 (unlocked) is modified.
            self.assertFalse(
                torch.equal(
                    output[:, video_start + 8 :], original[:, video_start + 8 :]
                )
            )

        try:
            with (
                pipe_fp32.transformer.register_forward_pre_hook(
                    fix_locked_times, with_kwargs=True, prepend=True
                ),
                pipe_fp32.transformer.transformer_blocks[0].attn.register_forward_hook(
                    check_locked
                ),
                trajectory_attention(
                    pipe_fp32,
                    layers=(0,),
                    start=0,
                    stop=1,
                    keys=[(0, 0, 0)],
                    path=[(0.0, 0.0), (1.0, 1.0)],
                    sigma_patch=1.0,
                    strength=2.0,
                ) as lock_events,
            ):
                _run_denoise(pipe_fp32, grid=small_grid, steps=1)
            self.assertEqual(lock_events[0].active_queries, 4)

            # Locking every target row fails closed.
            pipe_fp32._lsp_clean_rows = torch.ones(12, dtype=torch.bool)
            with (
                pipe_fp32.transformer.register_forward_pre_hook(
                    fix_locked_times, with_kwargs=True, prepend=True
                ),
                self.assertLogs(
                    "diffusers.modular_pipelines.modular_pipeline", "ERROR"
                ),
                self.assertRaisesRegex(ValueError, "locked"),
                trajectory_attention(
                    pipe_fp32,
                    layers=(0,),
                    start=0,
                    stop=1,
                    keys=[(0, 0, 0)],
                    path=[(0.0, 0.0), (1.0, 1.0)],
                    sigma_patch=1.0,
                    strength=2.0,
                ),
            ):
                _run_denoise(pipe_fp32, grid=small_grid, steps=1)
        finally:
            del pipe_fp32._lsp_clean_rows

    def test_runtime_integration_with_min_sigma_gating(self):
        from lsp import Capability, Runtime

        try:
            from . import test_h3_keyframes as kf_fixture
        except ImportError:
            import test_h3_keyframes as kf_fixture

        kf_fixture.H3KeyframeTests.setUp(self)
        data = Capability.load(
            Path(__file__).resolve().parents[1] / "examples/night-mail"
        ).model_dump()
        data["program"].update(start=0, stop=1)
        data["attention"] = None
        cap = Capability.model_validate(data | {"steps": 3})
        first = Image.new("RGB", (384, 256))
        runtime = Runtime.local(cap.model.id, cap.model.revision, first_frame=first)
        runtime.adapter.pipe = self.pipe

        probe = MiniMaxH3Scheduler()
        probe.set_timesteps(4)
        # Gate so steps 0 and 1 are active, step 2 is gated off!
        threshold = 0.5 * (float(probe.sigmas[1]) + float(probe.sigmas[2]))
        with trajectory_attention(
            self.pipe,
            layers=(0,),
            start=0,
            stop=3,
            keys=[(0, 2, 3), (1, 2, 4)],
            path=[(0.2, 0.3), (0.8, 0.6)],
            sigma_patch=1.5,
            strength=1.5,
            min_sigma=threshold,
            history=2,
        ) as events:
            result = runtime.run(
                cap,
                inputs={"prompt": "test", "target_region": [0, 0, 1, 1]},
                seed=42,
                budget={"max_inference_steps": 3},
            )
        self.assertTrue(result.metrics["external_attention"])
        self.assertEqual(result.metrics["attention_events"], [(0, 0), (1, 0)])
        self.assertEqual(len(events), 3)
        self.assertGreater(events[0].active_queries, 0)
        self.assertGreater(events[1].active_queries, 0)
        self.assertEqual(events[2].active_queries, 0)
        self.assertEqual(events[2].max_bias, 0.0)
        self.assertFalse(hasattr(self.pipe, "_lsp_attention_events"))
        self.assertFalse(hasattr(self.pipe, "_lsp_attention_slots"))

    def test_validation_and_cleanup(self):
        base = {
            "layers": (0,),
            "start": 0,
            "stop": 1,
            "keys": [(0, 0, 0)],
            "path": [(0.0, 0.0), (1.0, 1.0)],
            "sigma_patch": 1.0,
            "strength": 1.5,
        }
        bad_cases = [
            {"layers": ()},
            {"layers": (0, 0)},
            {"layers": (5,)},
            {"start": -1},
            {"stop": 51},
            {"sigma_patch": 0.0},
            {"sigma_patch": -1.0},
            {"sigma_patch": float("nan")},
            {"sigma_patch": True},
            {"min_sigma": -0.1},
            {"min_sigma": float("inf")},
            {"min_sigma": False},
            {"history": 0},
            {"history": 102},
            {"history": True},
            {"keys": []},
            {"keys": [(1, 0, 0)]},  # t >= history=1
            {"keys": [(0, -1, 0)]},
            {"keys": torch.zeros(3, 2, 2, dtype=torch.bool)},
            {"keys": torch.ones(3, 2, 2, dtype=torch.bool)},  # True in t >= history
            {"keys": {"a": [(0, 0, 0)]}, "path": [(0.0, 0.0)]},
            {"keys": {"a": [(0, 0, 0)]}, "path": {"b": [(0.0, 0.0)]}},
            {"path": []},
            {"path": [(-0.1, 0.5)]},
            {"path": [(0.5, float("nan"))]},
            {"path": [(0.5, 0.2, 0.2), (0.2, 0.8, 0.8)]},
            {"strength": 0.0},
            {"strength": -1.0},
            {"strength": float("nan")},
            {"strength": True},
            {"shape": (1, 2, 2)},  # T <= history
        ]
        for changes in bad_cases:
            with (
                self.subTest(changes=changes),
                self.assertRaises((ValueError, TypeError)),
                trajectory_attention(self.pipe, **(base | changes)),
            ):
                pass
            self.assertFalse(hasattr(self.pipe, "_lsp_attention_events"))
            self.assertFalse(hasattr(self.pipe, "_lsp_attention_slots"))

        with (
            self.assertRaisesRegex(RuntimeError, "missing"),
            trajectory_attention(self.pipe, **base),
        ):
            pass

    def test_coord_space_modes_cell_center_and_h3_latent_clock(self):
        from lsp.h3_attention import _extract_raw_path, _resolve_path
        from lsp.ops import frame_end, time_at

        grid = (4, 4, 5)
        _, height, width = grid
        # Normalized cell-center ((px + 0.5) / W, (py + 0.5) / H) lands on exact patch (px, py).
        cx_norm, cy_norm = 2.5 / width, 1.5 / height
        with trajectory_attention(
            self.pipe,
            layers=(0,),
            start=0,
            stop=1,
            keys=[(0, 0, 0)],
            path=[(cx_norm, cy_norm), (cx_norm, cy_norm)],
            sigma_patch=0.5,
            strength=2.5,
            coord_space="normalized",
        ) as events:
            _run_denoise(self.pipe, grid=grid, steps=1)
        self.assertAlmostEqual(events[0].max_bias, 2.5, places=5)

        # Normalized rejects > 1.0; patch rejects out-of-grid; auto rejects ambiguous integer [0, 1].
        with (
            self.assertRaisesRegex(ValueError, "coord_space='patch'"),
            trajectory_attention(
                self.pipe,
                layers=(0,),
                start=0,
                stop=1,
                keys=[(0, 0, 0)],
                path=[(0, 1), (2, 1)],
                sigma_patch=1.0,
                strength=1.5,
                shape=grid,
                coord_space="normalized",
            ),
        ):
            pass
        with (
            self.assertRaisesRegex(ValueError, "exceed"),
            trajectory_attention(
                self.pipe,
                layers=(0,),
                start=0,
                stop=1,
                keys=[(0, 0, 0)],
                path=[(0, 0), (5, 0)],
                sigma_patch=1.0,
                strength=1.5,
                shape=grid,
                coord_space="patch",
            ),
        ):
            pass
        with (
            self.assertRaisesRegex(ValueError, "ambiguous"),
            trajectory_attention(
                self.pipe,
                layers=(0,),
                start=0,
                stop=1,
                keys=[(0, 0, 0)],
                path=[(0, 0), (1, 1)],
                sigma_patch=1.0,
                strength=1.5,
                shape=grid,
                coord_space="auto",
            ),
        ):
            pass
        with (
            self.assertRaisesRegex(ValueError, "coord_space"),
            trajectory_attention(
                self.pipe,
                layers=(0,),
                start=0,
                stop=1,
                keys=[(0, 0, 0)],
                path=[(0.2, 0.2), (0.8, 0.8)],
                sigma_patch=1.0,
                strength=1.5,
                coord_space="pixel",
            ),
        ):
            pass

        # Unambiguous auto modes work cleanly.
        auto_patch = _resolve_path(
            _extract_raw_path([(0, 1), (3, 2)]), (2, 4, 5), coord_space="auto"
        )
        torch.testing.assert_close(
            auto_patch, torch.tensor([[0.0, 1.0], [3.0, 2.0]], dtype=torch.float64)
        )
        auto_norm = _resolve_path(
            _extract_raw_path([(0.5, 0.5), (0.5, 0.5)]), (2, 4, 5), coord_space="auto"
        )
        torch.testing.assert_close(
            auto_norm, torch.tensor([[2.0, 1.5], [2.0, 1.5]], dtype=torch.float64)
        )

        # Native H3 latent frame count (37) uses H3 causal clock time_at(..., clock="h3_latent").
        h3_timed = _resolve_path(
            _extract_raw_path([(0.0, 0.0, 0.5), (1.0, 1.0, 0.5)]),
            (37, 8, 12),
            coord_space="normalized",
        )
        h3_endpoints = _resolve_path(
            _extract_raw_path([(0.0, 0.5), (1.0, 0.5)]),
            (37, 8, 12),
            coord_space="normalized",
        )
        torch.testing.assert_close(h3_timed, h3_endpoints)
        for frame in (0, 1, 2, 5, 36):
            u = time_at(frame, 37, clock="h3_latent")
            self.assertAlmostEqual(u, frame_end(frame) / frame_end(36), places=7)
            self.assertAlmostEqual(float(h3_timed[frame, 0]), u * 12.0 - 0.5, places=6)
        # Frame 1 in H3 causal clock is 4/123 (~0.03252), distinct from uniform 1/36 (~0.02778).
        self.assertNotAlmostEqual(
            float(h3_timed[1, 0]), (1 / 36) * 12.0 - 0.5, places=2
        )


@unittest.skipUnless(HAS_H3, "requires Diffusers with MiniMax-H3")
class BoostTextKVTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(13)
        self.prompt = "A skater under a warm lamp."
        self.phrase = "warm lamp"

    def _sample(self, pipe, prompt=None, steps=3, **kwargs):
        return pipe(
            prompt=self.prompt if prompt is None else prompt,
            height=64,
            width=64,
            num_frames=124,
            num_inference_steps=steps,
            generator=torch.Generator().manual_seed(42),
            output="latents",
            **kwargs,
        )

    def test_uniform_copies_matches_explicit_kv_duplication_and_isolates_rows(self):
        pipe = _make_text_pipe("t2va")
        mask = torch.zeros(37, 2, 2, dtype=torch.bool)
        mask[0, 0, 1] = mask[12, 1, 0] = mask[36, 1, 1] = True
        baseline = self._sample(pipe)

        soft_attn_outputs = []
        dup_attn_outputs = []

        def capture(bucket):
            def hook(attn, args, output):
                if (pipe.scheduler.step_index or 0) == 1:
                    x, rotary, _ = args
                    original = attn.processor(attn, x, rotary)
                    rows = mask.flatten().nonzero().flatten() + x.size(1) - mask.numel()
                    changed = (output != original).any(-1)[0].nonzero().flatten()
                    self.assertTrue(torch.equal(changed, rows))
                    bucket.append(output.clone())

            return hook

        attn = pipe.transformer.transformer_blocks[1].attn
        with (
            attn.register_forward_hook(capture(soft_attn_outputs)),
            boost_text_kv(
                pipe,
                prompt=self.prompt,
                phrase=self.phrase,
                layers=(1,),
                start=1,
                stop=2,
                mask=mask,
                copies=3,
            ) as soft_events,
        ):
            soft_latents = self._sample(pipe)

        with (
            attn.register_forward_hook(capture(dup_attn_outputs)),
            boost_text_kv(
                pipe,
                prompt=self.prompt,
                phrase=self.phrase,
                layers=(1,),
                start=1,
                stop=2,
                mask=mask,
                copies=3,
                duplicate_kv=True,
            ) as dup_events,
        ):
            dup_latents = self._sample(pipe)

        self.assertEqual(len(soft_attn_outputs), 1)
        self.assertEqual(len(dup_attn_outputs), 1)
        torch.testing.assert_close(
            soft_attn_outputs[0], dup_attn_outputs[0], rtol=1e-5, atol=1e-5
        )
        torch.testing.assert_close(soft_latents, dup_latents, rtol=1e-5, atol=1e-5)
        self.assertFalse(torch.equal(soft_latents, baseline))
        self.assertEqual(soft_events[0].active_queries, 3)
        self.assertAlmostEqual(soft_events[0].max_bias, math.log(3.0), places=5)
        self.assertEqual(dup_events[0].active_queries, 3)
        self.assertAlmostEqual(dup_events[0].max_bias, math.log(3.0), places=5)
        torch.testing.assert_close(self._sample(pipe), baseline, rtol=0, atol=0)

    def test_continuous_weight_map_matches_explicit_kv_duplication_and_spatial_2d(self):
        pipe = _make_text_pipe("t2va")
        # Three masked patches with continuous weights: 1.0 (near lamp), 0.5 (skater), 0.0 (zero).
        # One unmasked patch with nonzero weight_map (0.9) that must remain bit-for-bit untouched.
        mask = torch.zeros(37, 2, 2, dtype=torch.bool)
        mask[5, 0, 0] = True  # w = 1.0 -> log(4) == 4 copies
        mask[5, 0, 1] = True  # w = 0.5 -> 0.5 * log(4) == log(2) == 2 copies
        mask[5, 1, 0] = True  # w = 0.0 -> untouched!
        weight_map = torch.zeros(37, 2, 2, dtype=torch.float32)
        weight_map[5, 0, 0] = 1.0
        weight_map[5, 0, 1] = 0.5
        weight_map[5, 1, 0] = 0.0
        weight_map[5, 1, 1] = 0.9  # Outside mask!

        attn = pipe.transformer.transformer_blocks[1].attn
        captured = {}

        def grab(key):
            def hook(module, args, output):
                if (pipe.scheduler.step_index or 0) == 1:
                    x, rotary, _ = args
                    captured[key] = (
                        output.clone(),
                        module.processor(module, x, rotary).clone(),
                        x.size(1) - mask.numel(),
                    )

            return hook

        with (
            attn.register_forward_hook(grab("continuous")),
            boost_text_kv(
                pipe,
                prompt=self.prompt,
                phrase=self.phrase,
                layers=(1,),
                start=1,
                stop=2,
                mask=mask,
                copies=4.0,
                weight_map=weight_map,
            ) as events,
        ):
            self._sample(pipe)

        # Reference 1: explicit duplicate_kv with copies=4 on patch (5, 0, 0).
        m4 = torch.zeros_like(mask)
        m4[5, 0, 0] = True
        with (
            attn.register_forward_hook(grab("dup4")),
            boost_text_kv(
                pipe,
                prompt=self.prompt,
                phrase=self.phrase,
                layers=(1,),
                start=1,
                stop=2,
                mask=m4,
                copies=4,
                duplicate_kv=True,
            ),
        ):
            self._sample(pipe)

        # Reference 2: explicit duplicate_kv with copies=2 on patch (5, 0, 1).
        m2 = torch.zeros_like(mask)
        m2[5, 0, 1] = True
        with (
            attn.register_forward_hook(grab("dup2")),
            boost_text_kv(
                pipe,
                prompt=self.prompt,
                phrase=self.phrase,
                layers=(1,),
                start=1,
                stop=2,
                mask=m2,
                copies=2,
                duplicate_kv=True,
            ),
        ):
            self._sample(pipe)

        out_c, orig_c, vstart = captured["continuous"]
        out_4, _, _ = captured["dup4"]
        out_2, _, _ = captured["dup2"]
        row_lamp = vstart + 5 * 4 + 0
        row_skater = vstart + 5 * 4 + 1
        row_zero = vstart + 5 * 4 + 2
        row_unmasked = vstart + 5 * 4 + 3

        torch.testing.assert_close(
            out_c[:, row_lamp], out_4[:, row_lamp], rtol=1e-5, atol=1e-5
        )
        torch.testing.assert_close(
            out_c[:, row_skater], out_2[:, row_skater], rtol=1e-5, atol=1e-5
        )
        # Zero-weight masked row, unmasked row, text rows, and audio rows are bit-for-bit untouched.
        self.assertTrue(torch.equal(out_c[:, row_zero], orig_c[:, row_zero]))
        self.assertTrue(torch.equal(out_c[:, row_unmasked], orig_c[:, row_unmasked]))
        changed = (out_c != orig_c).any(-1)[0].nonzero().flatten().tolist()
        self.assertEqual(changed, [row_lamp, row_skater])
        self.assertEqual(events[0].active_queries, 2)
        self.assertAlmostEqual(events[0].max_bias, math.log(4.0), places=5)

        # Verify 2D spatial (H, W) weight_map matches 3D expanded weight_map identically.
        spatial_w = torch.tensor([[1.0, 0.5], [0.0, 0.9]], dtype=torch.float32)
        with boost_text_kv(
            pipe,
            prompt=self.prompt,
            phrase=self.phrase,
            layers=(1,),
            start=1,
            stop=2,
            mask=mask,
            copies=4.0,
            weight_map=spatial_w,
        ):
            res_2d = self._sample(pipe)
        with boost_text_kv(
            pipe,
            prompt=self.prompt,
            phrase=self.phrase,
            layers=(1,),
            start=1,
            stop=2,
            mask=mask,
            copies=4.0,
            weight_map=weight_map,
        ):
            res_3d = self._sample(pipe)
        torch.testing.assert_close(res_2d, res_3d, rtol=0, atol=0)

    def test_fl2va_vision_prefix_min_sigma_and_composition(self):
        pipe = _make_text_pipe("fl2va")
        mask = torch.zeros(37, 2, 2, dtype=torch.bool)
        mask[10, 0, 1] = mask[36, 1, 1] = True
        fl2va_kwargs = {
            "image": Image.new("RGB", (64, 64)),
            "last_image": Image.new("RGB", (64, 64)),
            "condition_latents": [torch.zeros(1, 24, 1, 4, 4) for _ in range(2)],
        }
        # 5 steps -> 4 denoising evaluations; pick min_sigma between step 1 and step 2.
        probe = MiniMaxH3Scheduler()
        probe.set_timesteps(5)
        threshold = 0.5 * (float(probe.sigmas[1]) + float(probe.sigmas[2]))
        seen_changed = []
        seen_unchanged = []

        def check_gate(attn, args, output):
            x, rotary, _ = args
            orig = attn.processor(attn, x, rotary)
            s = pipe.scheduler.step_index or 0
            if torch.equal(output, orig):
                seen_unchanged.append(s)
            else:
                seen_changed.append(s)

        attn1 = pipe.transformer.transformer_blocks[1].attn
        with (
            attn1.register_forward_hook(check_gate),
            trajectory_attention(
                pipe,
                layers=(0,),
                start=0,
                stop=4,
                keys=[(0, 0, 0), (1, 0, 1)],
                path=[(0.1, 0.2), (0.9, 0.8)],
                sigma_patch=1.0,
                strength=1.5,
                history=2,
                min_sigma=threshold,
            ) as traj_events,
            boost_text_kv(
                pipe,
                prompt=self.prompt,
                phrase=self.phrase,
                layers=(1,),
                start=0,
                stop=4,
                mask=mask,
                copies=3.0,
                min_sigma=threshold,
            ) as kv_events,
        ):
            # Overlapping (step, layer) conflicts fail closed!
            with (
                self.assertRaisesRegex(RuntimeError, "step and layer"),
                temporal_attention(
                    pipe,
                    layers=(0,),
                    start=1,
                    stop=2,
                    mask=torch.ones_like(mask),
                    bias=1.0,
                ),
            ):
                pass
            self._sample(pipe, steps=5, **fl2va_kwargs)

        self.assertEqual(seen_changed, [0, 1])
        self.assertEqual(seen_unchanged, [2, 3])
        self.assertEqual(len(traj_events), 4)
        self.assertEqual(len(kv_events), 4)
        self.assertEqual(
            [e.active_queries > 0 for e in kv_events], [True, True, False, False]
        )
        self.assertEqual(
            [e.active_queries > 0 for e in traj_events], [True, True, False, False]
        )
        self.assertFalse(hasattr(pipe, "_lsp_attention_events"))
        self.assertFalse(hasattr(pipe, "_lsp_attention_slots"))

    def test_validation_locked_rows_and_prompt_mismatch(self):
        pipe = _make_text_pipe("t2va")
        mask = torch.zeros(37, 2, 2, dtype=torch.bool)
        mask[2, 0, 0] = True
        base = {
            "prompt": self.prompt,
            "phrase": self.phrase,
            "layers": (0,),
            "start": 0,
            "stop": 1,
            "mask": mask,
            "copies": 2.0,
        }
        for changes in (
            {"copies": 1.0},
            {"copies": 0.5},
            {"copies": -2.0},
            {"copies": float("nan")},
            {"copies": True},
            {"duplicate_kv": 1},
            {"copies": 2.5, "duplicate_kv": True},
            {"weight_map": torch.full((37, 2, 2), 1.5)},
            {"weight_map": torch.full((37, 2, 2), -0.1)},
            {"weight_map": torch.full((37, 2, 2), float("nan"))},
            {"weight_map": torch.ones(37, 2, 2, dtype=torch.bool)},
            {"weight_map": torch.ones(3, 3)},
            {"weight_map": torch.zeros(37, 2, 2)},
            {
                "weight_map": torch.full((37, 2, 2), 0.5),
                "copies": 2,
                "duplicate_kv": True,
            },
            {"phrase": "missing"},
            {"phrase": "amp"},
            {"mask": torch.zeros_like(mask)},
            {"min_sigma": -0.5},
        ):
            with (
                self.subTest(changes=changes),
                self.assertRaises(ValueError),
                boost_text_kv(pipe, **(base | changes)),
            ):
                pass
            self.assertFalse(hasattr(pipe, "_lsp_attention_events"))

        # Mismatched live prompt fails closed.
        with (
            self.assertLogs("diffusers.modular_pipelines.modular_pipeline", "ERROR"),
            self.assertRaisesRegex(ValueError, "specified prompt"),
            boost_text_kv(pipe, **base),
        ):
            self._sample(pipe, prompt="Another warm lamp.")
        self.assertFalse(hasattr(pipe, "_lsp_attention_events"))

        # Locked clean rows are skipped (unlocked rows still boosted) and fail closed if all masked rows are locked.
        mask2 = torch.zeros(37, 2, 2, dtype=torch.bool)
        mask2[2, 0, 0] = mask2[2, 0, 1] = True
        w_partial = torch.zeros(37, 2, 2, dtype=torch.float32)
        w_partial[2, 0, 0] = 1.0  # locked!
        w_partial[2, 0, 1] = 0.5  # unlocked!
        locked_partial = torch.zeros(mask2.numel(), dtype=torch.bool)
        locked_partial[2 * 4 + 0] = True
        pipe._lsp_clean_rows = locked_partial

        def clamp_locked_times(module, args, kwargs):
            times = kwargs["timestep"][kwargs["timestep_indices"]].clone()
            video = kwargs["video_indices"]
            cur = pipe._lsp_clean_rows
            times[video[cur]] = times[video[cur]].clamp_min(pipe.keyframe_noise_aug)
            kwargs["timestep"], kwargs["timestep_indices"] = torch.unique(
                times, return_inverse=True
            )

        try:
            with (
                pipe.transformer.register_forward_pre_hook(
                    clamp_locked_times, with_kwargs=True, prepend=True
                ),
                boost_text_kv(
                    pipe,
                    **(base | {"mask": mask2, "copies": 4.0, "weight_map": w_partial}),
                ) as lock_events,
            ):
                self._sample(pipe)
            self.assertEqual(lock_events[0].active_queries, 1)
            self.assertAlmostEqual(
                lock_events[0].max_bias, 0.5 * math.log(4.0), places=5
            )

            pipe._lsp_clean_rows = torch.ones(mask.numel(), dtype=torch.bool)
            with (
                pipe.transformer.register_forward_pre_hook(
                    clamp_locked_times, with_kwargs=True, prepend=True
                ),
                self.assertLogs(
                    "diffusers.modular_pipelines.modular_pipeline", "ERROR"
                ),
                self.assertRaisesRegex(ValueError, "locked"),
                boost_text_kv(pipe, **base),
            ):
                self._sample(pipe)
        finally:
            del pipe._lsp_clean_rows

        with (
            self.assertRaisesRegex(RuntimeError, "missing"),
            boost_text_kv(pipe, **base),
        ):
            pass


if __name__ == "__main__":
    unittest.main()
