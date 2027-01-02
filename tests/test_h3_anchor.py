"""Offline clean-context tests using H3's real packed denoising loop."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

if __package__:
    from . import test_h3_pipeline as pipeline
    from . import test_h3_text as text
else:
    import test_h3_pipeline as pipeline
    import test_h3_text as text

if pipeline.HAS_H3:
    import torch
    from diffusers import MiniMaxH3ModularPipeline
    from diffusers.modular_pipelines import insert_step_callback
    from diffusers.modular_pipelines.minimax_h3.before_denoise import (
        patchify_video_latents,
    )
    from diffusers.modular_pipelines.minimax_h3.modular_blocks_minimax_h3 import (
        MiniMaxH3Blocks,
    )
    from PIL import Image

    from lsp import Capability, Runtime
    from lsp.h3 import clean_context, shift_threshold
    from lsp.h3_attention import temporal_attention, text_attention
    from lsp.scene import Sample, compose


@unittest.skipUnless(pipeline.HAS_H3, "requires Diffusers with MiniMax-H3")
class H3AnchorTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(7)
        cap = Capability.load(
            Path(__file__).resolve().parents[1] / "examples/minimax-h3"
        ).model_dump()
        cap.update(steps=3, attention=None)
        cap["program"].update(start=0, stop=3)
        self.cap = Capability.model_validate(cap)
        self.shape = self.cap.model.grid_shape((384, 256))
        self.source = Sample(self.cap.model, torch.randn(self.shape))
        self.levels = torch.ones(self.shape[2:])
        self.levels[0] = 0

    def setup_pipe(self, keyframes=False):
        images = {}
        if keyframes:
            images = {
                "first_frame": Image.new("RGB", (384, 256)),
                "last_frame": Image.new("RGB", (384, 256), "white"),
            }
        self.runtime = Runtime.local(
            self.cap.model.id, self.cap.model.revision, **images
        )
        workflow = "fl2va" if keyframes else "t2va"
        blocks = MiniMaxH3Blocks().get_workflow(workflow)
        blocks.sub_blocks.pop("decode.audio")
        self.runtime.adapter.pipe = self.pipe = pipe = MiniMaxH3ModularPipeline(
            blocks=blocks
        )
        insert_step_callback(pipe)
        pipe.set_progress_bar_config(disable=True)
        parts = text.H3TextTests.pipeline(self, workflow)
        for name in (
            "scheduler",
            "audio_scheduler",
            "transformer",
            "tokenizer",
            "processor",
            "text_encoder",
        ):
            setattr(pipe, name, getattr(parts, name))
        pipe.vae = pipeline.Decoder()
        pipe.vae.encode = lambda x, **kw: (
            SimpleNamespace(
                sample=lambda generator: x[:, :1, :, ::16, ::16].repeat(1, 24, 1, 1, 1)
            ),
        )
        self.inputs = []
        self.predictions = []

        def capture(model, args, kwargs):
            times = kwargs["timestep"][kwargs["timestep_indices"]]
            self.inputs.append(
                (
                    kwargs["hidden_states"][0].clone(),
                    kwargs["audio_hidden_states"][0].clone(),
                    kwargs["video_indices"],
                    times,
                )
            )

        def record(prediction, t, sample, **kwargs):
            # The Euler update must act on the same edited rows that the model saw.
            self.assertTrue(torch.equal(sample, self.inputs[-1][0][-len(sample) :]))
            result = step(prediction, t, sample, **kwargs)
            self.predictions.append(result[0].clone())
            return result

        step = pipe.scheduler.step
        self.enterContext(
            pipe.transformer.register_forward_pre_hook(capture, with_kwargs=True)
        )
        self.enterContext(patch.object(pipe.scheduler, "step", record))

    def generate(self, hook):
        self.inputs.clear()
        self.predictions.clear()
        return self.runtime.run(
            self.cap,
            inputs={"prompt": "A red ball.", "target_region": [0, 0, 0.5, 0.5]},
            seed=42,
            budget={"max_inference_steps": 3},
            hook=hook,
            capture=True,
        )

    def baseline(self):
        self.generate(lambda x, i, sigma, _: x + 1 if sigma == 0 else x)
        return self.inputs[0]

    def pack(self, grid):
        return patchify_video_latents(grid, self.pipe.patch_size)

    def test_guide_reuses_draw_and_releases_at_equality(self):
        self.setup_pipe()
        noise, audio, _, _ = self.baseline()
        sigmas = self.pipe.scheduler.sigmas
        # Linear 1/3 maps via shift_threshold(..., shift=12) to exact sigmas[2].
        self.levels[1] = 1 / 3
        self.levels[2, 0, 0] = 0  # Conservatively locks the entire 2x2 patch (row 192).
        result = self.generate(self.source.guide(self.levels, seed=42, clean=True))
        source = self.pack(self.source.grid)
        time = source.new_tensor(self.pipe.keyframe_noise_aug)
        fixed = source * time + noise * (1 - time)
        self.assertTrue(torch.equal(audio, self.inputs[0][1]))
        self.assertTrue(torch.equal(noise[96:192], self.inputs[0][0][96:192]))
        for i, (rows, _, video, times) in enumerate(self.inputs):
            torch.testing.assert_close(rows[:96], fixed[:96], atol=0, rtol=0)
            self.assertTrue((times[video[:96]] == time).all())
            self.assertTrue(
                (times[video[96:192]] == self.pipe.scheduler.timesteps[i]).all()
            )
            # Patch 192 touched a locked cell, so all 4 cells stay locked at clean clock.
            torch.testing.assert_close(rows[192], fixed[192], atol=0, rtol=0)
            self.assertEqual(float(times[video[192]]), float(time))
            self.assertTrue(
                (times[video[193:]] == self.pipe.scheduler.timesteps[i]).all()
            )
            torch.testing.assert_close(
                rows[193:],
                noise[193:] if i == 0 else self.predictions[i - 1][193:],
                atol=0,
                rtol=0,
            )
        torch.testing.assert_close(
            self.inputs[1][0][96:192], torch.lerp(source, noise, sigmas[1])[96:192]
        )
        self.assertTrue(
            torch.equal(self.inputs[2][0][96:192], self.predictions[1][96:192])
        )
        locked = self.levels == 0
        locked[2, :2, :2] = True
        self.assertTrue(
            torch.equal(
                result.sample.grid[:, :, locked], self.source.grid[:, :, locked]
            )
        )
        self.assertEqual(
            [e["sigma"] for e in result.metrics["events"]], sigmas[1:].tolist()
        )
        info = result.metrics["anchor_start"]
        self.assertEqual(
            (info["step"], info["sigma"], info["locked_patches"], info["flow_shift"]),
            (0, 1.0, 97, 12.0),
        )
        self.assertGreater(info["delta"], 0)

    def test_shifted_threshold_20_steps_strength_065_releases_at_least_12_steps(self):
        self.assertEqual(shift_threshold(0.0), 0.0)
        self.assertEqual(shift_threshold(1.0), 1.0)
        self.assertAlmostEqual(
            shift_threshold(0.65, shift=12.0), (12.0 * 0.65) / (1.0 + 11.0 * 0.65)
        )
        for bad in (-0.1, 1.1, float("nan"), True):
            with self.assertRaises(ValueError):
                shift_threshold(bad)
        for bad_shift in (0.0, -2.0, float("inf"), False):
            with self.assertRaises(ValueError):
                shift_threshold(0.5, shift=bad_shift)

        self.cap = self.cap.model_copy(
            update={
                "steps": 20,
                "program": self.cap.program.model_copy(update={"start": 0, "stop": 20}),
            }
        )
        self.setup_pipe()
        levels = torch.full(self.shape[2:], 0.65)
        levels[0] = 0.0
        result = self.runtime.run(
            self.cap,
            inputs={"prompt": "A red ball.", "target_region": [0, 0, 0.5, 0.5]},
            seed=42,
            budget={"max_inference_steps": 20},
            hook=self.source.guide(levels, seed=42, clean=True),
            capture=True,
        )
        # Count steps where frame 1's denoised prediction survived into the next step
        # (plus the final step into result.sample.grid) rather than being overwritten.
        released = 0
        for i in range(19):
            if torch.equal(self.inputs[i + 1][0][96:192], self.predictions[i][96:192]):
                released += 1
        if torch.equal(
            self.pack(result.sample.grid)[96:192], self.predictions[19][96:192]
        ):
            released += 1
        self.assertGreaterEqual(released, 12)
        self.assertEqual(released, 14)

    def test_clean_context_guards_ref2va_stochastic_and_parks_before_alloc(self):
        from lsp import Inputs, Request

        self.setup_pipe()
        req = Request(
            capability=self.cap,
            inputs=Inputs(prompt="A red ball.", target_region=(0, 0, 0.5, 0.5)),
            seed=42,
            max_inference_steps=3,
        )
        anchor = self.source.guide(self.levels, seed=42, clean=True)

        # Ref2VA (pipe.transformer is None) fails closed with ValueError, not AttributeError.
        saved_tr = self.pipe.transformer
        self.pipe.transformer = None
        try:
            with (
                self.assertRaisesRegex(ValueError, "pipe.transformer"),
                clean_context(self.pipe, req, anchor, {}),
            ):
                pass
        finally:
            self.pipe.transformer = saved_tr

        # stochastic_sampling=True fails closed with ValueError.
        from diffusers import MiniMaxH3Scheduler

        with (
            patch.object(
                self.pipe,
                "scheduler",
                MiniMaxH3Scheduler(shift=12.0, stochastic_sampling=True),
            ),
            self.assertRaisesRegex(ValueError, "stochastic_sampling"),
            clean_context(self.pipe, req, anchor, {}),
        ):
            pass

        # _lsp_enter_phase("dit") is invoked before prepare runs on step 0.
        phases = []
        self.pipe._lsp_enter_phase = lambda phase: phases.append(phase)
        try:
            self.generate(self.source.guide(self.levels, seed=42, clean=True))
        finally:
            del self.pipe._lsp_enter_phase
        self.assertEqual(phases, ["dit", "dit", "dit"])

    def test_late_start_keeps_original_draw_and_scales_at_pre_step_sigma(self):
        self.setup_pipe()
        self.cap = self.cap.model_copy(
            update={"program": self.cap.program.model_copy(update={"start": 1})}
        )
        noise = self.baseline()[0]
        self.levels[1] = 0.5
        result = self.generate(self.source.guide(self.levels, seed=42, clean=True))
        sigma = float(self.pipe.scheduler.sigmas[1])
        self.assertEqual(result.metrics["anchor_start"]["step"], 1)
        self.assertEqual(result.metrics["anchor_start"]["sigma"], sigma)
        self.assertTrue(torch.equal(self.inputs[0][0], noise))
        expected = torch.lerp(self.pack(self.source.grid), noise, sigma)
        torch.testing.assert_close(self.inputs[1][0][96:192], expected[96:192])
        self.assertTrue(torch.equal(self.inputs[1][0][192:], self.predictions[0][192:]))
        self.assertTrue(
            torch.equal(self.pack(result.sample.grid)[96:], self.predictions[-1][96:])
        )

    def test_clean_time_does_not_authorize_other_patch_clocks(self):
        self.setup_pipe()
        mask = torch.zeros(37, 8, 12, dtype=torch.bool)
        mask[0, 0, 0] = mask[1, 0, 0] = True

        def alter(module, args, kwargs):
            times = kwargs["timestep_indices"].clone()
            video = kwargs["video_indices"]
            times[video[96]] = times[video[0]]
            kwargs["timestep_indices"] = times

        with (
            self.assertLogs("diffusers.modular_pipelines.modular_pipeline", "ERROR"),
            self.assertRaisesRegex(ValueError, "unexpected MiniMax-H3 video timestep"),
            self.pipe.transformer.register_forward_pre_hook(alter, with_kwargs=True),
            temporal_attention(
                self.pipe, layers=(0,), start=0, stop=1, mask=mask, bias=1
            ),
        ):
            self.generate(self.source.guide(self.levels, seed=42, clean=True))
        self.assertFalse(hasattr(self.pipe, "_lsp_clean_rows"))
        self.assertFalse(hasattr(self.pipe, "_lsp_attention_events"))

    def test_clean_history_keys_and_no_keyframe_prefix(self):
        self.setup_pipe()
        self.levels[:2] = 0
        mask = torch.zeros(37, 8, 12, dtype=torch.bool)
        mask[0, 0, 2] = mask[1, 0, 3] = mask[2, 0, 4] = True

        def check(attn, args, output):
            if len(self.inputs) != 1:
                return
            x, rotary, _ = args
            video = self.inputs[0][2]
            scores = x.new_zeros(1, x.size(1))
            scores[0, video[[2, 99]]] = 2
            expected = attn.processor(attn, x, rotary, scores)
            torch.testing.assert_close(output[:, video[196]], expected[:, video[196]])

        with (
            self.pipe.transformer.transformer_blocks[0].attn.register_forward_hook(
                check
            ),
            temporal_attention(
                self.pipe, history=2, layers=(0,), start=0, stop=1, mask=mask, bias=2
            ),
        ):
            result = self.generate(self.source.guide(self.levels, seed=42, clean=True))
        self.assertTrue(
            torch.equal(result.sample.grid[:, :, :2], self.source.grid[:, :, :2])
        )

    def test_multi_frame_history_rejects_fl2va(self):
        self.setup_pipe(keyframes=True)
        mask = torch.ones(37, 8, 12, dtype=torch.bool)
        with (
            self.assertLogs("diffusers.modular_pipelines.modular_pipeline", "ERROR"),
            self.assertRaisesRegex(ValueError, "without keyframe conditions"),
            temporal_attention(
                self.pipe, history=2, layers=(0,), start=0, stop=1, mask=mask, bias=2
            ),
        ):
            self.generate(self.source.guide(self.levels, seed=42, clean=True))
        self.assertFalse(hasattr(self.pipe, "_lsp_clean_rows"))
        self.assertFalse(hasattr(self.pipe, "_lsp_attention_events"))

    def test_keyframes_and_joint_attention_skip_locked_queries(self):
        self.setup_pipe(keyframes=True)
        baseline, audio, _, base_times = self.baseline()
        mask = torch.zeros(37, 8, 12, dtype=torch.bool)
        mask[0, 0, 2] = mask[1, 0, 3] = mask[2, 0, 4] = True
        self.levels[1] = 0
        observed = []

        def check(attn, args, output):
            x, rotary, _ = args
            changed = (
                (output != attn.processor(attn, x, rotary))
                .any(-1)[0]
                .nonzero()
                .flatten()
            )
            if len(self.inputs) > 1:
                self.assertFalse(changed.numel())
                return
            generated = self.inputs[-1][2][192:]
            self.assertEqual(changed.tolist(), [generated[196].item()])
            observed.append(attn)

        opts = {"start": 0, "stop": 1, "mask": mask, "bias": 2.0}
        modules = [block.attn for block in self.pipe.transformer.transformer_blocks]
        with (
            modules[0].register_forward_hook(check),
            modules[1].register_forward_hook(check),
            temporal_attention(self.pipe, layers=(0,), **opts),
            text_attention(
                self.pipe, prompt="A red ball.", phrase="red ball", layers=(1,), **opts
            ),
        ):
            result = self.generate(self.source.guide(self.levels, seed=42, clean=True))
        rows, audio_now, video, times = self.inputs[0]
        self.assertEqual(observed, modules)
        self.assertTrue(torch.equal(audio_now, audio))
        self.assertTrue(torch.equal(times[: video[192]], base_times[: video[192]]))
        for packed, *_ in self.inputs:
            self.assertTrue(torch.equal(packed[:192], baseline[:192]))
        self.assertTrue(torch.equal(rows[384:], baseline[384:]))
        self.assertEqual(result.metrics["attention_events"], [(0, 0), (0, 1)])
        self.assertTrue(
            torch.equal(result.sample.grid[:, :, :2], self.source.grid[:, :, :2])
        )

    def test_continuation_carries_seven_source_slices_and_writes_one_seam(self):
        from lsp.runtime import Result
        from lsp.shot import read_clip

        self.setup_pipe()
        spec = self.cap.model_dump()
        spec.update(
            program={"op": "continue", "overlap": 22},
            attention={
                "history": 7,
                "start": 0,
                "stop": 1,
                "mask_xyxy": (0, 0, 2, 2),
                "layers": (0,),
                "bias": 1.0,
            },
        )
        clip = [Image.new("RGB", (384, 256), (i, 42, 69)) for i in range(124)]
        cap = Capability.model_validate(spec)
        with tempfile.TemporaryDirectory() as folder:
            old, new = Path(folder) / "source", Path(folder) / "next"
            Result(clip, {"fps": 24}, cap.model.revision, self.source).save(old)
            with patch(
                "lsp.shot.load_vae", side_effect=AssertionError("should reuse latents")
            ):
                result = self.runtime.run(
                    cap,
                    inputs={"prompt": "A red ball.", "target_region": [0, 0, 1, 1]},
                    seed=42,
                    budget={"max_inference_steps": 3},
                    source=old,
                    capture=True,
                )
            self.assertTrue(
                torch.equal(result.sample.grid[:, :, :7], self.source.grid[:, :, -7:])
            )
            self.assertEqual(
                result.metrics["anchor_start"]["locked_patches"], 7 * 8 * 12
            )
            self.assertEqual(result.metrics["attention_events"], [(0, 0)])
            self.assertEqual(len(result.sequence), 226)
            self.assertIs(result.sequence[124], result.frames[22])
            result.save(new)
            sample, frames, report = read_clip(new)
            self.assertTrue(torch.equal(sample.grid, result.sample.grid))
            self.assertEqual(len(frames), 124)
            self.assertEqual(report["sequence_frames"], 226)
            self.assertEqual(
                report["source_sha256"],
                json.loads((old / "run.json").read_text())["sha256"],
            )
            for key in ("release", "sequence"):
                self.assertTrue((new / report[key]).is_file())
        for bad in (
            {"overlap": 21},
            {"overlap": 22, "after_frames": 7},
            {"overlap": 5},  # too little history for seven attention slices
        ):
            spec["program"] = {"op": "continue", **bad}
            with self.assertRaises(ValueError):
                Capability.model_validate(spec)

    def test_cleanup_after_interruption_and_invalid_seed(self):
        self.setup_pipe()
        guide = self.source.guide(self.levels, seed=42, clean=True)

        def abort(*args):
            raise RuntimeError("interrupted")

        with (
            self.assertLogs("diffusers.modular_pipelines.modular_pipeline", "ERROR"),
            self.assertRaisesRegex(RuntimeError, "interrupted"),
        ):
            self.generate(compose(guide, abort))
        self.assertFalse(hasattr(self.pipe, "_lsp_clean_rows"))
        self.assertIsNone(guide.post)
        self.assertTrue(
            torch.equal(
                self.generate(guide).sample.grid[:, :, 0], self.source.grid[:, :, 0]
            )
        )
        with self.assertRaisesRegex(ValueError, "request seed"):
            self.generate(self.source.guide(self.levels, seed=43, clean=True))
