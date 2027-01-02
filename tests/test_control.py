"""Cross-module tests on known RGB, feature and world coordinates. No downloads."""

import json
import unittest
from unittest.mock import patch

import numpy as np
import torch

import lsp
from lsp.control import Redraw
from lsp.deform import landmark_warp
from lsp.spatial import Camera
from lsp.viewguide import View


class ControlTests(unittest.TestCase):
    def setUp(self):
        self.frames = np.zeros((5, 32, 64, 3), dtype=np.uint8)
        self.frames[:, 12:16, 6:10, 0] = 255
        self.frames[:, 12:16, 54:58, 1] = 255
        self.subjects = {
            "near": (self.frames[..., 0] > 0).astype(np.float32),
            "far": (self.frames[..., 1] > 0).astype(np.float32),
        }
        self.stem = torch.nn.Conv3d(3, 2, 3, bias=False)
        self.stem.weight.data.zero_()
        self.values = (
            torch.from_numpy(self.frames[..., :2].copy())
            .permute(3, 0, 1, 2)[None]
            .float()
        )

    def scene(self):
        return lsp.analyze(self.frames, subjects=self.subjects, device="cpu")

    def test_independent_motion_crosses_half_width_and_reaches_absolute_frame(self):
        scene = self.scene()
        subject = scene.find("near").during(1, 5)
        subject.through([(0, 0.125, 0.5), (2, 0.75, 0.25), (3, 0.875, 0.5)])
        subject.orientation(0, source=90).scale(1).require(
            lsp.MotionGoal(
                min_span_x=0.5,
                direction="right",
                targets=(lsp.PathTarget(frame=3, xy=(0.75, 0.25), tolerance_px=0.01),),
            )
        )
        layers = scene.compile(self.stem)
        actual = torch.cat(
            [layers.taps[1](self.values[:, :, i : i + 2], i) for i in (0, 2, 4)], dim=2
        )
        torch.testing.assert_close(actual[:, :, 0], self.values[:, :, 0])
        self.assertEqual(actual[0, 0, 3, 8, 48], 255)
        self.assertEqual(actual[0, 0, 3, 14, 8], 0)
        self.assertEqual(actual[0, 1, 3, 14, 56], 255)
        self.assertIn("goal", layers.report()["motion"])
        subject.speed(0.1)
        with self.assertRaisesRegex(ValueError, "planned motion failed"):
            scene.plan()

    def test_project_then_clip_and_use_final_screen_goal(self):
        scene = self.scene()
        item = scene.find("near")
        item.move([(0, 0.125, 0.5), (1, 1.25, 0.5)], space="scene")
        tracking = scene.camera.follow([p[1:] for p in item.path], framing="clip")
        points = scene.plan(tracking)["near"].path
        np.testing.assert_allclose(np.array(points)[:, 1:], 0.5, atol=1e-6)
        item.require(lsp.MotionGoal.crossing("right"))
        with self.assertRaisesRegex(ValueError, "planned motion failed"):
            scene.plan(tracking)
        scene.plan()

    def test_target_order_is_explicit_and_independent_of_discovery_order(self):
        path = [(0, 0.5, 0.5), (1, 0.5, 0.5)]
        outputs = []
        for names in (("near", "far"), ("far", "near")):
            scene = self.scene()
            for name in names:
                scene.find(name).move(path)
            with self.assertRaisesRegex(ValueError, "stack"):
                scene.compile(self.stem)
            layers = scene.stack("far", "near").compile(self.stem)
            outputs.append(layers.taps[0](self.values, 0))
        torch.testing.assert_close(*outputs)
        self.assertEqual(outputs[0][0, :, 2, 16, 32].tolist(), [255, 0])
        self.assertEqual(outputs[0][0, :, 2, 14, 56].tolist(), [0, 0])

    def test_replacement_copies_original_features_over_an_erased_track(self):
        scene = self.scene()
        scene.replace("near", "far")
        layers = scene.compile(self.stem, align=True)
        result = layers.taps[2](self.values, 0)
        self.assertEqual(result[0, :, 0, 14, 8].tolist(), [0, 255])
        self.assertEqual(result[0, :, 0, 14, 56].tolist(), [0, 255])

    def test_locked_copy_preserves_both_instances_and_seeds_only_the_copy(self):
        scene = self.scene()
        subject = scene.find("near").lock_identity()
        subject.copy([(0, 0.75, 0.5), (1, 0.75, 0.5)])
        layers = scene.compile(self.stem, camera=scene.camera.pan(dx=0.125))
        self.assertTrue(layers.identity[:, 14, 16].all())
        self.assertTrue(layers.identity[:, 16, 48].all())
        self.assertFalse(layers.identity[:, 14, 8].any())
        release, selected = Redraw(
            "new background", steps=2, mask=layers.identity
        ).selection(layers)
        self.assertFalse(release.any() or selected.any())
        self.assertEqual(
            layers.report()["motion"]["output_seed"],
            [46 / 64, 14 / 32, 50 / 64, 18 / 32],
        )

    def test_camera_coordinates_cover_identity_and_holes(self):
        scene = self.scene()
        scene.find("near").lock_identity()
        scene.find("far").remove()
        pan = scene.camera.pan(dx=-0.125)
        layers = scene.compile(self.stem, camera=pan)
        layers.taps[0](self.values, 0)
        self.assertTrue(layers.identity[0, 14, 0])
        self.assertFalse(layers.identity[0, 14, 8])
        self.assertTrue(layers.vacated[0, 14, 48])
        self.assertTrue(layers.missing[0, :, 60].all())
        release, selected = Redraw("repair", steps=4).selection(layers)
        self.assertTrue(selected[0, 14, 48])
        self.assertFalse(release[0, 0, 0])
        self.assertTrue(release[0, 0, 3])

    def test_paste_can_occupy_the_previous_location_of_a_panned_protector(self):
        scene = self.scene()
        protect = np.zeros(self.frames.shape[:3], bool)
        protect[:, 12:16, 30:34] = True
        scene.find("near").move(
            [(0, 0.5, 14 / 32), (1, 0.5, 14 / 32)], framing="strict"
        )
        layers = scene.compile(
            self.stem, protect=protect, camera=scene.camera.pan(dx=0.125)
        )
        self.assertTrue(layers.protected[:, 14, 40].all())
        self.assertFalse(layers.protected[:, 14, 32].any())
        result = layers.taps[1](self.values, 0)
        self.assertEqual(result[0, 0, :, 14, 32].tolist(), [255] * 5)

    def test_landmark_constraints_have_compact_support(self):
        original = np.array([[[0.25, 0.25], [0.5, 0.5]]] * 2)
        requested = original.copy()
        requested[1, 0] += 0.0625
        warp = landmark_warp(original, requested, size=(64, 32), radius=12)
        coords = torch.tensor(
            [[[[0.3125, 0.3125], [0.5, 0.5], [0.85, 0.85]]]], dtype=torch.float32
        )
        expected = coords.clone()
        expected[0, 0, 0] = 0.25
        torch.testing.assert_close(warp(coords, 1), expected)
        with self.assertRaisesRegex(ValueError, "coincide"):
            landmark_warp(original, np.zeros_like(requested), size=(64, 32), radius=12)

    def test_real_depth_visibility_and_motion(self):
        scene = self.scene()
        camera = Camera.from_fov((64, 32), 90)
        depth = np.full((5, 32, 64), np.inf)
        depth[2] = 1
        actor = scene.find("near")
        actor.move_3d([camera] * 5, [(0, 0, 2)] * 5, depth=depth, scale_with_depth=True)
        actor.speed(1).speed(0.5)
        layers = scene.compile(self.stem)
        values = layers.taps[0](self.values, 0)
        self.assertEqual(values[0, 0, :, 16, 32].tolist(), [255, 255, 0, 255, 255])
        self.assertFalse(layers.occupied[2].any())
        self.assertEqual(
            layers.report()["motion"]["occluded"], [False, False, True, False, False]
        )
        actor.require(
            lsp.MotionGoal(
                targets=(lsp.PathTarget(frame=2, xy=(0.5, 0.5), tolerance_px=1),)
            )
        )
        with self.assertRaisesRegex(ValueError, "occluded"):
            scene.plan()

    def test_observation_coverage_counts_distinct_views_not_repeated_frames(self):
        a = Camera.from_fov((64, 32), 90)
        b = a.turn(yaw=40)
        left = View(self.frames[0], a)
        right = View(self.frames[1], b)
        partial = lsp.from_views([left, left], [a, b])
        self.assertLess(partial.coverage[1], 1)
        with self.assertRaisesRegex(ValueError, "coverage"):
            lsp.from_views([left, left], [a, b], min_coverage=1)
        full = lsp.from_views([left, right], [a, b], min_coverage=1)
        self.assertEqual(full.coverage, (1, 1))
        json.dumps(full.report(), allow_nan=False)
        self.assertTrue(all(ref["assigned_pixels"] for ref in full.references))

    def test_decline_unreachable_goal_before_loading_the_vae(self):
        frames = np.zeros((124, 256, 384, 3), dtype=np.uint8)
        matte = np.zeros(frames.shape[:3], np.float32)
        matte[:, 12:16, 6:10] = 1
        scene = lsp.analyze(frames, subjects={"tracked": matte})
        scene.find("tracked").move([(0, 0.4, 0.3), (1, 0.52, 0.6)]).require(
            lsp.MotionGoal.crossing("right")
        )
        with (
            patch("lsp.shot.load_vae") as load,
            self.assertRaisesRegex(ValueError, "planned motion"),
        ):
            scene.render()
        load.assert_not_called()
        with (
            patch("lsp.shot.load_vae") as load,
            self.assertRaisesRegex(ValueError, "no input bound"),
        ):
            lsp.analyze(frames).render(
                redraw=Redraw("<Picture 1>", mask=matte > 0, steps=2), max_steps=2
            )
        load.assert_not_called()

    def test_scene_audio_capture_override_and_render_routing(self):
        from PIL import Image

        from lsp import MODELS, Runtime
        from lsp.runtime import Result
        from lsp.scene import Sample

        model = MODELS["minimax-h3"]
        frames = np.zeros((124, 256, 384, 3), dtype=np.uint8)
        matte = np.zeros(frames.shape[:3], np.float32)
        matte[:, 12:16, 6:10] = 1
        source_pcm = torch.full((2, 1600), 0.2, dtype=torch.float32)
        generated_pcm = torch.full((2, 1600), -0.4, dtype=torch.float32)
        generated_latents = torch.zeros(2, 32, 207, dtype=torch.float32)

        # Path-based Scene reads audio by default, respects audio=False, and allows explicit override.
        pil_frames = [Image.new("RGB", (384, 256), "black") for _ in range(124)]
        with (
            patch(
                "lsp.shot.read_clip", return_value=(None, pil_frames, {"sha256": "abc"})
            ),
            patch("lsp.control.read_audio", return_value=(source_pcm, 32000)) as reader,
        ):
            from_path = lsp.analyze(
                "clip.mp4", subjects={"tracked": matte}, device="cpu"
            )
            reader.assert_called_once_with("clip.mp4", frames=124, fps=24)
            self.assertTrue(torch.equal(from_path._source_audio[0], source_pcm))
            self.assertEqual(from_path._source_audio[1], 32000)

            reader.reset_mock()
            muted_path = lsp.analyze(
                "clip.mp4", audio=False, subjects={"tracked": matte}, device="cpu"
            )
            reader.assert_not_called()
            self.assertEqual(muted_path._source_audio, (None, None))

            override_pcm = torch.ones(2, 800, dtype=torch.float32)
            overridden = lsp.analyze(
                "clip.mp4",
                audio=(override_pcm, 16000),
                subjects={"tracked": matte},
                device="cpu",
            )
            reader.assert_not_called()
            override_pcm.zero_()
            self.assertTrue(
                torch.equal(overridden._source_audio[0], torch.ones(2, 800))
            )
            self.assertEqual(overridden._source_audio[1], 16000)

        # Reject invalid audio specs in Scene.__init__.
        for bad in (
            True,
            "generated",
            (torch.zeros(3, 100), 32000),
            (torch.full((2, 100), float("nan")), 32000),
            (torch.zeros(2, 100), 0),
            ("not-tensor", 32000),
        ):
            with self.subTest(bad=bad), self.assertRaises((ValueError, TypeError)):
                lsp.analyze(
                    self.frames, audio=bad, subjects=self.subjects, device="cpu"
                )

        # Fake lightweight VAE + guided sampler to exercise all Scene.render audio modes.
        vae = torch.nn.Module()
        vae.encoder = torch.nn.Module()
        vae.encoder.conv_in = torch.nn.Conv3d(3, 1, 3)
        sample = Sample(model, torch.zeros(model.grid_shape((384, 256))))
        decoded = [Image.new("RGB", (384, 256), "black") for _ in range(124)]

        def make_guided(runtime, req, src, release):
            has_audio = getattr(runtime.adapter, "audio", True)
            return Result(
                decoded,
                {"audio_source": "generated" if has_audio else "silent"},
                model.revision,
                sample,
                audio=generated_pcm.clone() if has_audio else None,
                sample_rate=32000 if has_audio else None,
                audio_latents=generated_latents.clone() if has_audio else None,
            )

        scene_with_audio = lsp.analyze(
            frames, audio=(source_pcm, 32000), subjects={"tracked": matte}, device="cpu"
        )
        scene_with_audio.find("tracked").move([(0, 0.1, 0.1), (1, 0.5, 0.1)])
        scene_silent = lsp.analyze(frames, subjects={"tracked": matte}, device="cpu")
        scene_silent.find("tracked").move([(0, 0.1, 0.1), (1, 0.5, 0.1)])
        redraw = Redraw("relight", mask=matte > 0, steps=2)
        rt_audio = Runtime.local(model.id, model.revision, audio=True)
        rt_muted = Runtime.local(model.id, model.revision, audio=False)

        # Reject audio="generated" on zero-step VAE edit or muted runtime BEFORE loading VAE.
        with patch("lsp.shot.load_vae") as load:
            with self.assertRaisesRegex(ValueError, "denoising"):
                scene_with_audio.render(audio="generated")
            with self.assertRaisesRegex(ValueError, "audio enabled"):
                scene_with_audio.render(
                    redraw=redraw, runtime=rt_muted, max_steps=2, audio="generated"
                )
            for bad_mode in (True, "source", 0):
                with self.assertRaisesRegex(ValueError, "audio"):
                    scene_with_audio.render(audio=bad_mode)
            load.assert_not_called()

        with (
            patch("lsp.control.encode", return_value=sample),
            patch("lsp.control.decode", return_value=decoded),
            patch("lsp.shot._guided", side_effect=make_guided),
        ):
            # Zero-step VAE edit preserves source audio by default.
            r_vae = scene_with_audio.render(vae=vae)
            self.assertTrue(torch.equal(r_vae.audio, source_pcm))
            self.assertEqual(r_vae.sample_rate, 32000)
            self.assertEqual(r_vae.metrics["audio_source"], "source")

            # Zero-step VAE edit with audio=False mutes output.
            r_vae_mute = scene_with_audio.render(vae=vae, audio=False)
            self.assertIsNone(r_vae_mute.audio)
            self.assertEqual(r_vae_mute.metrics["audio_source"], "silent")

            # Zero-step VAE edit without source audio is silent.
            r_vae_silent = scene_silent.render(vae=vae)
            self.assertIsNone(r_vae_silent.audio)
            self.assertEqual(r_vae_silent.metrics["audio_source"], "silent")

            # Guided redraw with source audio preserves source soundtrack by default!
            r_redraw_preserve = scene_with_audio.render(
                vae=vae, redraw=redraw, runtime=rt_audio, max_steps=2
            )
            self.assertTrue(torch.equal(r_redraw_preserve.audio, source_pcm))
            self.assertIsNone(r_redraw_preserve.audio_latents)
            self.assertEqual(r_redraw_preserve.metrics["audio_source"], "source")

            # Guided redraw with audio="generated" explicitly opts in to model-generated audio.
            r_redraw_gen = scene_with_audio.render(
                vae=vae,
                redraw=redraw,
                runtime=rt_audio,
                max_steps=2,
                audio="generated",
            )
            self.assertTrue(torch.equal(r_redraw_gen.audio, generated_pcm))
            self.assertIsNotNone(r_redraw_gen.audio_latents)
            self.assertEqual(r_redraw_gen.metrics["audio_source"], "generated")

            # Guided redraw without source audio keeps generated audio.
            r_silent_redraw = scene_silent.render(
                vae=vae, redraw=redraw, runtime=rt_audio, max_steps=2
            )
            self.assertTrue(torch.equal(r_silent_redraw.audio, generated_pcm))
            self.assertEqual(r_silent_redraw.metrics["audio_source"], "generated")

            # Guided redraw with audio=False or muted runtime forces silence even with source audio.
            for kwargs in (
                {"runtime": rt_audio, "audio": False},
                {"runtime": rt_muted},
            ):
                r_muted = scene_with_audio.render(
                    vae=vae, redraw=redraw, max_steps=2, **kwargs
                )
                self.assertIsNone(r_muted.audio)
                self.assertIsNone(r_muted.audio_latents)
                self.assertEqual(r_muted.metrics["audio_source"], "silent")
