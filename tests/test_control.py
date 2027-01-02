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
        self.frames = np.zeros((5, 256, 384, 3), dtype=np.uint8)
        self.frames[:, 110:114, 46:50, 0] = 255
        self.frames[:, 110:114, 334:338, 1] = 255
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
        self.assertEqual(actual[0, 0, 3, 64, 288], 255)
        self.assertEqual(actual[0, 0, 3, 112, 48], 0)
        self.assertEqual(actual[0, 1, 3, 112, 336], 255)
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
        self.assertEqual(outputs[0][0, :, 2, 128, 192].tolist(), [255, 0])
        self.assertEqual(outputs[0][0, :, 2, 112, 336].tolist(), [0, 0])

    def test_replacement_copies_original_features_over_an_erased_track(self):
        scene = self.scene()
        scene.replace("near", "far")
        layers = scene.compile(self.stem, align=True)
        result = layers.taps[2](self.values, 0)
        self.assertEqual(result[0, :, 0, 112, 48].tolist(), [0, 255])
        self.assertEqual(result[0, :, 0, 112, 336].tolist(), [0, 255])

    def test_locked_copy_preserves_both_instances_and_seeds_only_the_copy(self):
        scene = self.scene()
        subject = scene.find("near").lock_identity()
        subject.copy([(0, 0.75, 0.5), (1, 0.75, 0.5)])
        layers = scene.compile(self.stem, camera=scene.camera.pan(dx=0.125))
        self.assertTrue(layers.identity[:, 112, 96].all())
        self.assertTrue(layers.identity[:, 128, 288].all())
        self.assertFalse(layers.identity[:, 112, 48].any())
        release, selected = Redraw(
            "new background", steps=2, mask=layers.identity
        ).selection(layers)
        self.assertFalse(release.any() or selected.any())
        self.assertEqual(
            layers.report()["motion"]["output_seed"],
            [286 / 384, 126 / 256, 290 / 384, 130 / 256],
        )

    def test_camera_coordinates_cover_identity_and_holes(self):
        scene = self.scene()
        scene.find("near").lock_identity()
        scene.find("far").remove()
        pan = scene.camera.pan(dx=-0.125)
        layers = scene.compile(self.stem, camera=pan)
        layers.taps[0](self.values, 0)
        self.assertTrue(layers.identity[0, 112, 0])
        self.assertFalse(layers.identity[0, 112, 48])
        self.assertTrue(layers.vacated[0, 112, 288])
        self.assertTrue(layers.missing[0, :, 360].all())
        release, selected = Redraw("repair", steps=4).selection(layers)
        self.assertTrue(selected[0, 112, 288])
        self.assertFalse(release[0, 7, 0])
        self.assertTrue(release[0, 7, 18])

    def test_redraw_selection_expands_missing_and_vacated_to_2x2_patches_without_relocking(
        self,
    ):
        from lsp.camera import subject_mask
        from lsp.ops import _align_release_to_patches

        # 124-frame pan dx=0.08*t at 384x256 creates 1..31px missing borders:
        # frames 1..62 only touch odd column x=0 (16px wide), which previously got
        # silently re-locked to 0 by _align_release_to_patches!
        frames = np.full((124, 256, 384, 3), 100, dtype=np.uint8)
        scene = lsp.analyze(frames, subjects={}, device="cpu")
        pan = scene.camera.pan(dx=0.08 * scene.camera.time)
        layers = scene.compile(self.stem, camera=pan)
        dummy = torch.zeros(1, 2, 124, 256, 384)
        layers.taps[0](dummy, 0)

        missing_cells = subject_mask(layers.missing.float())
        # Frames 1..16 (causal slices 1..4) have ONLY column 0 missing (column 1 is False).
        self.assertTrue(missing_cells[1:5, :, 0].all())
        self.assertFalse(missing_cells[1:5, :, 1].any())

        # Even with strength=0.65, unsupported missing borders MUST release at 1.0 on full 2x2 patches!
        release, selected = Redraw("clean outpaint", strength=0.65, steps=16).selection(
            layers
        )
        aligned = _align_release_to_patches(release)
        self.assertTrue(torch.equal(aligned, release))
        self.assertEqual(int(((aligned == 0) & missing_cells).sum()), 0)
        self.assertTrue((release[1:5, :, 0:2] == 1.0).all())
        self.assertFalse(release[0].any())
        self.assertFalse(release[:, :, 2:].any())
        # Selected pixel mask must match release > 0 expanded along H3 causal windows 1:1.
        from lsp.regions import _windows

        expected_selected = torch.zeros_like(selected)
        for span, cells in zip(_windows(len(layers.frames)), release > 0, strict=True):
            expected_selected[span] = cells.repeat_interleave(16, 0).repeat_interleave(
                16, 1
            )
        self.assertTrue(torch.equal(selected, expected_selected))

        # Protected/identity/occupied patches STILL veto overlapping missing/vacated cells,
        # while unprotected vacated cells expand outward to full 2x2 patches at self.strength!
        scene2 = self.scene()
        scene2.find("near").lock_identity()
        scene2.find("far").remove()
        # dx=-0.125 (-48px -> 3 odd cells: columns 21, 22, 23) + locked subject near x=0..2.
        pan2 = scene2.camera.pan(dx=-0.125)
        layers2 = scene2.compile(self.stem, camera=pan2)
        layers2.taps[0](self.values, 0)
        missing2 = subject_mask(layers2.missing.float())
        # Column 21 is odd and column 20 is not missing.
        self.assertTrue(missing2[:, :, 21].all())
        self.assertFalse(missing2[:, :, 20].any())
        rel2, sel2 = Redraw("repair", strength=0.65, steps=4).selection(layers2)
        self.assertTrue(torch.equal(_align_release_to_patches(rel2), rel2))
        self.assertEqual(int(((rel2 == 0) & missing2).sum()), 0)
        # Missing columns 21..23 expand outward to 20..23 at release=1.0.
        self.assertTrue((rel2[:, :, 20:24] == 1.0).all())
        # Vacated cell (7, 18) expands outward to full 2x2 patch (6..7, 18..19) at strength=0.65.
        self.assertTrue((rel2[:, 6:8, 18:20] == 0.65).all())
        # Locked identity cell (7, 0) conservatively locks full 2x2 patch (6..7, 0..1).
        self.assertFalse(rel2[:, 6:8, 0:2].any())
        self.assertFalse(sel2[:, 96:128, 0:32].any())
        self.assertTrue(sel2[:, :, 320:384].all())

        # Protect mask sharing a 2x2 patch with BOTH missing and vacated cells MUST veto
        # the full 2x2 patch in BOTH release and selected!
        scene3 = self.scene()
        scene3.find("far").remove()
        pan3 = scene3.camera.pan(dx=-0.125)
        # In source coordinates, pan dx=-0.125 shifts pixels left by 48px:
        # - source x=368..384 lands at output x=320..336 -> cell (0, 20), sharing patch (0:2, 20:22) with missing col 21!
        # - source x=352..368, y=96..112 lands at output x=304..320, y=96..112 -> cell (6, 19), sharing patch (6:8, 18:20) with vacated cell (7, 18)!
        protect3 = np.zeros(self.frames.shape[:3], dtype=bool)
        protect3[:, 0:16, 368:384] = True
        protect3[:, 96:112, 352:368] = True
        layers3 = scene3.compile(self.stem, camera=pan3, protect=protect3)
        layers3.taps[0](self.values, 0)
        self.assertTrue(layers3.protected[:, 0:16, 320:336].any())
        self.assertTrue(layers3.protected[:, 96:112, 304:320].any())
        rel3, sel3 = Redraw("repair", strength=0.65, steps=4).selection(layers3)
        self.assertTrue(torch.equal(_align_release_to_patches(rel3), rel3))
        # Shared patch (0:2, 20:22) with missing col 21 is conservatively vetoed!
        self.assertFalse(rel3[:, 0:2, 20:22].any())
        self.assertFalse(sel3[:, 0:32, 320:352].any())
        # Non-overlapping missing patch (0:2, 22:24) and rows (2:16, 20:24) remain at 1.0!
        self.assertTrue((rel3[:, 0:2, 22:24] == 1.0).all())
        self.assertTrue((rel3[:, 2:16, 20:24] == 1.0).all())
        # Shared patch (6:8, 18:20) with vacated cell (7, 18) is conservatively vetoed!
        self.assertFalse(rel3[:, 6:8, 18:20].any())
        self.assertFalse(sel3[:, 96:128, 288:320].any())

        # Explicit 16x16 single-cell mask collapses to 0 under H3 2x2 clean patch alignment
        # and fails closed pre-GPU, while a 32x32 aligned mask passes at exact strength!
        explicit_16 = torch.zeros(self.frames.shape[:3], dtype=torch.bool)
        explicit_16[:, 0:16, 0:16] = True
        rel_16, sel_16 = Redraw(
            "explicit16", mask=explicit_16, strength=0.5, steps=4
        ).selection(layers2)
        self.assertFalse(rel_16.any())
        self.assertFalse(sel_16.any())

        explicit_32 = torch.zeros(self.frames.shape[:3], dtype=torch.bool)
        explicit_32[:, 0:32, 0:32] = True
        rel_32, sel_32 = Redraw(
            "explicit32", mask=explicit_32, strength=0.5, steps=4
        ).selection(layers2)
        self.assertTrue(torch.equal(_align_release_to_patches(rel_32), rel_32))
        self.assertTrue((rel_32[:, 0:2, 0:2] == 0.5).all())
        self.assertFalse(rel_32[:, :, 2:].any())
        self.assertFalse(rel_32[:, 2:, :].any())
        self.assertTrue(sel_32[:, 0:32, 0:32].all())
        self.assertFalse(sel_32[:, :, 32:].any())

        # Verify Scene.render fails closed BEFORE shot._guided on a 16x16 single-cell explicit mask!
        from lsp import MODELS, Runtime
        from lsp.scene import Sample

        h3 = MODELS["minimax-h3"]
        clip124 = np.zeros((124, 256, 384, 3), dtype=np.uint8)
        sub_mask = np.zeros((124, 256, 384), dtype=bool)
        sub_mask[:, 0:16, 0:16] = True
        vae = torch.nn.Module()
        vae.encoder = torch.nn.Module()
        vae.encoder.conv_in = torch.nn.Conv3d(3, 1, 3)
        sample = Sample(h3, torch.zeros(h3.grid_shape((384, 256))))
        rt = Runtime.local(h3.id, h3.revision)
        scene_sub = lsp.analyze(clip124, subjects={}, device="cpu")
        with (
            patch("lsp.control.encode", return_value=sample),
            patch(
                "lsp.shot._guided",
                side_effect=AssertionError("must fail before GPU guided denoising"),
            ),
            self.assertRaisesRegex(ValueError, "no editable latent cells"),
        ):
            scene_sub.render(
                vae=vae,
                runtime=rt,
                redraw=Redraw("subpatch", mask=sub_mask, strength=0.5, steps=2),
                max_steps=2,
            )

    def test_paste_can_occupy_the_previous_location_of_a_panned_protector(self):
        scene = self.scene()
        protect = np.zeros(self.frames.shape[:3], bool)
        protect[:, 110:114, 190:194] = True
        scene.find("near").move(
            [(0, 0.5, 112 / 256), (1, 0.5, 112 / 256)], framing="strict"
        )
        layers = scene.compile(
            self.stem, protect=protect, camera=scene.camera.pan(dx=0.125)
        )
        self.assertTrue(layers.protected[:, 112, 240].all())
        self.assertFalse(layers.protected[:, 112, 192].any())
        result = layers.taps[1](self.values, 0)
        self.assertEqual(result[0, 0, :, 112, 192].tolist(), [255] * 5)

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
        camera = Camera.from_fov((384, 256), 90)
        depth = np.full((5, 256, 384), np.inf)
        depth[2] = 1
        actor = scene.find("near")
        actor.move_3d([camera] * 5, [(0, 0, 2)] * 5, depth=depth, scale_with_depth=True)
        actor.speed(1).speed(0.5)
        layers = scene.compile(self.stem)
        values = layers.taps[0](self.values, 0)
        self.assertEqual(values[0, 0, :, 128, 192].tolist(), [255, 255, 0, 255, 255])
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
        a = Camera.from_fov((384, 256), 90)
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

    def test_grade_with_remove_and_move_keeps_vacated_holes_and_halos_consistently_graded(
        self,
    ):
        from lsp.scene import _pixel_stats

        # Uniform mid-gray background (120, 120, 120) with a red moving object crossing frames 0..4
        # so background_taps recovers reliable background everywhere the object was at frame 0.
        frames = np.full((5, 256, 384, 3), 120, dtype=np.uint8)
        matte = np.zeros((5, 256, 384), dtype=np.float32)
        for i in range(5):
            x0 = 40 + i * 32
            frames[i, 100:112, x0 : x0 + 12] = [240, 20, 20]
            matte[i, 100:112, x0 : x0 + 12] = 1.0

        stem = torch.nn.Conv3d(3, 3, 3, bias=False)
        with torch.no_grad():
            stem.weight.zero_()
            stem.weight[:, :, 2, 1, 1] = torch.eye(3)

        # Build exact stem tap-0 input matching the normalized frames.
        rgb = torch.from_numpy(frames).permute(3, 0, 1, 2)[None].float()
        mean, std = _pixel_stats(rgb)
        features = (rgb / 255.0 - mean) / std

        # 1. grade (+1 EV) + remove: vacated hole at frame 0 (x=40..52) MUST equal graded background!
        scene_rm = lsp.analyze(frames, subjects={"obj": matte}, device="cpu")
        scene_rm.find("obj").remove()
        layers_rm = scene_rm.compile(stem, grade={"exposure": 1.0})
        out_rm = layers_rm.taps[0](features, 0)
        intact_bg = out_rm[0, :, 0, 20, 20]
        vacated_hole = out_rm[0, :, 0, 106, 46]
        torch.testing.assert_close(vacated_hole, intact_bg, atol=1e-4, rtol=1e-4)

        # 2. grade (+1 EV) + move: vacated hole matches graded background AND 2-px paste halo has no seam!
        scene_mv = lsp.analyze(frames, subjects={"obj": matte}, device="cpu")
        scene_mv.find("obj").move([(0, 0.75, 0.5), (1, 0.75, 0.5)])
        layers_mv = scene_mv.compile(stem, grade={"exposure": 1.0})
        out_mv = layers_mv.taps[0](features, 0)
        torch.testing.assert_close(
            out_mv[0, :, 0, 106, 46], out_mv[0, :, 0, 20, 20], atol=1e-4, rtol=1e-4
        )
        # Destination center (x=288, y=128) carries the graded red subject, while 2px outside
        # its 12x12 footprint (x=281, y=128 -> margin halo) stays equal to graded background!
        halo_px = out_mv[0, :, 0, 128, 281]
        torch.testing.assert_close(
            halo_px, out_mv[0, :, 0, 20, 20], atol=1e-4, rtol=1e-4
        )
        self.assertGreater(out_mv[0, 0, 0, 128, 288].item(), intact_bg[0].item())

    def test_render_onloads_supplied_vae_holds_lock_closes_internal_runtime_and_reuses_pipe_vae(
        self,
    ):
        from types import SimpleNamespace

        from PIL import Image

        from lsp import MODELS, Runtime
        from lsp.runtime import Result
        from lsp.scene import Sample

        model = MODELS["minimax-h3"]
        frames = np.zeros((124, 256, 384, 3), dtype=np.uint8)
        matte = np.zeros(frames.shape[:3], np.float32)
        matte[:, 12:28, 12:28] = 1
        sample = Sample(model, torch.zeros(model.grid_shape((384, 256))))
        decoded = [Image.new("RGB", (384, 256), "black") for _ in range(124)]

        # 1. Caller-supplied vae=pipe.vae MUST still invoke _lsp_ensure_onloaded at entry.
        ensure_calls = []
        supplied_vae = torch.nn.Module()
        supplied_vae.encoder = torch.nn.Module()
        supplied_vae.encoder.conv_in = torch.nn.Conv3d(3, 1, 3)
        supplied_vae._lsp_ensure_onloaded = lambda backward=False: ensure_calls.append(
            backward
        )
        scene = lsp.analyze(frames, subjects={"a": matte}, device="cpu")
        scene.find("a").remove()
        with (
            patch("lsp.control.encode", return_value=sample),
            patch("lsp.control.decode", return_value=decoded),
        ):
            scene.render(vae=supplied_vae)
        self.assertEqual(ensure_calls, [False])

        # 2. Internal Runtime created when runtime=None + redraw is closed on exit,
        #    standalone VAE is freed before _guided, and refine re-acquires pipe.vae without calling load_vae again!
        redraw = Redraw("relight", mask=matte > 0, steps=2)
        fb_mask = np.zeros(frames.shape[:3], bool)
        fb_mask[0, 128:160, 128:160] = True
        scene_fb = lsp.analyze(frames, subjects={"a": matte}, device="cpu")
        scene_fb.find("a").remove()

        pipe_vae = torch.nn.Module()
        pipe_vae.encoder = torch.nn.Module()
        pipe_vae.encoder.conv_in = torch.nn.Conv3d(3, 1, 3)
        pipe_vae.load_state_dict(supplied_vae.state_dict())
        pipe_vae_calls = []
        pipe_vae._lsp_ensure_onloaded = lambda backward=False: pipe_vae_calls.append(
            backward
        )
        standalone_vae = torch.nn.Module()
        standalone_vae.encoder = torch.nn.Module()
        standalone_vae.encoder.conv_in = torch.nn.Conv3d(3, 1, 3)
        standalone_vae.load_state_dict(supplied_vae.state_dict())

        rt = Runtime.local(model.id, model.revision)
        closed = []
        orig_close = rt.close

        def spy_close():
            closed.append(True)
            orig_close()

        rt.close = spy_close
        cache_clears = []

        def fake_guided(runtime_arg, req, src, release):
            # Simulate guided load populating runtime.adapter.pipe.vae.
            runtime_arg.adapter.pipe = SimpleNamespace(vae=pipe_vae)
            # Standalone VAE must have already triggered empty_cache before _guided.
            self.assertGreaterEqual(len(cache_clears), 1)
            return Result(decoded, {}, model.revision, sample)

        with (
            patch("lsp.control.Runtime.local", return_value=rt),
            patch("lsp.shot.load_vae", return_value=standalone_vae) as load_vae,
            patch("lsp.control.encode", return_value=sample),
            patch("lsp.control.decode", return_value=decoded),
            patch("lsp.shot._guided", side_effect=fake_guided),
            patch(
                "lsp.refine.refine_region", return_value=(sample, {"applied": False})
            ),
            patch("torch.cuda.is_available", return_value=True),
            patch(
                "torch.cuda.empty_cache", side_effect=lambda: cache_clears.append(True)
            ),
        ):
            scene_fb.render(redraw=redraw, feedback=fb_mask, max_steps=2)

        # Standalone load_vae called ONCE (initial encode), NOT duplicated for refine!
        self.assertEqual(load_vae.call_count, 1)
        # Re-acquired pipe.vae was onloaded with backward=True for refine.
        self.assertIn(True, pipe_vae_calls)
        # Internally created runtime was closed cleanly on exit.
        self.assertEqual(closed, [True])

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
        redraw_mask = np.zeros(frames.shape[:3], dtype=bool)
        redraw_mask[:, 0:32, 0:32] = True
        redraw = Redraw("relight", mask=redraw_mask, steps=2)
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

    def test_grade_preserves_soft_matte_defaults_hygiene_respects_protect_and_leak_guard(
        self,
    ):
        from lsp.control import _soft_mask
        from lsp.scene import _pixel_stats

        frames = np.full((5, 64, 64, 3), 80, dtype=np.uint8)
        # Realistic SAM2 sigmoid matte: non-zero background tails (1e-4..0.15) across the entire
        # background, plus continuous foreground transition on [0.5, 1.0]: 0.625 -> 0.25, 0.75 -> 0.50, 1.0 -> 1.0.
        rng = np.random.default_rng(17)
        soft_matte = rng.uniform(1e-4, 0.15, size=(5, 64, 64)).astype(np.float32)
        soft_matte[:, 16:48, 16:48] = 0.625
        soft_matte[:, 20:44, 20:44] = 0.75
        soft_matte[:, 24:40, 24:40] = 1.00

        stem = torch.nn.Conv3d(3, 3, 3, bias=False)
        with torch.no_grad():
            stem.weight.zero_()
            stem.weight[:, :, 2, 1, 1] = torch.eye(3)
        rgb = torch.from_numpy(frames).permute(3, 0, 1, 2)[None].float()
        mean, std = _pixel_stats(rgb)
        features = (rgb / 255.0 - mean) / std

        scene = lsp.analyze(frames, subjects={"lead": soft_matte}, device="cpu")
        lead = scene.find("lead")

        # 1. _soft_mask suppresses SAM2 sigmoid background tails (< 0.5 -> strictly 0.0),
        #    preserves continuous [0.5, 1.0] -> [0.0, 1.0] foreground ramp, preserves raw [0, 1]
        #    for explicit non-Subject masks, and rejects invalid shapes/values!
        sm = _soft_mask(lead, (5, 64, 64))
        self.assertEqual(sm.dtype, torch.float32)
        self.assertAlmostEqual(float(sm[0, 17, 17]), 0.25)
        self.assertAlmostEqual(float(sm[0, 21, 21]), 0.50)
        self.assertAlmostEqual(float(sm[0, 32, 32]), 1.00)
        bg_mask = torch.from_numpy(soft_matte < 0.5)
        self.assertTrue((sm[bg_mask] == 0.0).all())
        # Explicit float THW mask preserves raw [0, 1] without remapping.
        explicit_soft = np.full((5, 64, 64), 0.25, dtype=np.float32)
        self.assertAlmostEqual(
            float(_soft_mask(explicit_soft, (5, 64, 64))[0, 0, 0]), 0.25
        )
        # Mismatched Subject frame count / spatial shape fails closed.
        with self.assertRaisesRegex(ValueError, "does not match"):
            _soft_mask(lead, (4, 64, 64))
        with self.assertRaisesRegex(ValueError, "does not match"):
            _soft_mask(lead, (5, 32, 64))
        for bad_mask in (
            np.full((5, 64, 64), 1.5, dtype=np.float32),
            np.full((5, 64, 64), -0.1, dtype=np.float32),
            np.full((5, 64, 64), np.nan, dtype=np.float32),
            np.zeros((4, 64, 64), dtype=np.float32),
            torch.zeros((5, 64, 64), dtype=torch.complex64),
        ):
            with self.assertRaises(ValueError):
                _soft_mask(bad_mask, (5, 64, 64))

        # 2. Default masked grade enables feather=2.0 and highlight_rolloff=True;
        #    layers.support stays strictly on foreground (ZERO SAM2 background tail poisoning!).
        layers_default = scene.compile(stem, grade={"mask": lead, "exposure": 1.0})
        report_default = layers_default.report()["grade"]
        self.assertEqual(report_default["feather"], 2.0)
        self.assertIs(report_default["highlight_rolloff"], True)
        self.assertTrue(bool(layers_default.support[0, 17, 17]))
        self.assertFalse(bool(layers_default.support[bg_mask].any()))
        out_def = layers_default.taps[0](features, 0)
        self.assertTrue(
            torch.equal(
                out_def[bg_mask[None, None].expand_as(features)],
                features[bg_mask[None, None].expand_as(features)],
            )
        )

        # 3. Small subject with SAM2 background tails + default feather=2.0 has ZERO background bleed!
        small_matte = rng.uniform(1e-4, 0.15, size=(5, 64, 64)).astype(np.float32)
        small_matte[:, 30:34, 30:34] = 1.0
        small_scene = lsp.analyze(frames, subjects={"small": small_matte}, device="cpu")
        small_layers = small_scene.compile(
            stem, grade={"mask": small_scene.find("small"), "exposure": 1.0}
        )
        small_bg = torch.from_numpy(small_matte < 0.5)
        self.assertFalse(bool(small_layers.support[small_bg].any()))
        small_out = small_layers.taps[0](features, 0)
        self.assertTrue(
            torch.equal(
                small_out[small_bg[None, None].expand_as(features)],
                features[small_bg[None, None].expand_as(features)],
            )
        )

        # 4. Full-frame grade (mask=None OR explicit all-ones mask, no protect) defaults
        #    highlight_rolloff=True without extra feather.
        for g_spec in (
            {"exposure": 1.0},
            {"mask": np.ones((5, 64, 64), dtype=np.float32), "exposure": 1.0},
        ):
            layers_full = scene.compile(stem, grade=g_spec)
            report_full = layers_full.report()["grade"]
            self.assertIs(report_full["highlight_rolloff"], True)
            self.assertNotIn("feather", report_full)

        # 5. Explicit overrides feather=0.0, highlight_rolloff=False prove continuous foreground
        #    matte values (0.625->0.25, 0.75->0.50) are preserved AND SAM2 background tails have
        #    ZERO bleed even with feather=0.0!
        layers_soft_raw = scene.compile(
            stem,
            grade={
                "mask": lead,
                "exposure": 1.0,
                "feather": 0.0,
                "highlight_rolloff": False,
            },
        )
        out_raw = layers_soft_raw.taps[0](features, 0)
        delta_core = float(
            (out_raw[0, 0, 0, 32, 32] - features[0, 0, 0, 32, 32]).item()
        )
        delta_half = float(
            (out_raw[0, 0, 0, 21, 21] - features[0, 0, 0, 21, 21]).item()
        )
        delta_qtr = float((out_raw[0, 0, 0, 17, 17] - features[0, 0, 0, 17, 17]).item())
        self.assertGreater(delta_core, 0.1)
        self.assertAlmostEqual(delta_half, 0.5 * delta_core, places=4)
        self.assertAlmostEqual(delta_qtr, 0.25 * delta_core, places=4)
        self.assertTrue(
            torch.equal(
                out_raw[bg_mask[None, None].expand_as(features)],
                features[bg_mask[None, None].expand_as(features)],
            )
        )

        # 6. source_protected strictly vetoes graded pixels (exact 0 change even with default feather=2.0).
        protect = np.zeros((5, 64, 64), dtype=bool)
        protect[:, 24:40, 24:32] = True
        layers_prot = scene.compile(
            stem, protect=protect, grade={"mask": lead, "exposure": 1.0}
        )
        out_prot = layers_prot.taps[0](features, 0)
        prot_t = torch.from_numpy(protect)[None, None].expand_as(features)
        self.assertTrue(torch.equal(out_prot[prot_t], features[prot_t]))
        self.assertFalse(bool(layers_prot.support[0, 32, 28]))
        self.assertTrue(bool(layers_prot.support[0, 32, 36]))

        # 7. auto_repair=True with SAM2 background sigmoid tails STILL leaves background unprotected!
        from PIL import Image

        from lsp import MODELS
        from lsp.scene import Sample

        model = MODELS["minimax-h3"]
        clip124 = np.zeros((124, 256, 384, 3), dtype=np.uint8)
        sam2_tail_matte = rng.uniform(1e-4, 0.15, size=(124, 256, 384)).astype(
            np.float32
        )
        sam2_tail_matte[:, 100:140, 170:210] = 0.95
        scene_ar = lsp.analyze(
            clip124, subjects={"lead": sam2_tail_matte}, device="cpu"
        )
        vae_ar = torch.nn.Module()
        vae_ar.encoder = torch.nn.Module()
        vae_ar.encoder.conv_in = torch.nn.Conv3d(3, 3, 3, bias=False)
        sample_ar = Sample(model, torch.zeros(model.grid_shape((384, 256))))
        decoded_ar = [Image.new("RGB", (384, 256), "black") for _ in range(124)]
        seen_protect = []

        def spy_auto_repair(vae_arg, sample_arg, frames_arg, *, protect):
            seen_protect.append(protect.clone())
            return sample_arg, {"applied": False}

        with (
            patch("lsp.control.encode", return_value=sample_ar),
            patch("lsp.control.decode", return_value=decoded_ar),
            patch("lsp.repair.auto_repair", side_effect=spy_auto_repair),
        ):
            scene_ar.render(
                grade={"mask": scene_ar.find("lead"), "exposure": 1.0},
                auto_repair=True,
                vae=vae_ar,
            )
        self.assertEqual(len(seen_protect), 1)
        ar_bg = torch.from_numpy(sam2_tail_matte < 0.5)
        self.assertFalse(bool(seen_protect[0][ar_bg].any()))
        self.assertTrue(bool(seen_protect[0][:, 100:140, 170:210].all()))

        # 8. Scene.render rejects leaked Subject AND invalid non-Subject grade mask BEFORE loading VAE.
        leaked_matte = np.zeros((124, 256, 384), dtype=np.float32)
        leaked_matte[:100, 112:144, 176:208] = 1.0
        leaked_matte[100:, 20:236, 40:344] = 1.0
        scene_leaked = lsp.analyze(
            clip124,
            subjects={"lead": (176, 112, 208, 144)},
            tracker=lambda c, b, *, device: leaked_matte.copy(),
            device="cpu",
        )
        with (
            patch("lsp.control._render") as render_mock,
            self.assertRaisesRegex(ValueError, "leaked tracking masks"),
        ):
            scene_leaked.render(
                grade={"mask": scene_leaked.find("lead"), "exposure": 1.0}
            )
        render_mock.assert_not_called()
        with (
            patch("lsp.control._render") as render_mock,
            self.assertRaisesRegex(ValueError, "matching THW mask"),
        ):
            scene_leaked.render(
                grade={
                    "mask": np.full((124, 256, 384), 2.0, dtype=np.float32),
                    "exposure": 1.0,
                }
            )
        render_mock.assert_not_called()

    def test_patch_helpers_support_custom_patch_sizes_and_fail_closed(self):
        from lsp.ops import _align_release_to_patches, _expand_to_patches

        # 1. patch_size=(1, 1) accepts arbitrary (including odd) spatial dims cleanly
        #    and returns non-aliased clones so callers cannot mutate inputs.
        odd_mask = torch.zeros((2, 3, 5), dtype=torch.bool)
        odd_mask[0, 1, 2] = True
        expanded_bool_1x1 = _expand_to_patches(odd_mask, patch_size=(1, 1))
        self.assertTrue(torch.equal(expanded_bool_1x1, odd_mask))
        expanded_bool_1x1[0, 0, 0] = True
        self.assertFalse(odd_mask[0, 0, 0])
        odd_float_mask = odd_mask.float()
        expanded_1x1 = _expand_to_patches(odd_float_mask, patch_size=(1, 1))
        self.assertEqual(expanded_1x1.dtype, torch.bool)
        self.assertTrue(torch.equal(expanded_1x1, odd_mask))

        odd_rel = torch.tensor(
            [[[0.0, 0.5, 0.8], [0.2, 0.0, 1.0], [0.3, 0.4, 0.9]]],
            dtype=torch.float32,
        )
        aligned_1x1 = _align_release_to_patches(odd_rel, patch_size=(1, 1))
        self.assertTrue(torch.equal(aligned_1x1, odd_rel))
        aligned_1x1[0, 0, 1] = 0.0
        self.assertAlmostEqual(float(odd_rel[0, 0, 1]), 0.5)

        # 2. Custom patch_size=(2, 2), (4, 4), and non-square (2, 4) / (1, 2).
        for ph, pw in ((2, 2), (4, 4), (2, 4), (1, 2)):
            mask = torch.zeros((2, 8, 8), dtype=torch.bool)
            mask[1, ph - 1, pw - 1] = True
            expanded = _expand_to_patches(mask, patch_size=(ph, pw))
            expected = torch.zeros_like(mask)
            expected[1, :ph, :pw] = True
            self.assertTrue(
                torch.equal(expanded, expected), msg=f"expand patch_size={(ph, pw)}"
            )

            rel = torch.full((2, 8, 8), 0.75, dtype=torch.float32)
            rel[0, 0, 0] = 0.0
            rel[1, ph, pw] = 0.0
            aligned = _align_release_to_patches(rel, patch_size=(ph, pw))
            exp_rel = torch.full_like(rel, 0.75)
            exp_rel[0, :ph, :pw] = 0.0
            exp_rel[1, ph : 2 * ph, pw : 2 * pw] = 0.0
            self.assertTrue(
                torch.equal(aligned, exp_rel), msg=f"align patch_size={(ph, pw)}"
            )

        # 3. Fail-closed on invalid patch_size, non-divisible spatial dims, and wrong ndim.
        valid_grid = torch.zeros((2, 6, 6), dtype=torch.bool)
        valid_rel = torch.ones((2, 6, 6), dtype=torch.float32)
        for bad_ps in (
            (0, 2),
            (2, 0),
            (-2, 2),
            (True, 2),
            (2, False),
            (2.0, 2),
            [2, 2],
            (2,),
            (2, 2, 2),
            2,
            None,
        ):
            with self.assertRaisesRegex(ValueError, "patch_size"):
                _expand_to_patches(valid_grid, patch_size=bad_ps)
            with self.assertRaisesRegex(ValueError, "patch_size"):
                _align_release_to_patches(valid_rel, patch_size=bad_ps)

        for non_div in ((4, 4), (2, 4), (4, 2)):
            with self.assertRaisesRegex(ValueError, "divisible"):
                _expand_to_patches(valid_grid, patch_size=non_div)
            with self.assertRaisesRegex(ValueError, "divisible"):
                _align_release_to_patches(valid_rel, patch_size=non_div)

        with self.assertRaisesRegex(ValueError, "3D THW"):
            _expand_to_patches(torch.zeros((4, 4), dtype=torch.bool))
        with self.assertRaisesRegex(ValueError, "3D THW"):
            _align_release_to_patches(torch.ones((1, 1, 2, 4, 4)))

    def test_redraw_shadow_halo_decouples_body_and_environment_and_guards_scene_render(
        self,
    ):
        from PIL import Image

        from lsp import MODELS, Runtime
        from lsp.camera import subject_mask
        from lsp.ops import _align_release_to_patches, _expand_to_patches
        from lsp.runtime import Result
        from lsp.scene import Sample

        # 1. Invalid strength, shadow_halo, and halo_strength values fail closed on Redraw.__init__.
        for bad_s in (
            0,
            0.0,
            -0.1,
            1.1,
            float("nan"),
            float("inf"),
            float("-inf"),
            True,
            False,
            "0.5",
        ):
            with self.assertRaisesRegex(ValueError, "strength"):
                Redraw("clean road", strength=bad_s, steps=16)
        for bad_halo in (-1, 5, 99, True, False, 1.5, "1", None):
            with self.assertRaisesRegex(ValueError, "shadow_halo"):
                Redraw("clean road", steps=16, shadow_halo=bad_halo)
        for bad_hs in (
            0,
            0.0,
            -0.2,
            1.2,
            float("nan"),
            float("inf"),
            float("-inf"),
            True,
            False,
            "0.5",
        ):
            with self.assertRaisesRegex(ValueError, "halo_strength"):
                Redraw("clean road", steps=16, shadow_halo=1, halo_strength=bad_hs)
        with self.assertRaisesRegex(ValueError, "shadow_halo > 0"):
            Redraw("clean road", steps=16, shadow_halo=0, halo_strength=0.5)
        with self.assertRaisesRegex(ValueError, "mask is None"):
            Redraw(
                "clean road",
                mask=np.zeros((5, 256, 384), dtype=bool),
                steps=16,
                halo_strength=0.5,
            )

        # 2. Moved object on 256x384 (16x24 cell grid = 8x12 patches of 2x2):
        #    source at cells (6:8, 4:6) [px y=96..128, x=64..96],
        #    moved to cells (6:8, 16:18) [px y=96..128, x=256..288],
        #    with a protected patch adjacent to destination at (4:6, 16:18).
        frames = np.full((5, 256, 384, 3), 120, dtype=np.uint8)
        matte = np.zeros((5, 256, 384), dtype=np.float32)
        matte[:, 100:124, 68:92] = 1.0  # strictly inside patch (6:8, 4:6)
        protect = np.zeros((5, 256, 384), dtype=bool)
        protect[:, 68:92, 260:284] = True  # strictly inside patch (4:6, 16:18)
        bystander = np.zeros((5, 256, 384), dtype=np.float32)
        bystander[:, 132:156, 68:92] = 1.0  # locked identity at patch (8:10, 4:6)

        scene = lsp.analyze(
            frames,
            subjects={"car": matte, "bystander": bystander},
            device="cpu",
        )
        scene.find("bystander").lock_identity()
        # Move car cleanly to center (272/384, 112/256) -> patch (6:8, 16:18).
        scene.find("car").move([(0, 272 / 384, 112 / 256), (1, 272 / 384, 112 / 256)])
        layers = scene.compile(self.stem, protect=protect)

        occ_patches = _expand_to_patches(subject_mask(layers.occupied.float()))
        id_patches = _expand_to_patches(subject_mask(layers.identity.float()))
        prot_patches = _expand_to_patches(subject_mask(layers.protected.float()))
        self.assertTrue(occ_patches[:, 6:8, 16:18].all())
        self.assertFalse(occ_patches[:, :, :16].any())

        # shadow_halo=1 (default) with strength=1.0:
        # vacated core gets 1.0, outer 32px shadow/contact halo gets structure-preserving min(1.0, 0.65) = 0.65!
        r1 = Redraw("sunlit asphalt", strength=1.0, steps=16)
        self.assertEqual(r1.halo_strength, 0.65)
        rel1, sel1 = r1.selection(layers)
        self.assertTrue(torch.equal(_align_release_to_patches(rel1), rel1))
        # (a) Vacated core patch (6:8, 4:6) gets 1.0; its 1-patch (2-cell / 32px) outer cast-shadow ring
        #     gets 0.65 EXCEPT where locked identity patch (8:10, 4:6) sits!
        self.assertTrue((rel1[:, 6:8, 4:6] == 1.0).all())
        self.assertTrue(torch.allclose(rel1[:, 4:6, 2:8], torch.tensor(0.65)))
        self.assertTrue(torch.allclose(rel1[:, 6:8, 2:4], torch.tensor(0.65)))
        self.assertTrue(torch.allclose(rel1[:, 6:8, 6:8], torch.tensor(0.65)))
        self.assertTrue(torch.allclose(rel1[:, 8:10, 2:4], torch.tensor(0.65)))
        self.assertTrue(torch.allclose(rel1[:, 8:10, 6:8], torch.tensor(0.65)))
        self.assertFalse(rel1[:, 8:10, 4:6].any())  # locked bystander identity!
        # (b) Destination contact-shadow ring (4:10, 14:20) gets 0.65 strictly OUTSIDE
        #     occupied patch (6:8, 16:18) and protected patch (4:6, 16:18)!
        self.assertTrue(torch.allclose(rel1[:, 4:6, 14:16], torch.tensor(0.65)))
        self.assertTrue(torch.allclose(rel1[:, 4:6, 18:20], torch.tensor(0.65)))
        self.assertTrue(torch.allclose(rel1[:, 6:8, 14:16], torch.tensor(0.65)))
        self.assertTrue(torch.allclose(rel1[:, 6:8, 18:20], torch.tensor(0.65)))
        self.assertTrue(torch.allclose(rel1[:, 8:10, 14:20], torch.tensor(0.65)))
        # ALL occupied, identity, and protected patches stay strictly locked at 0.0!
        self.assertFalse(rel1[occ_patches | id_patches | prot_patches].any())
        # Distant background outside the 1-patch rings stays strictly locked at 0.0!
        self.assertFalse(rel1[:, 0:4, :].any())
        self.assertFalse(rel1[:, 10:, :].any())
        self.assertFalse(rel1[:, :, 8:14].any())
        self.assertFalse(rel1[:, :, 20:].any())
        # Pixel selection matches release > 0 1:1.
        self.assertFalse(sel1[:, 96:128, 256:288].any())
        self.assertTrue(sel1[:, 128:160, 224:320].all())

        # strength=0.5 with shadow_halo=1 uses min(0.5, 0.65) = 0.5 on both core and halo!
        r_low = Redraw("sunlit asphalt", strength=0.5, steps=16, shadow_halo=1)
        self.assertEqual(r_low.halo_strength, 0.5)
        rel_low, _ = r_low.selection(layers)
        self.assertTrue(torch.allclose(rel_low[:, 6:8, 4:6], torch.tensor(0.5)))
        self.assertTrue(torch.allclose(rel_low[:, 4:6, 2:8], torch.tensor(0.5)))
        self.assertTrue(torch.allclose(rel_low[:, 8:10, 14:20], torch.tensor(0.5)))

        # Explicit halo_strength=0.45 overrides default cleanly while leaving core at strength=1.0.
        rel_custom, _ = Redraw(
            "sunlit asphalt", strength=1.0, steps=16, shadow_halo=1, halo_strength=0.45
        ).selection(layers)
        self.assertTrue((rel_custom[:, 6:8, 4:6] == 1.0).all())
        self.assertTrue(torch.allclose(rel_custom[:, 4:6, 2:8], torch.tensor(0.45)))
        self.assertTrue(torch.allclose(rel_custom[:, 8:10, 14:20], torch.tensor(0.45)))

        # Combined move + camera pan with strength=1.0, shadow_halo=1:
        # missing_patches = 1.0, vacated_erase = 1.0, outer halo = 0.65!
        sc_combo = lsp.analyze(frames, subjects={"car": matte}, device="cpu")
        sc_combo.find("car").move(
            [(0, 272 / 384, 112 / 256), (1, 272 / 384, 112 / 256)], space="screen"
        )
        layers_combo = sc_combo.compile(self.stem, camera=sc_combo.camera.pan(dx=0.125))
        layers_combo.taps[0](self.values, 0)
        rel_combo, _ = Redraw("combo", strength=1.0, steps=16, shadow_halo=1).selection(
            layers_combo
        )
        # Missing left border cols 0:4 stay at 1.0, vacated core (6:8, 7:9 -> patches 6:8, 6:10) = 1.0,
        # destination contact-shadow ring (8:10, 14:20) = 0.65!
        self.assertTrue((rel_combo[:, :, 0:4] == 1.0).all())
        self.assertTrue((rel_combo[:, 6:8, 6:10] == 1.0).all())
        self.assertTrue(torch.allclose(rel_combo[:, 8:10, 14:20], torch.tensor(0.65)))
        self.assertFalse(rel_combo[:, 6:8, 16:18].any())

        # shadow_halo=0 disables the extra halo (exact legacy behavior: vacated only, ZERO around occupied).
        r0 = Redraw("sunlit asphalt", strength=1.0, steps=16, shadow_halo=0)
        self.assertIsNone(r0.halo_strength)
        rel0, _ = r0.selection(layers)
        self.assertTrue(torch.equal(_align_release_to_patches(rel0), rel0))
        self.assertTrue((rel0[:, 6:8, 4:6] == 1.0).all())
        self.assertFalse(rel0[:, 4:6, 2:8].any())
        self.assertFalse(rel0[:, :, 14:20].any())
        self.assertGreater(int((rel1 > 0).sum()), int((rel0 > 0).sum()))

        # shadow_halo=2 expands to a 2-patch (4-cell / 64px) ring at halo_strength=min(0.8, 0.65)=0.65 while locking cores.
        rel2, _ = Redraw(
            "sunlit asphalt", strength=0.8, steps=16, shadow_halo=2
        ).selection(layers)
        self.assertTrue(torch.equal(_align_release_to_patches(rel2), rel2))
        self.assertTrue(torch.allclose(rel2[:, 6:8, 4:6], torch.tensor(0.8)))
        self.assertTrue(torch.allclose(rel2[:, 2:4, 0:10], torch.tensor(0.65)))
        self.assertTrue(torch.allclose(rel2[:, 10:12, 12:22], torch.tensor(0.65)))
        self.assertFalse(rel2[occ_patches | id_patches | prot_patches].any())

        # 3. Pure camera pan (empty vacated & occupied) is bit-identical across shadow_halo=0..4!
        cam_scene = lsp.analyze(frames, subjects={}, device="cpu")
        cam_layers = cam_scene.compile(self.stem, camera=cam_scene.camera.pan(dx=0.125))
        cam_layers.taps[0](self.values, 0)
        cam_ref_rel, cam_ref_sel = Redraw(
            "pan", strength=0.75, steps=16, shadow_halo=0
        ).selection(cam_layers)
        for halo in (1, 2, 4):
            h_rel, h_sel = Redraw(
                "pan", strength=0.75, steps=16, shadow_halo=halo
            ).selection(cam_layers)
            self.assertTrue(torch.equal(h_rel, cam_ref_rel))
            self.assertTrue(torch.equal(h_sel, cam_ref_sel))

        # 4. Scene.render records metadata["redraw"]["shadow_halo"], propagates halo mask into
        #    auto_repair protect on both 384x256 and 1344x768, and fails closed pre-GPU on all-1 release!
        model = MODELS["minimax-h3"]
        vae = torch.nn.Module()
        vae.encoder = torch.nn.Module()
        vae.encoder.conv_in = torch.nn.Conv3d(3, 1, 3)
        rt = Runtime.local(model.id, model.revision)

        for size in ((384, 256), (1344, 768)):
            w, h = size
            clip = np.full((124, h, w, 3), 100, dtype=np.uint8)
            obj_m = np.zeros((124, h, w), dtype=np.float32)
            obj_m[:, 96:128, 64:96] = 1.0
            sc = lsp.analyze(clip, subjects={"car": obj_m}, device="cpu")
            sc.find("car").move([(0, 272 / w, 112 / h), (1, 272 / w, 112 / h)])
            sample = Sample(model, torch.zeros(model.grid_shape(size)))
            decoded = [Image.new("RGB", size, "black") for _ in range(124)]
            seen_ar_protect = []

            def fake_guided(_rt, _req, _src, release_arg, _sample=sample, _dec=decoded):
                return Result(
                    _dec,
                    {"guided_cells": {"editable": int((release_arg > 0).sum())}},
                    model.revision,
                    _sample,
                )

            def fake_ar(_vae, sample_arg, _frames, *, protect, _seen=seen_ar_protect):
                _seen.append(protect.clone())
                return sample_arg, {"applied": False}

            with (
                patch("lsp.control.encode", return_value=sample),
                patch("lsp.control.decode", return_value=decoded),
                patch("lsp.shot._guided", side_effect=fake_guided),
                patch("lsp.repair.auto_repair", side_effect=fake_ar),
            ):
                res = sc.render(
                    vae=vae,
                    runtime=rt,
                    redraw=Redraw("clean road", strength=1.0, steps=4, shadow_halo=1),
                    auto_repair=True,
                    max_steps=4,
                )
            self.assertEqual(res.metrics["redraw"]["shadow_halo"], 1)
            self.assertEqual(res.metrics["redraw"]["halo_strength"], 0.65)
            self.assertEqual(len(seen_ar_protect), 1)
            # Shadow halo ring below destination car (y=128..160, x=256..288) is protected from auto_repair,
            # while distant corner (y=0..32, x=w-32..w) remains unprotected for flicker repair!
            self.assertTrue(seen_ar_protect[0][:, 128:160, 256:288].all())
            self.assertFalse(seen_ar_protect[0][:, 0:32, w - 32 : w].any())

        # Full-frame all-1.0 release (e.g. giant remove + shadow_halo=4 + halo_strength=1.0 on 384x256)
        # MUST fail closed pre-GPU before shot._guided, while default halo_strength=0.65 preserves outer context!
        tiny_clip = np.full((124, 256, 384, 3), 100, dtype=np.uint8)
        giant_matte = np.zeros((124, 256, 384), dtype=np.float32)
        giant_matte[:, 32:224, 64:320] = 1.0
        sc_giant = lsp.analyze(tiny_clip, subjects={"giant": giant_matte}, device="cpu")
        sc_giant.find("giant").remove()
        sample_small = Sample(model, torch.zeros(model.grid_shape((384, 256))))
        with (
            patch("lsp.control.encode", return_value=sample_small),
            patch(
                "lsp.shot._guided",
                side_effect=AssertionError("must fail pre-GPU when release is all 1.0"),
            ),
            self.assertRaisesRegex(ValueError, "redraw leaves no reference context"),
        ):
            sc_giant.render(
                vae=vae,
                runtime=rt,
                redraw=Redraw(
                    "empty", strength=1.0, steps=4, shadow_halo=4, halo_strength=1.0
                ),
                max_steps=4,
            )

    def test_redraw_shadow_halo_seam_stationary_modes_and_explicit_mask_guards(self):
        from PIL import Image

        from lsp import MODELS, Runtime
        from lsp.ops import _align_release_to_patches
        from lsp.runtime import Result
        from lsp.scene import Sample
        from lsp.semantic import Appearance

        frames = np.full((5, 256, 384, 3), 120, dtype=np.uint8)

        # 1. Patch-seam-aligned vacated box [96:128, 64:96] (exact 2x2 patch (6:8, 4:6))
        #    MUST get strength=1.0 strictly on core (6:8, 4:6), halo_strength=0.65 on all 8
        #    outer 32px halo patches (4:10, 2:8) \ (6:8, 4:6), and 0.0 beyond (NEVER 64px)!
        seam_matte = np.zeros((5, 256, 384), dtype=np.float32)
        seam_matte[:, 96:128, 64:96] = 1.0
        sc_seam = lsp.analyze(frames, subjects={"box": seam_matte}, device="cpu")
        sc_seam.find("box").remove()
        layers_seam = sc_seam.compile(self.stem)
        rel_seam, _ = Redraw("clean", strength=1.0, steps=16, shadow_halo=1).selection(
            layers_seam
        )
        self.assertTrue(torch.equal(_align_release_to_patches(rel_seam), rel_seam))
        self.assertTrue((rel_seam[:, 6:8, 4:6] == 1.0).all())
        self.assertTrue(torch.allclose(rel_seam[:, 4:6, 2:8], torch.tensor(0.65)))
        self.assertTrue(torch.allclose(rel_seam[:, 8:10, 2:8], torch.tensor(0.65)))
        self.assertTrue(torch.allclose(rel_seam[:, 6:8, 2:4], torch.tensor(0.65)))
        self.assertTrue(torch.allclose(rel_seam[:, 6:8, 6:8], torch.tensor(0.65)))
        self.assertFalse(rel_seam[:, :4, :].any())
        self.assertFalse(rel_seam[:, 10:, :].any())
        self.assertFalse(rel_seam[:, :, :2].any())
        self.assertFalse(rel_seam[:, :, 8:].any())

        # 2. mode="remove" and mode="copy" shadow_halo=1 vs shadow_halo=0.
        padded_matte = np.zeros((5, 256, 384), dtype=np.float32)
        padded_matte[:, 100:124, 68:92] = 1.0  # strictly inside patch (6:8, 4:6)
        sc_rm = lsp.analyze(frames, subjects={"car": padded_matte}, device="cpu")
        sc_rm.find("car").remove()
        layers_rm = sc_rm.compile(self.stem)
        rel_rm1, _ = Redraw("road", strength=1.0, steps=16, shadow_halo=1).selection(
            layers_rm
        )
        rel_rm0, _ = Redraw("road", strength=1.0, steps=16, shadow_halo=0).selection(
            layers_rm
        )
        self.assertTrue((rel_rm1[:, 6:8, 4:6] == 1.0).all())
        self.assertTrue(torch.allclose(rel_rm1[:, 4:6, 2:8], torch.tensor(0.65)))
        self.assertTrue(torch.allclose(rel_rm1[:, 8:10, 2:8], torch.tensor(0.65)))
        self.assertFalse(rel_rm1[:, :4, :].any())
        self.assertTrue((rel_rm0[:, 6:8, 4:6] == 1.0).all())
        self.assertFalse(rel_rm0[:, 4:6, :].any())
        self.assertFalse(rel_rm0[:, 8:10, :].any())

        sc_cp = lsp.analyze(frames, subjects={"car": padded_matte}, device="cpu")
        sc_cp.find("car").lock_identity().copy(
            [(0, 272 / 384, 112 / 256), (1, 272 / 384, 112 / 256)]
        )
        layers_cp = sc_cp.compile(self.stem)
        rel_cp1, _ = Redraw("road", strength=0.9, steps=16, shadow_halo=1).selection(
            layers_cp
        )
        rel_cp0, _ = Redraw("road", strength=0.9, steps=16, shadow_halo=0).selection(
            layers_cp
        )
        self.assertFalse(rel_cp0.any())
        # Copy unlocks 1-patch contact-shadow ring around destination (6:8, 16:18) at halo_strength=0.65
        # while keeping both locked original (6:8, 4:6) and copy core (6:8, 16:18) strictly 0.0!
        self.assertFalse(rel_cp1[:, 6:8, 4:6].any())
        self.assertFalse(rel_cp1[:, 6:8, 16:18].any())
        self.assertTrue(torch.allclose(rel_cp1[:, 4:6, 14:20], torch.tensor(0.65)))
        self.assertTrue(torch.allclose(rel_cp1[:, 8:10, 14:20], torch.tensor(0.65)))
        self.assertTrue(torch.allclose(rel_cp1[:, 6:8, 14:16], torch.tensor(0.65)))
        self.assertTrue(torch.allclose(rel_cp1[:, 6:8, 18:20], torch.tensor(0.65)))
        self.assertFalse(rel_cp1[:, :, :14].any())

        # 3. Stationary f=0, stationary prefix 0..33, 100% stationary no-op move,
        #    and stationary scene-space move under camera pan unlock ZERO cells on stationary frames!
        # 3a. f=0 stationary, f=1..4 moved (mirrors along-track start): slice 0 has 0 unlocked cells.
        sc_f0 = lsp.analyze(frames, subjects={"car": padded_matte}, device="cpu")
        sc_f0.find("car").move(
            [
                (0.0, 80 / 384, 112 / 256),
                (0.25, 272 / 384, 112 / 256),
                (1.0, 272 / 384, 112 / 256),
            ]
        )
        layers_f0 = sc_f0.compile(self.stem)
        self.assertFalse(layers_f0.vacated[0].any())
        self.assertFalse(layers_f0.active_occupied[0].any())
        self.assertTrue(layers_f0.occupied[0, 100:124, 68:92].all())
        rel_f0, _ = Redraw("road", strength=1.0, steps=16).selection(layers_f0)
        self.assertFalse(rel_f0[0].any())
        self.assertTrue((rel_f0[1, 6:8, 4:6] == 1.0).all())
        self.assertTrue(torch.allclose(rel_f0[1, 4:6, 2:8], torch.tensor(0.65)))
        self.assertFalse(rel_f0[1, 6:8, 16:18].any())
        self.assertTrue(torch.allclose(rel_f0[1, 8:10, 14:20], torch.tensor(0.65)))

        # 3b. Stationary prefix frames 0..33 on 124-frame clip -> slices 0..9 stay 100% locked!
        clip124 = np.full((124, 256, 384, 3), 100, dtype=np.uint8)
        matte124 = np.zeros((124, 256, 384), dtype=np.float32)
        matte124[:, 100:124, 68:92] = 1.0
        prefix_path = [
            (i / 123, (80 if i < 34 else 272) / 384, 112 / 256) for i in range(124)
        ]
        sc_pref = lsp.analyze(clip124, subjects={"car": matte124}, device="cpu")
        sc_pref.find("car").move(prefix_path)
        layers_pref = sc_pref.compile(self.stem)
        rel_pref, _ = Redraw("road", strength=1.0, steps=16).selection(layers_pref)
        self.assertFalse(rel_pref[:10].any())
        self.assertTrue((rel_pref[10:, 6:8, 4:6] == 1.0).all())
        self.assertTrue(torch.allclose(rel_pref[10:, 4:6, 2:8], torch.tensor(0.65)))
        self.assertFalse(rel_pref[10:, 6:8, 16:18].any())
        self.assertTrue(torch.allclose(rel_pref[10:, 8:10, 14:20], torch.tensor(0.65)))

        # 3c. 100% stationary no-op move unlocks 0 cells, while keeping its occupied patch locked
        #     against an adjacent moving object's shadow halo!
        neighbor_matte = np.zeros((5, 256, 384), dtype=np.float32)
        neighbor_matte[:, 132:156, 68:92] = 1.0  # patch (8:10, 4:6) below car
        sc_noop = lsp.analyze(
            frames,
            subjects={"still": padded_matte, "mover": neighbor_matte},
            device="cpu",
        )
        still = sc_noop.find("still")
        still.move(still.path)
        layers_noop = sc_noop.compile(self.stem)
        self.assertFalse(layers_noop.vacated.any())
        self.assertFalse(layers_noop.active_occupied.any())
        self.assertTrue(layers_noop.occupied[:, 100:124, 68:92].all())
        rel_noop, sel_noop = Redraw("road", strength=1.0, steps=16).selection(
            layers_noop
        )
        self.assertFalse(rel_noop.any())
        self.assertFalse(sel_noop.any())

        # With mover moving away, mover's vacated halo (6:12, 2:8) MUST NOT unlock still's patch (6:8, 4:6)!
        sc_noop.find("mover").move(
            [(0, 272 / 384, 144 / 256), (1, 272 / 384, 144 / 256)]
        )
        layers_mix = sc_noop.compile(self.stem)
        rel_mix, _ = Redraw("road", strength=1.0, steps=16).selection(layers_mix)
        self.assertFalse(rel_mix[:, 6:8, 4:6].any())
        self.assertTrue((rel_mix[:, 8:10, 4:6] == 1.0).all())

        # 3d. Stationary scene-space move under fractional pan, smooth pan with stationary prefix,
        #     camera zoom, and stationary screen-space move matching camera projection under fractional pan!
        # (i) Fractional constant pan dx=0.1 (38.4px) with stationary scene-space move: 0 spurious halo cells.
        sc_cam_frac = lsp.analyze(frames, subjects={"car": padded_matte}, device="cpu")
        sc_cam_frac.find("car").move(sc_cam_frac.find("car").path, space="scene")
        pan_frac = sc_cam_frac.camera.pan(dx=0.1)
        layers_cam_frac = sc_cam_frac.compile(self.stem, camera=pan_frac)
        layers_cam_frac.taps[0](self.values, 0)
        self.assertFalse(layers_cam_frac.vacated.any())
        self.assertFalse(layers_cam_frac.active_occupied.any())
        rel_cam_frac, _ = Redraw("pan", strength=0.65, steps=16).selection(
            layers_cam_frac
        )
        # Missing border is left ~38px = cols 0:3 -> expands to cols 0:4 at 1.0; zero car halo cols 4:!
        self.assertTrue((rel_cam_frac[:, :, 0:4] == 1.0).all())
        self.assertFalse(rel_cam_frac[:, :, 4:].any())

        # (ii) Smooth fractional pan dx=0.08*t on 124 frames with stationary prefix 0..33 + later motion:
        #      slices 0..9 unlock ONLY missing border (0 car halo cells), slices 10.. unlock car halos!
        sc_cam_smooth = lsp.analyze(clip124, subjects={"car": matte124}, device="cpu")
        sc_cam_smooth.find("car").move(prefix_path, space="scene")
        pan_smooth = sc_cam_smooth.camera.pan(dx=0.08 * sc_cam_smooth.camera.time)
        layers_cam_smooth = sc_cam_smooth.compile(self.stem, camera=pan_smooth)
        layers_cam_smooth.taps[0](torch.zeros(1, 2, 124, 256, 384), 0)
        self.assertFalse(layers_cam_smooth.vacated[:34].any())
        self.assertFalse(layers_cam_smooth.active_occupied[:34].any())
        self.assertTrue(layers_cam_smooth.vacated[34:].any())
        self.assertTrue(layers_cam_smooth.active_occupied[34:].any())
        rel_cam_smooth, _ = Redraw("pan", strength=0.65, steps=16).selection(
            layers_cam_smooth
        )
        # Missing border stays within cols 0:2 (dx <= 31px -> cols 0:2); stationary slices 0..9 have ZERO cells in cols 2:!
        self.assertFalse(rel_cam_smooth[:10, :, 2:].any())
        # Moving slices 10.. unlock vacated + contact-shadow halo in cols 2: at strength=0.65!
        self.assertTrue((rel_cam_smooth[10:, :, 2:] == 0.65).any())

        # (iii) Stationary scene-space move under camera.zoom(1.25): camera magnification MUST NOT leak into posed!
        sc_cam_zoom = lsp.analyze(frames, subjects={"car": padded_matte}, device="cpu")
        sc_cam_zoom.find("car").move(sc_cam_zoom.find("car").path, space="scene")
        zoom_cam = sc_cam_zoom.camera.zoom(1.25)
        layers_cam_zoom = sc_cam_zoom.compile(self.stem, camera=zoom_cam)
        layers_cam_zoom.taps[0](self.values, 0)
        self.assertFalse(layers_cam_zoom.vacated.any())
        self.assertFalse(layers_cam_zoom.active_occupied.any())
        rel_cam_zoom, _ = Redraw("zoom", strength=0.65, steps=16).selection(
            layers_cam_zoom
        )
        self.assertFalse(rel_cam_zoom.any())

        # (iv) Stationary screen-space move matching camera-projected position under fractional pan (incl. half-pixel):
        #      0 spurious halo cells!
        for dx_val in (0.1, 0.5 / 384.0):
            sc_scr = lsp.analyze(frames, subjects={"car": padded_matte}, device="cpu")
            pan_scr = sc_scr.camera.pan(dx=dx_val)
            proj_xy, _ = pan_scr.project(sc_scr.find("car").centers)
            proj_path = [
                (i / 4, float(x), float(y)) for i, (x, y) in enumerate(proj_xy.tolist())
            ]
            sc_scr.find("car").move(proj_path, space="screen")
            layers_scr = sc_scr.compile(self.stem, camera=pan_scr)
            layers_scr.taps[0](self.values, 0)
            self.assertFalse(layers_scr.vacated.any(), msg=f"dx={dx_val}")
            self.assertFalse(layers_scr.active_occupied.any(), msg=f"dx={dx_val}")
            rel_scr, _ = Redraw("pan", strength=0.65, steps=16).selection(layers_scr)
            self.assertFalse(rel_scr[:, :, 4:].any(), msg=f"dx={dx_val}")

        # 4. Redraw(mask=...) defaults shadow_halo=0, records 0 in metadata, and rejects shadow_halo > 0!
        explicit = np.zeros((124, 256, 384), dtype=bool)
        explicit[:, 0:32, 0:32] = True
        self.assertEqual(Redraw("auto", steps=4).shadow_halo, 1)
        r_exp = Redraw("explicit", mask=explicit, steps=4)
        self.assertEqual(r_exp.shadow_halo, 0)
        self.assertEqual(
            Redraw("explicit0", mask=explicit, steps=4, shadow_halo=0).shadow_halo, 0
        )
        for bad_explicit_halo in (1, 2, 4):
            with self.assertRaisesRegex(ValueError, "mask is None"):
                Redraw("bad", mask=explicit, steps=4, shadow_halo=bad_explicit_halo)

        model = MODELS["minimax-h3"]
        vae = torch.nn.Module()
        vae.encoder = torch.nn.Module()
        vae.encoder.conv_in = torch.nn.Conv3d(3, 1, 3)
        rt = Runtime.local(model.id, model.revision)
        sample = Sample(model, torch.zeros(model.grid_shape((384, 256))))
        decoded = [Image.new("RGB", (384, 256), "black") for _ in range(124)]

        sc_meta = lsp.analyze(clip124, subjects={}, device="cpu")
        with (
            patch("lsp.control.encode", return_value=sample),
            patch(
                "lsp.shot._guided",
                return_value=Result(decoded, {}, model.revision, sample),
            ),
        ):
            res_exp = sc_meta.render(vae=vae, runtime=rt, redraw=r_exp, max_steps=4)
        self.assertEqual(res_exp.metrics["redraw"]["shadow_halo"], 0)
        self.assertNotIn("halo_strength", res_exp.metrics["redraw"])

        # 5. Scene.render(appearance=...) with full-frame strength=1.0 ((release == 1).all())
        #    fails closed pre-GPU BEFORE encode and BEFORE shot._guided!
        full_app = Appearance("A bright scene.", steps=4).region("bright", strength=1.0)
        with (
            patch(
                "lsp.control.encode",
                side_effect=AssertionError("must fail before encode on all-1 release"),
            ),
            patch(
                "lsp.shot._guided",
                side_effect=AssertionError("must fail before _guided on all-1 release"),
            ),
            self.assertRaisesRegex(
                ValueError, "appearance leaves no reference context"
            ),
        ):
            sc_meta.render(vae=vae, runtime=rt, appearance=full_app, max_steps=4)
