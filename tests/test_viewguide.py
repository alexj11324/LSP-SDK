import unittest

import numpy as np

from lsp.spatial import Camera
from lsp.viewguide import View, project_views


class ViewGuideTests(unittest.TestCase):
    def setUp(self):
        self.camera = Camera.from_fov((8, 4), 90)
        self.indices = np.arange(32).reshape(4, 8)
        self.rgb = np.arange(4 * 8 * 3, dtype=np.uint8).reshape(4, 8, 3)

    def test_mask_and_black_are_distinct_with_or_without_depth(self):
        self.rgb[0, 0] = 0
        mask = np.ones((4, 8), bool)
        mask[1, 3] = False
        depth = np.where(mask, 2.0, np.nan)
        for z in (None, depth):
            view = View(self.rgb, self.camera, depth=z, mask=mask)
            out = project_views([view], self.camera)
            np.testing.assert_array_equal(out.known, mask)
            np.testing.assert_array_equal(out.source, np.where(mask, 0, -1))
            np.testing.assert_array_equal(out.index[mask], self.indices[mask])
            self.assertTrue((out.index[~mask] == -1).all())
            self.assertTrue(np.isnan(out.depth[~mask]).all())
            self.assertFalse(hasattr(out, "image"))
            self.assertEqual(out.known.dtype, np.bool_)
            if z is None:
                self.assertTrue(np.isnan(out.depth).all())
            else:
                np.testing.assert_allclose(out.depth, z)

    def test_translation_preserves_holes_and_nearest_point_in_one_image(self):
        # Focal length 4. A half-unit translation shifts z=2 by one pixel and z=1 by two.
        z = np.full((4, 8), 2.0)
        z[:, 4] = 1
        target = self.camera.translate((0.5, 0, 0))
        out = project_views([View(self.rgb, self.camera, depth=z)], target)
        expected = np.ones((4, 8), bool)
        expected[:, [3, 7]] = False
        np.testing.assert_array_equal(out.known, expected)
        np.testing.assert_array_equal(out.index[:, 2], self.indices[:, 4])
        np.testing.assert_array_equal(out.index[:, 4], self.indices[:, 5])
        self.assertTrue((out.depth[:, 2] == 1).all())
        self.assertTrue(np.isnan(out.depth[~expected]).all())

    def test_z_buffer_uses_target_axial_depth_and_rotation_only_fills_holes(self):
        target = self.camera.translate((0, 0, 1))
        mask = np.zeros((4, 8), bool)
        mask[1, 3] = True
        # This point has source depth 3 but lies two units ahead of the target.
        close = View(self.rgb, self.camera, depth=np.full((4, 8), 3), mask=mask)
        far = View(255 - self.rgb, target, depth=np.full((4, 8), 2.5), mask=mask)
        fill = View(np.zeros_like(self.rgb), target)
        for refs in ([fill, close, far], [far, fill, close]):
            out = project_views(refs, target)
            self.assertEqual(out.source[1, 3], refs.index(close))
            self.assertEqual(out.depth[1, 3], 2)
            np.testing.assert_array_equal(out.index[1, 3], self.indices[1, 3])
            self.assertEqual(out.source[0, 0], refs.index(fill))
            self.assertTrue(np.isnan(out.depth[0, 0]))
            self.assertTrue(out.known.all())

    def test_yaw_selects_reference_by_ray_and_excludes_behind_camera(self):
        left = View(self.rgb, self.camera)
        right = View(255 - self.rgb, self.camera.turn(yaw=60))
        target = self.camera.turn(yaw=30)
        out = project_views([left, right], target)
        self.assertTrue(out.known.all())
        self.assertTrue((out.source[:, :4] == 0).all())
        self.assertTrue((out.source[:, 4:] == 1).all())
        reverse = project_views([right, left], target)
        np.testing.assert_array_equal(out.index, reverse.index)
        self.assertFalse(project_views([left], target).known[:, -1].any())
        back = self.camera.turn(yaw=180)
        for z in (None, np.ones((4, 8))):
            behind = project_views([View(self.rgb, self.camera, depth=z)], back)
            self.assertFalse(behind.known.any())
            self.assertTrue((behind.source == -1).all())

    def test_equal_depth_ties_are_stable_and_zoom_leaves_unsampled_holes(self):
        a = View(self.rgb, self.camera, depth=np.ones((4, 8)))
        b = View(255 - self.rgb, self.camera, depth=np.ones((4, 8)))
        large = Camera.from_fov((24, 12), 90)
        out = project_views([a, b], large)
        self.assertEqual(out.known.sum(), 32)
        self.assertTrue((out.source[out.known] == 0).all())
        np.testing.assert_array_equal(out.index[1::3, 1::3], self.indices)
        self.assertFalse(out.known[:, 0].any())

    def test_different_resolution_and_chunk_boundary(self):
        target = Camera.from_fov((512, 256), 90)
        out = project_views([View(self.rgb, self.camera)], target)
        np.testing.assert_array_equal(
            out.index, self.indices.repeat(64, 0).repeat(64, 1)
        )
        view = View(
            np.zeros((256, 512, 3), np.uint8), target, depth=np.ones((256, 512))
        )
        np.testing.assert_array_equal(
            project_views([view], target).index, np.arange(512 * 256).reshape(256, 512)
        )

    def test_rejects_unmeasured_translation_and_invalid_observations(self):
        for kwargs in (
            {"mask": np.ones((4, 8))},
            {"mask": np.ones((8, 4), bool)},
            {"depth": np.ones((8, 4))},
            {"depth": np.zeros((4, 8))},
            {"depth": np.full((4, 8), np.inf)},
            {"depth": np.full((4, 8), np.nan)},
        ):
            with self.assertRaises(ValueError):
                View(self.rgb, self.camera, **kwargs)
        for image in (self.rgb.astype(float), self.rgb[:, :, 0], self.rgb[:3]):
            with self.assertRaises(ValueError):
                View(image, self.camera)
        with self.assertRaises(ValueError):
            project_views([], self.camera)
        with self.assertRaisesRegex(ValueError, "depth"):
            project_views(
                [View(self.rgb, self.camera)], self.camera.translate((0.01, 0, 0))
            )

    def test_draft_onloads_vae_before_reading_device_and_render_rejects_non_chunk_start_without_redraw(
        self,
    ):
        from types import SimpleNamespace
        from unittest.mock import patch

        import torch

        from lsp.contracts import MODELS
        from lsp.viewguide import ViewPlan

        cam = Camera.from_fov((384, 256), 90)
        rgb = np.zeros((256, 384, 3), dtype=np.uint8)
        view = View(rgb, cam)
        plan = ViewPlan([view], [cam] * 124, min_coverage=1.0)

        # 1. Full coverage without redraw still fails closed when still-encoded latents
        #    occupy non-chunk-start slices (t % 5 != 0), BEFORE loading the VAE.
        with (
            patch("lsp.shot.load_vae", side_effect=AssertionError("must not load VAE")),
            self.assertRaisesRegex(ValueError, "non-chunk-start|redraw"),
        ):
            plan.render(redraw=None)

        # 2. ViewPlan._draft invokes _lsp_ensure_onloaded BEFORE reading vae.device.
        events = []

        class _ParkedVAE(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self._onloaded = False
                self.dtype = torch.float32
                self.config = SimpleNamespace(
                    latents_mean=[0.0] * 24,
                    latents_std=[1.0] * 24,
                )

            def _lsp_ensure_onloaded(self):
                events.append("ensure")
                self._onloaded = True

            @property
            def device(self):
                events.append(f"device:{self._onloaded}")
                if not self._onloaded:
                    raise AssertionError("read vae.device before _lsp_ensure_onloaded")
                return torch.device("cpu")

            def encode(self, x):
                return SimpleNamespace(
                    latent_dist=SimpleNamespace(
                        mode=lambda: torch.zeros(1, 24, 1, 16, 24)
                    )
                )

        sample = plan._draft(_ParkedVAE(), MODELS["minimax-h3"])
        self.assertEqual(sample.grid.shape, (1, 24, 37, 16, 24))
        self.assertEqual(events[:2], ["ensure", "device:True"])

    def test_render_expands_unseen_borders_for_default_and_explicit_masks_and_fails_closed(
        self,
    ):
        from unittest.mock import patch

        import torch

        from lsp.camera import subject_mask
        from lsp.control import Redraw
        from lsp.ops import _align_release_to_patches
        from lsp.viewguide import ViewPlan

        cam = Camera.from_fov((384, 256), 90)
        rgb = np.full((256, 384, 3), 120, dtype=np.uint8)

        # Cover both 16px (1-cell) and 48px (3-cell odd-column) unseen left borders,
        # for BOTH redraw.mask=None AND explicit redraw.mask=plan.missing.
        for border_px, expected_cols in ((16, 2), (48, 4)):
            valid = np.ones((256, 384), dtype=bool)
            valid[:, :border_px] = False
            view = View(rgb, cam, mask=valid)
            plan = ViewPlan([view], [cam] * 124, min_coverage=0.5)
            missing_cells = subject_mask(torch.from_numpy(plan.missing).float())
            self.assertEqual(int(missing_cells[0, 0].sum()), border_px // 16)

            for label, mask_arg in (("default", None), ("explicit", plan.missing)):
                captured = {}

                def fake_render(
                    size,
                    prepare,
                    redraw,
                    vae,
                    runtime,
                    seed,
                    max_steps,
                    *,
                    model=None,
                    out_box=captured,
                ):
                    with patch.object(ViewPlan, "_draft", return_value=None):
                        draft = prepare(None)
                    out_box["release"] = draft.release
                    return "ok"

                with (
                    self.subTest(border_px=border_px, mode=label),
                    patch("lsp.control._render", side_effect=fake_render),
                ):
                    out = plan.render(
                        redraw=Redraw(
                            "outpaint", mask=mask_arg, strength=0.65, steps=16
                        ),
                        max_steps=16,
                    )
                    self.assertEqual(out, "ok")
                    release = captured["release"]
                    self.assertTrue(
                        torch.equal(_align_release_to_patches(release), release)
                    )
                    self.assertEqual(int(((release == 0) & missing_cells).sum()), 0)
                    self.assertTrue((release[:, :, :expected_cols] == 1.0).all())
                    self.assertFalse(release[:, :, expected_cols:].any())

        # Fully covered plan with a 16x16 single-cell explicit mask MUST fail closed pre-GPU!
        full_plan = ViewPlan([View(rgb, cam)], [cam] * 124, min_coverage=1.0)
        cell_16 = np.zeros((124, 256, 384), dtype=bool)
        cell_16[:, 0:16, 0:16] = True
        with (
            patch(
                "lsp.control._render",
                side_effect=AssertionError("must fail before _render"),
            ),
            self.assertRaisesRegex(ValueError, "editable cells and reference context"),
        ):
            full_plan.render(
                redraw=Redraw("subpatch", mask=cell_16, strength=0.65, steps=16),
                max_steps=16,
            )

        # Nearly-all-missing plan whose 2x2 expansion consumes every column (all release==1)
        # MUST fail closed pre-GPU!
        tiny_seen = np.zeros((256, 384), dtype=bool)
        tiny_seen[:, -16:] = True
        almost_all_missing = ViewPlan([View(rgb, cam, mask=tiny_seen)], [cam] * 124)
        with (
            patch(
                "lsp.control._render",
                side_effect=AssertionError("must fail before _render"),
            ),
            self.assertRaisesRegex(ValueError, "editable cells and reference context"),
        ):
            almost_all_missing.render(
                redraw=Redraw("all", strength=0.65, steps=16), max_steps=16
            )
