"""Object paths, motion windows and protected cells through the public H3 workflow."""

import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from lsp import Capability, Request, Runtime
from lsp.motion import plan_rebound, track_centroids
from lsp.object_motion import (
    clean_track,
    motion_release,
    motion_support,
    object_transport,
    within_window,
)
from lsp.ops import center
from lsp.scene import Sample

ROOT = Path(__file__).resolve().parents[1] / "examples/move-object"


def request(cap, inputs):
    return Request.model_validate_json(
        json.dumps(
            {
                "capability": cap.model_dump(mode="json"),
                "inputs": inputs,
                "seed": 72,
                "max_inference_steps": cap.steps,
            }
        )
    )


class ObjectShot(unittest.TestCase):
    def setUp(self):
        self.cap = Capability.load(ROOT)
        self.inputs = json.loads((ROOT / "inputs.json").read_text())
        self.window = Capability.model_validate(
            self.cap.model_dump()
            | {"program": {"op": "move-object", "motion_frames": (12, 92)}}
        )

    def test_absolute_motion_is_not_a_camera_displacement(self):
        req = request(self.cap, self.inputs)
        path = req.inputs.path
        self.assertEqual(len(path), 124)
        self.assertEqual(center(path, 72 / 123), (0.12, 0.13))
        self.assertLess(path[72][1], min(path[71][1], path[73][1]))
        self.assertEqual(req.inputs.goal.min_span_x, 0.5)
        self.assertEqual(req.inputs.goal.targets[0].seconds, 3)
        expected = plan_rebound(
            (0.82, 0.67), (0.12, 0.13), contact_frame=72, gravity=0.12
        )
        np.testing.assert_allclose(path, expected, atol=1e-8)
        with self.assertRaisesRegex(ValueError, "absolute object centers"):
            request(self.cap, dict(self.inputs, path=[], goal=None))
        # Holding a moving subject still is a valid path.
        still = [[0, 0.4, 0.4], [1, 0.4, 0.4]]
        with self.assertRaisesRegex(ValueError, "planned motion"):
            request(self.cap, dict(self.inputs, path=still))
        request(self.cap, dict(self.inputs, path=still, goal=None))
        for bad in (
            {"motion_frames": [0, 1]},
            {"motion_frames": [30, 26]},
            {"motion_frames": [12, 125]},
            {"motion_frames": [-1, 80]},
            {"refine_return": True},
            {"overlap": 5},
            {"repair": 0.5},
        ):
            with self.assertRaises(ValueError):
                Capability.model_validate(
                    self.cap.model_dump() | {"program": {"op": "move-object", **bad}}
                )
        guided = Capability.model_validate(
            self.cap.model_dump()
            | {
                "program": {"op": "move-object", "repair": 0.55, "clean": True},
                "steps": 12,
            }
        )
        request(guided, self.inputs)
        with self.assertRaises(ValueError):
            request(
                self.window,
                dict(self.inputs, goal=None, protect=[[92, 0.5, 0.5, 0.6, 0.6]]),
            )

    def test_contact_hits_on_frame_72_without_changing_a_stationary_mark(self):
        req = request(self.cap, self.inputs)
        h, w = 64, 128
        mask = torch.zeros(124, h, w)
        mask[:, 40:44, 100:104] = 1
        bg = torch.ones(1, 1, h, w)
        bg[..., 5:8, 94:96] = 7
        edit, target, _ = object_transport(req.inputs, mask, (bg[0].bool(), (bg,) * 3))
        features = bg[:, :, None] + 3 * mask[None, None]
        actual = torch.cat(
            [edit[0](features[:, :, i : i + 17], i) for i in range(0, 124, 17)], 2
        )
        observed = (actual[0, 0] - bg[0, 0]) / 3
        np.testing.assert_allclose(
            track_centroids(observed.clamp_min(0)),
            np.asarray(req.inputs.path)[:, 1:],
            atol=1e-6,
        )
        self.assertTrue(torch.equal(actual[..., 5:8, 94:96], features[..., 5:8, 94:96]))
        self.assertTrue(torch.equal(actual[0, 0, 72, 40:44, 100:104], torch.ones(4, 4)))
        torch.testing.assert_close(observed, target, atol=2e-5, rtol=0)

    def test_multiframe_chunks_and_unedited_frames(self):
        def tap(x, offset):
            return (
                x
                + torch.arange(offset + 1, offset + 1 + x.shape[2])[
                    None, None, :, None, None
                ]
            )

        project = within_window((tap,) * 3, 15, 20)
        x = torch.zeros(1, 1, 34, 2, 2)
        edited = torch.cat(
            [project[1](x[:, :, :17], 0), project[1](x[:, :, 17:], 17)], dim=2
        )
        self.assertEqual(
            edited[0, 0, :, 1, 1].tolist(), [0] * 15 + [1, 2, 3, 4, 5] + [0] * 14
        )
        self.assertFalse(x.any())

    def test_release_follows_each_causal_window_and_excludes_subject_and_lock(self):
        from lsp.ops import _align_release_to_patches

        src = torch.zeros(8, 64, 96)
        src[:, 16:21, 15:21] = 1
        dst = src.roll(48, -1)
        lock = torch.zeros_like(src)
        lock[:, 0:16, 0:16] = 1
        support = motion_support(src, dst, lock)
        release = motion_release(support, dst, lock, 17, 124, 0.5)
        self.assertEqual(release.shape, (37, 4, 6))
        self.assertTrue(torch.equal(_align_release_to_patches(release), release))
        self.assertEqual(release.nonzero()[:, 0].unique().tolist(), [5, 6, 7])
        # Lock at (0, 0) shares H3 2x2 patch (0:2, 0:2) with (1, 1), so the full patch stays locked.
        self.assertFalse(release[:, 0:2, 0:2].any())
        # Target at (1, 3:5) conservatively locks patches (0:2, 2:6).
        self.assertFalse(release[:, 0:2, 2:6].any())
        # Unprotected halo patch (2:4, 0:2) expands to a full 2x2 patch at strength 0.5.
        self.assertTrue((release[5:8, 2:4, 0:2] == 0.5).all())

    def test_motion_release_expands_16px_moved_subject_to_2x2_patches_under_clean(self):
        from lsp.ops import _align_release_to_patches

        # Single 16x16 cell subject at (2, 0) moves to (2, 4), with lock at (0, 0).
        src = torch.zeros(8, 64, 96)
        src[:, 32:48, 0:16] = 1
        dst = src.roll(64, -1)
        lock = torch.zeros_like(src)
        lock[:, 0:16, 0:16] = 1
        support = motion_support(src, dst, lock)
        release = motion_release(support, dst, lock, 17, 124, 0.55)
        self.assertTrue(torch.equal(_align_release_to_patches(release), release))
        self.assertEqual(release.nonzero()[:, 0].unique().tolist(), [5, 6, 7])
        # Vacated 16x16 cell (2, 0) expands outward to full 2x2 patch (2:4, 0:2) at 0.55.
        self.assertTrue((release[5:8, 2:4, 0:2] == 0.55).all())
        # Protected patch (0:2, 0:2) and destination patch (2:4, 4:6) stay conservatively locked.
        self.assertFalse(release[:, 0:2, 0:2].any())
        self.assertFalse(release[:, 2:4, 4:6].any())

    def test_motion_release_shadow_halo_unlocks_cast_and_contact_rings_while_locking_cores(
        self,
    ):
        from lsp.ops import _align_release_to_patches

        # 256x384 -> 16x24 cells (8x12 patches of 2x2).
        # Source sits at single cell (6, 4) inside patch (6:8, 4:6);
        # destination sits at single cell (6, 16) inside patch (6:8, 16:18);
        # protected region sits adjacent to destination at patch (4:6, 16:18).
        src = torch.zeros(8, 256, 384)
        src[:, 96:112, 64:80] = 1
        dst = torch.zeros_like(src)
        dst[:, 96:112, 256:272] = 1
        lock = torch.zeros_like(src)
        lock[:, 64:80, 256:272] = 1
        support = motion_support(src, dst, lock)

        rel1 = motion_release(support, dst, lock, 17, 124, 0.75)
        rel0 = motion_release(support, dst, lock, 17, 124, 0.75, shadow_halo=0)
        rel2 = motion_release(support, dst, lock, 17, 124, 0.75, shadow_halo=2)

        for rel in (rel0, rel1, rel2):
            self.assertTrue(torch.equal(_align_release_to_patches(rel), rel))
            # Destination core patch (6:8, 16:18) and protected patch (4:6, 16:18) stay 100% locked!
            self.assertFalse(rel[:, 6:8, 16:18].any())
            self.assertFalse(rel[:, 4:6, 16:18].any())

        # shadow_halo=1 gives strength=0.75 on core vacated patch (6:8, 4:6) and structure-preserving
        # halo_strength=min(0.75, 0.65)=0.65 on the outer 1-patch vacated ring AND destination contact ring!
        self.assertTrue(torch.allclose(rel1[5:8, 6:8, 4:6], torch.tensor(0.75)))
        self.assertTrue(torch.allclose(rel1[5:8, 4:6, 2:8], torch.tensor(0.65)))
        self.assertTrue(torch.allclose(rel1[5:8, 8:10, 2:8], torch.tensor(0.65)))
        self.assertTrue(torch.allclose(rel1[5:8, 6:8, 2:4], torch.tensor(0.65)))
        self.assertTrue(torch.allclose(rel1[5:8, 6:8, 6:8], torch.tensor(0.65)))
        self.assertTrue(torch.allclose(rel1[5:8, 4:6, 14:16], torch.tensor(0.65)))
        self.assertTrue(torch.allclose(rel1[5:8, 4:6, 18:20], torch.tensor(0.65)))
        self.assertTrue(torch.allclose(rel1[5:8, 6:8, 14:16], torch.tensor(0.65)))
        self.assertTrue(torch.allclose(rel1[5:8, 6:8, 18:20], torch.tensor(0.65)))
        self.assertTrue(torch.allclose(rel1[5:8, 8:10, 14:20], torch.tensor(0.65)))
        # Far background outside the 1-patch ring remains locked.
        self.assertFalse(rel1[:, 0:4, :].any())
        self.assertFalse(rel1[:, 10:, :].any())
        self.assertFalse(rel1[:, :, 8:14].any())

        # strength=0.5 uses min(0.5, 0.65)=0.5 on both core and halo; explicit halo_strength overrides cleanly.
        rel_low = motion_release(support, dst, lock, 17, 124, 0.5)
        self.assertTrue(torch.allclose(rel_low[5:8, 6:8, 4:6], torch.tensor(0.5)))
        self.assertTrue(torch.allclose(rel_low[5:8, 4:6, 2:8], torch.tensor(0.5)))
        self.assertTrue(torch.allclose(rel_low[5:8, 8:10, 14:20], torch.tensor(0.5)))

        rel_custom = motion_release(
            support, dst, lock, 17, 124, 0.75, shadow_halo=1, halo_strength=0.4
        )
        self.assertTrue(torch.allclose(rel_custom[5:8, 6:8, 4:6], torch.tensor(0.75)))
        self.assertTrue(torch.allclose(rel_custom[5:8, 4:6, 2:8], torch.tensor(0.4)))
        self.assertTrue(torch.allclose(rel_custom[5:8, 8:10, 14:20], torch.tensor(0.4)))

        # shadow_halo=0 preserves legacy 3x3 cell dilation at full strength (does NOT reach lower/right rings).
        self.assertTrue(torch.allclose(rel0[5:8, 6:8, 4:6], torch.tensor(0.75)))
        self.assertFalse(rel0[:, 8:10, 2:8].any())
        self.assertFalse(rel0[:, 8:10, 14:20].any())
        self.assertFalse(rel0[:, 6:8, 18:20].any())
        self.assertGreater(int((rel1 > 0).sum()), int((rel0 > 0).sum()))
        self.assertGreater(int((rel2 > 0).sum()), int((rel1 > 0).sum()))

        # Invalid strength, shadow_halo, and halo_strength fail closed.
        for bad_s in (
            0,
            0.0,
            -0.1,
            1.5,
            float("nan"),
            float("inf"),
            float("-inf"),
            True,
            False,
        ):
            with self.assertRaisesRegex(ValueError, "strength"):
                motion_release(support, dst, lock, 17, 124, bad_s)
            with self.assertRaisesRegex(ValueError, "halo_strength"):
                motion_release(
                    support,
                    dst,
                    lock,
                    17,
                    124,
                    0.75,
                    shadow_halo=1,
                    halo_strength=bad_s,
                )
        for bad in (-1, 5, 99, True, False, 1.5, None):
            with self.assertRaisesRegex(ValueError, "shadow_halo"):
                motion_release(support, dst, lock, 17, 124, 0.75, shadow_halo=bad)
        with self.assertRaisesRegex(ValueError, "shadow_halo > 0"):
            motion_release(
                support, dst, lock, 17, 124, 0.75, shadow_halo=0, halo_strength=0.5
            )

    def test_specks_do_not_drag_the_background(self):
        track = np.zeros((4, 64, 96), np.float32)
        track[:, 26:38, 12:32] = 1
        track[:, 2, 82:84] = 1
        track[:, 16:27, 25] = 1
        mask = clean_track(track)
        self.assertFalse(mask[:, :, 80:].any())
        self.assertEqual(mask[1, 16, 25], 1)
        with self.assertRaisesRegex(ValueError, "lost subject"):
            clean_track(np.zeros_like(track))

    def test_runtime_changes_only_encoder_features_and_delivers_the_decoder_unchanged(
        self,
    ):
        cap = self.window
        config = dict(
            self.inputs,
            goal=None,
            resolution="384x256",
            target_region=[0.27, 0.34, 0.32, 0.40],
            path=[[0, 0.29, 0.38], [0.45, 0.62, 0.25], [1, 0.52, 0.33]],
        )
        runtime = Runtime.local(cap.model.id, cap.model.revision)
        images = [Image.new("RGB", (384, 256), "black") for _ in range(124)]
        mask = np.zeros((80, 256, 384), np.float32)
        mask[:, 94:100, 110:116] = 1
        vae = torch.nn.Module()
        vae.encoder = torch.nn.Module()
        vae.encoder.conv_in = torch.nn.Conv3d(3, 1, 3)

        decoded = [Image.new("RGB", (384, 256), "white")] * 124

        def capture(encoder, model, frames, *, edit_features, separate_time):
            self.assertIs(frames, images)
            self.assertTrue(all(frame.getbbox() is None for frame in frames))
            self.assertTrue(separate_time)
            x = torch.zeros(1, 1, 3, 256, 384)
            x[..., 94:100, 110:116] = 1
            out = edit_features[0](x, 90)
            self.assertTrue(torch.equal(out[:, :, 2], x[:, :, 2]))
            self.assertFalse(torch.equal(out[:, :, 1], x[:, :, 1]))
            return Sample(model, torch.zeros(model.grid_shape((384, 256))))

        with (
            patch(
                "lsp.shot.read_clip",
                return_value=(None, images, {"sha256": "test", "sample_sha256": None}),
            ),
            patch("lsp.shot.track_group", return_value=mask) as track,
            patch("lsp.shot.load_vae", return_value=vae),
            patch("lsp.shot.encode", side_effect=capture),
            patch(
                "lsp.shot.decode",
                return_value=decoded,
            ),
            patch.object(runtime.adapter, "load") as load,
        ):
            result = runtime.run(
                cap,
                inputs=config,
                seed=1,
                budget={"max_inference_steps": 0},
                source="clip.mp4",
                capture=True,
            )
            load.assert_not_called()
            self.assertEqual(len(track.call_args.args[0]), 80)
        self.assertEqual(len(result.metrics["motion"]["source"]), 80)
        self.assertEqual(result.metrics["motion"]["frames"], [12, 92])
        self.assertIs(result.frames, decoded)
        self.assertEqual(
            result.metrics["encoder"]["weights_before"],
            result.metrics["encoder"]["weights_after"],
        )
        self.assertNotIn("offsets", result.metrics)
        self.assertNotIn("sample_stage", result.metrics)
        self.assertEqual(result.frames[36].getpixel((112, 96)), (255, 255, 255))
        self.assertEqual(result.frames[36].getpixel((14, 29)), (255, 255, 255))
