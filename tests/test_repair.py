import unittest
from importlib.util import find_spec

if find_spec("torch") is None:
    raise unittest.SkipTest("local repair requires PyTorch")

import torch

from lsp import MODELS, Capability
from lsp.repair import detect_artifacts, repair_release, restore_temporal
from lsp.scene import Sample


class RepairTests(unittest.TestCase):
    def test_color_impulse_across_chunk_boundary_but_not_motion_or_cut(self):
        frames = torch.zeros(9, 2, 3, 3, dtype=torch.uint8)
        frames[5, 0, 0, 1] = 200
        frames[4, 0, 1] = 255
        frames[5:, 1] = 100
        subject = torch.zeros(frames.shape[:-1], dtype=torch.bool)
        subject[4, 0, 1] = True
        for rgb in [frames.numpy(), frames.float() / 255]:
            evidence = detect_artifacts(rgb, subject=subject.float())
            self.assertEqual(list(evidence), ["flicker"])
            self.assertEqual(evidence["flicker"].nonzero().tolist(), [[5, 0, 0]])

    def test_reviewed_impulses_and_manual_selection_restore_only_requested_sites(self):
        rgb = torch.zeros(5, 1, 4, 3)
        rgb[2, 0, :3] = 1
        rgb[1:3, 0, 3] = 1
        manual = torch.zeros(5, 1, 4, dtype=torch.bool)
        manual[1:3, 0, 3] = True
        roi = torch.tensor([True, True, False, False])
        selected = (detect_artifacts(rgb)["flicker"] & roi) | manual
        protected = torch.zeros_like(selected)
        protected[2, 0, 1] = True
        features = rgb.permute(3, 0, 1, 2)[None]
        restored = restore_temporal(features, selected, protect=protected)
        expected = torch.zeros_like(features)
        expected[:, :, 2, 0, 1:3] = 1
        self.assertTrue(torch.equal(restored, expected))

    def test_translation_separates_ghost_and_revealed_background(self):
        source = torch.zeros(3, 4, 8, dtype=torch.bool)
        source[:, 1:3, 1:3] = True
        original = source[..., None].expand(-1, -1, -1, 3).float()
        target = source.roll(4, 2)
        subject = target.clone()
        subject[1, 2, 5] = False
        occluder = torch.zeros_like(subject)
        occluder[0, 1, 6] = True
        occluder[2, 2, 1] = True
        rgb = subject[..., None].expand_as(original).byte() * 255
        rgb[1, 1, 1] = 240
        evidence = detect_artifacts(
            rgb,
            source=source,
            subject=subject,
            reference=original,
            path=((0, 0.75, 0.5), (1, 0.75, 0.5)),
            occluder=occluder,
        )
        self.assertTrue(torch.equal(evidence["disocclusion"], source & ~occluder))
        self.assertEqual(evidence["ghost"].nonzero().tolist(), [[1, 1, 1]])
        self.assertEqual(evidence["shape"].nonzero().tolist(), [[1, 2, 5]])
        self.assertEqual(evidence["occlusion"].nonzero().tolist(), [[0, 1, 6]])

    def test_h3_protection_overrides_selection_across_space_and_time(self):
        mask = torch.zeros(124, 256, 384, dtype=torch.bool)
        mask[[0, 1, 17, 123], 3, 5] = True
        protect = torch.zeros_like(mask)
        protect[4, 15, 15] = True
        release = repair_release(mask, protect=protect, strength=0.5)
        self.assertEqual(release.nonzero().tolist(), [[0, 0, 0], [5, 0, 0], [36, 0, 0]])
        self.assertEqual(release.sum(), 1.5)
        model = MODELS["minimax-h3"]
        cap = Capability(
            schema_id="lsp.capability/v1",
            id="test",
            version="0.1.0",
            sdk="0.1.0",
            model=model,
            steps=2,
            program={"op": "renoise", "start": 0, "stop": 2, "strength": 1.0},
        )
        sample = Sample(model, torch.zeros(model.grid_shape((384, 256))))
        hook = sample.repair(cap, seed=1, mask=release > 0, feather=0)
        result = hook(torch.ones_like(sample.grid), 1, 0.0, None)
        self.assertTrue(torch.equal(result, (release > 0).expand_as(result).float()))

    def test_nearest_clean_neighbors_per_site_and_batch(self):
        grid = torch.arange(5.0).view(1, 1, 5, 1, 1).repeat(2, 2, 1, 1, 4)
        grid[1] += 10
        grid[:, 1] += 20
        clean = grid.clone()
        mask = torch.zeros(5, 1, 4, dtype=torch.bool)
        mask[1:4, :, 0] = True
        mask[0, :, 1] = True
        mask[-1, :, 2] = True
        mask[:, :, 3] = True
        protect = torch.zeros_like(mask)
        protect[1, :, 1] = True
        protect[2, :, 0] = True
        grid[:, :, mask] = -100
        before = grid.clone()
        out = restore_temporal(grid, mask, protect=protect)
        expected = clean.clone()
        expected[:, :, 0, :, 1] = clean[:, :, 2, :, 1]
        expected[:, :, 4, :, 2] = clean[:, :, 3, :, 2]
        expected[:, :, :, :, 3] = -100
        expected[:, :, 2, :, 0] = -100
        torch.testing.assert_close(out, expected)
        self.assertTrue(torch.equal(grid, before))
        half = restore_temporal(grid.half(), mask, protect=protect, strength=0.5)
        torch.testing.assert_close(half, ((expected + grid) / 2).half())
        self.assertTrue(torch.equal(out[:, :, ~mask], grid[:, :, ~mask]))

    def test_rejects_bad_evidence_and_incompatible_grids(self):
        rgb = torch.zeros(3, 1, 1, 3)
        mask = torch.zeros(3, 1, 1, dtype=torch.bool)
        for bad in (rgb + 2, rgb + float("nan"), rgb.int(), rgb[..., :2]):
            with self.assertRaises(ValueError):
                detect_artifacts(bad)
        for kwargs in (
            {"source": mask},
            {"occluder": mask},
            {"subject": mask[:1]},
            {"reference": rgb},
            {"threshold": float("nan")},
        ):
            with self.assertRaises(ValueError):
                detect_artifacts(rgb, **kwargs)
        for bad in (mask, mask.expand(3, 16, 16), mask.float()):
            with self.assertRaises(ValueError):
                repair_release(bad)
        grid = torch.zeros(1, 1, 3, 1, 1)
        for kwargs in ({"protect": mask[:1]}, {"strength": -1}, {"strength": True}):
            with self.assertRaises(ValueError):
                restore_temporal(grid, mask, **kwargs)
