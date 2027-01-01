import unittest

import torch

from lsp.seams import heal_edges


class SeamTests(unittest.TestCase):
    def test_moving_contour_preserves_background_and_core_across_batches(self):
        x = torch.arange(80)
        distance = x - torch.arange(9)[:, None, None] - 12
        alpha = (distance + 1).float().clamp(0.08, 1).expand(-1, 24, -1)
        edited = torch.full((9, 3, 24, 80), 0.25)
        reference = torch.full_like(edited, 0.75)
        healed = heal_edges(reference, edited, alpha)
        changed = (healed != edited).any(dim=1)
        self.assertTrue(
            torch.equal(changed, ((distance >= 0) & (distance < 16)).expand_as(alpha))
        )
        torch.testing.assert_close(
            healed[:, 0, 0, 12:21].diag(), torch.full((9,), 0.67)
        )
        self.assertTrue((edited == 0.25).all())

    def test_restores_more_texture_than_illumination_without_temporal_bleed(self):
        edited = torch.full((2, 3, 32, 48), 0.5)
        reference = edited.clone()
        reference[0, 0] += 0.25
        reference[0, 1, :, ::2] += 0.25
        reference[0, 1, :, 1::2] -= 0.25
        alpha = torch.zeros(2, 32, 48)
        alpha[:, :, 16:] = 1
        alpha[:, :, 15] = 0.5
        healed = heal_edges(reference, edited, alpha)
        torch.testing.assert_close(
            healed[0, :, 16, 16], torch.tensor([0.71, 0.735, 0.5]), atol=0.001, rtol=0
        )
        self.assertAlmostEqual(healed[0, 0, 16, 15].item(), 0.605, places=4)
        self.assertTrue(torch.equal(healed[1], edited[1]))

    def test_no_seam_when_foreground_fills_frame(self):
        edited = torch.rand(1, 3, 8, 8, dtype=torch.float16)
        healed = heal_edges(1 - edited, edited, torch.ones(1, 8, 8), width=2)
        self.assertEqual(healed.dtype, edited.dtype)
        self.assertTrue(torch.equal(healed, edited))
