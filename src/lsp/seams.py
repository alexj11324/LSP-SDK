"""Narrowband correction for aligned H3 reconstructions.

Adapted from Whitebox R1 run_r1_h3_v2v_3d_recamera.py, Arm C+
and run_anima_lsp_poc.py (c) 2026 chenelex5-gif, MIT, see whitebox.LICENSE.
"""

import math

import torch
import torch.nn.functional as F


def _blur(x, sigma):
    radius = math.ceil(3 * sigma)
    coords = torch.arange(-radius, radius + 1, device=x.device, dtype=torch.float32)
    kernel = torch.exp(-0.5 * (coords / sigma).square())
    kernel = (kernel / kernel.sum()).view(1, 1, 1, -1)
    mode = "reflect" if min(x.shape[-2:]) > radius else "replicate"
    y = x.flatten(0, 1).unsqueeze(1)
    y = F.conv2d(F.pad(y, (radius, radius, 0, 0), mode), kernel)
    return F.conv2d(F.pad(y, (0, 0, radius, radius), mode), kernel.mT).view_as(x)


def _dilate(x, r):
    # Separable square dilation keeps pooling work linear in the band width.
    k = 2 * r + 1
    x = F.max_pool2d(x, (1, k), 1, (0, r))
    return F.max_pool2d(x, (k, 1), 1, (r, 0))


@torch.no_grad()
def heal_edges(reference, edited, foreground, *, width=16) -> torch.Tensor:
    """Restore locked contours from aligned T3HW RGB and stabilized THW alpha in [0, 1]."""
    if type(width) is not int or width < 1:
        raise ValueError("width must be a positive integer")
    if (
        edited.ndim != 4
        or edited.shape[1] != 3
        or reference.shape != edited.shape
        or foreground.shape != edited[:, 0].shape
        or not edited.numel()
    ):
        raise ValueError("expected aligned T3HW videos and THW foreground")
    if not all(
        x.is_floating_point() and x.device == edited.device
        for x in (reference, edited, foreground)
    ):
        raise ValueError("expected floating-point inputs on the same device")

    output = torch.empty_like(edited)
    for start in range(0, len(edited), 4):
        batch = slice(start, start + 4)
        alpha = foreground[batch, None].float()
        t = ((alpha - 0.08) / 0.84).clamp(0, 1)
        weight = t.square() * (3 - 2 * t)
        # Move R1's fade inside the band so the core is untouched at width, not width + 6.
        fade = min(4, width // 3)
        edge = _dilate((alpha < 0.5).float(), width - fade)
        weight *= _blur(edge, 2.2).clamp(0, 1) * _dilate(edge, fade)

        # Gaussian filtering is linear. Split the residual once for both reconstructions.
        rgb = edited[batch].float()
        delta = reference[batch].float() - rgb
        low = _blur(delta, 3.2)
        output[batch] = (rgb + weight * (0.84 * low + 0.94 * (delta - low))).clamp(0, 1)
    return output
