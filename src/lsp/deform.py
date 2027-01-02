"""Local landmark constraints for a tracked object, independent of its global pose."""

import torch

from .contracts import H3_MAX_FRAMES


def landmark_warp(source, target, *, size, radius):
    """Return an inverse sampling field mapping requested joints to source joints.

    Both point arrays are normalized T×K×2 coordinates before the global
    rotation, scaling and translation. A stationary point pins a body part.
    Influence is exactly zero outside the given radius in source pixels.
    """
    a, b = (
        torch.as_tensor(v, dtype=torch.float64, device="cpu").detach()
        for v in (source, target)
    )
    if (
        a.ndim != 3
        or a.shape != b.shape
        or a.shape[2] != 2
        or not 1 <= a.shape[0] <= H3_MAX_FRAMES
        or not 1 <= a.shape[1] <= 128
        or not all(((p >= 0) & (p <= 1)).all() for p in (a, b))
    ):
        raise ValueError("expected matching normalized TK2 control points")
    if len(size) != 2 or any(type(n) is not int or n <= 0 for n in size):
        raise ValueError("expected a positive pixel width and height")
    if type(radius) not in (float, int) or not 0 < radius <= 2 * max(size):
        raise ValueError("invalid control radius")
    scale = a.new_tensor(size) / radius

    def basis(distance):
        d = distance.clamp(max=1)
        return (1 - d).pow(4) * (1 + 4 * d)

    # Fit a compact radial basis once. Don't materialize a full THWK field.
    kernel = basis(
        torch.cdist(b * scale, b * scale, compute_mode="donot_use_mm_for_euclid_dist")
    )
    if not (torch.linalg.cond(kernel) < 1e6).all():
        raise ValueError("target landmarks coincide or are too close to distinguish")
    weights = torch.linalg.solve(kernel, a - b).float()
    points = b.float().clone()

    def sample(grid, offset):
        if (
            grid.ndim != 4
            or grid.shape[-1] != 2
            or not grid.is_floating_point()
            or type(offset) is not int
            or not 0 <= offset < offset + len(grid) <= len(a)
        ):
            raise ValueError("expected an aligned THW2 sampling grid")
        span = slice(offset, offset + len(grid))
        p = points[span].to(grid)
        w = weights[span].to(grid)
        factor = scale.to(grid)
        result = grid.clone()
        for i in range(p.shape[1]):
            delta = (grid - p[:, None, None, i]) * factor
            strength = basis(torch.linalg.vector_norm(delta, dim=-1))
            result.add_(strength[..., None] * w[:, None, None, i])
        return result

    return sample
