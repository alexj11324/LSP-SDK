"""Trusted local decoder feedback for the pinned Qwen Image and Wan adapters."""

import torch
from torch.nn.functional import pixel_shuffle

from .contracts import MODELS
from .ops import checked, region_mask


def red_loss(pixels, mask):
    """Mean squared error to red within the selected RGB region, in [0, 1]."""
    target = pixels.new_tensor([1, 0, 0]).view(1, 3, 1, 1, 1)
    return ((pixels - target).square() * mask).sum() / (3 * mask.sum())


def decoder_refine(runtime, loss, *, iterations=1, max_delta=0.05):
    """Build a Runtime.run hook minimizing loss(RGB, mask) on a frozen VAE."""
    if not callable(loss):
        raise TypeError("loss must be callable")
    if type(iterations) is not int or not 1 <= iterations <= 8:
        raise ValueError("iterations must be an integer from 1 to 8")
    if type(max_delta) not in (int, float) or not 0 < max_delta <= 1:
        raise ValueError("max_delta must be in (0, 1]")
    model = runtime.adapter.model
    if model not in (MODELS["qwen-image"], MODELS["wan"]):
        raise ValueError("unsupported model for decoder refinement")
    image = model == MODELS["qwen-image"]

    def hook(grid, step, sigma, inputs):
        vae = getattr(runtime.adapter.load(), "vae", None)
        if not isinstance(vae, torch.nn.Module) or not callable(
            getattr(vae, "decode", None)
        ):
            raise TypeError("decoder refinement requires a VAE")
        if vae.training or any(p.requires_grad for p in vae.parameters()):
            raise ValueError("decoder refinement requires a frozen VAE in eval mode")
        config = getattr(vae, "config", None)
        if not all(
            hasattr(config, key) for key in ("z_dim", "latents_mean", "latents_std")
        ) or getattr(vae, "dtype", None) not in (
            torch.float32,
            torch.bfloat16,
            torch.float16,
        ):
            raise ValueError("unsupported VAE configuration")
        channels = config.z_dim * (4 if image else 1)
        if (
            grid.dtype not in (torch.float32, torch.bfloat16, torch.float16)
            or grid.ndim != 5
            or grid.shape[:3] != (1, channels, 1 if image else 5)
        ):
            raise ValueError("unsupported refinement latent layout")
        checked(grid, grid)
        with torch.inference_mode(False), torch.enable_grad():
            stats = torch.tensor(
                [config.latents_mean, config.latents_std], device=grid.device
            ).to(vae.dtype)
            if (
                stats.shape != (2, config.z_dim)
                or not torch.isfinite(stats).all()
                or not (stats[1] > 0).all()
            ):
                raise ValueError("invalid VAE normalization")
            mean, std = stats.view(2, 1, config.z_dim, 1, 1, 1)
            mask = region_mask(grid, inputs)
            # An inference tensor cannot be used as the leaf for autograd.
            start = grid.detach().to(torch.float32, copy=True)
            candidate = start
            for _ in range(iterations):
                leaf = candidate.detach().requires_grad_(True)
                z = pixel_shuffle(leaf.squeeze(2), 2).unsqueeze(2) if image else leaf
                z = z.to(vae.dtype) / std.reciprocal() + mean
                decoded = vae.decode(z, return_dict=False)[0]
                if decoded.ndim != 5 or decoded.shape[:3] != (1, 3, model.frames):
                    raise ValueError("expected decoded RGB in BCTHW layout")
                pixels = (decoded.float() + 1) / 2
                value = loss(pixels, region_mask(pixels, inputs))
                if (
                    not isinstance(value, torch.Tensor)
                    or value.ndim != 0
                    or not value.is_floating_point()
                    or not value.requires_grad
                    or not torch.isfinite(value)
                ):
                    raise ValueError("loss must be a finite differentiable scalar")
                (grad,) = torch.autograd.grad(value, leaf, allow_unused=True)
                if grad is None or not torch.isfinite(grad).all():
                    raise ValueError("missing or non-finite latent gradient")
                grad = grad.masked_fill(~mask, 0)
                direction = grad / grad.abs().amax().clamp_min(1e-12)
                candidate = leaf.detach() - direction * (max_delta / iterations)

            delta = (candidate - start).clamp(-max_delta, max_delta)
            result = (start + delta).to(grid.dtype)
            # Rounding to the scheduler dtype can otherwise exceed the budget.
            over = (result.float() - start).abs() > max_delta
            result = torch.where(over, torch.nextafter(result, grid), result)
            return checked(grid, torch.where(mask, result, grid))

    return hook
