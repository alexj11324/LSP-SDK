"""Trusted local decoder feedback for the pinned image and video adapters."""

from copy import copy
from functools import partial

import torch
from torch.nn.functional import pixel_shuffle
from torch.utils.checkpoint import checkpoint

from .contracts import MODELS
from .ops import checked, region_mask
from .scene import Sample, _pixel_stats


def red_loss(pixels, mask):
    """Mean squared error to red within the selected RGB region, in [0, 1]."""
    target = pixels.new_tensor([1, 0, 0]).view(1, 3, 1, 1, 1)
    return ((pixels - target).square() * mask).sum() / (3 * mask.sum())


def _checkpoint_h3(vae):
    if (
        getattr(vae.config, "latent_channels", None) != 24
        or any(p.dtype != torch.float32 for p in vae.parameters())
        or not callable(getattr(vae, "_decode_clip", None))
        or not hasattr(vae, "decoder")
    ):
        raise ValueError("unsupported H3 VAE configuration")
    # Share frozen weights but keep checkpointing local to this decode. Diffusers
    # still owns spatial tiling, temporal overlap and the final cross-fades.
    local = copy(vae)
    decoder = copy(vae.decoder)
    local._modules = dict(vae._modules, decoder=decoder)
    decoder.gradient_checkpointing = True
    decoder._gradient_checkpointing_func = partial(checkpoint, use_reentrant=False)
    local._decode_clip = partial(checkpoint, local._decode_clip, use_reentrant=False)
    return local


def _limits(iterations, max_delta):
    if type(iterations) is not int or not 1 <= iterations <= 8:
        raise ValueError("iterations must be an integer from 1 to 8")
    if type(max_delta) not in (int, float) or not 0 < max_delta <= 1:
        raise ValueError("max_delta must be in (0, 1]")


def _latent_stats(vae, channels, device):
    stats = torch.tensor(
        [vae.config.latents_mean, vae.config.latents_std],
        device=device,
        dtype=vae.dtype,
    )
    if (
        stats.shape != (2, channels)
        or not torch.isfinite(stats).all()
        or not (stats[1] > 0).all()
    ):
        raise ValueError("invalid VAE normalization")
    return stats.view(2, 1, channels, 1, 1, 1)


def _bounded(candidate, grid, max_delta):
    start = grid.float()
    delta = (candidate - start).clamp(-max_delta, max_delta)
    result = (start + delta).to(grid.dtype)
    # Rounding to the scheduler dtype can otherwise exceed the budget.
    over = (result.float() - start).abs() > max_delta
    return torch.where(over, torch.nextafter(result, grid), result)


def decoder_refine(runtime, loss, *, iterations=1, max_delta=0.05):
    """Build a Runtime.run hook minimizing loss(RGB, mask) on a frozen VAE."""
    if not callable(loss):
        raise TypeError("loss must be callable")
    _limits(iterations, max_delta)
    model = runtime.adapter.model
    if model not in (MODELS["qwen-image"], MODELS["wan"], MODELS["minimax-h3"]):
        raise ValueError("unsupported model for decoder refinement")
    image = model == MODELS["qwen-image"]
    h3 = model == MODELS["minimax-h3"]

    def hook(grid, step, sigma, inputs):
        vae = getattr(runtime.adapter.load(), "vae", None)
        if not isinstance(vae, torch.nn.Module) or not callable(
            getattr(vae, "decode", None)
        ):
            raise TypeError("decoder refinement requires a VAE")
        if vae.training or any(p.requires_grad for p in vae.parameters()):
            raise ValueError("decoder refinement requires a frozen VAE in eval mode")
        config = getattr(vae, "config", None)
        z_dim = getattr(config, "latent_channels" if h3 else "z_dim", None)
        if (
            z_dim is None
            or not all(hasattr(config, key) for key in ("latents_mean", "latents_std"))
            or getattr(vae, "dtype", None)
            not in (torch.float32, torch.bfloat16, torch.float16)
        ):
            raise ValueError("unsupported VAE configuration")
        if h3:
            layout = grid.shape == model.grid_shape(inputs.size)
        else:
            channels = z_dim * (4 if image else 1)
            layout = grid.shape[:3] == (1, channels, 1 if image else 5)
        if (
            grid.dtype not in (torch.float32, torch.bfloat16, torch.float16)
            or grid.ndim != 5
            or not layout
        ):
            raise ValueError("unsupported refinement latent layout")
        checked(grid, grid)
        with torch.inference_mode(False), torch.enable_grad():
            mean, std = _latent_stats(vae, z_dim, grid.device)
            if h3:
                vae = _checkpoint_h3(vae)
                pixel_mean, pixel_std = _pixel_stats(mean)
            mask = region_mask(grid, inputs)
            # An inference tensor cannot be used as the leaf for autograd.
            start = grid.detach().to(torch.float32, copy=True)
            candidate = start
            for _ in range(iterations):
                leaf = candidate.detach().requires_grad_(True)
                z = pixel_shuffle(leaf.squeeze(2), 2).unsqueeze(2) if image else leaf
                z = z * std + mean if h3 else z.to(vae.dtype) / std.reciprocal() + mean
                decoded = vae.decode(z, return_dict=False)[0]
                if decoded.ndim != 5 or decoded.shape[:3] != (1, 3, model.frames):
                    raise ValueError("expected decoded RGB in BCTHW layout")
                if h3:
                    pixels = (decoded.float() * pixel_std + pixel_mean).clamp(0, 1)
                else:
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

            result = _bounded(candidate, grid, max_delta)
            return checked(grid, torch.where(mask, result, grid))

    return hook


@torch.inference_mode(False)
def refine_return(
    vae, sample, reference_frames, *, frames=4, iterations=2, max_delta=0.04
):
    """Opt in for a shot returning to its reference framing. Fit the last H3 token.

    Score the final 1–4 frames as normalized MSE after RGB8 rounding. Attention
    inside the last decoder clip can also change earlier frames in that clip.
    """
    import numpy as np

    _limits(iterations, max_delta)
    if sample.model != MODELS["minimax-h3"] or sample.grid.dtype not in (
        torch.float32,
        torch.float16,
        torch.bfloat16,
    ):
        raise ValueError("expected a MiniMax H3 sample")
    if type(frames) is not int or not 1 <= frames <= 4:
        raise ValueError("the final H3 latent covers 1 to 4 requested frames")
    if len(reference_frames) not in (sample.model.frames, frames):
        raise ValueError("expected the full reference clip or its requested tail")
    rgb = np.asarray(reference_frames[-frames:])
    if rgb.dtype != np.uint8 or rgb.shape != (frames, *sample.size[::-1], 3):
        raise ValueError("expected matching RGB8 reference frames")
    if (
        vae.config.clip_length != 17
        or vae.config.token_drop != 3
        or vae.temporal_compression_ratio != 4
        or vae.spatial_compression_ratio != 16
    ):
        raise ValueError("unsupported H3 temporal or spatial layout")

    vae = _checkpoint_h3(vae.eval().requires_grad_(False))
    mean, std = _latent_stats(vae, 24, vae.device)
    pixel_mean, pixel_std = _pixel_stats(mean)
    target = torch.tensor(rgb, device=vae.device, dtype=torch.float32).permute(
        3, 0, 1, 2
    )[None]
    # H3 decodes five tokens plus two of overlap. The last four frames are
    # outside the cross-fade and exactly match the tail of the full decode.
    span = vae.tokens_chunk_size + vae.token_overlap
    clip = sample.grid[:, :, -span:].to(device=vae.device, copy=True)
    context = clip[:, :, :-1].float()
    original = clip[:, :, -1:]
    candidate = best = original
    for step in range(iterations + 1):
        with torch.set_grad_enabled(step < iterations):
            leaf = candidate.float().detach().requires_grad_(step < iterations)
            z = torch.cat((context, leaf), dim=2) * std + mean
            decoded = vae.decode(z, return_dict=False)[0][:, :, -frames:]
            if decoded.shape != target.shape or not torch.isfinite(decoded).all():
                raise ValueError("invalid decoded H3 tail")
            pixels = (decoded.float() * pixel_std + pixel_mean).clamp(0, 1) * 255
            score = (pixels.detach().round() - target).square().mean(
                dtype=torch.float64
            ).item() / 255**2
            if step == 0:
                before = best_score = score
            elif score < best_score:
                best, best_score = candidate, score
            if step == iterations or score == 0:
                break
            (grad,) = torch.autograd.grad((pixels - target).square().mean(), leaf)
            if not torch.isfinite(grad).all():
                raise ValueError("non-finite H3 return gradient")
            direction = (grad / grad.square().mean().sqrt().clamp_min(1e-12)).clamp(
                -1, 1
            )
            candidate = _bounded(
                leaf.detach() - direction * (max_delta / iterations),
                original,
                max_delta,
            )

    result = sample
    if best_score < before:
        grid = sample.grid.clone()
        grid[:, :, -1:] = best.cpu()
        result = Sample(sample.model, grid)
    return result, {
        "frames": frames,
        "iterations": step,
        "before_mse": before,
        "after_mse": best_score,
        "max_abs_delta": (best.float() - original.float()).abs().max().item(),
        "applied": best_score < before,
    }
