"""Trusted local programs. A sample holds clean, normalized latents on CPU."""

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .contracts import Model
from .ops import checked, region_mask


def compose(*hooks):
    """Run edits in order on the same step, checking each boundary."""
    if not hooks or not all(callable(h) for h in hooks):
        raise ValueError("provide at least one callable")

    def program(grid, step, sigma, inputs):
        x = grid
        for hook in hooks:
            x = checked(grid, hook(x, step, sigma, inputs))
        return x

    return program


@dataclass(frozen=True)
class Sample:
    model: Model
    grid: torch.Tensor

    def __post_init__(self):
        x = self.grid
        expected = (1, 64, 1, 16, 24) if self.model.frames == 1 else (1, 16, 5, 32, 48)
        if x.shape != expected:
            raise ValueError("incompatible sample grid")
        object.__setattr__(self, "grid", checked(x, x).detach().to("cpu", copy=True))

    def reuse(self, source_frame, target_frame, *, strength=1.0):
        """Copy a saved patch at a clean step, including between generations."""
        if not 0 < strength <= 1 or any(
            type(i) is not int or not 0 <= i < self.grid.shape[2]
            for i in (source_frame, target_frame)
        ):
            raise ValueError("invalid latent frame or strength")

        def insert(x, step, sigma, inputs):
            if sigma != 0:
                raise ValueError("reuse requires the final, clean step")
            src = checked(x, self.grid.to(x))
            mask = region_mask(x, inputs)
            result = x.clone()
            result[:, :, target_frame] = torch.where(
                mask[:, :, target_frame],
                torch.lerp(x[:, :, target_frame], src[:, :, source_frame], strength),
                x[:, :, target_frame],
            )
            return result

        return insert

    def repair(self, capability, *, seed, reset=1.0, feather=1, frames=None):
        """Re-noise the selected region once and anchor the rest on every step."""
        p = capability.program
        if (
            capability.model != self.model
            or p.stop != capability.steps
            or p.start >= p.stop - 1
        ):
            raise ValueError(
                "repair needs a matching model and at least two steps ending at the final step"
            )
        first, last = (0, self.grid.shape[2]) if frames is None else frames
        if (
            type(first) is not int
            or type(last) is not int
            or not 0 <= first < last <= self.grid.shape[2]
            or type(seed) is not int
            or not 0 <= seed < 2**63
            or not 0 <= reset <= 1
            or type(feather) is not int
            or not 0 <= feather <= 8
            or 2 * feather + 1 > min(self.grid.shape[-2:])
        ):
            raise ValueError("invalid repair window, seed, strength or feather")
        noise = torch.randn(
            self.grid.shape, generator=torch.Generator().manual_seed(seed)
        )

        def anchor(x, step, sigma, inputs):
            if not p.start <= step < p.stop or not 0 <= sigma <= 1:
                raise ValueError("repair schedule mismatch")
            clean = checked(x, self.grid.to(x))
            source = torch.lerp(clean, noise.to(x), sigma)
            mask = region_mask(x, inputs)
            mask[:, :, :first] = False
            mask[:, :, last:] = False
            alpha = mask.float()
            if feather:
                alpha *= F.avg_pool3d(
                    alpha,
                    (1, 2 * feather + 1, 2 * feather + 1),
                    stride=1,
                    padding=(0, feather, feather),
                    count_include_pad=False,
                )
            if step == p.start:
                # Replace the initial patch with a seeded forward-flow sample.
                fresh = torch.randn(
                    x.shape,
                    device=x.device,
                    dtype=x.dtype,
                    generator=torch.Generator(device=x.device).manual_seed(
                        seed ^ 0x4C5350
                    ),
                )
                x = torch.lerp(source, torch.lerp(clean, fresh, sigma), reset)
            return checked(x, torch.lerp(source, x, alpha.to(x)))

        return anchor


@torch.no_grad()
def encode(vae, model, frames, *, edit_features=None):
    """Encode PIL frames. Optional hook receives early VAE features and frame offset."""
    if len(frames) != model.frames or any(f.size != (384, 256) for f in frames):
        raise ValueError("expected a full 384x256 sample")
    vae.eval().requires_grad_(False)
    from torchvision.transforms.functional import pil_to_tensor

    pixels = torch.stack(
        [pil_to_tensor(f.convert("RGB")) for f in frames], dim=1
    ).unsqueeze(0)
    pixels = pixels.to(device=vae.device, dtype=vae.dtype) / 127.5 - 1
    offset = 0

    def edit(module, args, features):
        nonlocal offset
        result = checked(features, edit_features(features.clone(), offset))
        offset += features.shape[2]
        return result

    handle = (
        vae.encoder.conv_in.register_forward_hook(edit)
        if edit_features is not None
        else None
    )
    try:
        z = vae.encode(pixels).latent_dist.mode()
    finally:
        if handle is not None:
            handle.remove()
    if edit_features is not None and offset != len(frames):
        raise RuntimeError("unsupported VAE chunking")
    mean = z.new_tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1)
    std = z.new_tensor(vae.config.latents_std).view(1, -1, 1, 1, 1)
    z = (z - mean) / std
    if model.frames == 1:
        z = F.pixel_unshuffle(z.squeeze(2), 2).unsqueeze(2)
    return Sample(model, z)


@torch.no_grad()
def decode(vae, sample):
    """Decode normalized source latents without loading a denoiser."""
    from torchvision.transforms.functional import to_pil_image

    z = sample.grid.to(device=vae.device, dtype=vae.dtype)
    if sample.model.frames == 1:
        z = F.pixel_shuffle(z.squeeze(2), 2).unsqueeze(2)
    mean = z.new_tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1)
    std = z.new_tensor(vae.config.latents_std).view(1, -1, 1, 1, 1)
    rgb = vae.eval().requires_grad_(False).decode(z * std + mean, return_dict=False)[0]
    if (
        rgb.shape != (1, 3, sample.model.frames, 256, 384)
        or not torch.isfinite(rgb).all()
    ):
        raise ValueError("invalid decoded media")
    return [
        to_pil_image(frame)
        for frame in ((rgb[0].float() + 1) / 2).clamp(0, 1).cpu().unbind(1)
    ]
