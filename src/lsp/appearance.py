"""Masked, time-varying appearance changes at the H3 causal encoder stem."""

from functools import partial

import torch
import torch.nn.functional as F
from PIL import Image

from .contracts import H3_MAX_FRAMES
from .ops import checked
from .scene import _pixel_stats

GRADE_STAGE = "vae.encoder.conv_in.causal_features"


def _reference_means(image, stem):
    """Encode the unmodified reference with the same normalization and spatial taps."""
    from torchvision.transforms.functional import pil_to_tensor

    if not isinstance(image, Image.Image) or image.mode != "RGB" or min(image.size) < 2:
        raise ValueError("expected an RGB reference at least two pixels wide and high")
    source = pil_to_tensor(image)[None, :, None].to(stem.weight)
    mean, std = _pixel_stats(source)
    source = (source / 255 - mean) / std
    padding = (0, 1, 1)
    if getattr(stem, "spatial_padding_mode", None) == "reflect":
        source = F.pad(source, (1, 1, 1, 1, 0, 0), mode="reflect")
        padding = 0
    return tuple(
        F.conv3d(source, kernel, padding=padding)
        .float()
        .mean((2, 3, 4))[:, :, None, None]
        for kernel in stem.weight.split(1, dim=2)[::-1]
    )


@torch.no_grad()
def grade(
    frames,
    stem,
    *,
    mask,
    exposure=0.0,
    saturation=1.0,
    rgb_gain=(1.0, 1.0, 1.0),
    light_position=(0.5, 0.5),
    light_radius=0.25,
    light_ev=0.0,
    reference=None,
    reference_mix=1.0,
):
    """Return three source-time editors for encode(..., separate_time=True).

    Source frames supply only dimensions and timing. All controls act on the
    incoming bias-free convolution responses, without a guarantee of RGB color.
    """
    total = len(frames)
    if not 1 <= total <= H3_MAX_FRAMES or not all(
        isinstance(f, Image.Image) for f in frames
    ):
        raise ValueError(f"expected 1 to {H3_MAX_FRAMES} PIL frames")
    w, h = frames[0].size
    if min(w, h) < 2 or any(f.size != (w, h) for f in frames):
        raise ValueError("expected matching frames at least two pixels wide and high")
    if (
        stem.weight.shape[1:] != (3, 3, 3, 3)
        or stem.groups != 1
        or stem.stride != (1, 1, 1)
        or stem.dilation != (1, 1, 1)
    ):
        raise ValueError("expected a 3x3x3 RGB stem")
    mask = torch.as_tensor(mask, device="cpu").detach()
    if (
        mask.shape != (total, h, w)
        or mask.is_complex()
        or not (mask.amin() >= 0 and mask.amax() <= 1)
    ):
        raise ValueError("expected a THW mask in [0, 1]")

    def control(value, low, high, channels=1):
        x = torch.as_tensor(value, device="cpu").detach()
        shape = () if channels == 1 else (channels,)
        if (
            x.shape not in (shape, (total, *shape))
            or x.is_complex()
            or x.dtype == torch.bool
        ):
            raise ValueError("expected a constant or one value per frame")
        if not (x.amin() >= low and x.amax() <= high):
            raise ValueError(f"expected values in [{low}, {high}]")
        return x.float().expand(total, *shape).reshape(total, channels, 1, 1)

    ev = control(exposure, -16, 16)
    sat = control(saturation, 0, 8)
    gain = control(rgb_gain, 0, 16, 3)
    position = control(light_position, 0, 1, 2)
    radius = control(light_radius, 1e-6, 16)
    light = control(light_ev, -16, 16)
    mix = control(reference_mix, 0, 1)
    if reference is None and not (mix == 1).all():
        raise ValueError("reference_mix requires a reference")
    means = _reference_means(reference, stem) if reference is not None else None

    mean, std = _pixel_stats(stem.weight.detach().float().cpu())
    mean_over_std = (mean / std).reshape(3)

    # Weight each output channel by its filter energy in the input and opponent axes,
    # and precompute each tap's response to mean/std so multiplicative controls act in
    # black-anchored linear RGB coordinates: K * (p / std) = K * u + K * (mean / std).
    scales = []
    black_offsets = []
    for kernel in stem.weight.detach().float().cpu().unbind(2)[::-1]:
        energy = kernel.square().sum((2, 3))
        total_energy = energy.sum(1, keepdim=True).clamp_min(1e-20)
        sensitivity = energy / total_energy
        opponent = (kernel - kernel.mean(1, keepdim=True)).square().sum((1, 2, 3))
        fraction = (opponent / total_energy[:, 0]).clamp(0, 1)
        color = 1 + (gain[:, :, 0, 0] - 1) @ sensitivity.T
        scales.append(
            color[:, :, None, None] * (1 + (sat - 1) * fraction[None, :, None, None])
        )
        black_offsets.append((kernel.sum((2, 3)) @ mean_over_std).view(1, -1, 1, 1))

    neutral_scale = (
        bool((ev == 0).all())
        and bool((light == 0).all())
        and bool((sat == 1).all())
        and bool((gain == 1).all())
    )

    @torch.no_grad()
    def edit(features, offset, *, delay):
        batch, channels, count, height, width = features.shape
        if (
            (batch, channels, height, width) != (1, stem.out_channels, h, w)
            or type(offset) is not int
            or offset < 0
            or not 1 <= count <= total - offset
        ):
            raise ValueError("expected an aligned H3 feature chunk")
        span = slice(offset, offset + count)
        if not mask[span].any() or (means is None and neutral_scale):
            return features
        device = features.device
        alpha = mask[span, None].to(device, torch.float32)
        base = features[0].transpose(0, 1).float()
        response = base
        if means is not None:
            mass = alpha.sum((2, 3), keepdim=True).clamp_min(1e-12)
            average = (base * alpha).sum((2, 3), keepdim=True) / mass
            response = base + (means[delay].to(device) - average) * mix[span].to(device)
        if neutral_scale:
            scaled = response
        else:
            stops = ev[span].to(device)
            if light[span].any():
                x, y = position[span].to(device).split(1, dim=1)
                dx = (torch.arange(w, device=device) + 0.5 - x * w) / h
                dy = (torch.arange(h, device=device)[:, None] + 0.5 - y * h) / h
                stops = stops + light[span].to(device) / (
                    1 + (dx.square() + dy.square()) / radius[span].to(device).square()
                )
            zero = black_offsets[delay].to(device)
            factor = scales[delay][span].to(device) * stops.exp2()
            scaled = response * factor + zero * (factor - 1.0)
        out = torch.lerp(base, scaled, alpha).to(features.dtype)
        return checked(features, out.transpose(0, 1).unsqueeze(0))

    return tuple(partial(edit, delay=delay) for delay in range(3))
