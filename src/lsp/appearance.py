"""Masked, time-varying appearance changes at the H3 causal encoder stem."""

from functools import partial

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .scene import _pixel_stats


def _linear(rgb):
    return torch.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def _srgb(rgb):
    return torch.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * rgb ** (1 / 2.4) - 0.055)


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

    Supply the same PIL frames and encoder.conv_in as encode. Controls are constant
    or per frame. The mask is THW, exposure and light_ev are stops, light_position
    is normalized xy and the light's half-strength radius is in picture heights.
    """
    total = len(frames)
    if not 1 <= total <= 124 or not all(isinstance(f, Image.Image) for f in frames):
        raise ValueError("expected 1 to 124 PIL frames")
    w, h = frames[0].size
    if min(w, h) < 2 or any(f.size != (w, h) for f in frames):
        raise ValueError("expected matching frames at least two pixels wide and high")
    if stem.weight.shape[1:] != (3, 3, 3, 3) or stem.groups != 1:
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
    if reference is not None:
        if not isinstance(reference, Image.Image) or min(reference.size) == 0:
            raise ValueError("expected a reference image")
        pixels = torch.from_numpy(np.array(reference.convert("RGB")))
        tone = _linear(pixels.float() / 255).mean((0, 1)).view(1, 3, 1, 1)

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
        if not mask[span].any():
            return features
        device = features.device
        alpha = mask[span, None].to(device, torch.float32)
        rgb = np.stack([np.asarray(f.convert("RGB")) for f in frames[span]])
        base = _linear(
            torch.from_numpy(rgb).to(device, torch.float32).permute(0, 3, 1, 2) / 255
        )
        adjusted = base
        if reference is not None:
            mass = alpha.sum((2, 3), keepdim=True).clamp_min(1e-12)
            mean = (base * alpha).sum((2, 3), keepdim=True) / mass
            adjusted = base + (tone.to(device) - mean) * mix[span].to(device)
        luma = (
            adjusted * base.new_tensor([0.2126, 0.7152, 0.0722]).view(1, 3, 1, 1)
        ).sum(1, keepdim=True)
        adjusted = adjusted + (sat[span].to(device) - 1) * (adjusted - luma)
        stops = ev[span].to(device)
        if light[span].any():
            x, y = position[span].to(device).split(1, dim=1)
            dx = (torch.arange(w, device=device) + 0.5 - x * w) / h
            dy = (torch.arange(h, device=device)[:, None] + 0.5 - y * h) / h
            stops = stops + light[span].to(device) / (
                1 + (dx.square() + dy.square()) / radius[span].to(device).square()
            )
        adjusted = (adjusted * gain[span].to(device) * stops.exp2()).clamp(0, 1)
        # H3's channel means and stem bias cancel in the difference. Keep the spatial halo.
        delta = ((_srgb(adjusted) - _srgb(base)) * alpha).transpose(0, 1).unsqueeze(0)
        _, std = _pixel_stats(delta)
        delta = (delta / std).to(features.dtype)
        reflect = getattr(stem, "spatial_padding_mode", None) == "reflect"
        if reflect:
            delta = F.pad(delta, (1, 1, 1, 1, 0, 0), mode="reflect")
        kernel = stem.weight[:, :, 2 - delay : 3 - delay]
        return features + F.conv3d(delta, kernel, padding=0 if reflect else (0, 1, 1))

    return tuple(partial(edit, delay=delay) for delay in range(3))
