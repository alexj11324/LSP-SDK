"""Masked, time-varying appearance changes at the H3 causal encoder stem."""

import math
from functools import partial

import torch
import torch.nn.functional as F
from PIL import Image

from .contracts import H3_MAX_FRAMES
from .ops import checked
from .scene import _pixel_stats

GRADE_STAGE = "vae.encoder.conv_in.causal_features"
_REC709_LUMA = (0.2126, 0.7152, 0.0722)


def _gaussian_kernel_1d(sigma: float) -> torch.Tensor:
    radius = max(1, math.ceil(3.0 * sigma))
    coords = torch.arange(-radius, radius + 1, dtype=torch.float64)
    kernel = torch.exp(-0.5 * (coords / float(sigma)).square())
    return (kernel / kernel.sum()).to(dtype=torch.float32)


def _gaussian_blur_2d(alpha: torch.Tensor, kernel_1d: torch.Tensor) -> torch.Tensor:
    """Apply a separable 2D Gaussian blur via 1D F.conv2d (never F.conv3d)."""
    radius = kernel_1d.numel() // 2
    kx = kernel_1d.view(1, 1, 1, -1)
    ky = kernel_1d.view(1, 1, -1, 1)
    blurred = F.conv2d(F.pad(alpha, (radius, radius, 0, 0), mode="replicate"), kx)
    blurred = F.conv2d(F.pad(blurred, (0, 0, radius, radius), mode="replicate"), ky)
    return blurred.clamp(0.0, 1.0)


def _inward_feather(alpha: torch.Tensor, kernel_1d: torch.Tensor) -> torch.Tensor:
    """Smoothly taper alpha strictly inward from mask edges with zero outward bleed."""
    a_max = alpha.amax(dim=(2, 3), keepdim=True).clamp_min(1e-12)
    b = _gaussian_blur_2d(alpha / a_max, kernel_1d).clamp(0.0, 1.0)
    b_max = b.amax(dim=(2, 3), keepdim=True)
    exponent = 1.0 + 2.0 * (b_max - 0.5).clamp(0.0, 0.5)
    return alpha * b.pow(exponent)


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
    feather=0.0,
    highlight_rolloff=False,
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
    if (
        type(feather) not in (int, float)
        or not math.isfinite(feather)
        or not 0.0 <= feather <= 64.0
    ):
        raise ValueError("feather must be a finite number in [0, 64]")
    feather_sigma = float(feather)
    feather_kernel = (
        _gaussian_kernel_1d(feather_sigma) if feather_sigma >= 1e-6 else None
    )
    if type(highlight_rolloff) is not bool:
        raise ValueError("highlight_rolloff must be a boolean")
    means = _reference_means(reference, stem) if reference is not None else None

    mean, std = _pixel_stats(stem.weight.detach().double().cpu())
    mean_vec = mean.reshape(3)
    std_vec = std.reshape(3)
    mean_over_std = mean_vec / std_vec

    # Build the exact 3x3 linear-RGB color operator M_t = diag(gain) @ (sat * I + (1 - sat) * 1 * l^T)
    # conjugated into ImageNet-normalized coordinates:
    #   A_t = diag(1/std) @ M_t @ diag(std),  b_t = (M_t @ mean - mean) / std
    # and project per causal tap via T_d = I + K_d @ ((A_t - I) kron I_9) @ K_d^+ + K_d.sum((2,3)) @ b_t.
    eye3 = torch.eye(3, dtype=torch.float64)
    luma = torch.tensor(_REC709_LUMA, dtype=torch.float64)
    gray_proj = torch.ones((3, 1), dtype=torch.float64) * luma[None, :]
    sat_v = sat[:, 0, 0, 0].double()
    gain_v = gain[:, :, 0, 0].double()
    sat_mat = (
        sat_v[:, None, None] * eye3[None]
        + (1.0 - sat_v[:, None, None]) * gray_proj[None]
    )
    color_mat = gain_v[:, :, None] * sat_mat
    norm_a = (1.0 / std_vec)[None, :, None] * color_mat * std_vec[None, None, :]
    delta_a = (norm_a - eye3[None]).float()
    norm_b = (color_mat @ mean_vec - mean_vec[None]) / std_vec[None]
    color_active = (sat[:, 0, 0, 0] != 1) | (gain[:, :, 0, 0] != 1).any(dim=1)

    kernels_flat = []
    kernels_pinv = []
    luma_projs = []
    color_offsets = []
    black_offsets = []
    luma_bias = float((luma * mean_vec).sum())
    for kernel in stem.weight.detach().double().cpu().unbind(2)[::-1]:
        c_out = kernel.shape[0]
        k_flat = kernel.reshape(c_out, 27)
        k_pinv = torch.linalg.pinv(k_flat, rcond=1e-6)
        k_sum = kernel.sum((2, 3))
        kernels_flat.append(k_flat.float())
        kernels_pinv.append(k_pinv.float())
        k_pinv_rgb_avg = k_pinv.reshape(3, 9, c_out).mean(dim=1)
        if c_out >= 27 and torch.allclose(k_pinv_rgb_avg @ k_sum, eye3, atol=1e-4):
            rgb_proj = k_pinv_rgb_avg
        else:
            rgb_proj = torch.linalg.pinv(k_sum, rcond=1e-6)
        luma_projs.append(((luma * std_vec) @ rgb_proj).float())
        color_offsets.append((norm_b @ k_sum.T).float().view(total, c_out, 1, 1))
        black_offsets.append((k_sum @ mean_over_std).float().view(1, c_out, 1, 1))

    neutral_color = not bool(color_active.any())
    neutral_stops = bool((ev == 0).all()) and bool((light == 0).all())
    neutral_scale = neutral_color and neutral_stops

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
        if feather_kernel is not None:
            alpha = _inward_feather(alpha, feather_kernel.to(device))
        base = features[0].transpose(0, 1).float()
        response = base
        if means is not None:
            mass = alpha.sum((2, 3), keepdim=True).clamp_min(1e-12)
            average = (base * alpha).sum((2, 3), keepdim=True) / mass
            response = base + (means[delay].to(device) - average) * mix[span].to(device)
        if neutral_scale:
            scaled = response
        else:
            colored = response
            span_color_active = color_active[span]
            if bool(span_color_active.any()):
                act_idx = span_color_active.nonzero(as_tuple=True)[0]
                r_act = response[act_idx]
                m = r_act.shape[0]
                k_pinv_dev = kernels_pinv[delay].to(device)
                k_dev = kernels_flat[delay].to(device)
                da_act = delta_a[span][act_idx].to(device)
                o_act = color_offsets[delay][span][act_idx].to(device)
                u_hat = torch.matmul(k_pinv_dev, r_act.reshape(m, channels, h * w))
                du = torch.bmm(da_act, u_hat.reshape(m, 3, 9 * h * w)).reshape(
                    m, 27, h * w
                )
                df = torch.matmul(k_dev, du).reshape(m, channels, h, w)
                colored = response.clone()
                colored[act_idx] = r_act + df + o_act
            if neutral_stops:
                scaled = colored
            else:
                stops = ev[span].to(device)
                if light[span].any():
                    x, y = position[span].to(device).split(1, dim=1)
                    dx = (torch.arange(w, device=device) + 0.5 - x * w) / h
                    dy = (torch.arange(h, device=device)[:, None] + 0.5 - y * h) / h
                    stops = stops + light[span].to(device) / (
                        1
                        + (dx.square() + dy.square()) / radius[span].to(device).square()
                    )
                zero = black_offsets[delay].to(device)
                factor = stops.exp2()
                if highlight_rolloff and bool((factor > 1.0).any()):
                    luma_proj_dev = luma_projs[delay].to(device)
                    luma_hat = (
                        (
                            torch.einsum("c,mchw->mhw", luma_proj_dev, colored)
                            + luma_bias
                        )
                        .clamp(0.0, 1.0)
                        .unsqueeze(1)
                    )
                    factor_eff = torch.where(
                        factor > 1.0,
                        factor / (1.0 + (factor - 1.0) * luma_hat),
                        factor,
                    )
                    scaled = colored * factor_eff + zero * (factor_eff - 1.0)
                else:
                    scaled = colored * factor + zero * (factor - 1.0)
        out = torch.lerp(base, scaled, alpha).to(features.dtype)
        return checked(features, out.transpose(0, 1).unsqueeze(0))

    return tuple(partial(edit, delay=delay) for delay in range(3))
