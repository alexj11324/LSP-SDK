"""Trusted local decoder feedback for the pinned image and video adapters."""

import math
from collections.abc import Callable, Mapping, Sequence
from copy import copy
from dataclasses import dataclass, field
from functools import partial

import torch
from torch.nn import functional as F
from torch.nn.functional import pixel_shuffle
from torch.utils.checkpoint import checkpoint

from .contracts import MODELS, Model
from .ops import checked, frame_end, region_mask
from .scene import Sample, _pixel_stats


def _is_h3_frames(frames: int) -> bool:
    return type(frames) is int and 124 <= frames <= 345 and (frames - 5) % 17 == 0


def _h3_video_latents(frames: int) -> int:
    return ((frames - 5) // 17) * 5 + 2


def _is_h3_model(model: Model) -> bool:
    base = MODELS["minimax-h3"]
    return (
        isinstance(model, Model)
        and model.id == base.id
        and model.revision == base.revision
        and model.adapter == base.adapter
        and model.layout == base.layout
        and model.scheduler == base.scheduler
        and model.license == base.license
        and model.hook == base.hook
        and _is_h3_frames(model.frames)
    )


def _is_supported_model(model: Model) -> bool:
    return model in (MODELS["qwen-image"], MODELS["wan"]) or _is_h3_model(model)


def _ensure_vae_onloaded(vae, *, backward: bool = False):
    ensure = getattr(vae, "_lsp_ensure_onloaded", None)
    if callable(ensure):
        if backward:
            try:
                ensure(backward=True)
            except TypeError:
                ensure()
        else:
            ensure()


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
    _ensure_vae_onloaded(vae, backward=True)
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
    if not _is_supported_model(model):
        raise ValueError("unsupported model for decoder refinement")
    image = model == MODELS["qwen-image"]
    h3 = _is_h3_model(model)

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
        _ensure_vae_onloaded(vae, backward=True)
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
    if not _is_h3_model(sample.model) or sample.grid.dtype not in (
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

    _ensure_vae_onloaded(vae, backward=True)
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


@torch.inference_mode(False)
def refine_region(
    vae, sample, reference_frames, mask, *, editable=None, iterations=2, max_delta=0.04
):
    """Fit selected RGB8 pixels anywhere in a shot, keeping only a strict improvement.

    The THW pixel mask selects the objective. An explicit THW latent mask replaces
    its default H3 projection as the write boundary.
    """
    import numpy as np

    from .camera import subject_mask

    _limits(iterations, max_delta)
    if not _is_h3_model(sample.model) or sample.grid.dtype not in (
        torch.float32,
        torch.float16,
        torch.bfloat16,
    ):
        raise ValueError("expected a MiniMax H3 sample")
    shape = (sample.model.frames, *sample.size[::-1])
    mask = torch.as_tensor(mask, device="cpu")
    if mask.dtype != torch.bool or mask.shape != shape or not mask.any():
        raise ValueError("expected nonempty boolean THW pixel mask")
    if editable is None:
        editable = subject_mask(mask.float())
    editable = torch.as_tensor(editable)
    if (
        editable.dtype != torch.bool
        or editable.shape != sample.grid.shape[2:]
        or not editable.any()
    ):
        raise ValueError("expected nonempty boolean THW latent editable mask")
    rgb = np.asarray(reference_frames)
    if rgb.dtype != np.uint8 or rgb.shape != (*shape, 3):
        raise ValueError("expected matching full RGB8 reference frames")
    if (
        vae.config.clip_length != 17
        or vae.config.token_drop != 3
        or vae.temporal_compression_ratio != 4
        or vae.spatial_compression_ratio != 16
        or vae.tokens_chunk_size != 5
        or vae.token_overlap != 2
        or vae.frame_overlap != 5
    ):
        raise ValueError("unsupported H3 temporal or spatial layout")

    _ensure_vae_onloaded(vae, backward=True)
    vae = _checkpoint_h3(vae.eval().requires_grad_(False))
    mean, std = _latent_stats(vae, 24, vae.device)
    pixel_mean, pixel_std = _pixel_stats(mean)
    original = sample.grid.to(device=vae.device, copy=True)
    active = editable.to(vae.device)
    frames = mask.flatten(1).any(1)
    count = 3 * int(torch.count_nonzero(mask))
    # Each 7-token decode advances by five tokens. The last owns the remaining
    # five frames. Include the previous clip for its native cross-fade.
    num_chunks = (sample.model.frames - 5) // 17
    spans = []
    for i in range(num_chunks):
        start = i * 17
        stop = start + 17 if i < num_chunks - 1 else len(mask)
        if not frames[start:stop].any():
            continue
        overlap = i > 0 and bool(frames[start : start + 5].any())
        tokens = slice((i - 1 if overlap else i) * 5, i * 5 + 7)
        selected = mask[start:stop].clone()  # Autograd must save a non-inference index.
        target = torch.from_numpy(rgb[start:stop][selected.numpy()])
        spans.append((tokens, 17 if overlap else 0, selected, target))

    def evaluate(candidate, grad):
        error = 0.0
        for tokens, offset, selected, target in spans:
            leaf = (
                candidate[:, :, tokens]
                .float()
                .detach()
                .requires_grad_(grad is not None)
            )
            decoded = vae.decode(leaf * std + mean, return_dict=False)[0]
            if decoded.shape != (1, 3, offset + 22, *shape[1:]):
                raise ValueError("invalid decoded H3 region")
            window = decoded[0, :, offset : offset + len(selected)]
            values = window.permute(1, 2, 3, 0)[selected.to(vae.device)]
            if not torch.isfinite(values).all():
                raise ValueError("non-finite H3 feedback pixels")
            pixels = (values * pixel_std.flatten() + pixel_mean.flatten()).clamp(
                0, 1
            ) * 255
            target = target.to(vae.device, dtype=torch.float32)
            error += (
                (pixels.detach().round() - target)
                .square()
                .sum(dtype=torch.float64)
                .item()
            )
            if grad is not None:
                (update,) = torch.autograd.grad(
                    (pixels - target).square().sum() / count, leaf
                )
                grad[:, :, tokens] += update
            del decoded, window, values, pixels
        return error / count / 255**2

    candidate = best = original
    for step in range(iterations + 1):
        with torch.set_grad_enabled(step < iterations):
            grad = (
                torch.zeros_like(original, dtype=torch.float32)
                if step < iterations
                else None
            )
            score = evaluate(candidate, grad)
            if step == 0:
                before = best_score = score
            elif score < best_score:
                best, best_score = candidate, score
            if grad is None or score == 0:
                break
            if not torch.isfinite(grad).all():
                raise ValueError("non-finite H3 region gradient")
            selected = grad[:, :, active]
            rms = selected.square().mean().sqrt()
            if not rms:
                break
            direction = (selected / rms.clamp_min(1e-12)).clamp(-1, 1)
            candidate = candidate.clone()
            candidate[:, :, active] = _bounded(
                candidate[:, :, active].float() - direction * (max_delta / iterations),
                original[:, :, active],
                max_delta,
            )
    result = Sample(sample.model, best) if best_score < before else sample
    return result, {
        "frames": int(frames.sum()),
        "iterations": step,
        "before_mse": before,
        "after_mse": best_score,
        "max_abs_delta": (best.float() - original.float()).abs().max().item(),
        "applied": best_score < before,
    }


def _loss_inputs(decoded, reference, mask=None):
    if (
        not isinstance(decoded, torch.Tensor)
        or not isinstance(reference, torch.Tensor)
        or decoded.ndim != 5
        or decoded.shape[1] != 3
        or decoded.shape != reference.shape
        or not decoded.numel()
        or not decoded.is_floating_point()
        or not reference.is_floating_point()
    ):
        raise ValueError("expected matching non-empty BCTHW floating RGB tensors")
    d = decoded.float()
    r = reference.to(device=decoded.device, dtype=torch.float32)
    if not torch.isfinite(d).all() or not torch.isfinite(r).all():
        raise ValueError("expected finite RGB tensors in [0, 1]")
    if (
        d.amin() < -1e-4
        or d.amax() > 1 + 1e-4
        or r.amin() < -1e-4
        or r.amax() > 1 + 1e-4
    ):
        raise ValueError("expected RGB tensors in [0, 1]")
    if mask is None:
        w = torch.ones(
            (d.shape[0], 1, *d.shape[2:]), device=d.device, dtype=torch.float32
        )
        return d, r, w
    m = torch.as_tensor(mask, device=d.device)
    if m.ndim == 3 and m.shape == d.shape[2:]:
        m = m[None, None].expand(d.shape[0], 1, -1, -1, -1)
    elif (
        m.ndim == 5
        and m.shape[1:] == (1, *d.shape[2:])
        and m.shape[0] in (1, d.shape[0])
    ):
        m = m.expand(d.shape[0], 1, -1, -1, -1)
    else:
        raise ValueError("expected a THW or B1THW pixel mask matching decoded frames")
    if m.dtype == torch.bool or (
        m.is_floating_point()
        and torch.isfinite(m).all()
        and m.amin() >= 0
        and m.amax() <= 1
    ):
        w = m.float()
    else:
        raise ValueError("expected a boolean mask or float weights in [0, 1]")
    if w.sum() <= 0:
        raise ValueError("expected nonempty pixel mask")
    return d, r, w


def detail_loss(decoded, reference, mask=None):
    """Masked per-pixel RGB reconstruction MSE on BCTHW tensors in [0, 1]."""
    d, r, w = _loss_inputs(decoded, reference, mask)
    return ((d - r).square() * w).sum() / (3 * w.sum())


def motion_loss(decoded, reference, mask=None):
    """Masked frame-to-frame temporal difference MSE on BCTHW tensors in [0, 1]."""
    d, r, w = _loss_inputs(decoded, reference, mask)
    if d.shape[2] < 2:
        return (d * 0).sum()
    wt = w[:, :, 1:] * w[:, :, :-1]
    denom = wt.sum()
    if denom <= 0:
        return (d * 0).sum()
    dt_d = d[:, :, 1:] - d[:, :, :-1]
    dt_r = r[:, :, 1:] - r[:, :, :-1]
    return ((dt_d - dt_r).square() * wt).sum() / (3 * denom)


def edge_loss(decoded, reference, mask=None):
    """Masked spatial gradient (dy, dx) MSE on BCTHW tensors in [0, 1]."""
    d, r, w = _loss_inputs(decoded, reference, mask)
    total_err = (d * 0).sum()
    total_w = d.new_tensor(0.0)
    if d.shape[3] >= 2:
        wy = w[..., 1:, :] * w[..., :-1, :]
        sy = wy.sum()
        if sy > 0:
            dy_d = d[..., 1:, :] - d[..., :-1, :]
            dy_r = r[..., 1:, :] - r[..., :-1, :]
            total_err = total_err + ((dy_d - dy_r).square() * wy).sum()
            total_w = total_w + sy
    if d.shape[4] >= 2:
        wx = w[..., :, 1:] * w[..., :, :-1]
        sx = wx.sum()
        if sx > 0:
            dx_d = d[..., :, 1:] - d[..., :, :-1]
            dx_r = r[..., :, 1:] - r[..., :, :-1]
            total_err = total_err + ((dx_d - dx_r).square() * wx).sum()
            total_w = total_w + sx
    if total_w <= 0:
        return (d * 0).sum()
    return total_err / (3 * total_w)


def color_loss(decoded, reference, mask=None):
    """Masked opponent chrominance and channel-mean MSE on BCTHW tensors in [0, 1]."""
    d, r, w = _loss_inputs(decoded, reference, mask)
    chroma_d = d - d.mean(dim=1, keepdim=True)
    chroma_r = r - r.mean(dim=1, keepdim=True)
    denom = w.sum()
    chroma_mse = ((chroma_d - chroma_r).square() * w).sum() / (3 * denom)
    batch_w = w.sum(dim=(2, 3, 4)).clamp_min(1e-12)
    mean_d = (d * w).sum(dim=(2, 3, 4)) / batch_w
    mean_r = (r * w).sum(dim=(2, 3, 4)) / batch_w
    mean_mse = (mean_d - mean_r).square().mean()
    return 0.5 * (chroma_mse + mean_mse)


_LOSS_TERMS = {
    "detail": detail_loss,
    "motion": motion_loss,
    "edge": edge_loss,
    "color": color_loss,
}
_VALID_STAGE_WEIGHTS = frozenset((*_LOSS_TERMS, "delta_l2"))


@dataclass
class RefineStage:
    """One Adam decoder-refinement stage with composable masked objectives."""

    name: str
    steps: int = 8
    lr: float = 0.02
    max_delta: float = 0.04
    mask: torch.Tensor | None = None
    editable: torch.Tensor | None = None
    weights: dict[str, float] = field(default_factory=lambda: {"detail": 1.0})
    loss_fn: Callable | None = None

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("stage name must be a non-empty string")
        if type(self.steps) is not int or not 1 <= self.steps <= 64:
            raise ValueError("stage steps must be an integer from 1 to 64")
        if (
            type(self.lr) not in (int, float)
            or not math.isfinite(self.lr)
            or self.lr <= 0
        ):
            raise ValueError("stage lr must be a positive finite number")
        if (
            type(self.max_delta) not in (int, float)
            or not math.isfinite(self.max_delta)
            or not 0 < self.max_delta <= 1
        ):
            raise ValueError("stage max_delta must be in (0, 1]")
        if not isinstance(self.weights, Mapping):
            raise TypeError("stage weights must be a mapping")
        clean = {}
        for key, value in self.weights.items():
            if key not in _VALID_STAGE_WEIGHTS:
                raise ValueError(f"unsupported stage loss term: {key!r}")
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"invalid weight for {key!r}")
            clean[key] = float(value)
        self.weights = clean
        if self.loss_fn is not None and not callable(self.loss_fn):
            raise TypeError("stage loss_fn must be callable")
        if self.loss_fn is None and not any(v > 0 for v in self.weights.values()):
            raise ValueError(
                "stage requires at least one positive loss weight or a custom loss_fn"
            )


def _reference_tensor(reference_frames, expected_frames):
    import numpy as np

    if isinstance(reference_frames, torch.Tensor):
        t = reference_frames.detach()
        if t.ndim == 5 and t.shape[:3] == (1, 3, expected_frames):
            ref = t.float() / 255.0 if t.dtype == torch.uint8 else t.float()
        elif t.ndim == 4 and t.shape[0] == expected_frames and t.shape[-1] == 3:
            ref = (t.float() / 255.0 if t.dtype == torch.uint8 else t.float()).permute(
                3, 0, 1, 2
            )[None]
        else:
            raise ValueError("expected matching reference frames")
    else:
        arr = np.asarray(reference_frames)
        if arr.ndim != 4 or arr.shape[0] != expected_frames or arr.shape[-1] != 3:
            raise ValueError("expected matching reference frames")
        if arr.dtype == np.uint8:
            ref = (
                torch.from_numpy(np.ascontiguousarray(arr))
                .float()
                .permute(3, 0, 1, 2)[None]
                / 255.0
            )
        elif np.issubdtype(arr.dtype, np.floating):
            ref = (
                torch.from_numpy(np.ascontiguousarray(arr))
                .float()
                .permute(3, 0, 1, 2)[None]
            )
        else:
            raise ValueError("expected uint8 or floating RGB reference frames")
    if (
        not ref.numel()
        or not torch.isfinite(ref).all()
        or ref.amin() < 0
        or ref.amax() > 1
    ):
        raise ValueError("expected finite reference RGB frames in [0, 1]")
    return ref.cpu()


def _project_pixel_mask_to_latent(mask_thw, model, latent_shape):
    from .camera import subject_mask

    t_z, h_z, w_z = latent_shape
    active = mask_thw > 0 if mask_thw.is_floating_point() else mask_thw.bool()
    t, h, w = active.shape
    if _is_h3_model(model) and (t, h, w) == (model.frames, h_z * 16, w_z * 16):
        return subject_mask(active.to(device="cpu", dtype=torch.float32))
    active_cpu = active.to(device="cpu")
    if t == t_z:
        t_mask = active_cpu
    elif (_is_h3_frames(t) and t_z == _h3_video_latents(t)) or (t, t_z) == (17, 5):
        ends = [frame_end(i) for i in range(t_z)]
        t_mask = torch.stack(
            [active_cpu[a + 1 : b + 1].any(0) for a, b in zip([-1] + ends, ends)]
        )
    else:
        t_mask = (
            F.adaptive_max_pool3d(active_cpu[None, None].float(), (t_z, h, w))[0, 0] > 0
        )
    if (h, w) == (h_z, w_z):
        return t_mask
    if h % h_z == 0 and w % w_z == 0:
        return F.max_pool2d(t_mask.float(), (h // h_z, w // w_z)) > 0
    return F.adaptive_max_pool2d(t_mask.float(), (h_z, w_z)) > 0


def _compute_stage_loss(pixels, reference, mask_5d, eff_delta, active, stage):
    total = None
    for name, weight in stage.weights.items():
        if weight <= 0:
            continue
        if name == "delta_l2":
            term = eff_delta[:, :, active].square().mean()
        else:
            term = _LOSS_TERMS[name](pixels, reference, mask_5d)
        weighted = term * weight
        total = weighted if total is None else total + weighted
    if stage.loss_fn is not None:
        custom = stage.loss_fn(pixels, reference, mask_5d)
        if (
            not isinstance(custom, torch.Tensor)
            or custom.ndim != 0
            or not custom.is_floating_point()
            or not torch.isfinite(custom)
        ):
            raise ValueError("custom loss_fn must return a finite scalar tensor")
        total = custom if total is None else total + custom
    return total


@torch.inference_mode(False)
def refine_stages(vae, sample, reference_frames, stages, *, protect=None):
    """Run multi-stage Adam optimization on latents through a frozen checkpointed VAE.

    Each stage clamps updates to [-stage.max_delta, stage.max_delta], zeroes gradients
    and deltas outside editable cells and inside protected regions, keeps only strict
    improvements (keep_best), and chains accepted improvements into the next stage.
    """
    if not isinstance(vae, torch.nn.Module) or not callable(
        getattr(vae, "decode", None)
    ):
        raise TypeError("decoder refinement requires a VAE")
    if vae.training or any(p.requires_grad for p in vae.parameters()):
        raise ValueError("decoder refinement requires a frozen VAE in eval mode")
    if (
        not isinstance(sample, Sample)
        or not _is_supported_model(sample.model)
        or sample.grid.dtype not in (torch.float32, torch.float16, torch.bfloat16)
    ):
        raise ValueError("expected a supported sample with floating latents")
    if (
        not isinstance(stages, Sequence)
        or isinstance(stages, (str, bytes))
        or not stages
        or not all(isinstance(stage, RefineStage) for stage in stages)
    ):
        raise ValueError("expected a non-empty sequence of RefineStage")

    _ensure_vae_onloaded(vae, backward=True)
    model = sample.model
    image = model == MODELS["qwen-image"]
    h3 = _is_h3_model(model)
    config = getattr(vae, "config", None)
    z_dim = getattr(config, "latent_channels" if h3 else "z_dim", None)
    vae_params = tuple(vae.parameters())
    vae_dtype = getattr(vae, "dtype", None)
    if vae_dtype is None:
        vae_dtype = vae_params[0].dtype if vae_params else torch.float32
    vae_device = getattr(vae, "device", None)
    if not isinstance(vae_device, torch.device):
        vae_device = vae_params[0].device if vae_params else sample.grid.device
    if (
        z_dim is None
        or not all(hasattr(config, key) for key in ("latents_mean", "latents_std"))
        or vae_dtype not in (torch.float32, torch.bfloat16, torch.float16)
    ):
        raise ValueError("unsupported VAE configuration")

    stats = torch.tensor(
        [config.latents_mean, config.latents_std],
        device=vae_device,
        dtype=vae_dtype,
    )
    if (
        stats.shape != (2, z_dim)
        or not torch.isfinite(stats).all()
        or not (stats[1] > 0).all()
    ):
        raise ValueError("invalid VAE normalization")
    mean, std = stats.view(2, 1, z_dim, 1, 1, 1)
    if h3:
        pixel_mean, pixel_std = _pixel_stats(mean.float())

    if h3 and callable(getattr(vae, "_decode_clip", None)) and hasattr(vae, "decoder"):
        decode_vae = _checkpoint_h3(vae)
        use_external_checkpoint = False
    else:
        decode_vae = vae
        use_external_checkpoint = True

    reference = _reference_tensor(reference_frames, model.frames).to(device=vae_device)
    ref_thw = reference.shape[2:]
    latent_thw = sample.grid.shape[2:]

    if protect is None:
        protect_latent = torch.zeros(latent_thw, device=vae_device, dtype=torch.bool)
    else:
        p = torch.as_tensor(protect)
        if p.dtype != torch.bool or p.ndim != 3:
            raise ValueError("expected a boolean THW protect mask")
        if p.shape == latent_thw:
            protect_latent = p.to(device=vae_device, copy=True)
        elif p.shape == ref_thw:
            protect_latent = _project_pixel_mask_to_latent(p, model, latent_thw).to(
                device=vae_device
            )
        else:
            raise ValueError("protect mask must match latent or reference THW shape")

    prepared = []
    for stage in stages:
        if stage.mask is None:
            mask_5d = torch.ones((1, 1, *ref_thw), device=vae_device, dtype=torch.bool)
            stage_mask_thw = None
        else:
            m = torch.as_tensor(stage.mask)
            if m.ndim != 3 or m.shape != ref_thw:
                raise ValueError(
                    f"stage {stage.name!r}: expected THW pixel mask matching reference"
                )
            if m.dtype == torch.bool:
                if not m.any():
                    raise ValueError(f"stage {stage.name!r}: empty pixel mask")
                mask_5d = m[None, None].to(device=vae_device, copy=True)
                stage_mask_thw = m
            elif (
                m.is_floating_point()
                and torch.isfinite(m).all()
                and m.amin() >= 0
                and m.amax() <= 1
                and m.sum() > 0
            ):
                mask_5d = m[None, None].to(
                    device=vae_device, dtype=torch.float32, copy=True
                )
                stage_mask_thw = m
            else:
                raise ValueError(
                    f"stage {stage.name!r}: expected boolean or [0, 1] pixel mask"
                )
        if stage.editable is None:
            if stage_mask_thw is None:
                editable = torch.ones(latent_thw, device=vae_device, dtype=torch.bool)
            else:
                editable = _project_pixel_mask_to_latent(
                    stage_mask_thw, model, latent_thw
                ).to(device=vae_device)
        else:
            e = torch.as_tensor(stage.editable)
            if e.dtype != torch.bool or e.shape != latent_thw or not e.any():
                raise ValueError(
                    f"stage {stage.name!r}: expected nonempty boolean THW latent editable mask"
                )
            editable = e.to(device=vae_device, copy=True)
        prepared.append((stage, mask_5d, editable))

    def _decode_pixels(z_f32):
        z_in = pixel_shuffle(z_f32.squeeze(2), 2).unsqueeze(2) if image else z_f32
        z_in = (
            z_in.to(vae_dtype) * std + mean
            if h3
            else z_in.to(vae_dtype) / std.reciprocal() + mean
        )
        if use_external_checkpoint and torch.is_grad_enabled() and z_in.requires_grad:
            decoded = checkpoint(
                lambda t: decode_vae.decode(t, return_dict=False)[0],
                z_in,
                use_reentrant=False,
            )
        else:
            decoded = decode_vae.decode(z_in, return_dict=False)[0]
        if decoded.shape != reference.shape or not torch.isfinite(decoded).all():
            raise ValueError("invalid decoded RGB frames during refinement")
        if h3:
            return (decoded.float() * pixel_std + pixel_mean).clamp(0, 1)
        return ((decoded.float() + 1) / 2).clamp(0, 1)

    original = sample.grid.detach().to(device=vae_device, copy=True)
    current = original.clone()
    stage_reports = []
    any_applied = False

    with torch.enable_grad():
        for stage, mask_5d, editable in prepared:
            active = editable & ~protect_latent
            editable_cells = int(active.count_nonzero().item())
            if editable_cells == 0:
                stage_reports.append(
                    {
                        "name": stage.name,
                        "steps": stage.steps,
                        "lr": float(stage.lr),
                        "max_delta": float(stage.max_delta),
                        "weights": dict(stage.weights),
                        "before_loss": None,
                        "after_loss": None,
                        "best_step": 0,
                        "loss_curve": [],
                        "editable_cells": 0,
                        "changed_cells": 0,
                        "max_abs_delta": 0.0,
                        "applied": False,
                        "reason": "protected_cells",
                    }
                )
                continue

            active_5d = active[None, None]
            base = current.detach().clone()
            base_f32 = base.float()
            delta = torch.zeros_like(base_f32, requires_grad=True)
            optimizer = torch.optim.Adam([delta], lr=stage.lr)

            loss_curve = []
            before_loss = 0.0
            best_loss = 0.0
            best_delta = torch.zeros_like(base_f32)
            best_step = 0

            for step in range(stage.steps + 1):
                training_step = step < stage.steps
                with torch.set_grad_enabled(training_step):
                    if training_step:
                        optimizer.zero_grad(set_to_none=True)
                    eff_delta = delta * active_5d.float()
                    pixels = _decode_pixels(base_f32 + eff_delta)
                    loss = _compute_stage_loss(
                        pixels, reference, mask_5d, eff_delta, active, stage
                    )
                    if (
                        not isinstance(loss, torch.Tensor)
                        or loss.ndim != 0
                        or not loss.is_floating_point()
                        or not torch.isfinite(loss)
                        or (training_step and not loss.requires_grad)
                    ):
                        raise ValueError(
                            "stage loss must be a finite differentiable scalar"
                        )
                    value = float(loss.detach().item())
                    loss_curve.append(value)
                    if step == 0:
                        before_loss = best_loss = value
                        best_delta = eff_delta.detach().clone()
                        best_step = 0
                    elif value < best_loss:
                        best_loss = value
                        best_delta = eff_delta.detach().clone()
                        best_step = step
                    if not training_step:
                        break
                    loss.backward()
                    if delta.grad is None or not torch.isfinite(delta.grad).all():
                        raise ValueError("missing or non-finite latent gradient")
                    delta.grad.masked_fill_(~active_5d, 0.0)
                    optimizer.step()
                    with torch.no_grad():
                        delta.clamp_(-stage.max_delta, stage.max_delta)
                        delta.masked_fill_(~active_5d, 0.0)

            stage_applied = False
            if best_loss < before_loss:
                candidate = torch.where(
                    active_5d,
                    _bounded(base_f32 + best_delta, base, stage.max_delta),
                    base,
                )
                final_loss = best_loss
                if base.dtype != torch.float32:
                    with torch.no_grad():
                        q_delta = candidate.float() - base_f32
                        q_pixels = _decode_pixels(candidate.float())
                        final_loss = float(
                            _compute_stage_loss(
                                q_pixels, reference, mask_5d, q_delta, active, stage
                            ).item()
                        )
                if final_loss < before_loss:
                    current = candidate
                    best_loss = final_loss
                    stage_applied = True
                    any_applied = True

            if stage_applied:
                stage_diff = current.float() - base_f32
                changed_cells = int(
                    (stage_diff != 0).any(dim=(0, 1)).count_nonzero().item()
                )
                max_abs_delta = float(stage_diff.abs().max().item())
                reason = "improved"
            else:
                changed_cells = 0
                max_abs_delta = 0.0
                best_loss = before_loss
                best_step = 0
                reason = "no_improvement"

            stage_reports.append(
                {
                    "name": stage.name,
                    "steps": stage.steps,
                    "lr": float(stage.lr),
                    "max_delta": float(stage.max_delta),
                    "weights": dict(stage.weights),
                    "before_loss": before_loss,
                    "after_loss": best_loss,
                    "best_step": best_step,
                    "loss_curve": loss_curve,
                    "editable_cells": editable_cells,
                    "changed_cells": changed_cells,
                    "max_abs_delta": max_abs_delta,
                    "applied": stage_applied,
                    "reason": reason,
                }
            )

    total_diff = current.float() - original.float()
    total_changed_cells = int((total_diff != 0).any(dim=(0, 1)).count_nonzero().item())
    total_cells = int(latent_thw[0] * latent_thw[1] * latent_thw[2])
    total_max_abs_delta = float(total_diff.abs().max().item())
    result = Sample(sample.model, current.cpu()) if any_applied else sample
    return result, {
        "applied": any_applied,
        "stages": stage_reports,
        "changed_cells": total_changed_cells,
        "total_cells": total_cells,
        "max_abs_delta": total_max_abs_delta,
    }
