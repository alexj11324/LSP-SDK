"""Trusted local post-step latent capture and edits for Runtime.execute."""

import hashlib
import os
import stat
from typing import Literal

import torch
from pydantic import Field
from safetensors.torch import load, save

from .contracts import MODELS, Contract, Program, Request
from .ops import align_drift, checked
from .regions import hole_release, normalize_holes
from .scene import Sample, _clean_anchor, compose


class _State(Contract):
    schema_id: Literal["lsp.latent/v1"]
    request: Request
    step: int
    sigma: float = Field(ge=0, le=1)


def _window(request, start, stop):
    program = request.capability.program
    if not isinstance(program, Program):
        raise TypeError("shot programs do not accept custom post-step hooks")
    if (
        type(start) is not int
        or type(stop) is not int
        or not program.start <= start < stop <= program.stop
    ):
        raise ValueError("window must be inside the active post-step interval")
    return program


def _grid(request, grid):
    if not isinstance(grid, torch.Tensor) or grid.shape != request.latent_shape:
        raise ValueError("expected the request's BCTHW grid")
    return checked(grid, grid)


class Capture:
    """A one-run, read-only hook. Save after the run succeeds."""

    def __init__(self, request: Request, *, step: int):
        _window(request, step, step + 1)
        self._request = request
        self._step = step
        self._data = None

    def __call__(self, grid, step, sigma, inputs):
        if step != self._step:
            return grid
        if self._data is not None:
            raise RuntimeError("create a fresh capture for each run")
        if inputs != self._request.inputs:
            raise ValueError("capture inputs differ from the request")
        state = _State(
            schema_id="lsp.latent/v1", request=self._request, step=step, sigma=sigma
        )
        # Keep the contract and grid in one immutable snapshot, independent of later edits.
        self._data = save(
            {
                "contract": torch.frombuffer(
                    bytearray(state.model_dump_json(), "utf8"), dtype=torch.uint8
                ),
                "grid": _grid(self._request, grid).detach().cpu().contiguous(),
            }
        )
        return grid

    def save(self, path) -> str:
        """Write once without overwriting an existing file. Return the trusted SHA-256."""
        if self._data is None:
            raise RuntimeError("target step has not been captured")
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(self._data)
        return hashlib.sha256(self._data).hexdigest()


def _read_regular_bytes(path) -> bytes:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("expected a regular latent checkpoint file")
        with os.fdopen(fd, "rb") as stream:
            fd = -1
            return stream.read()
    finally:
        if fd >= 0:
            os.close(fd)


def reinject(path, *, request: Request, expected_digest: str):
    """Build a hook for a fresh run, replacing only the matching post-step grid."""
    data = _read_regular_bytes(path)
    if hashlib.sha256(data).hexdigest() != expected_digest:
        raise ValueError("untrusted latent checkpoint")
    # Deserialize exactly the verified bytes, even if the file is later replaced.
    tensors = load(data)
    if tensors.keys() != {"grid", "contract"}:
        raise ValueError("expected a latent checkpoint")
    contract = tensors["contract"]
    if contract.dtype != torch.uint8 or contract.ndim != 1:
        raise ValueError("invalid latent contract")
    state = _State.model_validate_json(bytes(contract.tolist()))
    if state.request != request:
        raise ValueError("latent checkpoint belongs to another request")
    _window(request, state.step, state.step + 1)
    saved = _grid(request, tensors["grid"])

    def restore(grid, step, sigma, inputs):
        if step != state.step:
            return grid
        if inputs != request.inputs or sigma != state.sigma:
            raise ValueError("latent inputs or sigma differ from the capture")
        return checked(grid, saved.to(device=grid.device, copy=True))

    return restore


def schedule(request: Request, *windows):
    """Compose ordered (start, stop, hook) windows with exclusive stop steps."""

    def during(start, stop, hook):
        program = _window(request, start, stop)
        if not callable(hook):
            raise TypeError("expected a callable post-step hook")
        if _clean_anchor(hook) is not None:
            if (start, stop) != (program.start, program.stop):
                raise ValueError("a clean anchor must span the full active interval")
            return hook

        def run(grid, step, sigma, inputs):
            return hook(grid, step, sigma, inputs) if start <= step < stop else grid

        return run

    return compose(*(during(*window) for window in windows))


def scheduled_guide(
    source,
    schedule,
    *,
    seed: int,
    reduce: Literal["max", "mean"] = "max",
    timestep_bins: int | None = None,
    align_drift: bool = False,
    align_mask: torch.Tensor | None = None,
    align_mode: Literal["mean_std", "mean"] = "mean_std",
    align_strength: float = 1.0,
    align_per_frame: bool = False,
):
    """Build a Runtime-compatible continuous g(t, h, w) schedule hook for MiniMax-H3."""
    from .h3 import SchedulePlan

    plan = SchedulePlan(
        source=source,
        schedule=schedule,
        seed=seed,
        reduce=reduce,
        timestep_bins=timestep_bins,
        align_drift=align_drift,
        align_mask=align_mask,
        align_mode=align_mode,
        align_strength=align_strength,
        align_per_frame=align_per_frame,
    )
    return plan.as_hook()


def _is_h3_model(model):
    base = MODELS["minimax-h3"]
    return (
        model.id == base.id
        and model.revision == base.revision
        and model.adapter == base.adapter
        and model.layout == base.layout
        and model.scheduler == base.scheduler
        and model.license == base.license
        and model.hook == base.hook
        and type(model.frames) is int
        and 124 <= model.frames <= 345
        and (model.frames - 5) % 17 == 0
    )


def complete_holes(
    source,
    holes,
    *,
    seed: int,
    feather: int = 0,
    strength: float = 1.0,
    spatial_mask: torch.Tensor | None = None,
    continuous: bool = True,
    clean: bool = True,
    align_drift: bool = False,
    align_mask: torch.Tensor | None = None,
    align_mode: Literal["mean_std", "mean"] = "mean_std",
    align_strength: float = 1.0,
    align_per_frame: bool = False,
    timestep_bins: int | None = None,
    reduce: Literal["max", "mean"] = "max",
):
    """Build a bidirectional latent-time hole completion hook for one or more interior spans.

    Keeps the leading prefix, any interior anchors between holes, and the trailing
    suffix strictly locked to `source` while resampling only the requested hole spans.
    """
    if not isinstance(source, Sample):
        raise TypeError("source must be a Sample")
    if type(continuous) is not bool or type(clean) is not bool:
        raise TypeError("continuous and clean must be booleans")
    frames, h, w = source.grid.shape[2:]
    spans = normalize_holes(frames, holes)
    release = hole_release(
        frames, spans, shape=(h, w), feather=feather, strength=strength
    )
    if spatial_mask is not None:
        if (
            not isinstance(spatial_mask, torch.Tensor)
            or spatial_mask.dtype != torch.bool
        ):
            raise ValueError("spatial_mask must be a boolean tensor")
        if spatial_mask.shape == (h, w):
            mask_3d = spatial_mask[None].expand(frames, h, w)
        elif spatial_mask.shape == (frames, h, w):
            mask_3d = spatial_mask
        else:
            raise ValueError(
                f"spatial_mask must have shape {(h, w)} or {(frames, h, w)}"
            )
        release = release.masked_fill(~mask_3d.to(release.device), 0.0)
        if not (release > 0).any():
            raise ValueError(
                "spatial_mask leaves no editable latent cells inside holes"
            )

    if clean:
        if not _is_h3_model(source.model):
            raise ValueError("clean hole completion requires MiniMax H3")
        if continuous:
            hook = scheduled_guide(
                source,
                release,
                seed=seed,
                reduce=reduce,
                timestep_bins=timestep_bins,
                align_drift=align_drift,
                align_mask=align_mask,
                align_mode=align_mode,
                align_strength=align_strength,
                align_per_frame=align_per_frame,
            )
        else:
            if align_drift or align_mask is not None or timestep_bins is not None:
                raise ValueError(
                    "align_drift and timestep_bins require continuous=True"
                )
            hook = source.guide(release, seed=seed, clean=True)
            hook.release = release.clone()
    else:
        if align_drift or align_mask is not None or timestep_bins is not None:
            raise ValueError(
                "align_drift and timestep_bins require clean=True and continuous=True"
            )
        hook = source.guide(release, seed=seed, clean=False)
        hook.release = release.clone()

    hook.holes = spans
    return hook


def _axis_slice(spec, limit, name):
    if spec is None:
        return slice(0, limit)
    if isinstance(spec, slice):
        if spec.step not in (None, 1):
            raise ValueError(f"strided {name} slices are not supported")
        start = 0 if spec.start is None else spec.start
        stop = limit if spec.stop is None else spec.stop
    elif isinstance(spec, (tuple, list)) and len(spec) == 2:
        start, stop = spec
    else:
        raise ValueError(f"invalid {name} slice specification")
    if type(start) is not int or type(stop) is not int:
        raise ValueError(f"{name} slice bounds must be integers")
    if not 0 <= start < stop <= limit:
        raise ValueError(
            f"{name} slice ({start}, {stop}) out of bounds for size {limit}"
        )
    return slice(start, stop)


def _normalize_splice_spans(spans, t_len, h_len, w_len):
    if isinstance(spans, slice) or (
        isinstance(spans, tuple)
        and (
            (len(spans) == 2 and all(isinstance(x, int) for x in spans))
            or (len(spans) == 6 and all(isinstance(x, int) for x in spans))
            or (
                len(spans) == 3
                and any(isinstance(x, slice) or x is None for x in spans)
            )
        )
    ):
        raw_spans = [spans]
    elif isinstance(spans, (list, tuple)) and spans:
        raw_spans = list(spans)
    else:
        raise ValueError("expected a non-empty latent span or sequence of spans")

    resolved = []
    for item in raw_spans:
        if isinstance(item, slice):
            ts = _axis_slice(item, t_len, "time")
            ys = slice(0, h_len)
            xs = slice(0, w_len)
        elif isinstance(item, (tuple, list)):
            if len(item) == 2 and all(isinstance(x, int) for x in item):
                ts = _axis_slice(item, t_len, "time")
                ys = slice(0, h_len)
                xs = slice(0, w_len)
            elif len(item) == 6 and all(isinstance(x, int) for x in item):
                ts = _axis_slice((item[0], item[1]), t_len, "time")
                ys = _axis_slice((item[2], item[3]), h_len, "height")
                xs = _axis_slice((item[4], item[5]), w_len, "width")
            elif len(item) == 3:
                ts = _axis_slice(item[0], t_len, "time")
                ys = _axis_slice(item[1], h_len, "height")
                xs = _axis_slice(item[2], w_len, "width")
            else:
                raise ValueError("unsupported latent splice span")
        else:
            raise TypeError("unsupported latent splice span")
        resolved.append((ts, ys, xs))
    return resolved


def splice_latents(base, patch, spans):
    """Copy only the selected latent time/space slices from `patch` onto a clone of `base`.

    Accepts either two 5D BCTHW tensors or two `Sample` objects for the same model.
    Enforces exact shape, dtype, device, and finiteness via `ops.checked`, and never
    mutates `base` or `patch` in place.
    """
    is_sample = isinstance(base, Sample) or isinstance(patch, Sample)
    if is_sample:
        if not (isinstance(base, Sample) and isinstance(patch, Sample)):
            raise TypeError("base and patch must both be Sample or both be Tensor")
        if base.model != patch.model:
            raise ValueError("base and patch samples belong to different models")
        base_grid, patch_grid = base.grid, patch.grid
    else:
        if not isinstance(base, torch.Tensor) or base.ndim != 5:
            raise ValueError("expected 5D BCTHW latent tensors")
        base_grid, patch_grid = base, patch

    checked(base_grid, base_grid)
    checked(base_grid, patch_grid)
    _, _, t_len, h_len, w_len = base_grid.shape
    resolved = _normalize_splice_spans(spans, t_len, h_len, w_len)
    out = base_grid.clone()
    for ts, ys, xs in resolved:
        out[:, :, ts, ys, xs] = patch_grid[:, :, ts, ys, xs]
    checked(base_grid, out)
    return Sample(base.model, out) if is_sample else out


__all__ = [
    "Capture",
    "align_drift",
    "complete_holes",
    "hole_release",
    "reinject",
    "schedule",
    "scheduled_guide",
    "splice_latents",
]
