"""Trusted local post-step latent capture and edits for Runtime.execute."""

import hashlib
import os
from pathlib import Path
from typing import Literal

import torch
from pydantic import Field
from safetensors.torch import load, save

from .contracts import Contract, Program, Request
from .ops import checked
from .scene import _clean_anchor, compose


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


def reinject(path, *, request: Request, expected_digest: str):
    """Build a hook for a fresh run, replacing only the matching post-step grid."""
    data = Path(path).read_bytes()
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
