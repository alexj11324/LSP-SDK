"""Local scene snapshots and aligned reuse of clean latent frames."""

from copy import deepcopy

import torch
from torch.nn.functional import interpolate

from .contracts import Capability, Inputs, Program
from .ops import _regions, checked
from .scene import Sample


class SceneMemory:
    """Named positions whose sample and facts travel together during swaps."""

    def __init__(self):
        self._slots = {}

    def save(self, name: str, sample: Sample, **facts):
        if (
            not isinstance(name, str)
            or not name.strip()
            or not isinstance(sample, Sample)
        ):
            raise ValueError("expected a named sample")
        self._slots[name] = deepcopy((sample, facts))

    def recall(self, name: str) -> tuple[Sample, dict]:
        """Return a private copy so edits cannot change the saved scene."""
        return deepcopy(self._slots[name])

    def swap(self, a: str, b: str):
        slots = self._slots
        slots[a], slots[b] = slots[b], slots[a]


def reuse_span(
    sample: Sample,
    capability: Capability,
    *,
    source: Inputs,
    source_frame: int,
    target_frame: int,
    length: int = 1,
    strength: float = 1.0,
):
    """Align a clean patch sequence with the runtime's target on its final step."""
    frames = sample.grid.shape[2]
    if (
        capability.model != sample.model
        or not isinstance(capability.program, Program)
        or capability.program.stop != capability.steps
    ):
        raise ValueError(
            "reuse needs a matching model and an interval ending at the final step"
        )
    if (
        any(type(i) is not int for i in (source_frame, target_frame, length))
        or length < 1
        or not 0 <= source_frame <= frames - length
        or not 0 <= target_frame <= frames - length
        or type(strength) not in (int, float)
        or not 0 < strength <= 1
        or (frames == 1 and source.path)
    ):
        raise ValueError("invalid reuse span, strength or source path")
    origins = [region for region, _ in _regions(sample.grid, source)]

    def insert(x, step, sigma, inputs):
        if step != capability.steps - 1:
            return x
        if sigma != 0:
            raise ValueError("reuse requires a clean final step")
        if frames == 1 and inputs.path:
            raise ValueError("paths require a video model")
        clean = checked(x, sample.grid.to(x))
        targets = [region for region, _ in _regions(x, inputs)]
        result = x.clone()
        for i in range(length):
            patch = clean[origins[source_frame + i]]
            dst = targets[target_frame + i]
            if patch.shape != x[dst].shape:
                patch = interpolate(
                    patch, size=x[dst].shape[-2:], mode="bilinear", align_corners=False
                )
            result[dst] = torch.lerp(x[dst], patch, strength)
        return checked(x, result)

    return insert
