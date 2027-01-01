"""Local scene snapshots and aligned reuse of clean latent frames."""

import hashlib
import json
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

import torch
from pydantic import Field, JsonValue, field_validator
from torch.nn.functional import interpolate

from .contracts import MODELS, Capability, Contract, Inputs, Program, ShotProgram
from .ops import _regions, checked
from .scene import Sample


class _Slot(Contract):
    name: str = Field(pattern=r"\S")
    source: Inputs | None
    facts: dict[str, JsonValue]
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @field_validator("facts", mode="before")
    @classmethod
    def finite_json(cls, value):
        # JsonValue alone accepts nested NaN and infinity.
        return json.loads(json.dumps(value, allow_nan=False))


class _Manifest(Contract):
    format: Literal["lsp-scene-memory"]
    version: int = Field(ge=1, le=1)
    slots: list[_Slot] = Field(min_length=1)


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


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
        source = facts.get("source")
        if isinstance(source, Inputs) and (
            source.size != sample.size or (sample.model.frames == 1 and source.path)
        ):
            raise ValueError("source selection does not match the sample")
        self._slots[name] = deepcopy((sample, facts))

    @property
    def names(self):
        return tuple(self._slots)

    def dump(self, directory, *, names):
        """Write explicitly selected slots to a new directory, never following references."""
        root = Path(directory)
        if root.exists():
            raise FileExistsError(root)
        if isinstance(names, str):
            raise TypeError("pass a collection of slot names")
        names = tuple(names)
        if not names or len(set(names)) != len(names):
            raise ValueError("select distinct slots")
        slots = []
        with TemporaryDirectory(dir=root.parent) as scratch:
            for i, name in enumerate(names):
                sample, facts = self._slots[name]
                facts = facts.copy()
                source = (
                    facts.pop("source")
                    if isinstance(facts.get("source"), Inputs)
                    else None
                )
                path = Path(scratch) / f"{i}.safetensors"
                if sample.model not in MODELS.values():
                    raise ValueError("unsupported model")
                checked(sample.grid, sample.grid)
                sample.save(path)
                slots.append(
                    _Slot(name=name, source=source, facts=facts, sha256=_digest(path))
                )
            manifest = _Manifest(format="lsp-scene-memory", version=1, slots=slots)
            (Path(scratch) / "memory.json").write_text(
                manifest.model_dump_json(), encoding="utf-8"
            )
            Path(scratch).rename(root)

    @classmethod
    def load(cls, directory):
        """Restore a versioned snapshot on CPU. Names and facts are never filenames."""
        root = Path(directory)
        manifest = root / "memory.json"
        if manifest.is_symlink() or not manifest.is_file():
            raise ValueError("expected a memory manifest")
        data = _Manifest.model_validate_json(manifest.read_bytes())
        memory = cls()
        for i, slot in enumerate(data.slots):
            if slot.name in memory._slots or (
                slot.source is not None and "source" in slot.facts
            ):
                raise ValueError("duplicate slot or source")
            if {"self", "name", "sample"} & slot.facts.keys():
                raise ValueError("invalid fact name")
            path = root / f"{i}.safetensors"
            if path.is_symlink() or not path.is_file() or _digest(path) != slot.sha256:
                raise ValueError("missing or changed memory sample")
            sample = Sample.load(path)
            facts = slot.facts.copy()
            if slot.source is not None:
                facts["source"] = slot.source
            memory.save(slot.name, sample, **facts)
        return memory

    def reuse(
        self,
        name,
        capability,
        *,
        source_frame=0,
        target_frame=0,
        length=1,
        strength=1.0,
    ):
        """Bind a saved selection to a final-step hook for another shot."""
        sample, facts = self._slots[name]
        source = facts.get("source")
        if "source" not in facts or not isinstance(source, Inputs):
            raise ValueError("save a source Inputs selection before reuse")
        return reuse_span(
            sample,
            capability,
            source=source,
            source_frame=source_frame,
            target_frame=target_frame,
            length=length,
            strength=strength,
        )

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


def stitch_shots(first_frames, continuations):
    """Join H3 shots using (continue program, decoded frames) pairs in order."""
    count = MODELS["minimax-h3"].frames
    size = getattr(first_frames[0], "size", None) if len(first_frames) else None

    def check_shot(frames):
        if len(frames) != count:
            raise ValueError("expected one complete H3 shot")
        if isinstance(size, tuple) and any(
            getattr(frame, "size", None) != size for frame in frames
        ):
            raise ValueError("shot sizes must match")

    check_shot(first_frames)
    sequence = list(first_frames)
    incoming = 0
    for program, frames in continuations:
        if not isinstance(program, ShotProgram) or program.op != "continue":
            raise ValueError("expected a continuation program")
        program = ShotProgram.model_validate(program.model_dump())
        cut = program.after_frames or count
        check_shot(frames)
        if cut < incoming:
            raise ValueError("cut inside the preceding overlap")
        if cut < count:
            del sequence[cut - count :]
        sequence.extend(frames[program.overlap :])
        incoming = program.overlap
    return sequence
