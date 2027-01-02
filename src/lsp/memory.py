"""Local scene snapshots and aligned reuse of clean latent frames."""

import hashlib
import hmac
import json
import math
import os
import stat
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from math import isclose
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

import torch
from pydantic import Field, JsonValue, field_validator
from torch.nn.functional import adaptive_avg_pool2d, interpolate

from .contracts import MODELS, Capability, Contract, Inputs, Model, Program, ShotProgram
from .ops import _regions, checked, frame_end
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


def _expected_grid_shape(model: Model, size: tuple[int, int]) -> tuple[int, ...]:
    if _is_h3_model(model):
        if size not in ((384, 256), (1344, 768)):
            raise ValueError("unsupported model resolution")
        width, height = size
        return (1, 24, _h3_video_latents(model.frames), height // 16, width // 16)
    return model.grid_shape(size)


def _read_regular_bytes(path) -> bytes:
    """Open a regular file once without following symlinks and read its raw bytes."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        raise ValueError(f"expected a regular file: {path}") from exc
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError(f"expected a regular file: {path}")
        with os.fdopen(fd, "rb") as stream:
            fd = -1
            return stream.read()
    finally:
        if fd >= 0:
            os.close(fd)


def _parse_safetensors_header(raw: bytes, label: str) -> dict:
    if len(raw) < 8:
        raise ValueError(f"invalid {label} file")
    header_len = int.from_bytes(raw[:8], "little")
    if header_len <= 0 or 8 + header_len > len(raw):
        raise ValueError(f"invalid {label} header")
    try:
        header = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"corrupted {label} metadata") from exc
    if type(header) is not dict:
        raise ValueError(f"invalid {label} header")
    return header


def _load_sample_bytes(raw: bytes) -> Sample:
    from safetensors.torch import load as load_tensors

    header = _parse_safetensors_header(raw, "memory sample")
    metadata = header.get("__metadata__")
    model_raw = metadata.get("model", "") if type(metadata) is dict else ""
    if type(model_raw) is not str:
        raise ValueError("unsupported sample format or model")
    model = Model.model_validate_json(model_raw)
    tensors = load_tensors(raw)
    if not _is_supported_model(model) or list(tensors.keys()) != ["grid"]:
        raise ValueError("unsupported sample format or model")
    grid = tensors["grid"]
    scale = 8 if model == MODELS["wan"] else 16
    if grid.ndim != 5 or tuple(grid.shape) != _expected_grid_shape(
        model, (grid.shape[4] * scale, grid.shape[3] * scale)
    ):
        raise ValueError("incompatible sample grid")
    return Sample(model, grid)


def _digest(path):
    return hashlib.sha256(_read_regular_bytes(path)).hexdigest()


@dataclass(frozen=True)
class SubjectView:
    """One trusted selection and its half-open, shot-local decoded frame spans."""

    selection: Inputs
    visible: tuple[tuple[int, int], ...]

    def _features(self, sample):
        if (
            not isinstance(self.selection, Inputs)
            or self.selection.size != sample.size
            or (sample.model.frames == 1 and self.selection.path)
            or self.selection.protect
            or self.selection.rigid_layers
            or self.selection.regions
            or not isinstance(self.visible, (tuple, list))
        ):
            raise ValueError("expected a selection and visibility for this sample")
        present = [False] * sample.model.frames
        stop = 0
        for span in self.visible:
            if (
                not isinstance(span, (tuple, list))
                or len(span) != 2
                or any(type(i) is not int for i in span)
                or not stop <= span[0] < span[1] <= len(present)
            ):
                raise ValueError("invalid visible frame interval")
            start, stop = span
            present[start:stop] = [True] * (stop - start)

        features = {}
        for i, (region, _) in enumerate(_regions(sample.grid, self.selection)):
            # A causal latent can include hidden frames even when its endpoint is visible.
            first = frame_end(i - 1) + 1 if i else 0
            if not all(present[first : frame_end(i) + 1]):
                continue
            patch = sample.grid[region].double()
            vector = adaptive_avg_pool2d(patch, (2, 2)).flatten()
            norm = vector.norm()
            if not torch.isfinite(norm):
                raise ValueError("non-finite subject features")
            if norm > 0:
                features[i] = vector / norm
        return features


@dataclass(frozen=True)
class IdentityMatch:
    """Ranked appearance evidence, with a reuse hook only for a clear match."""

    scores: tuple[tuple[str, float], ...]
    reason: Literal["no_evidence", "low_similarity", "ambiguous"] | None = None
    candidate: str | None = None
    source_frame: int | None = None
    target_frame: int | None = None
    target: Inputs | None = None
    _sample: Sample | None = field(default=None, repr=False, compare=False)
    _source: Inputs | None = field(default=None, repr=False)

    def reuse(self, capability, *, strength=1.0):
        """Bind the best visible pair to a local, final-step latent transfer."""
        if self.candidate is None:
            raise ValueError(f"identity match rejected: {self.reason}")
        insert = reuse_span(
            self._sample,
            capability,
            source=self._source,
            source_frame=self.source_frame,
            target_frame=self.target_frame,
            strength=strength,
        )

        def apply(x, step, sigma, inputs):
            if inputs != self.target:
                raise ValueError("reuse requires the matched target inputs")
            return insert(x, step, sigma, inputs)

        return apply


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

    def remember(self, name: str, sample: Sample, view: SubjectView, **facts):
        """Save an explicitly trusted subject, its clean latent evidence and state."""
        if (
            not isinstance(sample, Sample)
            or not _is_supported_model(sample.model)
            or not isinstance(view, SubjectView)
            or not view._features(sample)
        ):
            raise ValueError(
                "expected visible subject evidence from a supported sample"
            )
        self.save(
            name, sample, source=view.selection, subject_visible=view.visible, **facts
        )

    def match(
        self,
        name: str,
        sample: Sample,
        candidates: Mapping[str, SubjectView],
        *,
        min_similarity=0.85,
        min_margin=0.05,
    ) -> IdentityMatch:
        """Compare selected latent patches across shots, abstaining on weak evidence."""
        saved, facts = self._slots[name]
        if (
            not isinstance(sample, Sample)
            or sample.model != saved.model
            or sample.size != saved.size
            or not _is_supported_model(saved.model)
        ):
            raise ValueError("expected matching supported samples")
        if (
            type(min_similarity) not in (int, float)
            or not 0 < min_similarity <= 1
            or type(min_margin) not in (int, float)
            or not 0 < min_margin <= 2
            or not isinstance(candidates, Mapping)
        ):
            raise ValueError(
                "expected candidate mapping and positive similarity thresholds"
            )
        view = SubjectView(facts.get("source"), facts.get("subject_visible"))
        references = view._features(saved)
        if not references:
            raise ValueError("missing visible subject evidence")
        basis = torch.stack(tuple(references.values()))
        ranking = []
        for key, candidate in candidates.items():
            if (
                not isinstance(key, str)
                or not key.strip()
                or not isinstance(candidate, SubjectView)
            ):
                raise ValueError("expected named subject views")
            features = candidate._features(sample)
            if not features:
                continue
            # Score every observed target window against its nearest trusted view.
            similarities = (torch.stack(tuple(features.values())) @ basis.T).clamp(
                -1, 1
            )
            values, indices = similarities.max(dim=1)
            best = int(values.argmax())
            ranking.append(
                (
                    key,
                    float(values.mean()),
                    tuple(references)[indices[best]],
                    tuple(features)[best],
                )
            )

        ranking.sort(key=lambda item: (-item[1], item[0]))
        scores = tuple((key, score) for key, score, *_ in ranking)
        if not ranking:
            return IdentityMatch(scores, reason="no_evidence")
        key, score, source_frame, target_frame = ranking[0]
        if score < min_similarity and not isclose(score, min_similarity):
            return IdentityMatch(scores, reason="low_similarity")
        if len(scores) > 1:
            margin = score - scores[1][1]
            if margin < min_margin and not isclose(margin, min_margin):
                return IdentityMatch(scores, reason="ambiguous")
        return IdentityMatch(
            scores,
            candidate=key,
            source_frame=source_frame,
            target_frame=target_frame,
            target=candidates[key].selection,
            _sample=saved,
            _source=view.selection,
        )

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
                if not _is_supported_model(sample.model):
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
        try:
            raw_manifest = _read_regular_bytes(manifest)
        except ValueError as exc:
            raise ValueError("expected a memory manifest") from exc
        data = _Manifest.model_validate_json(raw_manifest)
        memory = cls()
        for i, slot in enumerate(data.slots):
            if slot.name in memory._slots or (
                slot.source is not None and "source" in slot.facts
            ):
                raise ValueError("duplicate slot or source")
            if {"self", "name", "sample"} & slot.facts.keys():
                raise ValueError("invalid fact name")
            path = root / f"{i}.safetensors"
            try:
                raw = _read_regular_bytes(path)
            except ValueError as exc:
                raise ValueError("missing or changed memory sample") from exc
            if not hmac.compare_digest(hashlib.sha256(raw).hexdigest(), slot.sha256):
                raise ValueError("missing or changed memory sample")
            sample = _load_sample_bytes(raw)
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
    size = getattr(first_frames[0], "size", None) if len(first_frames) else None

    def check_shot(frames):
        if not _is_h3_frames(len(frames)):
            raise ValueError("expected one complete H3 shot")
        if isinstance(size, tuple) and any(
            getattr(frame, "size", None) != size for frame in frames
        ):
            raise ValueError("shot sizes must match")

    check_shot(first_frames)
    sequence = list(first_frames)
    prev_count = len(first_frames)
    incoming = 0
    for program, frames in continuations:
        if not isinstance(program, ShotProgram) or program.op != "continue":
            raise ValueError("expected a continuation program")
        program = ShotProgram.model_validate(program.model_dump())
        cut = program.after_frames or prev_count
        check_shot(frames)
        if cut > prev_count:
            raise ValueError("cut exceeds preceding shot")
        if cut < incoming:
            raise ValueError("cut inside the preceding overlap")
        if program.overlap > len(frames):
            raise ValueError("overlap exceeds continuation shot")
        if cut < prev_count:
            del sequence[cut - prev_count :]
        sequence.extend(frames[program.overlap :])
        incoming = program.overlap
        prev_count = len(frames)
    return sequence


class _DeltaMeta(Contract):
    schema_id: Literal["lsp.latent-delta/v1"]
    model: Model
    source_frames: tuple[int, int]
    threshold: float = Field(ge=0)
    note: str
    changed_cells: int = Field(ge=0)
    total_cells: int = Field(ge=1)
    max_abs_delta: float = Field(ge=0)


def _latent_bool_mask(mask, sample: Sample, name: str) -> torch.Tensor:
    m = torch.as_tensor(mask)
    if m.ndim == 5 and m.shape[:2] == (1, 1):
        m = m[0, 0]
    if m.dtype != torch.bool or m.ndim != 3:
        raise ValueError(f"expected a boolean THW {name} mask")
    if m.shape == sample.grid.shape[2:]:
        return m.to(device="cpu", copy=True)
    if _is_h3_model(sample.model) and m.shape == (
        sample.model.frames,
        *sample.size[::-1],
    ):
        from .camera import subject_mask

        return subject_mask(m.to(device="cpu", dtype=torch.float32))
    raise ValueError(f"{name} mask does not match sample grid or H3 pixel shape")


@dataclass(frozen=True)
class LatentDelta:
    """Sparse latent difference between two matching samples, portable without pickle."""

    model: Model
    delta: torch.Tensor
    source_frames: tuple[int, int]
    threshold: float = 0.0
    note: str = ""
    changed_cells: int = field(init=False)
    total_cells: int = field(init=False)
    changed_fraction: float = field(init=False)
    max_abs_delta: float = field(init=False)

    def __post_init__(self):
        if not _is_supported_model(self.model):
            raise ValueError("unsupported model for latent delta")
        if (
            not isinstance(self.delta, torch.Tensor)
            or self.delta.ndim != 5
            or not self.delta.is_floating_point()
        ):
            raise ValueError("expected a floating BCTHW delta tensor")
        scale = 8 if self.model == MODELS["wan"] else 16
        size = (self.delta.shape[-1] * scale, self.delta.shape[-2] * scale)
        if self.delta.shape != _expected_grid_shape(self.model, size):
            raise ValueError("incompatible latent delta grid shape")
        clean = (
            checked(self.delta, self.delta)
            .detach()
            .to(device="cpu", dtype=torch.float32, copy=True)
        )
        clean = torch.where(clean == 0, torch.zeros_like(clean), clean)
        if (
            not isinstance(self.source_frames, (tuple, list))
            or len(self.source_frames) != 2
            or any(type(i) is not int for i in self.source_frames)
        ):
            raise ValueError("source_frames must be a (start, stop) pair of ints")
        start, stop = int(self.source_frames[0]), int(self.source_frames[1])
        frames = clean.shape[2]
        if not 0 <= start < stop <= frames:
            raise ValueError("source_frames out of range for latent grid")
        if (start > 0 and (clean[:, :, :start] != 0).any()) or (
            stop < frames and (clean[:, :, stop:] != 0).any()
        ):
            raise ValueError("delta contains nonzero entries outside source_frames")
        if (
            type(self.threshold) not in (int, float)
            or not math.isfinite(self.threshold)
            or self.threshold < 0
        ):
            raise ValueError("threshold must be a finite non-negative number")
        if not isinstance(self.note, str):
            raise TypeError("note must be a string")

        changed_mask = (clean != 0).any(dim=(0, 1))
        changed_cells = int(changed_mask.count_nonzero().item())
        total_cells = int(clean.shape[2] * clean.shape[3] * clean.shape[4])
        max_abs = float(clean.abs().max().item())

        object.__setattr__(self, "delta", clean)
        object.__setattr__(self, "source_frames", (start, stop))
        object.__setattr__(self, "threshold", float(self.threshold))
        object.__setattr__(self, "changed_cells", changed_cells)
        object.__setattr__(self, "total_cells", total_cells)
        object.__setattr__(self, "changed_fraction", changed_cells / total_cells)
        object.__setattr__(self, "max_abs_delta", max_abs)

    @property
    def size(self):
        scale = 8 if self.model == MODELS["wan"] else 16
        return (self.delta.shape[-1] * scale, self.delta.shape[-2] * scale)

    def save(self, path) -> str:
        """Save sparse latent delta + JSON metadata atomically (O_EXCL 0o600), returning SHA-256."""
        from safetensors.torch import save as save_tensors

        dest = Path(path)
        meta = _DeltaMeta(
            schema_id="lsp.latent-delta/v1",
            model=self.model,
            source_frames=self.source_frames,
            threshold=self.threshold,
            note=self.note,
            changed_cells=self.changed_cells,
            total_cells=self.total_cells,
            max_abs_delta=self.max_abs_delta,
        )
        data = save_tensors(
            {"delta": self.delta.contiguous()},
            metadata={"meta": meta.model_dump_json()},
        )
        fd = os.open(dest, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
        return hashlib.sha256(data).hexdigest()

    @classmethod
    def load(cls, path, *, expected_digest: str | None = None) -> "LatentDelta":
        """Load a saved latent delta on CPU, optionally enforcing an exact SHA-256 digest."""
        from safetensors.torch import load as load_tensors

        source = Path(path)
        try:
            raw = _read_regular_bytes(source)
        except ValueError as exc:
            raise ValueError("expected a regular latent delta file") from exc
        digest = hashlib.sha256(raw).hexdigest()
        if expected_digest is not None and (
            not isinstance(expected_digest, str)
            or not hmac.compare_digest(digest, expected_digest)
        ):
            raise ValueError("untrusted or tampered latent delta")
        header = _parse_safetensors_header(raw, "latent delta")
        metadata = header.get("__metadata__")
        meta_raw = metadata.get("meta") if type(metadata) is dict else None
        if type(meta_raw) is not str:
            raise ValueError("missing latent delta metadata")
        meta = _DeltaMeta.model_validate_json(meta_raw)
        tensors = load_tensors(raw)
        if tensors.keys() != {"delta"} or tensors["delta"].dtype != torch.float32:
            raise ValueError("unsupported latent delta tensor payload")
        loaded = cls(
            model=meta.model,
            delta=tensors["delta"],
            source_frames=meta.source_frames,
            threshold=meta.threshold,
            note=meta.note,
        )
        if (
            loaded.changed_cells != meta.changed_cells
            or loaded.total_cells != meta.total_cells
            or not isclose(
                loaded.max_abs_delta, meta.max_abs_delta, rel_tol=1e-6, abs_tol=1e-7
            )
        ):
            raise ValueError("latent delta metadata does not match tensor")
        return loaded


def extract_delta(
    before: Sample,
    after: Sample,
    *,
    mask=None,
    frames=None,
    threshold: float = 0.0,
    note: str = "",
) -> LatentDelta:
    """Compute a sparse latent delta (after - before) restricted to optional mask/frames."""
    if not isinstance(before, Sample) or not isinstance(after, Sample):
        raise TypeError("expected Sample instances for before and after")
    if (
        before.model != after.model
        or not _is_supported_model(before.model)
        or before.grid.shape != after.grid.shape
    ):
        raise ValueError("before and after samples must match model and grid shape")
    if (
        type(threshold) not in (int, float)
        or not math.isfinite(threshold)
        or threshold < 0
    ):
        raise ValueError("threshold must be a finite non-negative number")
    if not isinstance(note, str):
        raise TypeError("note must be a string")

    total_frames = before.grid.shape[2]
    if frames is not None:
        if (
            not isinstance(frames, (tuple, list))
            or len(frames) != 2
            or any(type(i) is not int for i in frames)
            or not 0 <= frames[0] < frames[1] <= total_frames
        ):
            raise ValueError("frames must be a valid (start, stop) latent frame range")
        source_frames = (int(frames[0]), int(frames[1]))
    else:
        source_frames = (0, total_frames)

    diff = after.grid.float() - before.grid.float()
    checked(diff, diff)
    keep = torch.zeros(diff.shape[2:], dtype=torch.bool)
    keep[source_frames[0] : source_frames[1]] = True
    if mask is not None:
        keep &= _latent_bool_mask(mask, before, "delta")
    diff = diff.masked_fill(~keep[None, None], 0.0)
    if threshold > 0:
        diff = diff.masked_fill(diff.abs() <= threshold, 0.0)
    return LatentDelta(
        model=before.model,
        delta=diff,
        source_frames=source_frames,
        threshold=float(threshold),
        note=note,
    )


def apply_delta(
    sample: Sample,
    delta: LatentDelta,
    *,
    target_frame: int | None = None,
    strength: float = 1.0,
    protect=None,
) -> tuple[Sample, dict]:
    """Apply strength * delta onto sample at optional target_frame, obeying protect."""
    if not isinstance(sample, Sample) or not isinstance(delta, LatentDelta):
        raise TypeError("expected a Sample and a LatentDelta")
    if (
        sample.model != delta.model
        or not _is_supported_model(sample.model)
        or sample.grid.shape != delta.delta.shape
    ):
        raise ValueError("sample and latent delta must match model and grid shape")
    if (
        type(strength) not in (int, float)
        or not math.isfinite(strength)
        or strength < 0
    ):
        raise ValueError("strength must be a finite non-negative number")

    src_start, src_stop = delta.source_frames
    span = src_stop - src_start
    total_frames = sample.grid.shape[2]
    dst_start = src_start if target_frame is None else target_frame
    if type(dst_start) is not int or not 0 <= dst_start <= total_frames - span:
        raise ValueError("target_frame out of range for delta span")
    dst_stop = dst_start + span

    shifted = torch.zeros_like(sample.grid, dtype=torch.float32)
    if strength > 0:
        shifted[:, :, dst_start:dst_stop] = delta.delta[
            :, :, src_start:src_stop
        ] * float(strength)
    requested_cells = (shifted != 0).any(dim=(0, 1))
    if protect is not None:
        protect_mask = _latent_bool_mask(protect, sample, "protect")
        protected_blocked_cells = int(
            (requested_cells & protect_mask).count_nonzero().item()
        )
        shifted = shifted.masked_fill(protect_mask[None, None], 0.0)
    else:
        protected_blocked_cells = 0

    allowed_cells = (shifted != 0).any(dim=(0, 1))
    updated_f32 = sample.grid.float() + shifted
    checked(updated_f32, updated_f32)
    updated = torch.where(
        allowed_cells[None, None], updated_f32.to(sample.grid.dtype), sample.grid
    )
    checked(sample.grid, updated)

    actual_diff = updated.float() - sample.grid.float()
    actual_changed = (actual_diff != 0).any(dim=(0, 1))
    changed_cells = int(actual_changed.count_nonzero().item())
    outside_changed_cells = int(
        (actual_changed & ~allowed_cells).count_nonzero().item()
    )
    if outside_changed_cells != 0:
        raise RuntimeError("latent delta modified cells outside allowed boundary")
    max_abs_delta = float(actual_diff.abs().max().item())

    return Sample(sample.model, updated), {
        "applied": changed_cells > 0,
        "source_frames": [src_start, src_stop],
        "target_frames": [dst_start, dst_stop],
        "strength": float(strength),
        "changed_cells": changed_cells,
        "total_cells": delta.total_cells,
        "outside_changed_cells": outside_changed_cells,
        "protected_blocked_cells": protected_blocked_cells,
        "max_abs_delta": max_abs_delta,
    }
