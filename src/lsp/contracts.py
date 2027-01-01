import hashlib
import json
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Contract(BaseModel):
    model_config = ConfigDict(
        extra="forbid", frozen=True, allow_inf_nan=False, strict=True
    )


class Model(Contract):
    id: str
    revision: str
    adapter: str
    layout: str
    frames: int
    scheduler: str
    license: Literal["Apache-2.0", "minimax-h3-community-license-agreement"] = (
        "Apache-2.0"
    )
    hook: Literal["denoise.post_step"] = "denoise.post_step"

    def grid_shape(self, size):
        if size != (384, 256) and not (
            self.scheduler == "MiniMaxH3Scheduler" and size == (1344, 768)
        ):
            raise ValueError("unsupported model resolution")
        if self.scheduler == "MiniMaxH3Scheduler":
            width, height = size
            return (1, 24, 37, height // 16, width // 16)
        return (1, 64, 1, 16, 24) if self.frames == 1 else (1, 16, 5, 32, 48)


MODELS = {
    "minimax-h3": Model(
        id="MiniMaxAI/MiniMax-H3",
        revision="12253298adb81e36757eabebb81d2ba1c0cc70cc",
        adapter="minimax-h3@0.1.0",
        layout="BCTHW",
        frames=124,
        scheduler="MiniMaxH3Scheduler",
        license="minimax-h3-community-license-agreement",
    ),
    "qwen-image": Model(
        id="Qwen/Qwen-Image",
        revision="75e0b4be04f60ec59a75f475837eced720f823b6",
        adapter="qwen-image@0.1.0",
        layout="B(H/16 W/16)C",
        frames=1,
        scheduler="FlowMatchEulerDiscreteScheduler",
    ),
    "wan": Model(
        id="Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        revision="0fad780a534b6463e45facd96134c9f345acfa5b",
        adapter="wan@0.1.0",
        layout="BCTHW",
        frames=17,
        scheduler="UniPCMultistepScheduler",
    ),
}
Unit = Annotated[float, Field(ge=0, le=1)]
Track = tuple[Annotated[int, Field(ge=0, lt=124)], Unit, Unit, Unit, Unit]


class RigidLayer(Contract):
    """Track these parts separately, then move them at one relative inverse depth."""

    disparity: Unit
    tracks: tuple[Track, ...] = Field(min_length=1, max_length=8)


class EditRegion(Contract):
    """A named region of a draft to release during setting changes."""

    name: str = Field(min_length=1, max_length=64, pattern=r"\S")
    box: tuple[Unit, Unit, Unit, Unit]
    noise: Unit


class Inputs(Contract):
    prompt: str = Field(min_length=1, max_length=1000, pattern=r"\S")
    target_region: tuple[Unit, Unit, Unit, Unit]
    path: tuple[tuple[Unit, Unit, Unit], ...] = Field(default=(), max_length=124)
    resolution: Literal["384x256", "1344x768"] = "384x256"
    protect: tuple[Track, ...] = Field(default=(), max_length=8)
    rigid_layers: tuple[RigidLayer, ...] = Field(default=(), max_length=4)
    regions: tuple[EditRegion, ...] = Field(default=(), max_length=16)

    @property
    def size(self):
        return tuple(map(int, self.resolution.split("x")))

    @model_validator(mode="after")
    def geometry(self):
        x, y, r, b = self.target_region
        if x >= r or y >= b:
            raise ValueError("empty target region")
        tracks = self.protect + tuple(
            t for layer in self.rigid_layers for t in layer.tracks
        )
        if any(x >= r or y >= b for _, x, y, r, b in tracks):
            raise ValueError("empty tracking region")
        if len({area.name for area in self.regions} | {"all"}) != len(self.regions) + 1:
            raise ValueError("expected unique region names other than 'all'")
        if any(
            area.box[0] >= area.box[2] or area.box[1] >= area.box[3]
            for area in self.regions
        ):
            raise ValueError("empty edit region")
        if self.path and (
            self.path[0][0] != 0
            or self.path[-1][0] != 1
            or any(a[0] >= b[0] for a, b in zip(self.path, self.path[1:]))
        ):
            raise ValueError("path must increase strictly from time 0 to 1")
        return self


class Program(Contract):
    op: Literal["transport", "renoise"]
    start: int = Field(ge=0)
    stop: int = Field(gt=0)
    strength: float = Field(gt=0, le=1)


class Transition(Contract):
    frame: int = Field(ge=0, lt=123)
    ramp: int = Field(ge=1, le=123)
    before: Unit = 0


class ShotProgram(Contract):
    """Operations on an explicitly supplied H3 source clip."""

    op: Literal["reframe", "reframe-fast", "change-setting", "continue", "move-object"]
    motion_frames: tuple[int, int] | None = None
    change: Transition | None = None
    repair: float | None = Field(default=None, gt=0, le=1)
    refine_return: Literal[True] | None = None
    clean: Literal[True] | None = None
    overlap: Literal[5, 22, 39, 56, 73, 90] | None = None
    after_frames: int | None = Field(default=None, ge=5, le=124)

    @property
    def context_slices(self):
        # Each complete 17-frame clip contributes five slices, its 5-frame tail two.
        return 0 if self.overlap is None else self.overlap // 17 * 5 + 2

    @model_validator(mode="after")
    def timing(self):
        if self.op == "continue":
            if self.overlap is None or self.overlap > (self.after_frames or 124):
                raise ValueError("continuation requires an overlap inside the source")
        elif self.overlap is not None or self.after_frames is not None:
            raise ValueError("overlap and after_frames require continuation")
        if (
            self.clean
            and self.op not in ("change-setting", "continue")
            and not self.repair
        ):
            raise ValueError("clean context requires guided denoising")
        if self.repair is not None and self.op not in ("reframe", "move-object"):
            raise ValueError("repair requires reframe or move-object")
        if self.refine_return and self.op != "reframe":
            raise ValueError("return refinement requires reframe")
        if self.motion_frames is not None:
            start, stop = self.motion_frames
            if self.op != "move-object" or not 0 <= start < stop - 1 < 124:
                raise ValueError(
                    "move-object needs at least two frames in [start, stop)"
                )
        if self.change is not None and (
            self.op != "change-setting" or self.change.frame + self.change.ramp > 123
        ):
            raise ValueError("expected a setting transition within this clip")
        return self


class AttentionSelection(Contract):
    """Select H3 queries inside a half-open patch box and sampling interval."""

    layers: tuple[Annotated[int, Field(ge=0, lt=50)], ...] = Field(min_length=1)
    start: int = Field(ge=0)
    stop: int = Field(gt=0)
    mask_xyxy: tuple[int, int, int, int]
    bias: float = Field(ge=2**-126, le=255 * 2**120)  # Normal BF16 range.

    @model_validator(mode="after")
    def check(self):
        if len(set(self.layers)) != len(self.layers):
            raise ValueError("duplicate attention layers")
        x, y, right, bottom = self.mask_xyxy
        if not (0 <= x < right <= 42 and 0 <= y < bottom <= 24):
            raise ValueError("invalid H3 attention patch box")
        return self


class H3Attention(AttentionSelection):
    require_first_frame: bool = False
    history: int | None = Field(default=None, ge=1, le=36)


class TextCue(AttentionSelection):
    phrase: str = Field(min_length=1, max_length=1000, pattern=r"\S")
    frames: tuple[int, int]

    @model_validator(mode="after")
    def interval(self):
        if not 0 <= self.frames[0] < self.frames[1] <= 124:
            raise ValueError("invalid cue frame interval")
        return self


class Capability(Contract):
    schema_id: Literal["lsp.capability/v1"]
    id: str = Field(pattern="^[a-z][a-z0-9-]{0,63}$")
    version: str = Field(pattern=r"^\d+\.\d+\.\d+$", max_length=32)
    sdk: Literal["0.1.0"]
    model: Model
    steps: int = Field(ge=0, le=50)
    program: Program | ShotProgram
    attention: H3Attention | None = None
    cues: tuple[TextCue, ...] | None = Field(default=None, min_length=1, max_length=8)
    validation: Literal["pending"] = "pending"

    @model_validator(mode="after")
    def compatible(self):
        if self.model not in MODELS.values():
            raise ValueError("unsupported model, revision, license or adapter")
        if isinstance(self.program, ShotProgram):
            if self.model != MODELS["minimax-h3"] or (
                self.attention is not None
                and (
                    self.program.op != "continue" or self.attention.require_first_frame
                )
            ):
                raise ValueError(
                    "shot programs require an H3 source without keyframe attention"
                )
            if (
                self.program.op == "continue"
                and self.attention is not None
                and ((self.attention.history or 1) > self.program.context_slices)
            ):
                raise ValueError("attention history exceeds the clean overlap")
            if (
                self.program.op in ("change-setting", "continue")
                or self.program.repair is not None
            ):
                if self.steps < 2:
                    raise ValueError("guided programs require denoising")
            elif self.steps:
                raise ValueError(
                    "feature edits without repair use zero denoising steps"
                )
        elif self.steps < 2 or not self.program.start < self.program.stop <= self.steps:
            raise ValueError("invalid post-step interval")
        taken = set()
        for steering in self.selections:
            if self.model != MODELS["minimax-h3"]:
                raise ValueError("temporal attention requires MiniMax H3")
            if not steering.start < steering.stop <= self.steps:
                raise ValueError("invalid attention step interval")
            slots = {
                (i, layer)
                for i in range(steering.start, steering.stop)
                for layer in steering.layers
            }
            if taken & slots:
                raise ValueError("attention edits overlap at the same layer and step")
            taken.update(slots)
        return self

    @property
    def selections(self):
        return ((self.attention,) if self.attention else ()) + (self.cues or ())

    @property
    def digest(self):
        return hashlib.sha256(
            self.model_dump_json(exclude_none=True).encode()
        ).hexdigest()

    def export(self, path):
        with Path(path).open("x") as f:
            json.dump(
                {
                    "capability": self.model_dump(mode="json", exclude_none=True),
                    "sha256": self.digest,
                },
                f,
                indent=2,
            )

    @classmethod
    def load(cls, path, *, expected_digest=None):
        path = Path(path)
        if path.is_dir():
            path = path / "capability.json"
        with path.open("rb") as f:
            raw = f.read(65537)
        if len(raw) > 65536:
            raise ValueError("manifest too large")
        if path.suffix == ".lsp":
            package = Package.model_validate_json(raw)
            cap = package.capability
            if package.sha256 != cap.digest:
                raise ValueError("package digest mismatch")
        else:
            cap = cls.model_validate_json(raw)
        if expected_digest is not None and cap.digest != expected_digest:
            raise ValueError("untrusted capability")
        return cap


class Package(Contract):
    capability: Capability
    sha256: str


class Request(Contract):
    capability: Capability
    inputs: Inputs
    seed: int = Field(ge=0, lt=2**63)
    max_inference_steps: int = Field(ge=0, le=50)

    @property
    def latent_shape(self):
        return self.capability.model.grid_shape(self.inputs.size)

    @model_validator(mode="after")
    def check(self):
        *_, height, width = self.latent_shape
        program = self.capability.program
        if isinstance(program, ShotProgram):
            path = self.inputs.path
            if program.op == "move-object":
                if not path:
                    raise ValueError("provide a path of absolute object centers")
                if program.motion_frames and any(
                    at >= program.motion_frames[1] for at, *_ in self.inputs.protect
                ):
                    raise ValueError("protection starts after the motion window")
            if program.op.startswith("reframe") and len({p[1:] for p in path}) < 2:
                raise ValueError("provide a non-stationary camera path")
            if program.refine_return and path[0][1:] != path[-1][1:]:
                raise ValueError("return refinement needs the original camera position")
            if self.inputs.rigid_layers and program.op != "reframe":
                raise ValueError("rigid layers require reframe")
            if self.inputs.regions and program.op != "change-setting":
                raise ValueError("edit regions require change-setting")
            if program.op == "continue" and (path or self.inputs.protect):
                raise ValueError("continuation takes source context, not motion tracks")
            if program.op == "change-setting" and path:
                raise ValueError(
                    "change-setting uses a static selection and tracked subjects"
                )
        elif self.inputs.protect or self.inputs.rigid_layers or self.inputs.regions:
            raise ValueError("subject tracks and edit regions require a shot program")
        for selection in self.capability.selections:
            _, _, right, bottom = selection.mask_xyxy
            if right > width // 2 or bottom > height // 2:
                raise ValueError("attention patch box exceeds requested resolution")
            if (
                isinstance(selection, TextCue)
                and self.inputs.prompt.count(selection.phrase) != 1
            ):
                raise ValueError(
                    "each cue phrase must occur exactly once in the prompt"
                )
        if self.capability.steps > self.max_inference_steps:
            raise ValueError("inference step budget exceeded")
        if self.inputs.path and self.capability.model.frames == 1:
            raise ValueError("paths require a video model")
        return self
