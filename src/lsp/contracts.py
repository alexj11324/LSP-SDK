import hashlib
import math
from fractions import Fraction
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .goals import MotionGoal

H3_FPS = 24
H3_MIN_FRAMES = 124
H3_MAX_FRAMES = 345
H3_MIN_VIDEO_LATENTS = 37
H3_MAX_VIDEO_LATENTS = 102
H3_MIN_SECONDS = 5.0
H3_MAX_SECONDS = 15.0
H3_AUDIO_SAMPLE_RATE = 32000
H3_AUDIO_LATENT_RATE = 40
H3_AUDIO_HOP_SAMPLES = H3_AUDIO_SAMPLE_RATE // H3_AUDIO_LATENT_RATE


def is_valid_h3_frames(frames: int) -> bool:
    """Return True iff ``frames`` is a native MiniMax-H3 count ``17*n + 5`` in ``[124, 345]``."""
    return (
        type(frames) is int
        and H3_MIN_FRAMES <= frames <= H3_MAX_FRAMES
        and (frames - 5) % 17 == 0
    )


def h3_frames(
    seconds: float | None = None,
    *,
    frames: int | None = None,
    exact: bool = False,
) -> int:
    """Resolve a native MiniMax-H3 frame count (``17*n + 5`` in ``[124, 345]`` at 24 fps)."""
    if type(exact) is not bool:
        raise TypeError("exact must be a boolean")
    if seconds is not None and frames is not None:
        raise ValueError("specify either seconds or frames, not both")
    if seconds is None and frames is None:
        return H3_MIN_FRAMES
    if frames is not None:
        if type(frames) is not int:
            raise ValueError("frames must be an integer")
        if exact:
            if not is_valid_h3_frames(frames):
                raise ValueError(
                    f"MiniMax H3 frames must be 17*n + 5 in "
                    f"[{H3_MIN_FRAMES}, {H3_MAX_FRAMES}], got {frames}"
                )
            return frames
        if frames < 120:
            raise ValueError(
                f"MiniMax H3 requires at least 120 frames (5.0s at 24 fps), got {frames}"
            )
        snapped = frames + (5 - frames) % 17
        if not is_valid_h3_frames(snapped):
            raise ValueError(
                f"MiniMax H3 frames {frames} snap up to {snapped}, exceeding "
                f"the maximum {H3_MAX_FRAMES} frames (14.375s at 24 fps)"
            )
        return snapped
    if exact:
        raise ValueError("exact=True requires explicit frames, not seconds")
    if (
        type(seconds) not in (int, float)
        or not math.isfinite(seconds)
        or not H3_MIN_SECONDS <= seconds <= H3_MAX_SECONDS
    ):
        raise ValueError(
            f"MiniMax H3 duration must be between {H3_MIN_SECONDS} and "
            f"{H3_MAX_SECONDS} seconds, got {seconds!r}"
        )
    target = round(seconds * H3_FPS)
    snapped = target + (5 - target) % 17
    return min(snapped, H3_MAX_FRAMES)


def h3_video_latents(frames: int) -> int:
    """Return MiniMax-H3 video latent frame count ``5*n + 2`` for ``17*n + 5`` frames."""
    if not is_valid_h3_frames(frames):
        raise ValueError(
            f"MiniMax H3 frames must be 17*n + 5 in "
            f"[{H3_MIN_FRAMES}, {H3_MAX_FRAMES}], got {frames!r}"
        )
    return ((frames - 5) // 17) * 5 + 2


def h3_audio_latents(frames: int) -> int:
    """Return MiniMax-H3 40 Hz audio latent frame count for ``frames`` at 24 fps."""
    if not is_valid_h3_frames(frames):
        raise ValueError(
            f"MiniMax H3 frames must be 17*n + 5 in "
            f"[{H3_MIN_FRAMES}, {H3_MAX_FRAMES}], got {frames!r}"
        )
    return round(Fraction(frames * H3_AUDIO_LATENT_RATE, H3_FPS))


def h3_audio_samples(frames: int) -> int:
    """Return MiniMax-H3 32 kHz PCM sample count ``h3_audio_latents(frames) * 800``."""
    return h3_audio_latents(frames) * H3_AUDIO_HOP_SAMPLES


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
    license: Annotated[str, Field(min_length=1, max_length=128, pattern=r"\S")] = (
        "Apache-2.0"
    )
    hook: Literal["denoise.post_step"] = "denoise.post_step"

    def grid_shape(self, size):
        from .specs import get_codec

        return get_codec(self).grid_shape(self.frames, size)


_H3_PINNED_MODEL = Model(
    id="MiniMaxAI/MiniMax-H3",
    revision="12253298adb81e36757eabebb81d2ba1c0cc70cc",
    adapter="minimax-h3@0.1.0",
    layout="BCTHW",
    frames=124,
    scheduler="MiniMaxH3Scheduler",
    license="minimax-h3-community-license-agreement",
)
_QWEN_PINNED_MODEL = Model(
    id="Qwen/Qwen-Image",
    revision="75e0b4be04f60ec59a75f475837eced720f823b6",
    adapter="qwen-image@0.1.0",
    layout="B(H/16 W/16)C",
    frames=1,
    scheduler="FlowMatchEulerDiscreteScheduler",
)
_WAN_PINNED_MODEL = Model(
    id="Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
    revision="0fad780a534b6463e45facd96134c9f345acfa5b",
    adapter="wan@0.1.0",
    layout="BCTHW",
    frames=17,
    scheduler="UniPCMultistepScheduler",
)

MODELS = {
    "minimax-h3": _H3_PINNED_MODEL,
    "qwen-image": _QWEN_PINNED_MODEL,
    "wan": _WAN_PINNED_MODEL,
}


def is_h3(model: object) -> bool:
    """Return True iff ``model`` matches the pinned MiniMax-H3 contract with valid duration."""
    if not isinstance(model, Model):
        return False
    base = _H3_PINNED_MODEL
    if not (
        model.id == base.id
        and model.revision == base.revision
        and model.adapter == base.adapter
        and model.layout == base.layout
        and model.scheduler == base.scheduler
        and model.license == base.license
        and model.hook == base.hook
        and is_valid_h3_frames(model.frames)
    ):
        return False
    from .specs import is_registered_model

    return is_registered_model(model)


def h3_model(
    *,
    frames: int | None = None,
    seconds: float | None = None,
    exact: bool = False,
) -> Model:
    """Return a pinned MiniMax-H3 ``Model`` contract for the requested duration."""
    from .specs import is_registered_model

    if not is_registered_model(_H3_PINNED_MODEL):
        raise ValueError("unknown model 'minimax-h3'")
    return _H3_PINNED_MODEL.model_copy(
        update={"frames": h3_frames(seconds, frames=frames, exact=exact)}
    )


Unit = Annotated[float, Field(ge=0, le=1)]
Coordinate = Annotated[float, Field(ge=-1e4, le=1e4)]
Track = tuple[Annotated[int, Field(ge=0, lt=H3_MAX_FRAMES)], Unit, Unit, Unit, Unit]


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
    path: tuple[tuple[Unit, Coordinate, Coordinate], ...] = Field(
        default=(), max_length=H3_MAX_FRAMES
    )
    framing: Literal["strict", "clip"] = "strict"
    goal: MotionGoal | None = None
    camera_offsets: tuple[tuple[Coordinate, Coordinate], ...] = Field(
        default=(), max_length=H3_MAX_FRAMES
    )
    angles: tuple[float, ...] = Field(default=(), max_length=H3_MAX_FRAMES)
    scales: tuple[Annotated[float, Field(gt=0)], ...] = Field(
        default=(), max_length=H3_MAX_FRAMES
    )
    resolution: Annotated[str, Field(pattern=r"^[1-9]\d{1,3}x[1-9]\d{1,3}$")] = (
        "384x256"
    )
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
        if self.framing == "strict" and any(
            not (0 <= u <= 1 and 0 <= v <= 1) for _, u, v in self.path
        ):
            raise ValueError("offscreen object centers require clip framing")
        return self


class Program(Contract):
    op: Literal["transport", "renoise"]
    start: int = Field(ge=0)
    stop: int = Field(gt=0)
    strength: float = Field(gt=0, le=1)


class Transition(Contract):
    frame: int = Field(ge=0, lt=H3_MAX_FRAMES - 1)
    ramp: int = Field(ge=1, le=H3_MAX_FRAMES - 1)
    before: Unit = 0


class ShotProgram(Contract):
    """Operations on an explicitly supplied H3 source clip."""

    op: Literal["reframe", "reframe-fast", "change-setting", "continue", "move-object"]
    motion_frames: tuple[int, int] | None = None
    mode: Literal["move", "copy", "remove"] | None = None
    change: Transition | None = None
    repair: float | None = Field(default=None, gt=0, le=1)
    refine_return: Literal[True] | None = None
    clean: Literal[True] | None = None
    overlap: Literal[5, 22, 39, 56, 73, 90] | None = None
    after_frames: int | None = Field(default=None, ge=5, le=H3_MAX_FRAMES)

    @property
    def context_slices(self):
        # Each complete 17-frame clip contributes five slices, its 5-frame tail two.
        return 0 if self.overlap is None else self.overlap // 17 * 5 + 2

    @model_validator(mode="after")
    def timing(self):
        if self.op == "continue":
            if self.overlap is None or self.overlap > (
                self.after_frames or H3_MAX_FRAMES
            ):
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
        if self.mode is not None and self.op != "move-object":
            raise ValueError("object mode requires move-object")
        if self.motion_frames is not None:
            start, stop = self.motion_frames
            if self.op != "move-object" or not 0 <= start < stop - 1 < H3_MAX_FRAMES:
                raise ValueError(
                    "move-object needs at least two frames in [start, stop)"
                )
        if self.change is not None and (
            self.op != "change-setting"
            or self.change.frame + self.change.ramp > H3_MAX_FRAMES - 1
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
    history: int | None = Field(default=None, ge=1, le=H3_MAX_VIDEO_LATENTS - 1)


class TextCue(AttentionSelection):
    phrase: str = Field(min_length=1, max_length=1000, pattern=r"\S")
    frames: tuple[int, int]

    @model_validator(mode="after")
    def interval(self):
        if not 0 <= self.frames[0] < self.frames[1] <= H3_MAX_FRAMES:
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
        from .specs import get_codec, is_registered_model

        if not is_registered_model(self.model):
            raise ValueError("unsupported model, revision, license or adapter")
        h3 = is_h3(self.model)
        codec = get_codec(self.model)
        if isinstance(self.program, ShotProgram):
            if not h3 or (
                self.attention is not None
                and (
                    self.program.op != "continue" or self.attention.require_first_frame
                )
            ):
                raise ValueError(
                    "shot programs require an H3 source without keyframe attention"
                )
            if (
                self.program.after_frames is not None
                and self.program.after_frames > self.model.frames
            ):
                raise ValueError("after_frames exceeds model frame count")
            if self.program.op == "continue" and self.program.overlap > (
                self.program.after_frames or self.model.frames
            ):
                raise ValueError("continuation requires an overlap inside the source")
            if (
                self.program.motion_frames is not None
                and self.program.motion_frames[1] > self.model.frames
            ):
                raise ValueError("move-object motion_frames exceeds model frame count")
            if (
                self.program.change is not None
                and self.program.change.frame + self.program.change.ramp
                > self.model.frames - 1
            ):
                raise ValueError("expected a setting transition within this clip")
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
            if not h3:
                raise ValueError("temporal attention requires MiniMax H3")
            if (
                isinstance(steering, H3Attention)
                and steering.history is not None
                and steering.history >= codec.video_latents(self.model.frames)
            ):
                raise ValueError("attention history exceeds model latent frames")
            if isinstance(steering, TextCue) and steering.frames[1] > self.model.frames:
                raise ValueError("cue frame interval exceeds model frame count")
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
        package = Package(capability=self, sha256=self.digest)
        raw = package.model_dump_json(exclude_none=True).encode()
        if len(raw) > 65536:
            raise ValueError("manifest too large")
        with Path(path).open("xb") as f:
            f.write(raw)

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
        transformed = bool(self.inputs.angles or self.inputs.scales)
        if self.inputs.goal and (program.op != "move-object" or not self.inputs.path):
            raise ValueError(
                "a screen motion goal needs a move-object destination path"
            )
        if (
            transformed or self.inputs.camera_offsets or self.inputs.framing == "clip"
        ) and program.op != "move-object":
            raise ValueError("object transforms and clip framing require move-object")
        if isinstance(program, ShotProgram):
            path = self.inputs.path
            if program.op == "move-object":
                first, stop = program.motion_frames or (0, self.capability.model.frames)
                if self.inputs.goal:
                    self.inputs.goal.require_path(
                        path, frames=stop - first, start=first, size=self.inputs.size
                    )
                offsets = self.inputs.camera_offsets
                if offsets and (len(offsets) != stop - first or offsets[0] != (0, 0)):
                    raise ValueError(
                        "camera offsets must match the motion window and start at zero"
                    )
                if any(
                    len(values) not in (0, 1, stop - first)
                    for values in (self.inputs.angles, self.inputs.scales)
                ):
                    raise ValueError(
                        "expected a constant or one value per motion frame"
                    )
                if program.mode == "remove":
                    if path or transformed or self.inputs.framing == "clip":
                        raise ValueError("removal takes no destination or transform")
                elif not path and (not transformed or program.mode == "copy"):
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
        from .specs import get_codec

        codec = get_codec(self.capability.model)
        if self.inputs.size not in codec.supported_resolutions:
            raise ValueError("unsupported model resolution")
        patch_h, patch_w = codec.grid_patch_size[1], codec.grid_patch_size[2]
        for selection in self.capability.selections:
            _, _, right, bottom = selection.mask_xyxy
            if right > width // patch_w or bottom > height // patch_h:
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
        max_frames = self.capability.model.frames
        tracks = self.inputs.protect + tuple(
            t for layer in self.inputs.rigid_layers for t in layer.tracks
        )
        if any(at >= max_frames for at, *_ in tracks):
            raise ValueError("track frame index exceeds model frame count")
        if self.capability.model.frames > 1 and len(self.inputs.path) > max_frames:
            raise ValueError("path length exceeds model frame count")
        if self.inputs.goal and len(self.inputs.goal.targets) > max_frames:
            raise ValueError("motion goal targets exceed model frame count")
        if self.inputs.path and self.capability.model.frames == 1:
            raise ValueError("paths require a video model")
        return self
