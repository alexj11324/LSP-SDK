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
    license: Literal["Apache-2.0"] = "Apache-2.0"
    hook: Literal["denoise.post_step"] = "denoise.post_step"


MODELS = {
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


class Inputs(Contract):
    prompt: str = Field(min_length=1, max_length=1000, pattern=r"\S")
    target_region: tuple[Unit, Unit, Unit, Unit]
    path: tuple[tuple[Unit, Unit, Unit], ...] = Field(default=(), max_length=64)

    @model_validator(mode="after")
    def geometry(self):
        x, y, r, b = self.target_region
        if x >= r or y >= b:
            raise ValueError("empty target region")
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


class Capability(Contract):
    schema_id: Literal["lsp.capability/v1"]
    id: str = Field(pattern="^[a-z][a-z0-9-]{0,63}$")
    version: str = Field(pattern=r"^\d+\.\d+\.\d+$", max_length=32)
    sdk: Literal["0.1.0"]
    model: Model
    steps: int = Field(ge=2, le=50)
    program: Program
    validation: Literal["pending"] = "pending"

    @model_validator(mode="after")
    def compatible(self):
        if self.model not in MODELS.values():
            raise ValueError("unsupported model, revision, license or adapter")
        if not self.program.start < self.program.stop <= self.steps:
            raise ValueError("invalid post-step interval")
        return self

    @property
    def digest(self):
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()

    def export(self, path):
        with Path(path).open("x") as f:
            json.dump(
                {"capability": self.model_dump(mode="json"), "sha256": self.digest},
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
    max_inference_steps: int = Field(ge=1, le=50)

    @model_validator(mode="after")
    def check(self):
        if self.capability.steps > self.max_inference_steps:
            raise ValueError("inference step budget exceeded")
        if self.inputs.path and self.capability.model.frames == 1:
            raise ValueError("paths require a video model")
        return self
