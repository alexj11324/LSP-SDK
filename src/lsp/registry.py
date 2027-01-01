"""Append-only declarations for portable edits and caller-bound local programs."""

import hashlib
import inspect
import json
import marshal
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated, Literal

from pydantic import BaseModel, Field

from .contracts import MODELS, Capability, Contract, Inputs, Model, Request, ShotProgram
from .runtime import Runtime, _sdk_digest


class _Identity(Contract):
    id: str = Field(pattern=r"^[a-z][a-z0-9-]{0,63}$")
    version: str = Field(pattern=r"^[0-9]+\.[0-9]+\.[0-9]+$", max_length=32)


class _Reference(_Identity):
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class ShotStep(_Reference):
    input: str = Field(pattern=r"^[a-z][a-z0-9_-]{0,63}$")


class _Manifest(_Identity):
    @property
    def digest(self):
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()

    @classmethod
    def load(cls, path):
        with Path(path).open("rb") as f:
            raw = f.read(65537)
        if len(raw) > 65536:
            raise ValueError("manifest too large")
        return cls.model_validate_json(raw)


class ShotSequence(_Manifest):
    """Each step consumes its named Inputs and the preceding shot's capture."""

    schema_id: Literal["lsp.shot-sequence/v1"]
    sdk: Literal["0.1.0"]
    model: Model
    total_steps: int = Field(ge=0)
    steps: tuple[ShotStep, ...] = Field(min_length=2, max_length=16)


_Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
_Label = Annotated[str, Field(pattern=r"^[a-zA-Z][a-zA-Z0-9_.-]{0,63}$")]


class LocalManifest(_Manifest):
    """Inert provenance only. No fields are interpreted as files or imports."""

    schema_id: Literal["lsp.local-program/v1"]
    sdk: Literal["0.1.0"]
    sdk_sha256: _Digest
    model: Model
    scope: str = Field(pattern=r"\S", max_length=512)
    total_steps: int = Field(ge=0)
    function: str
    module_sha256: _Digest
    code_sha256: _Digest
    input_schema_sha256: _Digest
    input_module_sha256: _Digest
    dependencies: dict[_Label, _Digest] = Field(max_length=64)


def _file_digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@dataclass(frozen=True, kw_only=True)
class LocalProgram:
    """An explicitly trusted Python binding. Only its manifest is published."""

    id: str
    version: str
    model: Model
    scope: str
    total_steps: int
    function: Callable
    input_schema: type[BaseModel]
    dependencies: dict[str, Path] = field(default_factory=dict)

    def manifest(self):
        fn, schema = self.function, self.input_schema
        if (
            not inspect.isfunction(fn)
            or not fn.__name__.isidentifier()
            or fn.__qualname__ != fn.__name__
            or fn.__closure__
            or inspect.iscoroutinefunction(fn)
            or inspect.isgeneratorfunction(fn)
            or inspect.isasyncgenfunction(fn)
        ):
            raise ValueError("expected a synchronous top-level Python function")
        inspect.signature(fn).bind(
            None, source=None, seed=0, budget={}, capture=False, runtime=None
        )
        if (
            not isinstance(schema, type)
            or not issubclass(schema, BaseModel)
            or schema.model_config.get("strict") is not True
            or schema.model_config.get("extra") != "forbid"
        ):
            raise ValueError("expected a strict input model forbidding extra fields")
        if self.model not in MODELS.values():
            raise ValueError("unsupported local program model")
        description = json.dumps(schema.model_json_schema(), sort_keys=True).encode()
        # Hash the live code as well as its file. No bytecode is stored or read back.
        code = marshal.dumps(fn.__code__.replace(co_filename=""))
        return LocalManifest(
            schema_id="lsp.local-program/v1",
            sdk="0.1.0",
            sdk_sha256=_sdk_digest(),
            id=self.id,
            version=self.version,
            model=self.model,
            scope=self.scope,
            total_steps=self.total_steps,
            function=f"{fn.__module__}.{fn.__name__}",
            module_sha256=_file_digest(inspect.getfile(fn)),
            code_sha256=hashlib.sha256(code).hexdigest(),
            input_schema_sha256=hashlib.sha256(description).hexdigest(),
            input_module_sha256=_file_digest(inspect.getfile(schema)),
            dependencies={
                key: _file_digest(path)
                for key, path in sorted(self.dependencies.items())
            },
        )


def _request(capability, inputs, seed, limit):
    if isinstance(inputs, Inputs):
        inputs = inputs.model_dump(mode="json")
    inputs = Inputs.model_validate_json(json.dumps(inputs))
    return Request(
        capability=capability, inputs=inputs, seed=seed, max_inference_steps=limit
    )


class Registry:
    def __init__(self, directory):
        self.directory = Path(directory)

    def _path(self, key):
        path = self.directory / f"{key.id}@{key.version}"
        if path.is_symlink():
            raise ValueError("registry entries cannot be symlinks")
        return path

    def _capability(self, key):
        path = self._path(key) / "capability.lsp"
        if path.is_symlink() or not path.is_file():
            raise ValueError("expected a registered capability")
        cap = Capability.load(path, expected_digest=key.sha256)
        if (cap.id, cap.version) != (key.id, key.version):
            raise ValueError("capability identity mismatch")
        return cap

    def _resolve(self, sequence):
        capabilities = []
        for step in sequence.steps:
            cap = self._capability(step)
            if not isinstance(cap.program, ShotProgram):
                raise TypeError("sequences require source shot programs")
            if cap.model != sequence.model or cap.sdk != sequence.sdk:
                raise ValueError("sequence model or SDK mismatch")
            capabilities.append(cap)
        if sum(cap.steps for cap in capabilities) != sequence.total_steps:
            raise ValueError("incorrect total_steps")
        return capabilities

    def export(self, program: Capability | ShotSequence | LocalProgram) -> str:
        if isinstance(program, LocalProgram):
            program = program.manifest()
        elif isinstance(program, ShotSequence):
            program = ShotSequence.model_validate_json(program.model_dump_json())
            self._resolve(program)
        elif isinstance(program, Capability):
            program = Capability.model_validate_json(program.model_dump_json())
        else:
            raise TypeError(
                "expected a capability, shot sequence or trusted local binding"
            )
        entry = self._path(_Identity(id=program.id, version=program.version))
        self.directory.mkdir(parents=True, exist_ok=True)
        if entry.exists():
            raise FileExistsError(entry)
        # Publish only complete, readable packages. A competing nonempty entry wins.
        with TemporaryDirectory(dir=self.directory) as temp:
            staging = Path(temp)
            if isinstance(program, Capability):
                package = staging / "capability.lsp"
                program.export(package)
                Capability.load(package, expected_digest=program.digest)
            else:
                filename = (
                    "local.json"
                    if isinstance(program, LocalManifest)
                    else "sequence.json"
                )
                path = staging / filename
                path.write_text(program.model_dump_json(indent=2), encoding="utf-8")
                type(program).load(path)
            staging.rename(entry)
        return program.digest

    def _lookup(self, name, version, expected_digest):
        key = _Reference(id=name, version=version, sha256=expected_digest)
        entry = self._path(key)
        local = entry / "local.json"
        if local.is_symlink():
            raise ValueError("registry entries cannot be symlinks")
        if local.exists():
            if not local.is_file():
                raise ValueError("expected a local manifest")
            manifest = LocalManifest.load(local)
            if (manifest.id, manifest.version, manifest.digest) != (
                name,
                version,
                expected_digest,
            ):
                raise ValueError("untrusted local program")
            return manifest, []
        path = entry / "sequence.json"
        if path.is_symlink():
            raise ValueError("registry entries cannot be symlinks")
        if not path.exists():
            cap = self._capability(key)
            return cap, [cap]
        if not path.is_file():
            raise ValueError("expected a sequence file")
        sequence = ShotSequence.load(path)
        if sequence.digest != expected_digest or (sequence.id, sequence.version) != (
            name,
            version,
        ):
            raise ValueError("untrusted sequence")
        return sequence, self._resolve(sequence)

    def load(self, name, version, *, expected_digest):
        program, _ = self._lookup(name, version, expected_digest)
        return program

    def run(
        self,
        name,
        version,
        *,
        expected_digest,
        inputs,
        seed,
        budget,
        source=None,
        capture=False,
        runtime=None,
        local: LocalProgram | None = None,
    ):
        program, caps = self._lookup(name, version, expected_digest)
        if not isinstance(budget, dict) or budget.keys() != {"max_inference_steps"}:
            raise ValueError("provide max_inference_steps only")
        limit = budget["max_inference_steps"]
        if isinstance(program, LocalManifest):
            if (
                not isinstance(local, LocalProgram)
                or local.manifest().digest != expected_digest
            ):
                raise ValueError("provide the matching trusted local program")
            if type(limit) is not int or limit < program.total_steps:
                raise ValueError("local inference step budget exceeded")
            if (
                type(seed) is not int
                or not 0 <= seed < 2**63
                or type(capture) is not bool
            ):
                raise ValueError("invalid seed or capture")
            if runtime is not None and runtime.adapter.model != program.model:
                raise ValueError("local runtime model mismatch")
            validated = local.input_schema.model_validate_json(
                json.dumps(inputs, allow_nan=False)
            )
            return local.function(
                validated,
                source=source,
                seed=seed,
                budget={"max_inference_steps": program.total_steps},
                capture=capture,
                runtime=runtime,
            )
        if local is not None:
            raise ValueError("portable programs cannot take local bindings")
        if isinstance(program, ShotSequence):
            if type(limit) is not int or limit < program.total_steps:
                raise ValueError("sequence inference step budget exceeded")
            if not isinstance(inputs, dict) or inputs.keys() != {
                s.input for s in program.steps
            }:
                raise ValueError("provide exactly the declared sequence inputs")
            requests = [
                _request(cap, inputs[step.input], seed, cap.steps)
                for cap, step in zip(caps, program.steps, strict=True)
            ]
            if len({r.inputs.size for r in requests}) != 1:
                raise ValueError("all shot resolutions must match")
        else:
            requests = [_request(program, inputs, seed, limit)]
        if isinstance(caps[0].program, ShotProgram) != (source is not None):
            raise ValueError("provide a source only for shot programs")
        if runtime is None:
            runtime = Runtime.local(program.model.id, program.model.revision)
        if isinstance(program, Capability):
            return runtime.execute(requests[0], capture=capture, source=source)

        with TemporaryDirectory() as temp:
            history = []
            for i, request in enumerate(requests[:-1]):
                intermediate = runtime.execute(request, source=source, capture=True)
                if intermediate.sample is None:
                    raise RuntimeError("missing intermediate shot capture")
                history.append(
                    {
                        key: intermediate.metrics.get(key)
                        for key in ("source_sha256", "source_sample_sha256")
                    }
                )
                source = Path(temp) / str(i)
                intermediate.save(source)
                del intermediate
            result = runtime.execute(requests[-1], source=source, capture=capture)
        result.metrics["shot_sequence"] = {
            "manifest": program.model_dump(mode="json"),
            "intermediate_sources": history,
            "sha256": program.digest,
            "inputs": {
                s.input: r.inputs.model_dump(mode="json")
                for s, r in zip(program.steps, requests, strict=True)
            },
            "seed": seed,
            "max_inference_steps": limit,
        }
        return result
