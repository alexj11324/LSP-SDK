"""Structured verifiable repair trajectory and SFT/RLVR dataset exporter.

Converts ``Iteration`` traces, ``LookaheadSearch`` decisions, human ``FeedbackPatch``
annotations, and executable latent-program code into verifiable, privacy-safe
``lsp.trajectory-sample/v1`` JSONL files and self-contained bundles for distilling
smaller one-shot latent repair models.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import stat
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from typing import Any, Literal

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None

from pydantic import Field, model_validator

from .audio import write_private_exclusive
from .contracts import Contract
from .iteration import Attempt, Iteration

SCHEMA_ID = "lsp.trajectory-sample/v1"
BUNDLE_SCHEMA_ID = "lsp.trajectory-bundle/v1"


def _validate_relative_posix_path(raw: str) -> str:
    if not isinstance(raw, str) or not raw:
        raise ValueError("artifact path must be a non-empty relative POSIX path")
    if "\x00" in raw or any(ord(ch) < 32 for ch in raw):
        raise ValueError("artifact path contains invalid control characters")
    if "\\" in raw or ":" in raw:
        raise ValueError(
            "artifact path must be a relative POSIX path without backslashes or drive letters"
        )
    if raw.startswith("/") or raw.endswith("/"):
        raise ValueError(
            "artifact path must be relative without leading or trailing slash"
        )
    parts = raw.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise ValueError("artifact path cannot contain empty, '.' or '..' segments")
    if PurePosixPath(raw).is_absolute() or Path(raw).is_absolute():
        raise ValueError("artifact path must not be absolute")
    return raw


def _ensure_json_safe(value: Any, name: str) -> Any:
    try:
        return json.loads(json.dumps(value, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{name} must be strictly JSON-serializable without NaN/Inf"
        ) from exc


def _is_sha256_hex(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(ch in "0123456789abcdef" for ch in value)
    )


def _read_regular_bytes(path: str | os.PathLike) -> bytes:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(Path(path), flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError("expected a regular file")
        with os.fdopen(fd, "rb") as stream:
            fd = -1
            return stream.read()
    finally:
        if fd >= 0:
            os.close(fd)


class ObservationBundle(Contract):
    """Structured visual, motion, audio, and human-feedback summary without host paths."""

    frames: int | None = Field(default=None, ge=1)
    fps: float | None = Field(default=None, gt=0)
    size: tuple[int, int] | None = None
    motion_summary: dict[str, Any] | None = None
    audio_summary: dict[str, Any] | None = None
    feedback_patches: tuple[dict[str, Any], ...] = ()
    artifact_files: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _check_fields(self) -> ObservationBundle:
        if self.size is not None:
            width, height = self.size
            if width < 1 or height < 1:
                raise ValueError("size dimensions must be positive")
        if self.motion_summary is not None:
            _ensure_json_safe(self.motion_summary, "motion_summary")
        if self.audio_summary is not None:
            _ensure_json_safe(self.audio_summary, "audio_summary")
        for patch in self.feedback_patches:
            _ensure_json_safe(patch, "feedback_patches")
        seen = set()
        for rel in self.artifact_files:
            _validate_relative_posix_path(rel)
            if rel in seen:
                raise ValueError(f"duplicate artifact path: {rel}")
            seen.add(rel)
        return self


class RepairPair(Contract):
    """Verifiable (failure/baseline -> latent-only fix) training sample."""

    schema_id: Literal["lsp.trajectory-sample/v1"] = SCHEMA_ID
    sample_id: str = Field(min_length=1, max_length=128, pattern=r"\S")
    goal: str = Field(min_length=1, pattern=r"\S")
    model_id: str = Field(min_length=1, pattern=r"\S")
    model_revision: str = Field(min_length=1, pattern=r"\S")
    weights_source: dict[str, Any] | None = None
    sdk_source_sha256: str | None = None
    baseline_attempt_index: int = Field(ge=0)
    fix_attempt_index: int = Field(ge=1)
    failure_diagnosis: str = Field(min_length=1, pattern=r"\S")
    observation_before: ObservationBundle
    observation_after: ObservationBundle | None = None
    fix_capability: dict[str, Any] | None = None
    fix_code: str | None = None
    fix_code_sha256: str | None = None
    fix_rationale: str | None = None
    search_decisions: tuple[dict[str, Any], ...] = ()
    score_before: float | None = None
    score_after: float
    delta_score: float | None = None
    reward: float
    verified_frozen_weights: bool
    verified_latent_only: bool
    human_feedback: bool

    @model_validator(mode="after")
    def _check_invariants(self) -> RepairPair:
        if self.fix_attempt_index <= self.baseline_attempt_index:
            raise ValueError(
                "fix_attempt_index must be greater than baseline_attempt_index"
            )
        if self.fix_capability is None and self.fix_code is None:
            raise ValueError("repair pair requires fix_capability or fix_code")
        if self.fix_code is not None:
            if not self.fix_code.strip():
                raise ValueError("fix_code must be non-empty")
            expected = hashlib.sha256(self.fix_code.encode("utf-8")).hexdigest()
            if not _is_sha256_hex(self.fix_code_sha256) or not hmac.compare_digest(
                self.fix_code_sha256, expected
            ):
                raise ValueError(
                    "fix_code_sha256 does not match UTF-8 SHA-256 of fix_code"
                )
        elif self.fix_code_sha256 is not None:
            raise ValueError("fix_code_sha256 requires fix_code")
        if self.fix_rationale is not None and not self.fix_rationale.strip():
            raise ValueError("fix_rationale must be non-empty when provided")
        if self.sdk_source_sha256 is not None and not _is_sha256_hex(
            self.sdk_source_sha256
        ):
            raise ValueError(
                "sdk_source_sha256 must be a 64-character lowercase SHA-256 hex digest"
            )
        if self.score_before is not None:
            if self.delta_score is None or not math.isclose(
                self.delta_score,
                self.score_after - self.score_before,
                rel_tol=1e-9,
                abs_tol=1e-9,
            ):
                raise ValueError("delta_score must equal score_after - score_before")
            if not math.isclose(
                self.reward, self.delta_score, rel_tol=1e-9, abs_tol=1e-9
            ):
                raise ValueError(
                    "reward must equal delta_score when score_before is set"
                )
        else:
            if self.delta_score is not None:
                raise ValueError("delta_score must be None when score_before is None")
            if not math.isclose(
                self.reward, self.score_after, rel_tol=1e-9, abs_tol=1e-9
            ):
                raise ValueError(
                    "reward must equal score_after when score_before is None"
                )
        if self.reward <= 0:
            raise ValueError("reward must be positive for a repair transition")
        if self.weights_source is not None:
            _ensure_json_safe(self.weights_source, "weights_source")
        if self.fix_capability is not None:
            _ensure_json_safe(self.fix_capability, "fix_capability")
        for decision in self.search_decisions:
            _ensure_json_safe(decision, "search_decisions")
        return self


def _normalize_patches(patches: Sequence[Any]) -> tuple[dict[str, Any], ...]:
    if isinstance(patches, (str, bytes)):
        raise TypeError("feedback_patches must be a sequence of FeedbackPatch or dict")
    normalized = []
    for entry in patches:
        if hasattr(entry, "model_dump") and callable(entry.model_dump):
            item = _ensure_json_safe(entry.model_dump(mode="json"), "feedback_patches")
        elif isinstance(entry, dict):
            item = _ensure_json_safe(entry, "feedback_patches")
        else:
            raise TypeError("each feedback patch must be a Contract or dict")
        normalized.append(item)
    return tuple(normalized)


def _normalize_bundle(
    raw: ObservationBundle | dict[str, Any] | None,
    *,
    motion_summary: dict[str, Any] | None = None,
    extra_patches: tuple[dict[str, Any], ...] = (),
    create_if_empty: bool = False,
) -> ObservationBundle | None:
    if raw is None:
        if not create_if_empty and motion_summary is None and not extra_patches:
            return None
        return ObservationBundle(
            motion_summary=_ensure_json_safe(motion_summary, "motion_summary")
            if motion_summary is not None
            else None,
            feedback_patches=extra_patches,
        )
    if isinstance(raw, ObservationBundle):
        data = raw.model_dump(mode="json")
    elif isinstance(raw, dict):
        data = ObservationBundle.model_validate(raw).model_dump(mode="json")
    else:
        raise TypeError("observation must be an ObservationBundle, dict, or None")
    if data.get("motion_summary") is None and motion_summary is not None:
        data["motion_summary"] = _ensure_json_safe(motion_summary, "motion_summary")
    if extra_patches:
        existing = list(data.get("feedback_patches") or ())
        for patch in extra_patches:
            if patch not in existing:
                existing.append(patch)
        data["feedback_patches"] = tuple(existing)
    else:
        data["feedback_patches"] = tuple(data.get("feedback_patches") or ())
    if data.get("size") is not None:
        data["size"] = tuple(data["size"])
    data["artifact_files"] = tuple(data.get("artifact_files") or ())
    return ObservationBundle.model_validate(data)


def _diagnose_failure(
    baseline: Attempt,
    patches: tuple[dict[str, Any], ...],
) -> str:
    if baseline.error and baseline.error.strip():
        return baseline.error.strip()
    if baseline.evaluation is not None and baseline.evaluation.feedback.strip():
        return baseline.evaluation.feedback.strip()
    if patches:
        parts = []
        for p in patches:
            defect = p.get("defect")
            instruction = p.get("instruction")
            if defect and instruction:
                parts.append(f"{defect}: {instruction}")
            elif defect:
                parts.append(str(defect))
            elif instruction:
                parts.append(str(instruction))
        if parts:
            return "; ".join(parts)
    return "baseline attempt did not meet target quality"


def _deterministic_sample_id(payload: dict[str, Any]) -> str:
    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return f"lsp-repair-{hashlib.sha256(canonical).hexdigest()[:24]}"


def extract_repair_samples(
    iteration: Iteration,
    *,
    goal: str,
    model_id: str,
    model_revision: str,
    weights_source: dict[str, Any] | None = None,
    sdk_source_sha256: str | None = None,
    observation_before: ObservationBundle | dict[str, Any] | None = None,
    observation_after: ObservationBundle | dict[str, Any] | None = None,
    observations: Mapping[int, ObservationBundle | dict[str, Any]] | None = None,
    feedback_patches: Sequence[Any] = (),
    require_verified: bool = True,
) -> tuple[RepairPair, ...]:
    """Extract verifiable ``(baseline/failure -> improved fix)`` transitions from ``Iteration``.

    When ``require_verified=True`` (the default anti-cheat RLVR gate), transitions are
    emitted only when the fix attempt has ``frozen_weights_verified is True``,
    ``latent_only_verified is True``, ``rejected_regression is False``, no error, and
    strictly improves over the incumbent baseline score (when the baseline was scored).
    Pass per-attempt ``observations={attempt_index: ObservationBundle}`` so multi-step
    traces attach each step's own observation instead of reusing one global pair.
    """
    if not isinstance(iteration, Iteration):
        raise TypeError("expected an Iteration instance")
    if not isinstance(goal, str) or not goal.strip():
        raise ValueError("goal must be a non-empty string")
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("model_id must be a non-empty string")
    if not isinstance(model_revision, str) or not model_revision.strip():
        raise ValueError("model_revision must be a non-empty string")
    if type(require_verified) is not bool:
        raise TypeError("require_verified must be a boolean")
    if weights_source is not None:
        if not isinstance(weights_source, dict):
            raise TypeError("weights_source must be a dict or None")
        weights_source = _ensure_json_safe(weights_source, "weights_source")
    if sdk_source_sha256 is not None and not _is_sha256_hex(sdk_source_sha256):
        raise ValueError(
            "sdk_source_sha256 must be a 64-character lowercase SHA-256 hex digest"
        )
    per_attempt_obs: dict[int, ObservationBundle | None] | None = None
    if observations is not None:
        if not isinstance(observations, Mapping):
            raise TypeError("observations must be a mapping of attempt index -> bundle")
        per_attempt_obs = {}
        for k, v in observations.items():
            if type(k) is not int or k < 0:
                raise ValueError(
                    "observations keys must be nonnegative integer indices"
                )
            if v is None:
                per_attempt_obs[k] = None
            elif isinstance(v, ObservationBundle):
                per_attempt_obs[k] = v
            elif isinstance(v, dict):
                per_attempt_obs[k] = ObservationBundle.model_validate(v)
            else:
                raise TypeError(
                    "observations values must be ObservationBundle, dict, or None"
                )

    extra_patches = _normalize_patches(feedback_patches)
    samples: list[RepairPair] = []

    incumbent_scored: tuple[int, Attempt] | None = None
    latest_failure: tuple[int, Attempt] | None = None

    for idx, attempt in enumerate(iteration.trace):
        if not isinstance(attempt, Attempt):
            raise TypeError("iteration.trace entries must be Attempt instances")

        is_failed = (
            attempt.error is not None
            or attempt.rejected_regression
            or attempt.evaluation is None
        )
        if is_failed:
            if incumbent_scored is None:
                latest_failure = (idx, attempt)
            continue

        # Candidate scored attempt.
        fix_frozen = attempt.frozen_weights_verified is True
        fix_latent = attempt.latent_only_verified is True
        passes_verification = (not require_verified) or (fix_frozen and fix_latent)

        has_fix_artifact = attempt.capability is not None or attempt.code is not None
        if not passes_verification:
            # Never let an unverified or cheated attempt replace the incumbent or emit a sample.
            continue

        if incumbent_scored is None:
            if (
                latest_failure is not None
                and has_fix_artifact
                and float(attempt.evaluation.score) > 0.0
            ):
                base_idx, base_attempt = latest_failure
                if require_verified and (
                    base_attempt.frozen_weights_verified is False
                    or base_attempt.latent_only_verified is False
                ):
                    incumbent_scored = (idx, attempt)
                    continue
                obs_before_src = (
                    per_attempt_obs[base_idx]
                    if per_attempt_obs is not None and base_idx in per_attempt_obs
                    else observation_before
                )
                obs_after_src = (
                    per_attempt_obs[idx]
                    if per_attempt_obs is not None and idx in per_attempt_obs
                    else observation_after
                )
                sample = _build_pair(
                    base_idx=base_idx,
                    base_attempt=base_attempt,
                    fix_idx=idx,
                    fix_attempt=attempt,
                    goal=goal,
                    model_id=model_id,
                    model_revision=model_revision,
                    weights_source=weights_source,
                    sdk_source_sha256=sdk_source_sha256,
                    observation_before=obs_before_src,
                    observation_after=obs_after_src,
                    extra_patches=extra_patches,
                )
                samples.append(sample)
            incumbent_scored = (idx, attempt)
            continue

        base_idx, base_attempt = incumbent_scored
        assert base_attempt.evaluation is not None
        score_before = float(base_attempt.evaluation.score)
        score_after = float(attempt.evaluation.score)
        if score_after <= score_before:
            continue

        if has_fix_artifact:
            obs_before_src = (
                per_attempt_obs[base_idx]
                if per_attempt_obs is not None and base_idx in per_attempt_obs
                else observation_before
            )
            obs_after_src = (
                per_attempt_obs[idx]
                if per_attempt_obs is not None and idx in per_attempt_obs
                else observation_after
            )
            sample = _build_pair(
                base_idx=base_idx,
                base_attempt=base_attempt,
                fix_idx=idx,
                fix_attempt=attempt,
                goal=goal,
                model_id=model_id,
                model_revision=model_revision,
                weights_source=weights_source,
                sdk_source_sha256=sdk_source_sha256,
                observation_before=obs_before_src,
                observation_after=obs_after_src,
                extra_patches=extra_patches,
            )
            samples.append(sample)
        incumbent_scored = (idx, attempt)

    return tuple(samples)


def _build_pair(
    *,
    base_idx: int,
    base_attempt: Attempt,
    fix_idx: int,
    fix_attempt: Attempt,
    goal: str,
    model_id: str,
    model_revision: str,
    weights_source: dict[str, Any] | None,
    sdk_source_sha256: str | None,
    observation_before: ObservationBundle | dict[str, Any] | None,
    observation_after: ObservationBundle | dict[str, Any] | None,
    extra_patches: tuple[dict[str, Any], ...],
) -> RepairPair:
    assert fix_attempt.evaluation is not None
    obs_before = _normalize_bundle(
        observation_before,
        motion_summary=base_attempt.observation,
        extra_patches=extra_patches,
        create_if_empty=True,
    )
    assert obs_before is not None
    obs_after = _normalize_bundle(
        observation_after,
        motion_summary=fix_attempt.observation,
        create_if_empty=False,
    )

    score_before = (
        float(base_attempt.evaluation.score)
        if base_attempt.evaluation is not None
        else None
    )
    score_after = float(fix_attempt.evaluation.score)
    delta_score = None if score_before is None else score_after - score_before
    reward = score_after if delta_score is None else delta_score

    fix_capability = (
        fix_attempt.capability.model_dump(mode="json")
        if fix_attempt.capability is not None
        else None
    )
    fix_code = fix_attempt.code
    fix_code_sha256 = (
        hashlib.sha256(fix_code.encode("utf-8")).hexdigest()
        if fix_code is not None
        else None
    )
    failure_diagnosis = _diagnose_failure(base_attempt, obs_before.feedback_patches)

    identity_payload = {
        "schema_id": SCHEMA_ID,
        "goal": goal,
        "model_id": model_id,
        "model_revision": model_revision,
        "baseline_attempt_index": base_idx,
        "fix_attempt_index": fix_idx,
        "failure_diagnosis": failure_diagnosis,
        "observation_before": obs_before.model_dump(mode="json"),
        "observation_after": obs_after.model_dump(mode="json")
        if obs_after is not None
        else None,
        "fix_capability": fix_capability,
        "fix_code_sha256": fix_code_sha256,
        "search_decisions": list(fix_attempt.search_decisions),
        "score_before": score_before,
        "score_after": score_after,
    }
    sample_id = _deterministic_sample_id(identity_payload)
    return RepairPair(
        schema_id=SCHEMA_ID,
        sample_id=sample_id,
        goal=goal,
        model_id=model_id,
        model_revision=model_revision,
        weights_source=weights_source,
        sdk_source_sha256=sdk_source_sha256,
        baseline_attempt_index=base_idx,
        fix_attempt_index=fix_idx,
        failure_diagnosis=failure_diagnosis,
        observation_before=obs_before,
        observation_after=obs_after,
        fix_capability=fix_capability,
        fix_code=fix_code,
        fix_code_sha256=fix_code_sha256,
        fix_rationale=fix_attempt.rationale,
        search_decisions=fix_attempt.search_decisions,
        score_before=score_before,
        score_after=score_after,
        delta_score=delta_score,
        reward=reward,
        verified_frozen_weights=fix_attempt.frozen_weights_verified is True,
        verified_latent_only=fix_attempt.latent_only_verified is True,
        human_feedback=bool(obs_before.feedback_patches),
    )


def _validate_samples(samples: Iterable[RepairPair]) -> tuple[RepairPair, ...]:
    if isinstance(samples, (str, bytes)):
        raise TypeError("samples must be an iterable of RepairPair")
    validated = []
    for item in samples:
        if not isinstance(item, RepairPair):
            raise TypeError("expected RepairPair instances")
        validated.append(RepairPair.model_validate(item.model_dump()))
    if not validated:
        raise ValueError("provide at least one RepairPair")
    return tuple(validated)


def export_jsonl(
    samples: Iterable[RepairPair],
    path: str | os.PathLike,
    *,
    append: bool = False,
) -> str:
    """Write ``RepairPair`` samples to JSONL safely and return the file's SHA-256 hex digest.

    Uses ``O_EXCL`` mode ``0o600`` by default, or ``O_APPEND | O_NOFOLLOW`` when
    ``append=True`` (refusing symlinks and non-regular files).
    """
    if type(append) is not bool:
        raise TypeError("append must be a boolean")
    validated = _validate_samples(samples)
    lines = [
        json.dumps(
            sample.model_dump(mode="json"),
            allow_nan=False,
            separators=(",", ":"),
        )
        for sample in validated
    ]
    payload = ("\n".join(lines) + "\n").encode("utf-8")
    dest = Path(path)
    nofollow = getattr(os, "O_NOFOLLOW", 0)

    if not append:
        return write_private_exclusive(dest, payload)

    fd = os.open(dest, os.O_RDWR | os.O_CREAT | os.O_APPEND | nofollow, 0o600)
    locked = False
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError("expected a regular file")
        if fcntl is not None:
            fcntl.flock(fd, fcntl.LOCK_EX)
            locked = True
        with os.fdopen(fd, "r+b") as stream:
            fd = -1
            try:
                stream.seek(0)
                existing = stream.read()
                if existing and not existing.endswith(b"\n"):
                    raise ValueError("existing JSONL file is missing trailing newline")
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
                stream.seek(0)
                full_bytes = stream.read()
            finally:
                if locked and fcntl is not None:
                    fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
                    locked = False
        return hashlib.sha256(full_bytes).hexdigest()
    finally:
        if fd >= 0:
            if locked and fcntl is not None:
                fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)


def load_jsonl(
    path: str | os.PathLike,
    *,
    expected_digest: str | None = None,
) -> tuple[RepairPair, ...]:
    """Read and validate a ``lsp.trajectory-sample/v1`` JSONL file once without following symlinks."""
    if expected_digest is not None and not isinstance(expected_digest, str):
        raise ValueError("untrusted dataset digest")
    raw = _read_regular_bytes(path)
    if expected_digest is not None:
        actual = hashlib.sha256(raw).hexdigest()
        if not hmac.compare_digest(actual, expected_digest):
            raise ValueError("untrusted dataset digest")
    text = raw.decode("utf-8")
    lines = text.splitlines()
    if not lines:
        raise ValueError("dataset JSONL file is empty")
    parsed = []
    for line in lines:
        if not line.strip():
            raise ValueError("blank line in dataset JSONL file")
        parsed.append(RepairPair.model_validate_json(line))
    return tuple(parsed)


def export_bundle(
    samples: Iterable[RepairPair],
    directory: str | os.PathLike,
    *,
    artifacts: Mapping[str, str | os.PathLike] | None = None,
) -> Path:
    """Export samples, optional artifact files, and a SHA-256 manifest into an exclusive directory.

    Only relative POSIX paths appear in ``samples.jsonl`` and ``manifest.json``;
    no host filesystem paths are written into the bundle.
    """
    validated = _validate_samples(samples)
    artifact_entries: list[tuple[str, bytes, str]] = []
    seen_rel: set[str] = set()
    if artifacts is not None:
        if not isinstance(artifacts, Mapping):
            raise TypeError("artifacts must be a mapping of relative name -> file path")
        for raw_name, src in artifacts.items():
            clean = _validate_relative_posix_path(raw_name)
            subpath = clean.removeprefix("artifacts/")
            _validate_relative_posix_path(subpath)
            rel_path = f"artifacts/{subpath}"
            if rel_path in seen_rel:
                raise ValueError(f"duplicate bundle artifact path: {rel_path}")
            seen_rel.add(rel_path)
            raw_bytes = _read_regular_bytes(src)
            artifact_entries.append(
                (rel_path, raw_bytes, hashlib.sha256(raw_bytes).hexdigest())
            )

    dest_dir = Path(directory)
    if dest_dir.exists() or dest_dir.is_symlink():
        raise FileExistsError(dest_dir)

    referenced: set[str] = set()
    for sample in validated:
        referenced.update(sample.observation_before.artifact_files)
        if sample.observation_after is not None:
            referenced.update(sample.observation_after.artifact_files)
    missing = sorted(referenced - seen_rel)
    if missing:
        raise ValueError(
            f"bundle is missing referenced observation artifacts: {', '.join(missing)}"
        )

    dest_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".lsp-bundle-", dir=dest_dir.parent) as scratch:
        staging = Path(scratch)
        os.chmod(staging, 0o700)
        samples_digest = export_jsonl(
            validated, staging / "samples.jsonl", append=False
        )
        manifest_artifacts: dict[str, dict[str, Any]] = {}
        for rel_path, raw_bytes, digest in artifact_entries:
            target = staging / PurePosixPath(rel_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            write_private_exclusive(target, raw_bytes)
            manifest_artifacts[rel_path] = {
                "sha256": digest,
                "bytes": len(raw_bytes),
            }

        manifest = {
            "schema_id": BUNDLE_SCHEMA_ID,
            "sample_schema_id": SCHEMA_ID,
            "sample_count": len(validated),
            "samples_file": "samples.jsonl",
            "samples_sha256": samples_digest,
            "artifacts": manifest_artifacts,
        }
        manifest_bytes = (
            json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n"
        ).encode("utf-8")
        write_private_exclusive(staging / "manifest.json", manifest_bytes)
        if dest_dir.exists() or dest_dir.is_symlink():
            raise FileExistsError(dest_dir)
        staging.rename(dest_dir)
    return dest_dir


_SFT_SYSTEM_PROMPT = (
    "You are a latent-space video and audio repair programmer for frozen diffusion models. "
    "Given a goal, failure diagnosis, and structured observations, emit a strictly latent-only "
    "repair program (capability manifest and/or Python latent intervention) without editing "
    "decoded RGB pixels or modifying model weights."
)


def to_sft_messages(
    sample: RepairPair, *, require_verified: bool = True
) -> dict[str, Any]:
    """Format a verified ``RepairPair`` into an SFT/RLVR chat training record."""
    if not isinstance(sample, RepairPair):
        raise TypeError("expected a RepairPair instance")
    if type(require_verified) is not bool:
        raise TypeError("require_verified must be a boolean")
    sample = RepairPair.model_validate(sample.model_dump())
    if require_verified and not (
        sample.verified_frozen_weights and sample.verified_latent_only
    ):
        raise ValueError(
            "refusing unverified RepairPair for SFT/RLVR export "
            "(verified_frozen_weights and verified_latent_only must both be True)"
        )

    user_payload: dict[str, Any] = {
        "goal": sample.goal,
        "model": {"id": sample.model_id, "revision": sample.model_revision},
        "failure_diagnosis": sample.failure_diagnosis,
        "observation_before": sample.observation_before.model_dump(
            mode="json", exclude_none=True
        ),
    }
    if sample.score_before is not None:
        user_payload["score_before"] = sample.score_before

    assistant_sections: list[str] = []
    if sample.fix_rationale is not None:
        assistant_sections.append(sample.fix_rationale.strip())
    if sample.fix_capability is not None:
        cap_json = json.dumps(
            sample.fix_capability, indent=2, sort_keys=True, allow_nan=False
        )
        assistant_sections.append(f"```json\n{cap_json}\n```")
    if sample.fix_code is not None:
        assistant_sections.append(f"```python\n{sample.fix_code.rstrip()}\n```")

    record = {
        "messages": [
            {"role": "system", "content": _SFT_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": json.dumps(
                    user_payload, indent=2, sort_keys=True, allow_nan=False
                ),
            },
            {"role": "assistant", "content": "\n\n".join(assistant_sections)},
        ],
        "reward": sample.reward,
        "metadata": {
            "schema_id": sample.schema_id,
            "sample_id": sample.sample_id,
            "model_id": sample.model_id,
            "model_revision": sample.model_revision,
            "weights_source": sample.weights_source,
            "sdk_source_sha256": sample.sdk_source_sha256,
            "baseline_attempt_index": sample.baseline_attempt_index,
            "fix_attempt_index": sample.fix_attempt_index,
            "score_before": sample.score_before,
            "score_after": sample.score_after,
            "delta_score": sample.delta_score,
            "verified_frozen_weights": sample.verified_frozen_weights,
            "verified_latent_only": sample.verified_latent_only,
            "human_feedback": sample.human_feedback,
            "fix_code_sha256": sample.fix_code_sha256,
            "search_decisions": list(sample.search_decisions),
            "artifact_files": list(sample.observation_before.artifact_files),
        },
    }
    return _ensure_json_safe(record, "sft_record")


__all__ = [
    "BUNDLE_SCHEMA_ID",
    "SCHEMA_ID",
    "ObservationBundle",
    "RepairPair",
    "export_bundle",
    "export_jsonl",
    "extract_repair_samples",
    "load_jsonl",
    "to_sft_messages",
]
