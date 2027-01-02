# Verifiable Repair Trajectory & SFT/RLVR Dataset Exporter

`lsp.dataset` turns verified latent-programming repair loops (`Iteration`, `LookaheadSearch`, `FeedbackPatch`, and executable Python `fix_code`) into reproducible `lsp.trajectory-sample/v1` records ready for SFT or RLVR distillation of smaller one-shot repair models.

## Recording Verifiable Attempts in `lsp.iteration.iterate`

`Candidate` accepts optional `code: str | None = None` and `rationale: str | None = None`. During `iterate(...)`:

- Non-empty `candidate.code` is stored on `Attempt.code` alongside its UTF-8 SHA-256 (`Attempt.code_sha256`), and `candidate.rationale` on `Attempt.rationale`.
- After `runtime.execute(...)`, `Attempt` derives:
  - `frozen_weights_verified`: `True` iff `weights_before` and `weights_after` are matching non-empty digests; `False` if mutated or malformed; `None` on mock adapters without weight digests.
  - `latent_only_verified`: `True` iff `decoded_frames_sha256` is present and no legacy pixel-editing keys (`rgb_seam_width`, `sample_stage`) appear; `False` if legacy pixel keys are present; `None` on mock adapters.
  - `search_decisions`: serialized `SearchDecision` dicts captured from hooks exposing `.decisions` (such as `lsp.search.LookaheadSearch`).

## Extracting Anti-Cheat Filtered Repair Pairs

```python
from lsp.dataset import (
    ObservationBundle,
    export_bundle,
    export_jsonl,
    extract_repair_samples,
    load_jsonl,
    to_sft_messages,
)

samples = extract_repair_samples(
    iteration,
    goal="Keep railing intact while adding fireworks to the sky",
    model_id=capability.model.id,
    model_revision=capability.model.revision,
    observation_before=ObservationBundle(
        frames=124,
        fps=24.0,
        size=(1344, 768),
        artifact_files=("artifacts/before-062.png",),
    ),
    feedback_patches=patches,
    require_verified=True,  # default anti-cheat RLVR gate
)
```

With `require_verified=True` (the default), `extract_repair_samples` keeps only `(baseline/failure -> improved fix)` transitions where:

1. `frozen_weights_verified is True`
2. `latent_only_verified is True`
3. `rejected_regression is False` and `error is None`
4. `score_after > score_before` whenever the baseline had a score
5. At least one of `fix_capability` or `fix_code` is present (and `fix_code_sha256` matches UTF-8 `fix_code`).

Each emitted `RepairPair` receives a deterministic `sample_id`, `delta_score`, `reward`, and `human_feedback` flag.

## Safe Persistence & Privacy-Safe Bundles

```python
# JSONL export (O_EXCL 0o600; append=True uses O_APPEND | O_NOFOLLOW)
digest = export_jsonl(samples, "datasets/repairs.jsonl")
loaded = load_jsonl("datasets/repairs.jsonl", expected_digest=digest)

# Self-contained bundle with relative POSIX paths only (zero host paths leaked)
bundle_dir = export_bundle(
    samples,
    "datasets/bundle-001",
    artifacts={"before-062.png": local_keyframe_png},
)

# SFT / RLVR chat record: {"messages": [...], "reward": ..., "metadata": {...}}
sft_record = to_sft_messages(samples[0])
```

- `ObservationBundle.artifact_files` and `export_bundle(..., artifacts=...)` accept only clean relative POSIX paths—leading `/`, backslashes, drive letters, `..`, and NUL bytes are rejected.
- `load_jsonl` reads once via `O_RDONLY | O_NOFOLLOW` + `S_ISREG` and verifies `expected_digest` before UTF-8 decoding or JSON parsing.
- `export_bundle` creates an exclusive `0o700` directory containing `samples.jsonl`, copied `artifacts/`, and `manifest.json` with SHA-256 checksums and zero host filesystem paths.
