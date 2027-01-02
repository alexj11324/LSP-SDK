# Mid-Denoising Lookahead Search & Checkpoint Branching

`lsp.search` implements strictly latent-only search inside the frozen denoiser's sampling trajectory. It is distinct from `lsp.iteration.iterate`:

- **`lsp.iteration.iterate` (`mode="post_hoc"`)** renders complete candidate takes end-to-end before scoring and revising the program or inputs.
- **`lsp.search.LookaheadSearch` (`mode="mid_sampling"`)** tests localized latent perturbations at selected intermediate denoising steps inside a single run and commits a perturbation only when it passes `regression_guard` and beats the incumbent by strictly more than `min_gain`.
- **`lsp.search.branch_candidates` (`mode="checkpoint_branch"`)** pauses once at step `k` via `lsp.checkpoint.pause`, forks verified candidate checkpoints via `lsp.checkpoint.fork_checkpoint`, resumes each branch through the exact saved video and audio scheduler clocks, and keeps the winning branch.

All operations act exclusively on frozen-model latent tensors; RGB frames are never painted, warped, or composited back into the render.

## Localized Perturbations (`vary_noise`)

```python
from lsp.search import vary_noise

candidates = vary_noise(
    z,
    mask=edit_mask,   # bool tensor: full shape, (1, 1, T, H, W), (T, H, W), or (2, T)
    count=8,
    seed=42,
    strength=0.15,
    sigma=0.65,       # optional flow noise level in [0, 1]
)
```

- Every cell outside `mask` is guaranteed **bit-for-bit identical** to `z` (including `bfloat16`/`float16`).
- Each trial `1..count` uses an isolated `torch.Generator` seeded deterministically from `(seed, trial_index)` so trials do not depend on `count` or global RNG state.
- When `sigma` is supplied, the perturbation weight scales as `strength * sigma` with a variance-preserving spherical mix.

## Fast Clean Estimates (`flow_preview_x0`)

```python
from lsp import MODELS
from lsp.search import flow_preview_x0, make_x0_preview

# Standard rectified flow (v = eps - x0): x0 = z - sigma * v
x0 = flow_preview_x0(z, velocity, sigma, direction="noise")

# MiniMax-H3 native data-ward velocity (v = x0 - eps): x0 = z + sigma * v
x0_h3 = flow_preview_x0(z, velocity, sigma, direction="data")

# Or infer direction fail-closed from model / scheduler (no silent default)
x0_h3_inferred = flow_preview_x0(z, velocity, sigma, model=MODELS["minimax-h3"])
preview = make_x0_preview(
    predict_velocity, scheduler=pipe.scheduler, decode_fn=decode_clip
)
```

`flow_preview_x0` and `make_x0_preview` fail closed if neither an explicit `direction` (`"data"` or `"noise"`) nor a supported `model`/`scheduler` (`MiniMax-H3` / `MiniMaxH3Scheduler` -> `"data"`, `FlowMatchEulerDiscreteScheduler` -> `"noise"`) is supplied.

`LookaheadSearch` accepts any pluggable `preview(candidate_z, step, sigma)` callable—1-step `x0` estimation, a short rollout, or a local-clip VAE decode preview.

## Mid-Sampling Hook (`LookaheadSearch`)

```python
from lsp.search import LookaheadSearch

search = LookaheadSearch(
    search_steps=(6, 12, 18),
    trials=8,
    mask=edit_mask,               # static bool tensor or mask(z, step, sigma, inputs)
    preview=preview_fn,           # (candidate_z, step, sigma) -> preview
    scorer=score_preview,         # (preview) -> finite float
    regression_guard=keeps_scene, # (candidate_preview, baseline_preview) -> bool
    min_gain=0.018,
    max_evaluations=27,
    seed=42,
    strength=0.15,
)

# Drop directly into Runtime.execute (or compose with lsp.scene.compose)
result = runtime.execute(request, hook=search, capture=True)

# Or drive inside a custom denoising loop
z, decision = search.search_step(z, step=6, sigma=0.72)
```

At each active step:

1. Evaluates the current latent `z` once (`current_score`).
2. Draws up to `min(trials, remaining_budget)` localized perturbations strictly inside `mask`.
3. Runs `preview` on a clone of each candidate; if `regression_guard(candidate_preview, baseline_preview)` returns `False`, records the 1-based trial index in `rejected_regressions` and skips `scorer`.
4. Switches `z` to the highest-scoring passing trial **only if** `best_score > current_score + min_gain`. Otherwise keeps `z` (`selected_index == 0`, `gain == 0.0`).
5. Records every step as a frozen, JSON-serializable `SearchDecision` (with per-trial `SearchTrial` entries) in `search.decisions`.

## Verified Checkpoint Forking & Branching

Use `lsp.checkpoint.fork_checkpoint` to branch a saved joint H3 checkpoint without touching the original file:

```python
from lsp.checkpoint import fork_checkpoint, pause
from lsp.search import BranchVariation, branch_candidates, vary_noise

digest = pause(runtime, request, "runs/step10.safetensors", after_step=10)

# Low-level verified fork (enforces SHA-256, frozen contract, float32 layout, O_EXCL 0o600)
branch_digest = fork_checkpoint(
    "runs/step10.safetensors",
    "runs/branch1.safetensors",
    expected_digest=digest,
    edit_latents=lambda z: vary_noise(z, mask=edit_mask, count=1, seed=101)[0],
)

# High-level fan-out from the exact same verified checkpoint
outcome = branch_candidates(
    runtime,
    request,
    "runs/step10.safetensors",
    expected_digest=digest,
    variations=[
        BranchVariation(
            edit_latents=lambda z, s=s: vary_noise(z, mask=edit_mask, count=1, seed=s)[0],
            label=f"trial-{s}",
            seed=s,
        )
        for s in range(1, 9)
    ],
    scorer=score_result,
    regression_guard=keeps_scene,
    min_gain=0.018,
    capture=True,
)
```

`branch_candidates` validates the source checkpoint and writes every candidate branch checkpoint *before* spending denoising steps. The original checkpoint file is never modified, and both video and audio scheduler clocks resume identically from `next_step`.

## Guarded Post-Hoc Iteration (`lsp.iteration.iterate`)

`lsp.iteration.iterate` now accepts optional `min_improvement: float = 0.0` and `regression_guard(candidate_result, best_result) -> bool` with 100% backwards-compatible defaults, and tags both `Iteration` and every `Attempt` with `mode="post_hoc"` so post-hoc search traces stay distinct from `mid_sampling` and `checkpoint_branch` decisions.
