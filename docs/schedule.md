# Continuous spatio-temporal schedules, hole completion and drift alignment

All primitives below operate strictly inside the frozen model's normalized latent
tensors (no RGB pixel compositing, warping, or re-encoding).

## Continuous spatio-temporal `g(t, h, w)` schedules

In MiniMax-H3's rectified-flow schedule, global noise level `s` steps from `1` to `0`
(`t = 1 - s`). A continuous schedule map `g(t, h, w)` in `[0, 1]` assigns every latent
region its own noise trajectory `sigma_p = g_p * s`:

- **Initial mix (`program.start`)**: `z = (1 - g * s) * source + (g * s) * noise`
  (which is `(1 - g) * source + g * noise` at `s = 1`). Cells with `g == 0` are
  held at H3's clean conditioning level `keyframe_noise_aug` (`0.999`).
- **Per-patch DiT timestep**: each 2×2 H3 video patch receives
  `time_p = 1 - g_p * s`, clamped at `max(t, keyframe_noise_aug)` so `g == 0`
  patches stay at the clean anchor clock while `g == 1` patches keep the global
  clock `t`. Distinct timesteps are packed via `torch.unique(..., return_inverse=True)`.
  Pass `timestep_bins` (e.g. `64`) to quantize interior `(0 < g < 1)` patch clocks
  while preserving `g == 0` and `g == 1` exactly.
- **Per-step scaled update**: after each Euler step `z_model_next`, every cell updates
  proportionally to its weight, `z_next = z_prev + g * (z_model_next - z_prev)`,
  and `g == 0` cells are re-anchored after every step (exact `source` at `sigma == 0`).
  Conditioning prefix rows (`FL2VA` keyframes), text rows, and audio rows stay isolated.

### Building and validating `g(t, h, w)` (`lsp.regions`)

```python
from lsp.regions import (
    moving_envelope,
    patch_schedule,
    resolve_schedule_grids,
    schedule_map,
    temporal_ramp,
    validate_schedule,
)

# H3 cell grid is (37, 48, 84) at 1344x768 or (37, 16, 24) at 384x256.
# Patch grid is (37, 24, 42) or (37, 8, 12).
env = moving_envelope(
    (37, 48, 84),
    path=((0.0, 0.25, 0.5), (1.0, 0.75, 0.5)),
    radius=0.18,
    value=1.0,
    base=0.15,
    feather=0.10,
)
ramp = temporal_ramp(37, start=4, stop=12, low=0.0, high=1.0, kind="cosine")
g = schedule_map((37, 48, 84), base=0.0, layers=[env], temporal=ramp)

validate_schedule(g, shape=(37, 48, 84))
g_patch = patch_schedule(g, reduce="max")  # or reduce="mean"
cell_g, patch_g = resolve_schedule_grids(g_patch, (37, 48, 84), reduce="max")
```

Both `"max"` and `"mean"` cell-to-patch reductions preserve `g_patch == 0` if and
only if all four cells in the 2×2 patch are zero.

### Running a continuous schedule (`lsp.h3` / `lsp.latent`)

Use `scheduled_guide` with `Runtime.run` / `Runtime.execute` (automatically wired
through H3's clean anchor context), or wrap `generate` / `pipe` directly with
`scheduled_context`:

```python
from lsp.h3 import SchedulePlan, scheduled_context, generate
from lsp.latent import scheduled_guide

# Option 1: Runtime hook
hook = scheduled_guide(
    source,
    g,
    seed=request.seed,
    reduce="max",
    timestep_bins=64,
    align_drift=True,
)
result = runtime.execute(request, hook=hook, capture=True)

# Option 2: Direct context manager around H3 generate()
plan = SchedulePlan(source, g, seed=request.seed, align_drift=True)
info = {}
with scheduled_context(pipe, request, plan, info):
    frames = generate(pipe, request, lambda p, i, t, v: {})
```

Existing `clean_context` and `Sample.guide(..., clean=True)` map linear release strengths onto H3's shifted sigma curve via `lsp.h3.shift_threshold(strength, shift=flow_shift)` (so `strength=0.65` releases across ~65% of denoising steps under `shift=12.0`), and both `clean_context` and `SchedulePlan` conservatively lock any 2×2 spatial patch touching a locked (`0`) cell so no 96-dim `proj_in` token mixes clean and noisy latents. `scheduled_context` and `clean_context` also reject Ref2VA pipelines (`pipe.transformer is None`) and `stochastic_sampling=True` schedulers.

## Latent drift alignment (`lsp.ops.align_drift`)

Iterative or partial denoising can introduce low-frequency per-channel mean and
variance drift relative to the source draft. `align_drift` aligns channel mean and
standard deviation in float32 using statistics measured over `mask` (or all cells
when `mask=None`), without touching pixels:

```python
from lsp.ops import align_drift

aligned = align_drift(
    new_latents,
    draft_latents,
    mask=anchor_mask,   # bool (T, H, W) or (1, 1, T, H, W)
    mode="mean_std",    # or "mean"
    strength=1.0,
    per_frame=False,
)
```

Enabling `align_drift=True` on `SchedulePlan` / `scheduled_guide` / `complete_holes`
measures affine drift over locked anchor cells from pre-clamp `z_model_next` against
the anchor reference (never fighting editable content when `align_mask=None`, and
no-oping cleanly if no locked cells exist) — or over an explicit `align_mask` — then
applies the affine correction to `z_next` before re-anchoring `g == 0` cells.

## Bidirectional latent-time hole completion and safe splicing (`lsp.latent`)

`hole_release` and `complete_holes` resample one or more strictly interior time
intervals while keeping the leading prefix, any interior anchors between holes,
and the trailing suffix locked to clean context latents so H3 attends bidirectionally
to both past and future anchors:

```python
from lsp.latent import complete_holes, hole_release, splice_latents

# Single hole (7, 23) or multiple holes [(4, 11), (19, 25)] in a 37-slice H3 clip
release = hole_release(37, [(4, 11), (19, 25)], shape=(48, 84), feather=1)
hook = complete_holes(
    source,
    [(4, 11), (19, 25)],
    seed=request.seed,
    feather=1,
    strength=1.0,
    align_drift=True,
)
result = runtime.execute(request, hook=hook, capture=True)

# Copy only selected latent time or space slices onto a clone of base
combined = splice_latents(source, result.sample, [(4, 11), (19, 25)])
sub_box = splice_latents(source.grid, result.sample.grid, (7, 23, 8, 40, 12, 72))
```

- `feather > 0` tapers release weights **inward** inside each hole so anchor slices
  never unlock.
- `spatial_mask` optionally restricts hole editing to a boolean `(H, W)` or
  `(T, H, W)` region inside the holes.
- `splice_latents` enforces exact shape, dtype, device, and finiteness via
  `lsp.ops.checked`, rejects out-of-bounds or strided slices, and never mutates
  `base` or `patch` in place.
