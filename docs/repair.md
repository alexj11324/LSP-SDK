# Local repair

Use `lsp.repair` on one static or motion-aligned shot at a time. It takes local
tensors or NumPy arrays for evidence and requires PyTorch. No tracker, model
download or generation runs during inspection.

## Automatically repair H3 background flicker

Use a trusted, time- and view-aligned reference for the same 124-frame shot.
Pass RGB PIL frames or a CPU uint8 THWC array. Protect any intentional edits or
unreliable reference areas. Split at cuts and check alignment before calling.
The SDK cannot infer whether an unmarked, one-frame flash was intentional.

```python
from lsp.repair import auto_repair
from lsp.scene import decode

sample, report = auto_repair(
    vae, sample, reference_frames,
    subject=observed, expected=planned, source=original,
    occluder=foreground, protect=locked,
)
frames = decode(vae, sample)
```

All masks are optional. Use the same silhouettes and translation `path` as
in the inspection API below. `protect` must be boolean THW. An `occluder` on
its own protects the foreground. The original silhouette requires a target
or observed subject. When supplying `source`, use the original clip as the
reference so `ghost` measures resemblance to the source. Shape, occlusion,
disocclusion and ghost evidence is reported for review only. The original
clip cannot show the background hidden behind a moved object.

The first full decode identifies isolated spikes. A candidate must differ
from its reference by at least `threshold` (default 0.12) in one channel.
Both decoded neighbors must match that reference within half the threshold
in every channel. The union of all masks excludes sites in any of the three
frames and vetoes whole H3 cells in the loss and latent update.

[`refine_region`](refine.md) fits the remaining sites through the frozen
float32 decoder. Only selected latent cells can change. `iterations` defaults
to 2 and accepts 1–8. `max_delta` defaults to 0.04 and accepts (0, 1]. A
second full decode verifies a proposed change. On the initial selection,
both reference MSE and MSE to the mean of the decoded neighbors must strictly
decrease. Whole-clip reference MSE cannot increase. New confirmed spikes or
any RGB8 change under a locked mask reject the candidate. A failed check or
an empty selection returns the original sample unchanged.
No RGB is repaired, pasted back or encoded in this loop.

The JSON-compatible report includes `applied`, `reason`, intervention
`stage`, mask and reference hashes, editable cell count, actual iteration
count and maximum accepted change. `before` and `after` contain detection
counts, `confirmed` sites and normalized `clip_mse`. The fixed-site
`before_mse`, `after_mse` and corresponding flicker errors are null without
a writable target. `candidate` records the attempted full decode, including
when rejected. A smaller error can leave some spikes above the threshold.
Review the final decode before delivery. The offline tests use a tiny,
randomly initialized H3 and establish no production quality or memory budget.

## Inspect a draft

`detect_artifacts(rgb, ...)` accepts THWC RGB in uint8 or floating [0, 1].
Evidence masks are matching THW booleans or floating mattes in [0, 1] thresholded
at 0.5. The result contains boolean THW tensors for the available checks. These
are candidates for review. A flash, a legitimate pose change, a similar-colored
background or an inaccurate matte can produce a false positive.

| Key | Evidence and interpretation |
| --- | --- |
| `flicker` | An interior frame differs from its neighbors' mean by at least `threshold` (default 0.12) in any RGB channel while neighbors agree within half that threshold. Supplied silhouette and occluder transitions suppress this signal. |
| `shape` | The measured `subject` and intended `expected` silhouettes disagree outside known occluders. |
| `occlusion` | The measured subject overlaps a supplied `occluder` that should be in front. |
| `disocclusion` | The original `source` silhouette covers pixels outside the intended silhouette (or the measured subject if no prediction is available) and outside known occluders. Newly exposed background may already be correct. |
| `ghost` | The draft at newly exposed pixels still resembles the original `reference` RGB within the threshold in every channel. Both clips must be aligned and on the same device. |

For a translation, supply `source` and `path=inputs.path` in place of `expected`.
The path uses normalized (time, x, y) tuples from time 0 to 1 across the inspected
frames. Every source frame needs a visible subject. The projection moves each
silhouette by its centroid offset. Supply explicit expected masks for shape
changes or occlusion. Inspect only the motion interval when using an interval
path, then place the selected pixels back into a full-length mask before H3 pooling.

## Choose what to change

Given aligned RGB frames, a boolean review area, hand-painted additions and a
protected foreground, combine evidence before writing any features.

```python
from lsp.repair import detect_artifacts, repair_release, restore_temporal

issues = detect_artifacts(rgb, subject=subject)
selected = (issues["flicker"] & review_area) | manual
fixed = restore_temporal(features, selected, protect=protected)
```

Here `features` is a floating BCTHW tensor with the same THW as the boolean masks.
For each selected location, the operation linearly interpolates between the
nearest unselected, unprotected times in the original tensor. One donor suffices
at a boundary. Without donors it keeps the original. Set `strength` in [0, 1]
for partial correction. There is no motion estimation or cut detection. Split
at cuts and align moving features first. Pass the whole temporal span needed
for recovery, since an encoder chunk cannot access donors outside that chunk.

## Release H3 cells

For an H3 `Sample`, pool the full pixel mask before using the latent grid.

```python
release = repair_release(selected, protect=protected, strength=0.35)
if release.any():
    guide = sample.guide(release, seed=seed)
    # Alternatively, use a matching denoising capability ending at the final step.
    hook = sample.repair(capability, seed=seed, mask=release > 0, reset=0.35)
```

Pick one hook for a run. The float32 release map controls when guide cells
unlock. The boolean repair mask selects cells and `reset` separately controls
re-noising. For deterministic latent recovery use
`restore_temporal(sample.grid, release > 0, protect=repair_release(protected) > 0)`.

Each H3 cell spans 16×16 pixels and one causal time window. Even a single
protected pixel vetoes the whole cell, including selections on another frame
in that window. An empty release means skip denoising. Unselected feature or
latent values stay fixed at the repair boundary. Decoding and later processing
can still affect nearby RGB pixels.

## Plan human-feedback localized defect repairs

When a human reviewer flags specific frames and normalized boxes (for example,
an untouched paint edge or a localized wrist blur), represent each review note
as a `FeedbackPatch` and map all patches to H3 latent slices with
`plan_feedback_repair`:

```python
from lsp.repair import FeedbackPatch, plan_feedback_repair

patches = [
    FeedbackPatch(
        frame_span=(17, 26),
        region_xyxy=(0.25, 0.25, 0.5, 0.5),
        defect="unpainted_edge",
        instruction="Brush has not touched this edge yet; complete stroke.",
        strength=0.85,
        protect_margin_px=16,
    ),
]
plan = plan_feedback_repair((124, 256, 384), patches, protect=locked, fps=24)
if plan["actionable"]:
    guide = sample.guide(plan["release"], seed=seed)
```

`plan_feedback_repair` maps pixel `frame_span` and normalized `region_xyxy` to
exact H3 causal latent slices and spatial cells, dilates any `protect` mask by
each patch's `protect_margin_px` before pooling, and builds a continuous
float32 `release` tensor that is strictly `0` on protected cells and outside
flagged patches. The returned dict is an audit record marked with
`human_intervention: True`, per-patch slice/box/time metadata, `editable_cells`,
`protected_cells`, `protected_blocked_cells`, `latent_slices`, and
`affected_frame_spans`. If `protect` covers the entire flagged patch, the
planner fails closed with `actionable: False`, `reason: "empty_editable_region"`,
an explicit `notice`, and an all-zero `release` tensor.
