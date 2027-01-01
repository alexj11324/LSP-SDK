# Local repair

Use `lsp.repair` on one static or motion-aligned shot at a time. It takes local
tensors or NumPy arrays for evidence and requires PyTorch. No tracker, model
download or generation runs during inspection.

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
