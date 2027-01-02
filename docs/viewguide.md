# Route calibrated reference latents into a target camera

`lsp.viewguide` uses calibrated cameras in a shared coordinate system. The inputs can differ in resolution and focal length. Each `View` takes an RGB uint8 image, a `Camera`, and optional keyword arguments `depth` and `mask`. The Boolean mask marks valid observations. Depth is positive distance along the camera's forward axis, in the same units as camera translations. Mask out missing or invalid measurements.

```python
from lsp.viewguide import View, project_views

views = [View(image_a, camera_a, depth=z_a, mask=valid_a),
         View(image_b, camera_b, depth=z_b, mask=valid_b)]
guide = project_views(views, target_camera)
missing = ~guide.known
```

Planning computes visibility and source indices without projecting RGB. Calibrated views are separate from [native image references and semantic pictures](pictures.md). With depth, each valid source pixel center becomes a world point. Each target location records the nearest point in front of its camera. Equal depths favor the earliest reference, then the first source pixel in row order. Point samples leave holes when a surface was hidden or is magnified. The projector does not stretch or interpolate neighboring foreground over those holes.

For a panorama or pure camera rotation, references taken at the target's optical center can omit depth. For each uncovered target ray, the projector records the corresponding source index in the most front-facing valid reference. A translated reference requires its own depth map.

```python
views = [View(front, camera), View(right, camera.turn(yaw=60))]
guide = project_views(views, camera.turn(yaw=30))
```

- `guide.known` is a target-sized Boolean visibility map.
- `guide.index` identifies the row-major pixel index in the selected source image, or −1 for a missing observation. There is no projected RGB image.
- `guide.depth` stores target-axis depth. Uncovered pixels and observations without depth have NaN depth.
- `guide.source` holds the zero-based reference index or -1 where no reference supplied a sample.

These observations assume consistent geometry across references. Supply registered poses and axial depths in the same units. A monocular relative-depth estimate alone cannot supply those distances.

## Plan and redraw a shot

```python
import lsp
from lsp.control import Redraw

# Set this threshold for the project. Each target is checked independently.
plan = lsp.from_views(views, target_cameras, min_coverage=0.8)
print(min(plan.coverage), max(plan.coverage))
if plan.missing.any():
    result = plan.render(
        redraw=Redraw("Fill the exposed edges in the same light", steps=24),
        max_steps=24,
    )
else:
    result = plan.render()
```

Planning rejects a target with zero coverage or coverage below the chosen
threshold. Render with 124 target cameras at 24 fps on one supported H3
canvas, either 384 × 256 or 1344 × 768. Each reference that supplies latent
cells must have width and height divisible by 16. Keep the references and
calibration unchanged between planning and rendering.

The plan samples the source and index maps at offset 8 in each 16 × 16
target cell at the end of each H3 causal window. The frozen VAE encodes each
contributing original image separately. The SDK routes normalized latent
vectors from the corresponding source cells into the target grid. Unassigned
cells start at zero. No RGB draft is projected, filled or encoded.

Missing coverage requires a redraw instruction. By default the SDK expands
the missing region by two pixels on the selection mask. A custom mask must
cover every missing location. The sampler fully releases latent cells
covering gaps and applies the chosen strength elsewhere in the selection.
A redraw needs editable cells and some retained context. Complete coverage
permits direct VAE decoding without denoising.

Inspect `plan.report()` or `result.metrics["views"]`. The intervention
stage is `vae.normalized_latents`. The report records camera poses,
reference digests, coverage by target frame and the total missing pixel
count. Each reference records `assigned_pixels` for geometric matches and
`assigned_cells` for actual latent assignments. A reference with zero
assigned cells contributes no encoded features. Counts accumulate across
frames, so repeated poses can increase totals without exposing new surfaces.
Coverage measures visibility under the supplied calibration. It cannot
validate that calibration or the appearance of generated regions.
