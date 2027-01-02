# Compose a controlled shot

A project supplies the source, subjects, timing and acceptance criteria. The SDK
checks the request, applies the operations in a common coordinate system and
reports what ran. Start with the planner before allocating a GPU.

```sh
lsp models support minimax-h3
lsp models support minimax-h3 --backend runpod
lsp plan examples/move-object --source --inputs examples/move-object/inputs.json --max-steps 0
lsp plan examples/references --inputs examples/references/inputs.json --references 2 --max-steps 30
```

Here `--source` means a source will be supplied, and `--references 2` declares
a count. Planning checks combinations, time windows, declared targets and the
denoising budget. It cannot validate file contents, detect the subject or predict
memory consumption. Use `lsp.preflight(request, ...)` for the same check in Python.
A configured `Runtime.plan(request, source=...)` reads the roles from its adapter.

## Move one subject and keep the camera independent

This example expects RGB frames and an aligned float32 subject mask supplied
by the caller. The source must contain a single continuous take and a visible
track through the active interval. Use a fresh scene for each alternative.

```python
import lsp

def plan_crossing(frames, matte):
    scene = lsp.analyze(frames, subjects={"lead": matte}, fps=24)
    lead = scene.find("lead").during(0, 124)
    goal = lsp.MotionGoal(
        min_span_x=0.5, direction="right",
        targets=(lsp.PathTarget(seconds=3, xy=(0.75, 0.3), tolerance_px=12),),
    )
    lead.through([(0, 0.10, 0.6), (72, 0.75, 0.3), (123, 0.90, 0.5)])
    lead.lock_identity().require(goal)
    scene.plan()
    return scene
```

- `lsp.analyze` returns an editable scene. Its `analysis` property exposes the
  [tracks, cuts, detection evidence, pose and relative depth](analysis.md).
  A local source MP4 or captured directory uses the H3 reader. Arrays can
  have other sizes and clocks for analysis and planning.
- Positions are normalized centers, x right and y down. `during(start, stop)`
  sets a half-open interval. `through` takes local frame indices or seconds
  with `unit="seconds"`. The last waypoint must reach the last active frame.
  [Goal](goals.md) contacts use absolute output time. `move` takes normalized
  time from 0 to 1. `framing="clip"` permits departure and re-entry.
- The default path is in final screen coordinates. Use `space="scene"` to
  project a route through a [camera move](optics.md). Pass the same immutable
  camera path to `scene.plan(camera)` and `scene.render(camera=camera)`.
  A follow shot can cancel the apparent motion. The SDK checks visible travel
  after projection.
- `rotate` takes a relative clockwise angle in degrees. `orientation` and
  `face_motion` need source headings. Combine them with `scale`, `speed`,
  `velocity` or `deform` for supplied landmark paths. A path alone says
  nothing about the orientation, joints, contact forces or shadow.
- `remove` erases a track. `copy` and `scene.replace(original, donor)`
  use an existing track as donor. Specify `scene.stack(back, front)` with
  all pasted names if destinations overlap. The order stays fixed for the
  interval. Make a separate plan when depth order changes.

## Render and measure

```python
from lsp.control import Redraw
from lsp.observation import observe_motion

def render_crossing(frames, matte, output):
    scene = plan_crossing(frames, matte)
    result = scene.render(
        redraw=Redraw("Restore the newly exposed background", steps=20),
        max_steps=20, seed=42,
    )
    result.save(output)
    return observe_motion(frames, output, subject="lead")
```

H3 rendering uses 124 frames at 24 fps and either 384 × 256 or 1344 × 768.
Without redraw the frozen VAE edits features with zero diffusion steps.
`align=True` uses [estimated background translations](alignment.md) for
temporal donors. `protect` takes a source-space subject or boolean THW
mask. `grade` takes [appearance controls](appearance.md) and an optional
source mask. Subjects are pasted from the original graded features after
the camera transform.

Default redraw selects vacated and newly exposed pixels with a narrow halo.
An explicit redraw mask uses the **output** coordinates and may also select
pasted subjects. `lock_identity()` excludes the subject from resampling.
A copy locks the retained original too. This protects cells without verifying
identity. Optional `feedback` fits a [frozen decoder](refine.md) to a visible
source region in a fixed view. A zero budget only disables denoising.
Tracking, encoding and decoder gradients still cost compute.

Inspect `evaluation`, the [recorded observations](observation.md) and the
actual frames. A tracker can follow the wrong instance. A successful spatial
check gives no verdict on anatomy, lighting, contacts, ghosting or seams.
Record the reviewed Python program with the [registry](registry.md) if it
uses local code. A sampled grid alone cannot reproduce that program.

## Use 3D evidence when available

`scene.world(cameras, axial_depth, units="m")` exposes the measured
[world tracks](world.md) to an agent. `lead.move_3d(cameras, positions,
depth=depth, scale_with_depth=True)` projects world centers, tests their
depth, and adjusts apparent size. Use one calibrated camera and one world
position per active frame. A hidden center hides the entire object. This
does not resolve partial self-occlusion or synthesize a new back view.

For a different viewpoint, use [calibrated reference views](viewguide.md).
For appearance guidance, use [native references or semantic pictures](pictures.md).
Monocular relative disparity is useful for parallax. Translating a calibrated
view needs depth in the same units as its pose.
