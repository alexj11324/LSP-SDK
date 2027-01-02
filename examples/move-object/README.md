# Move a tracked object

The SDK takes a box and a path from the caller. A project program decides which subject to move, which features to protect, when to move it, and what path to request. The SDK does not detect collisions or choose the desired motion.

Use a stationary shot with one continuously visible subject. The H3 adapter accepts native durations from 124 to 345 frames on the `17*n + 5` grid (5.2–14.4 s at 24 fps, defaulting to 124 frames in this example), at either 384 × 256 or 1344 × 768. `target_region` is a normalized left, top, right, bottom box on the first frame of the edit. `path` contains absolute centers as normalized time, x and y. Right and down are positive. The first point is at time 0 and the last at 1. The portable default keeps the subject in the picture. Set `framing="clip"` for intentional departure and re-entry. The caller can change or omit the example's goal when requesting a different motion.

```python
from pathlib import Path
from lsp import Inputs, MotionGoal, PathTarget
from lsp.motion import plan_rebound

# These values illustrate a caller-specified event in a fixed camera shot.
path = plan_rebound((0.82, 0.67), (0.12, 0.13), contact_frame=72, gravity=0.12)
inputs = Inputs(
    prompt="Preserve all other motion.",
    target_region=(0.79, 0.62, 0.85, 0.72),
    resolution="1344x768",
    path=path,
    goal=MotionGoal(
        min_span_x=0.5,
        direction="left",
        targets=(
            PathTarget(seconds=3, xy=(0.12, 0.13), tolerance_px=12),
            PathTarget(frame=123, xy=path[-1][1:], tolerance_px=16),
        ),
    ),
)
Path("motion.json").write_text(inputs.model_dump_json())
```

The example uses a horizontal contact normal in image space. Gravity is in image heights per second squared. Frame 72 is 3 s from frame zero. Supply the surface normal and restitution for your own shot. To plan floor contact, pass the center's lower limit as `ground_y`. An arbitrary sampled path works without a physics planner.

```sh
lsp plan examples/move-object --source --inputs motion.json --max-steps 0
lsp run examples/move-object --source source.mp4 --inputs motion.json \
  --max-steps 0 --capture --output runs/motion
```

The default uses the frozen video encoder and decoder on a CUDA device. It runs no diffusion steps. The SDK tracks the object, estimates visible background across time and translates masked features separately for the three causal filter taps. The background estimate uses observed encoder responses. The SDK decodes the resulting latent sample directly, without restoring original pixels. Earlier exports that blended the source back into the result cannot verify this workflow. The input tracker supplies `motion.source`. The caller's requested plan supplies `motion.target`. Measure actual travel on the saved output.

The supplied [input](inputs.json) spans 70% of the width in the plan. The
minimum span and both position tolerances belong to this example. A contact
and a later return point constrain the rebound more than the endpoint alone.
For a precise, subtle edit set your own [goal](../../docs/goals.md). For a full crossing with no specified distance, use `MotionGoal.crossing("left")` or `MotionGoal.crossing("right")`.

## Compose and constrain

- Set `program.motion_frames` to a half-open interval of zero-based indices, such as `[12, 92]`, to restrict the feature intervention to that interval. Encoding and decoding can still affect adjacent frames. Times along the path span this interval. Supply any `protect` tracks in absolute shot frames.
- Supply `angles` in clockwise degrees or positive `scales`, one value or one per active frame. Pass cumulative `camera_offsets` to [align background donors](../../docs/alignment.md). To move the viewpoint itself, use [scene composition](../../docs/control.md).
- For local denoising, set `program.repair` in (0, 1], give the capability at least two steps and raise the caller's budget accordingly. The sampler anchors destination and protected cells while repairing the old footprint and nearby cells.
- For a caller-owned tracker and custom motion law, pass its mask, path and background taps to `lsp.object_motion.object_transport`. The H3 workflow sets `margin=2` to move the spatial filter response and soft edges around the track. A zero margin is appropriate for features already confined to the mask. Supply the returned editors to `lsp.scene.encode` with `separate_time=True`.

A fixed-view background estimate can fail under parallax, occlusion or lighting changes. The operator translates the observed appearance. It does not infer new poses, spin, contact shadows, forces, or the geometry of a hidden object. Inspect the rendered frames before accepting the result.

## Check the result

```sh
lsp observe runs/motion --source source.mp4 --save
```

[Observation](../../docs/observation.md) tracks the exported pixels with SAM2 by default.
The command exits unsuccessfully on a missed goal. Use an independent output
box with `--box LEFT TOP RIGHT BOTTOM` when needed. Omit `--save` for
partially visible tracks.

Compare the source and exported video at matching frame numbers. Check the vacated region, body heading, ground contact, shadow and occlusion order. Verify that parts such as wheels stay attached and follow a background landmark outside the edit. Track the subject again in the decoded output. Keep the measured centers separate from the requested path, especially when a tracker loses a fast or partially occluded subject.

For a complete in-frame single edit, `--save` writes `measurements.json` beside `run.json`. Keep the original track, target and observations separate in a synchronized review. Leave the exported video untouched.
