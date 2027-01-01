# Move a tracked object

The SDK takes a box and a path from the caller. A project program decides which subject to move, which features to protect, when to move it, and what path to request. The SDK does not detect collisions or choose the desired motion.

Use a stationary shot with one continuously visible subject. The H3 adapter accepts 124 frames at 24 fps, either 384 × 256 or 1344 × 768. `target_region` is a normalized left, top, right, bottom box on the first frame of the edit. `path` contains absolute centers as normalized time, x and y. Right and down are positive. The first point is at time 0 and the last at 1. The whole subject must stay in the picture.

```python
from pathlib import Path
from lsp import Capability, Inputs
from lsp.motion import plan_rebound

# These values illustrate a caller-specified event in a fixed camera shot.
path = plan_rebound((0.82, 0.67), (0.12, 0.13),
                    contact_frame=72, gravity=0.12)
inputs = Inputs(prompt="Preserve all other motion.",
                target_region=(0.79, 0.62, 0.85, 0.72),
                resolution="1344x768", path=path)
Path("motion.json").write_text(inputs.model_dump_json())
```

The example uses a horizontal contact normal in image space. Gravity is in image heights per second squared. Frame 72 is 3 s from frame zero. Supply the surface normal and restitution for your own shot. To plan floor contact, pass the center's lower limit as `ground_y`. An arbitrary sampled path works without a physics planner.

```sh
lsp run examples/move-object --source source.mp4 --inputs motion.json \
  --max-steps 0 --capture --output runs/motion
```

The default uses the frozen video encoder and decoder on a CUDA device. It runs no diffusion steps. The SDK tracks the object, estimates visible background across time and translates masked features separately for the three causal filter taps. The decoded result is blended locally with the input to limit changes outside the edit. The recorded `motion.source` comes from the input tracker. `motion.target` is the requested plan, not a measurement of the output.

## Compose and constrain

- Set `program.motion_frames` to a half-open interval of zero-based indices, such as `[12, 92]`, to leave earlier and later frames alone. Times along the path span this interval. Supply any `protect` tracks in absolute shot frames.
- For local denoising, set `program.repair` in (0, 1], give the capability at least two steps and raise the caller's budget accordingly. The sampler anchors destination and protected cells while repairing the old footprint and nearby cells.
- For a caller-owned tracker and custom motion law, pass its mask, path and background taps to `lsp.object_motion.object_transport`. The H3 workflow sets `margin=2` to move the spatial filter response and soft edges around the track. A zero margin is appropriate for features already confined to the mask. Supply the returned editors to `lsp.scene.encode` with `separate_time=True`.

A fixed-view background estimate can fail under parallax, occlusion or lighting changes. The operator translates the observed appearance. It does not infer new poses, spin, contact shadows, forces, or the geometry of a hidden object. Inspect the rendered frames before accepting the result.

## Check the result

Compare the source and exported video at matching frame numbers. Check the old position for leftover edges, verify that parts such as wheels stay attached, and follow a background landmark outside the edit. Track the subject again in the decoded output. Keep the measured centers separate from the requested path, especially when a tracker loses a fast or partially occluded subject.

To prepare a [Studio](https://github.com/alexj11324/LSP-Studio) review, place the independent observations in `measurements.json` beside `run.json`. Use `frames: 124`, `fps: 24` and an `observed` array of normalized `[x, y]` pairs for the motion window, in order. Include `source_sha256` and `sha256` for the original and rendered files. From a Studio checkout containing `scripts/motion-review.mjs`, pass that script the original video, the run directory and a new project path. The player can then display both tracks together without drawing over the exported video.
