# Plan motion in a moving shot

`plan_path` returns normalized `(time, x, y)` keyframes for [Inputs.path](../src/lsp/contracts.py). For a fixed camera, the [red ball example](../examples/move_ball.py) can use a constant-velocity path across Wan's 17 frames.

```python
from lsp.motion import plan_path

path = plan_path((0.22, 0.54), (0.78, 0.54), frames=17)
```

For a moving camera, supply the **apparent displacement of the background** from a common reference in each frame. A background point that shifts right by 8 pixels in a 320-pixel image has offset `(8 / 320, 0)`. Use cumulative offsets, with positive x to the right and positive y down.

This CPU example uses synthetic masks and the SDK's GPU extra. It removes a stepped pan before planning an arc, then restores the pan for the [encoder edit](scene.md).

```python
import numpy as np
from lsp import Inputs
from lsp.motion import plan_path, track_centroids
from lsp.transport import FeatureTransport, move_features

frame = np.arange(17)
pan = frame // 4
offsets = [(dx / 32, 0) for dx in pan]
masks = np.zeros((17, 16, 32), dtype=bool)
masks[frame, 8, 6 + frame + pan] = True

stable = track_centroids(masks, camera_offsets=offsets)
target = plan_path(stable[0], stable[-1], len(masks),
                   acceleration=(0, 1), camera_offsets=offsets)
source = tuple((i / 16, *xy) for i, xy in enumerate(track_centroids(masks)))
inputs = Inputs(prompt="ball", target_region=(0.45, 0.4, 0.55, 0.6), path=target)
edit_features = move_features(FeatureTransport(source_path=source), inputs, len(masks))
```

Pass `edit_features` to `lsp.scene.encode` for the corresponding clip. Keep the source in camera coordinates. The transport patch must fit completely inside every frame.

- `track_centroids` takes a NumPy-compatible array shaped time × height × width. It averages pixel centers using finite, nonnegative mask weights and subtracts the offsets. Each frame needs visible foreground. Separate objects in one mask produce a single weighted center.
- `plan_path` uses 2–124 evenly spaced samples. Acceleration is in frame widths and heights per squared clip duration. For normalized time `t`, the stabilized center is `(1 - t) * start + t * end + 0.5 * t * (t - 1) * acceleration`. The example rises by one eighth of the image height at the midpoint relative to the straight path. The planner adds the camera offsets and rejects projected centers outside the image.
- Supply the masks, camera translations and desired acceleration. This model does not estimate forces, rotation, zoom, depth or hidden positions.

## Hit a point on a given frame

Use zero-based frame numbers or seconds. The first point is at frame 0 and
the last one sets the sample count. At 24 fps, 3 seconds is frame 72. All
times must land on frames, in strictly increasing order. The 2–124 samples
returned by the path planners fit `Inputs.path`. Their normalized time runs
from 0 to 1 inclusive. Positions are absolute centers in image widths and
heights, with the origin at the upper left.

```python
from lsp.motion import plan_waypoints

path = plan_waypoints(
    [(0, 0.1, 0.6), (3, 0.65, 0.4), (4, 0.85, 0.5)],
    unit="seconds", fps=24, accelerations=[(0, 0.12), (0, 0)],
)
assert path[72] == (72 / 96, 0.65, 0.4)
```

Each segment starts at the velocity needed to reach its next point. A
waypoint may therefore change velocity abruptly. Supply one acceleration
pair per segment in image widths and heights per second squared, or omit
the list for straight lines. Positive vertical acceleration acts like gravity.
The planner checks both samples and intervening extrema. These checks cover
the center only. The subject's extent still has to fit when applying the edit.

## Coordinate several subjects

`synchronize` takes a shared schedule. Specify all subjects at the first and
last events. Each intermediate event constrains only the named subjects. The
result contains one independent path per subject with the same time base.

```python
from lsp.motion import synchronize

paths = synchronize([
    (0, {"a": (0.1, 0.5), "b": (0.9, 0.5)}),
    (12, {"a": (0.25, 0.4)}),
    (24, {"a": (0.45, 0.5), "b": (0.55, 0.5)}),
])
assert paths["a"][24][0] == paths["b"][24][0] == 1
```

## Resolve a contact and continue moving

Given the velocities at contact and a normal pointing from the first body
toward the second, `collision` returns the two new velocities. It applies a
frictionless impulse only to closing bodies. Restitution from 0 to 1 controls
the normal separation speed. Tangential velocity is preserved. Use
`masses=(1, None)` for a surface whose velocity is unaffected by impact.

```python
from lsp.motion import collision, plan_inertia, plan_rebound

va, vb = collision((0.2, 0), (-0.1, 0), (1, 0), masses=(2, 1), restitution=0.5)
a = plan_inertia((0.45, 0.5), va, frames=25, fps=24, acceleration=(0, 0.2))
b = plan_inertia((0.55, 0.5), vb, frames=25, fps=24)
single = plan_rebound((0.82, 0.67), (0.12, 0.13), contact_frame=72, gravity=0.12)
```

`plan_inertia` takes a velocity in image widths and heights per second.
For a physically angled contact, give `collision` a normal and velocities
in the same Cartesian display units. Convert the returned x and y velocities
back by dividing by display width and height before planning. The caller
supplies the contact time and geometry. For one prescribed static surface
hit, `plan_rebound` solves the approach and reflection directly in normalized
coordinates. Its optional `ground_y` is the center's floor limit.

## Retime a sequence

`retime` returns zero-based fractional source frame indices. For each index
use the corresponding sample, or interpolate the enclosing pair using the
fractional part. The same indices can drive images, masks or positions.
Keep the output clock's timestamps when resampling a path.

```python
from lsp.motion import retime

assert retime(5, speed=2) == (0, 2, 4)
assert retime(3, speed=-0.5) == (2, 1.5, 1, 0.5, 0)
assert retime(6, start=1, speed=[0, 1, 2, -1]) == (1, 1, 2, 4, 3)
```

A scalar speed advances that many source frames per output interval until
the next step would leave the source. Speed zero holds for the source
length. A list gives one signed step per interval. A negative first nonzero
step starts at the last source frame by default. Set `start` and `frames`
to request a specific range. Out-of-bounds samples raise an error.

## Separate facing from travel

```python
from lsp.motion import kinematics, orientation

headings = orientation(350, len(path), fps=24, angular_velocity=30)
samples = kinematics(path, size=(1344, 768), fps=24, headings=headings)
```

Angles increase clockwise from right, so down is 90°. `orientation` integrates
degrees per second, either constant or one rate per interval. It preserves
turns beyond 360°. `kinematics` takes uniformly sampled path points and
returns a `MotionSample(speed, direction, slip)` per frame. It measures the
outgoing interval, reusing the final interval at the last frame. Speed uses
display pixels per second, with horizontal distance multiplied by
`pixel_aspect` (pixel width divided by pixel height, default 1).

Travel direction is in [0°, 360°). Slip is travel direction minus facing,
wrapped to [−180°, 180°). Straight backward motion gives −180°. At rest both
angles are `None`. Without headings only slip is `None` during motion.
The orientation and retiming functions return numerical data for the caller
to apply. Saving a center path alone does not rotate or retime video.

## Let a center leave and re-enter the frame

The path planners and `synchronize` default to `framing="strict"`. Choose
`framing="clip"` to preserve the original path outside the image. Rendering
can then clip a subject at the boundary without pinning its center to the
edge. One unit still equals the full image width or height. A center at
`(-0.25, 0.5)` lies one quarter of the width to the left of the image.

```python
from lsp.motion import plan_waypoints

crossing = plan_waypoints(
    [(0, 0.3, 0.5), (12, -0.25, 0.5), (24, 0.4, 0.5)],
    framing="clip",
)
assert crossing[12] == (0.5, -0.25, 0.5)
```

Time stays within [0, 1]. Center coordinates must be finite and at most
10,000 in absolute value. A rebound still respects its `ground_y` floor,
even when that floor lies below the frame. `kinematics` measures the full
path, including offscreen samples. Use a consumer that accepts offscreen
coordinates for such paths.
