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
