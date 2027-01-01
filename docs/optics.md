# Virtual camera controls

`lsp.optics.CameraPath` edits the full-resolution spatial features of the H3
encoder. Each method returns a new path, so a shot can reuse a move with a
different lens or focus. Values are constant or sampled once per input frame.
The clock `time` runs from 0 to 1 inclusive, with 0 for a single frame.

```python
import torch

from lsp import MODELS
from lsp.optics import CameraPath
from lsp.scene import encode

# Supply a loaded H3 VAE, RGB frames and aligned floating THW disparity.
path = CameraPath(len(frames))
t = path.time
ease = t.square() * (3 - 2 * t)
move = path.pan(dx=0.04 * ease, dy=-0.02 * ease).lens(50 + 8 * ease)
shot = move.orbit(dx=0.06 * ease, pivot=0.7).focus(0.2 + 0.6 * ease, blur=6)
missing = torch.zeros(disparity.shape, dtype=torch.bool)
sample = encode(
    vae, MODELS["minimax-h3"], frames,
    edit_features=shot.editor(disparity, missing=missing), separate_time=True,
)
```

The editor is callable as `edit(features, offset, *, delay=0)`. Each of the
three causal taps receives the same projection at its **source** frame time
before summation. `offset` is the global starting frame of a BCTHW chunk with
batch size one. The output keeps shape, dtype and device.

## Coordinates and composition

Coordinates count right and down in fractions of the frame. Positive pan
moves the **image** right or down. To look farther right, use negative
`dx`. For example, `path.pan(dx=-0.1*t).zoom(1.2)` keeps a 10% pan inside
the original horizontal field. A plain pan or zoom needs no depth map.

- `stabilize(offsets)` subtracts measured T×2 image drift relative to a
  reference, before scaling. Supply cumulative offsets, not frame deltas.
- `follow(centers, target=(0.5, 0.5))` places T×2 normalized subject centers
  at a fixed output point. For THW masks use `lsp.motion.track_centroids`.
  When combining with stabilization use centers measured in the stabilized
  coordinate system to avoid correcting drift twice.
- `zoom(factor)` multiplies image size. `lens(focal_length, reference=50)`
  uses the ratio of two positive focal lengths in the same units.
- `dolly(amount)` pushes toward the nearest plane by a fraction of its
  distance. Positive amounts must sum to less than 1. Negative pulls back.
- `orbit(dx=0, dy=0, pivot=0.5)` shifts the near plane relative to the far
  plane by the requested image fractions. The pivot disparity stays fixed.
- `focus(plane, blur=4)` sets the sharp disparity and maximum source-pixel
  box blur radius. A later focus setting replaces the previous one.

Controls share one projection. Recentring and drift correction happen first,
then scaling around that center, then output pan and orbit. Zoom and lens
ratios multiply, displacements add. For relative disparity `z`, magnification
is `zoom / (1 - dolly * (0.22 + 0.78*z))`. Orbit adds `(dx, dy) * (z - pivot)`.
For an exact subject lock with orbit, match the pivot to the subject's plane.

## Visibility and limits

Dolly, orbit and nonzero depth blur require aligned THW relative disparity
in [0, 1], where 1 is nearest. The editor groups depth into five bands and
uses each occupied band's mean disparity per frame. It blurs each band in
isolation with radius `round(blur * abs(z - plane))` and composites far to
near. This approximates small changes of viewpoint and focus. Depth noise
can cause stepping, and a single view cannot recover unseen geometry,
true 3D rotation or physical lens bokeh.

The optional Boolean THW `missing` tensor is populated in output coordinates
during encoding. True means projected samples do not fully support the pixel.
The editor fills holes from the farthest observed plane using the camera
pull-push filter and extends the outer border. Those pixels are estimates.
Use the mask for subsequent repair, or reduce the move and zoom in for
overscan. Large displacements can leave an entire frame unsupported.
