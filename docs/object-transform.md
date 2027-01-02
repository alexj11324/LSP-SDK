# Transform tracked H3 features

`lsp.object_motion.object_transport` operates on the three spatial responses of the H3 encoder stem, before temporal mixing. Pass a float32 probability mask of shape (frames, height, width), a clean background from `lsp.camera.background_taps`, and the shot's inputs. Each source frame needs visible, unprotected subject pixels. Estimate the background with every foreground subject masked out.

```python
from lsp.object_motion import object_transport, motion_support, within_window

pose = dict(angles=degrees, scales=zoom, framing="clip")
editors, alpha, source_path = object_transport(
    inputs, matte, background, protected=locked, margin=2, **pose
)
support = motion_support(matte, alpha, locked, **pose)
edit_features = within_window(editors, first, first + len(matte))
```

Pass `edit_features` and `separate_time=True` to [scene.encode](scene.md). The returned CPU alpha is per-frame destination coverage. `source_path` holds the measured (time, x, y) centers before the edit. Time runs from 0 to 1 over the local window. The feature margin carries the surrounding convolution response relative to the clean plate. Protected pixels are excluded from both sampling and writing.

## Geometry

- `inputs.path` gives absolute destination centers in frame widths and heights, measured from the upper left. An empty path at this level keeps the tracked center of each frame. Use positive angles for clockwise rotation and positive isotropic scales, one number per local frame. Defaults are zero degrees and unit scale. Rotation and scaling use pixel distances about the measured center.
- `framing="strict"` checks the transformed silhouette against the frame. `framing="clip"` allows positions outside the frame. Sampling uses zero padding, so the subject can leave completely and return. The donor still needs to be visible in every original frame.
- `warp(grid, offset)` is an optional inverse deformation for move or copy. The grid already maps destination pixel centers back through translation, rotation and scale. Return the original donor coordinates to sample as a finite float32 tensor of the same shape and device. The shape is (chunk length, rows, columns, 2), with (x, y) measured in normalized coordinates. Values may extend beyond [0, 1]. The integer offset counts from the start of the editing window.
- Evaluate the same mapping for any chunk size, on CPU for the alpha and on the feature device for each tap. In strict mode the alpha query includes an extra pixel around all four edges. Use original frame dimensions for pixel distances. The border check detects clipping at that ring and rejects a vanished subject. It cannot detect a disconnected piece that jumped completely past the ring while another piece stayed visible.

## Same-frame replacement

`move` erases the source and writes the target. `remove` restores the background under the source, returning zero target alpha. `copy` writes only the target, including any overlap with the donor. Away from the target and its feature margin, the canvas stays intact. For a swap or replacement, clear all outgoing subjects first. Always sample donors from the untouched original chunk.

```python
erase, _, _ = object_transport(inputs, recipient, background, mode="remove", margin=2)
paste, _, _ = object_transport(inputs, donor, background, mode="copy", margin=2)

def replace(features, offset, delay):
    canvas = erase[delay](features, offset)
    return paste[delay](features, offset, canvas=canvas)
```

Use the same delay and offset throughout a pass. The canvas must match the original shape, dtype and device. Later copies win where they overlap. Combine the supports of all edits when building `motion_release` and latent protection masks; the SDK decodes the edited latents directly without blending decoded pixels. Pass the same pose options to `motion_support` so a rotation of a symmetric silhouette still updates its internal features. A supplied warp conservatively marks every affected silhouette, even when its outline stays fixed.
