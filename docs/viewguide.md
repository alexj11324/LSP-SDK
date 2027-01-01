# Project observed views into a target camera

`lsp.viewguide` uses calibrated cameras in a shared coordinate system. The inputs can differ in resolution and focal length. Each `View` takes an RGB uint8 image, a `Camera`, and optional keyword arguments `depth` and `mask`. The Boolean mask marks valid observations. Depth is positive distance along the camera's forward axis, in the same units as camera translations. Mask out missing or invalid measurements.

```python
from lsp.viewguide import View, project_views

views = [View(image_a, camera_a, depth=z_a, mask=valid_a),
         View(image_b, camera_b, depth=z_b, mask=valid_b)]
guide = project_views(views, target_camera)
missing = ~guide.known
```

With depth, each valid source pixel center becomes a world point. A target pixel receives the closest point in front of its camera. Equal depths favor the earliest reference, then the first source pixel in row order. Point samples leave holes when a surface was hidden or is magnified. The projector does not stretch or interpolate neighboring foreground over those holes.

For a panorama or pure camera rotation, references taken at the target's optical center can omit depth. For each uncovered target ray, the projector samples the corresponding pixel in the most front-facing valid reference. A translated reference requires its own depth map.

```python
views = [View(front, camera), View(right, camera.turn(yaw=60))]
guide = project_views(views, camera.turn(yaw=30))
```

- `guide.image` is target-sized RGB uint8. Treat a pixel as observed only where `guide.known` is true. An observed pixel can be black.
- `guide.depth` stores target-axis depth. Uncovered pixels and observations without depth have NaN depth.
- `guide.source` holds the zero-based reference index or -1 where no reference supplied a sample.

These observations assume consistent geometry across references. Supply poses and depth separately. To repair unobserved pixels, pass the missing mask to the downstream synthesis step.
