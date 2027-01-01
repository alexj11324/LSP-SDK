# Calibrated world coordinates

Use `lsp.spatial` to share world points across views. All cameras and
trajectories must use one coordinate frame and one length unit. A surveyed
baseline in metres gives distances in metres. A guessed field of view and
a monocular relative disparity map cannot establish metric scale.

```python
from lsp.spatial import Camera, camera_path, project_track, triangulate

first = Camera.from_fov((1280, 720), 90)
second = first.translate((1, 0, 0))
point = triangulate([first, second], [(0.5, 0.5), (0.375, 0.5)])
# point is [0, 0, 4] in units of this baseline.
views = camera_path([(0, first), (24, second.turn(yaw=10))], range(25))
track = project_track(views, point, size=(1, 0.5))
centers = track.uv[track.visible]
```

## Projection contract

Local +x points right, +y down, +z forward. The default pose is identity.
`Camera(size, intrinsics, camera_to_world=None)` takes (width, height), an
upper-triangular 3×3 pixel calibration matrix and a rigid 4×4 transform.
The pose maps camera points into the world. Invert a world-to-camera pose
before passing it. `from_fov` uses a horizontal angle in degrees, square
pixels and a centered principal point. Lens distortion must be removed first.

Pixel (x, y) has normalized center ((x + 0.5) / width, (y + 0.5) / height).
Intrinsics use this same edge-origin convention. If the top-left pixel center
has coordinates (0, 0) in an existing calibration, add 0.5 to both principal
point coordinates when importing it.

- `uv, z = camera.project(xyz)` accepts any NumPy shape ending in 3. The
  returned depth is signed distance along the optical axis. Points on or
  behind the camera plane have NaN UVs. In front, UVs remain unclipped.
- `camera.unproject(uv, z)` accepts finite UV pairs and broadcastable positive
  axial depth. With z=1 the result is a world point on a ray. Subtract
  `camera.position` and normalize for a unit direction.
- `triangulate(cameras, uv)` fits one common point to two or more observed
  rays by least squares. It rejects coincident centers, rank-deficient
  geometry and solutions behind a camera. Check reprojection residuals
  against your measurement uncertainty. Incorrect correspondences and
  small baselines can still give poor estimates.

## Motion and visibility

Each transform returns a new camera. `translate(delta)` uses world axes,
or local axes with `local=True`. `turn(yaw=0, pitch=0, roll=0)` rotates
in place around successive local axes, in degrees. Positive yaw looks
right, pitch looks up and roll rotates the camera clockwise. The image of
a stationary point moves left when the camera looks right. For example,
turning the first camera right by 45° puts (1, 0, 1) on its optical axis.

`look_at(target, up=(0, -1, 0))` aims the optical axis at a world point.
Supply a nonparallel world up vector. `orbit(target, yaw=..., pitch=...)`
rotates the position and orientation together, keeping the target at its
current projection. For a circular arc evaluate orbit at each angle.
`camera_path(keyframes, times)` samples strictly increasing (time, camera)
keys on a common canvas. It uses shortest-arc rotation, linear world
translation and linear pixel intrinsics. Timestamps may be frames or
seconds, consistently. Use intermediate keys for turns over 180°.

`project_track(cameras, xyz, size=(width, height), depth=..., tolerance=...)`
accepts one world center and physical size or one pair of these per time.
It returns UVs, camera z and normalized width and height of a front-facing
rectangle at that depth. Size defaults to zero. This is an apparent scale
estimate for a billboard. Project 3D vertices individually for a rigid mesh.

`in_frame` tests the center against positive z and [0, 1) on both image
axes. Optional THW depth maps store positive axial depth in each view,
with +infinity for clear pixels. A center beyond the containing pixel's
depth plus the nonnegative world-space tolerance is `occluded`. Without
depth only the frustum test applies. `visible` combines both tests. These
center tests do not determine partial silhouette visibility.
