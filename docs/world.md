# Observe a scene in world coordinates

```python
import json
from lsp.analysis import analyze
from lsp.world import WorldScene

analysis = analyze(frames, subjects={"tool": tool_matte, "hand": hand_matte}, fps=30)
world = WorldScene(analysis, cameras, axial_depth, units="cm")
tool = world.find("tool")
positions = tool.positions[tool.valid]
summary = json.dumps(world.describe(max_frames=8), allow_nan=False)
```

Supply one calibrated `lsp.spatial.Camera` per frame with matching image dimensions. Every pose must map its camera into the same world frame. Use the same length unit for pose translations and depth. Arbitrary scene units work if the scale is consistent.

Depth must be a registered THW array of positive distances along the camera's optical axis. Mark holes with 0 or NaN. Convert ray lengths to axial distances before calling. The SDK's `Analysis.depth` is relative inverse depth with no metric calibration. Passing it directly is rejected. Copies or externally estimated depths still require calibration by the caller.

## What the measurements mean

- Only already tracked names are measured. Add any text queries to the analysis before constructing the world. Looking up an unknown name raises `KeyError` without loading a detector.
- At each frame, threshold each matte at 0.5 and discard shared pixels. For at least five valid samples, filter extreme pixel coordinates and depths using 4.5 median absolute deviations with a one-pixel floor in each image dimension and a 2% floor in depth. The filter assumes a compact subject. Widely separated parts or a long object extending toward the camera may be underestimated.
- Unproject retained pixel centers at normalized coordinates `((x + 0.5) / width, (y + 0.5) / height)`. Camera axes point right, down and forward. `positions[T,3]` gives componentwise medians in world coordinates. `bounds[T,2,3]` gives axis-aligned minima and maxima of the observed surface. Changing viewpoints or occlusion can move these statistics even for a rigid object.
- `valid[T]` marks measured frames. Missing rows are NaN in the numeric arrays. `status` distinguishes absent masks, ambiguous overlap and missing depth. `directions[T,3]` gives unit displacement from the previous observed frame only when consecutive in one shot. Stationary steps are zero. A gap, cut or first frame has no incoming direction.
- `camera_z[T]` gives median axial depth. Smaller values are nearer within the same frame. `overlaps[i]` lists pairs of overlapping masks. `occlusions[i]` estimates (front, back) pairs only when both have independent, distinct depth evidence. This ordering can fail for crossing or interleaved surfaces. A hidden subject is never reconstructed from a shared pixel.

## Agent summary

`describe(max_frames=8, max_tracks=16)` returns a JSON-compatible dictionary. It samples frames uniformly and reports full-clip counts and observed bounds for the first tracks in insertion order. Unmeasured values are null. Each sample includes calibration and a near-to-far ranking of observed subjects by axial depth, with tied names grouped together. Camera translation refers only to a change of optical center. Repeated poses, pure rotation and zoom provide no new baseline. Even a translated camera does not prove that a particular surface was observed from multiple viewpoints. The measurements come from supplied depth, with no triangulation, extrapolation or inferred hidden geometry.
