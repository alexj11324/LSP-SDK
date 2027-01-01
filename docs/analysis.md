# Analyze a scene

Use RGB frames in presentation order. Analysis accepts a sequence of equal-sized RGB PIL images or a uint8 array of shape `(frames, height, width, 3)`. It does not require an H3 frame count or canvas size. Install the SDK's GPU extra for the vision dependencies. The same functions can run on CPU.

```python
from lsp.analysis import analyze

scene = analyze(frames, fps=30, subjects={"lead": lead_matte}, device="cpu")
print(scene.cuts, scene.camera_offsets)
track = scene.find("lead")
print(track.visible, track.lost, track.centers)
```

A supplied matte must have shape `(T, H, W)`, dtype float32 and values in [0, 1]. At least one frame must contain a pixel at or above 0.5. Frame and matte arrays may be shared with the caller. Treat them as read-only. All frame numbers start at zero. The default frame rate is 24 fps.

## Select subjects

```python
scene = analyze(
    frames,
    subjects={
        "actor": (70, 16, 130, 180),
        "assembly": [(0, 144, 80, 225, 150), (5, 188, 97, 250, 160)],
    },
    queries=["a red backpack"],
    depth=True,
    pose=True,
)
actor = scene.find("actor")
joints = actor.pose
vehicle = scene.find("a parked van")
```

Each name identifies one track. Provide a pixel box `(left, top, right, bottom)` on frame zero, a timed box `(frame, left, top, right, bottom)`, or a list of parts. SAM2 tracks each part from its prompt through the end of the shot. Parts of one subject are combined by maximum probability. A later shot needs a new prompt. Use distinct names and boxes to distinguish instances of the same category.

`scene.tracks` maps names to tracks. `find(name)` returns a cached track or performs text detection. Each query scans each shot until it finds a box, then starts SAM2 at that frame. The built-in detector selects the highest scoring valid box above 0.15. A query with no detection raises `LookupError`. Separate shots can match different instances. A miss after tracking has begun is not automatically re-detected.

## Check identity across cuts

`track.describe()` returns a JSON-compatible summary with the name, `cross_shot_verified` and `bindings`. The SDK performs no identity verification across shots. Matching the same query in multiple shots emits a warning and preserves the full-length matte for compatibility. Treat the matches as independent until reviewed. A later `find` returns the cached track, including any manual corrections.

Each entry of `track.bindings` identifies a zero-based shot, a half-open active range (`start`, `stop`), the description, initialization frame, source (`mask`, `box`, `text` or `external_detector`), tracker (`sam2` or `external` when applicable), and timed prompts in absolute frame numbers. Mask initialization uses the first visible frame. A detection confidence describes only the selected box. Missing scores and missing initializations are null. Identity is `caller` for explicitly provided observations, `unverified` for automatic matches, `unobserved` where no initialization succeeded, or `manual` after a correction.

```python
# Bind an existing name to a different subject for the second shot.
actor = scene.rebind("actor", replacement_box, shot=1, description="lead actor")
# Alternatively, replace an interval inside one shot using its own THW mask.
actor = scene.rebind("actor", local_matte, span=(start, stop))
```

Use one selector. A replacement accepts the same inputs as a named subject, with prompt frames relative to the selected range. Only that range is replaced. Surviving ranges retain their original prompts and initialization frame, which may lie outside the retained range. A successful call returns a new track, leaving existing references unchanged. A failed call leaves the cached track intact. Manual binding records a caller decision and never asserts automated cross-shot verification.

## Read measurements

- `Track.matte` is a float32 THW array. `centers[i]` is the mean of pixel centers at or above 0.5, normalized by width and height, or `None` when absent. `visible` and `lost` contain half-open frame intervals. Lost includes time before the first prompt. Absence alone cannot distinguish full occlusion from a failed track.
- `cuts` gives the first frame of each new shot based on large RGB histogram and appearance changes. Flashes may trigger a cut and similar-looking shots can be missed.
- `camera_offsets` estimates cumulative background translation using phase correlation outside known subjects. Each pair gives a fraction of width to the right and height down from the shot's first frame. A pan right usually moves the background left. Offsets reset at cuts and are recomputed when a track is added. Textureless backgrounds, rotations, zooms and large shifts can be ambiguous.
- `depth=True` computes relative inverse depth in [0, 1] with shot-local normalization and smoothing. Higher values mean closer. `scene.occlusions[i]` lists overlapping (front, back) name pairs ordered by median depth on each subject's exclusive pixels. Ties and fully overlapping masks lack ordering evidence. Depth and occlusions default to `None`.
- `pose=True` enables lazy COCO keypoints when reading `Track.pose`. It holds float32 `(T, 17, 3)` in COCO order with normalized x, y and sigmoid-transformed keypoint score. Scores are not calibrated probabilities. Unmatched frames are zero. The built-in estimator matches a detected person to the subject extent by box overlap and detection score. Use individual person tracks in crowds.

## Inference providers

No weights are loaded for supplied mattes, cuts or camera motion. Text detection uses [OWLv2](https://huggingface.co/google/owlv2-base-patch16-ensemble/tree/cfd3195ba4ea9592eec887ded089f4c08eff231d). The default tracker and depth estimator use the pinned SAM2 and Depth Anything revisions in `lsp.vision`. Pose uses Torchvision's Keypoint R-CNN ResNet-50 FPN COCO_V1 weights (`fc266e95`). On first use each built-in provider can download its weights to the local cache.

To run with local providers, supply any of these callables independently.

- `detector(frame, name)` returns a pixel xyxy box, a mapping `{"box": xyxy, "confidence": score}` with a finite score in [0, 1], or `None`.
- `tracker(frames, parts, *, device)` returns a THW matte for a single shot. The timed boxes use shot-local frame numbers. Each prompt must overlap visible foreground at its start. The provider must check each part before merging overlapping masks.
- `depth(frames)` returns a normalized float32 THW inverse-depth array. The same array can be passed directly as `depth=`.
- `pose(frames, matte)` returns the normalized float32 COCO array described above.
