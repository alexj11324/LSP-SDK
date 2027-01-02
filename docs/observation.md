# Measure an exported motion edit

Run the observer on a local SDK motion export. Pass the original MP4 and the
directory containing `run.json` and `video.mp4`. Both video hashes must match
the trusted run report before the observer decodes the result. The observer
uses the SDK's 124-frame, 24 fps H3 reader. It measures the frames decoded from
the saved MP4, including compression effects. The current render path leaves
the model decoder output untouched. `decoded_frames_sha256` identifies the
frames before delivery encoding. `sha256` identifies the saved file. Neither
digest measures motion.

Historical exports can include RGB compositing or edge correction. An
observation of such a file describes only that file. To evaluate the current
model-only path, render and observe a fresh export.

```python
from lsp.observation import observe_motion

report = observe_motion("source.mp4", "runs/edit", box=(0.1, 0.3, 0.2, 0.5))
start, stop = report["motion_frames"]
for frame, center in enumerate(report["observed"], start):
    if center is None:
        print("Missing observation at frame", frame)
```

The box uses normalized left, top, right, bottom coordinates on the **first
output frame of the motion window**. Without a box the observer uses
`motion.output_seed`, the first projected mask's bounding box. This seeds the
tracker near the intended copy even when the original remains visible. Verify
this initialization on the rendered frame. Older single-subject exports can fall
back to the source box. A missing seed for a copy or an invisible first
frame requires a caller-supplied output box or independent masks.
The default SAM2 tracker needs a visible subject at its seed frame. It uses
the SDK's pinned weights and defaults to CUDA. A failed seed raises an error.

For external tracking, provide one of these alternatives.

- `tracker(frames, boxes, *, device)` is a trusted local callback. It receives
  window-only THWC RGB8 frames and one pixel box starting at local frame zero.
  It returns THW boolean masks or float32 probabilities in [0, 1].
- `masks=` accepts the same window-sized array from an independent observation
  of the output. Use empty planes for missing subjects, including a hidden
  first frame. This bypasses tracking. The caller is responsible for provenance.

The observer validates the source and target paths for review compatibility.
Neither path is supplied to the tracker. Each observed pair is the centroid
of pixel centers with probability at least 0.5, normalized by width and height.
The origin is top left. Keep all track and target overlays in a separate review
artifact. `observed[i]` describes frame `start + i`, with `stop` exclusive. Empty masks produce `None` without interpolation. Tracker
drift can still produce a visible mask on the wrong subject. `complete`
only records coverage. A missing observation cannot establish a hit.

Pass `save=True` to create `measurements.json` in the export directory.
The observer refuses incomplete tracks and existing destinations. OpenFilm's
`scripts/motion-review.mjs` reads the full frame count, fps, both digests
and window-local normalized observations. It separately checks source and
result timing, dimensions and geometry. The SDK observation step runs independently of OpenFilm.

## Inspect a goal

```sh
lsp observe runs/edit --source source.mp4
```

For a [goal](goals.md), compare `plan` with `evaluation`. Offsets are observed
minus requested pixels, positive right and down. A missing required observation
blocks a pass. Explicitly occluded and planned offscreen centers do not earn
travel. The CLI exits with status 1 on a failed goal or an incomplete track
without a goal. Passing this check establishes only the declared motion criteria.

Use `subject="name"` or CLI `--subject name` to choose one object from a
composed shot. Python also accepts the original THWC RGB array. A shot
sequence verifies the original file and reports the last intermediate
source digest separately. OpenFilm export requires a single in-frame file
edit with a complete track. Omit `--save` for all other cases.
