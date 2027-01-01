# Measure an exported motion edit

Run the observer on a local SDK motion export. Pass the original MP4 and the
directory containing `run.json` and `video.mp4`. Both video hashes must match
the trusted run report before the observer decodes the result. The observer
uses the SDK's 124-frame, 24 fps H3 reader. It measures the encoded output
after compositing and compression, independently of the latent sample.

```python
from lsp.observation import observe_motion

report = observe_motion("source.mp4", "runs/edit", box=(0.1, 0.3, 0.2, 0.5))
start, stop = report["motion_frames"]
for frame, center in enumerate(report["observed"], start):
    if center is None:
        print("Missing observation at frame", frame)
```

The box uses normalized left, top, right, bottom coordinates on the **first
output frame of the motion window**. Without a box the observer reuses the
original subject selection in `request.inputs.target_region`. Inspect the
output and provide a new box if the subject already moved at that frame.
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
The origin is top left. `observed[i]` describes frame `start + i`, with
`stop` exclusive. Empty masks produce `None` without interpolation. Tracker
drift can still produce a visible mask on the wrong subject. `complete`
only records coverage. A missing observation cannot establish a hit.

Pass `save=True` to create `measurements.json` in the export directory.
The observer refuses incomplete tracks and existing destinations. OpenFilm's
`scripts/motion-review.mjs` reads the full frame count, fps, both digests
and window-local normalized observations. It separately checks source and
result timing, dimensions and geometry. The SDK observation step does not
run OpenFilm, compare hits against goals or certify visual quality.
