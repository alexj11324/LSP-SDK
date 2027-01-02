# Check one subject's motion

Choose the goal before proposing the path. For a requested large crossing,
`MotionGoal.crossing("right")` requires at least half the frame width of
rightward motion. Left, up and down work on their respective axes. For small
moves, use the requested span or specific positions. No crossing threshold
applies unless you choose one.

A subject starting at x = 0.50 and ending at 0.90 spans 40% of the width on
a straight path. A second version ending at 0.10 also spans 40%. Their endpoints
are 80% apart. Neither version reaches half the width.

```python
from lsp.goals import MotionGoal, PathTarget

goal = MotionGoal(
    direction="right", min_span_x=0.5,
    targets=(PathTarget(seconds=1, xy=(0.5, 0.4), tolerance_px=8),),
)
window = dict(size=(1344, 768), fps=24, start=12)
plan = goal.require_path([(0, .2, .4), (1, .8, .4)], frames=25, **window)
assert plan["kind"] == "planned"

# Supply a fresh track measured on the decoded output, in the same window.
def evaluate(observed):
    return goal.check(observed, **window)
```

`require_path` samples the piecewise linear plan at each active frame and raises
`ValueError` on failure. A turn between frame times may never appear on screen.
Only use `check` with independently measured centers. The caller is responsible
for tracker identity, measurement provenance and matching the window length.
Reports distinguish `planned` and `observed` inputs. A successful plan alone
provides no evidence of rendered motion.

- Supply ordered normalized `(x, y)` centers, one per frame. Preserve a lost
  frame as `None`. Coordinates increase rightward and downward. Centers outside
  the closed unit square do not contribute, even for paths entering or leaving
  the frame. Planned coordinates may range from −10,000 to 10,000.
- `span_x` and `span_y` are the visible maximum minus minimum as fractions of
  the frame. Direction compares the first and last visible centers. A minimum
  along the requested direction also requires an ordered pair of visible
  positions separated by at least that amount in that direction.
- `travel_px` sums distances between adjacent visible frames, skipping gaps.
  Repeated jitter can increase travel without meeting a span requirement.
  Missing in-view observations fail the check. Pass the original plan's
  `hidden_frames` to `check` for intentional exits or known occlusions.
  The saved-output observer carries these through automatically.
- Each of up to 124 targets uses one absolute zero-based frame or a time in
  seconds from the beginning of the clip. Time rounds to the nearest frame,
  ties forward. `start` is the absolute index of the first supplied frame.
  A missed, offscreen or out-of-window target fails with a null error.
  Otherwise `targets` reports Euclidean pixel errors and individual outcomes.
  `passed` requires all constraints. Inspect `reasons` for failures.
