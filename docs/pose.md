# Transfer joint motion

`lsp.pose.transfer_pose` maps a reference performance onto an existing subject's
skeleton. It returns two arrays of control points. `Subject.deform` uses them to
sample frozen VAE encoder features before the subject's global transform.
Neither step needs a rendered image of the requested pose.

For a left arm gesture, take the actor and performer from two scenes analyzed
with `pose=True` or a [pose provider](analysis.md). Select the desired shot in
each scene before transferring motion.

```python
from lsp.pose import transfer_pose

actor = scene.find("actor")
performer = reference_scene.find("performer")
original, target = transfer_pose(
    actor.track.pose[actor.first : actor.stop],
    performer.track.pose[performer.first : performer.stop],
    size=actor.size,
    reference_size=performer.size,
    chains=((5, 7, 9),),
    pins=(6, 11, 12),
    min_confidence=0.6,
    max_gap=1,
)
actor.deform(original, target, radius=40)
```

## What moves

Both poses contain normalized `(x, y, score)` triples in an array of shape
`(frames, joints, 3)`. Give each shot's `(width, height)` in pixels.
`reference_size` defaults to `size` for matching aspect ratios. The reference
supplies projected bone directions. Its translation, magnification and limb
lengths do not set the actor's position or proportions.

- Each chain starts at an anchor that follows its source joint every frame.
  Downstream joints rotate around their parents, preserving that frame's
  source lengths in pixels. The default COCO chains are the arms
  `(5, 7, 9)`, `(6, 8, 10)` and legs `(11, 13, 15)`, `(12, 14, 16)`.
- Custom chains can share roots. Every moving joint needs one parent and
  cannot also be a root or pin. Extra `pins` hold source landmarks such as
  the opposite shoulder. Only the source needs observations for these pins.
  Unselected points can still move within the deformation radius.
- The two normalized `(frames, controls, 2)` arrays list chain joints in order
  of first appearance, then any additional pins. Select at most 128 controls
  and a source window of 2–124 frames for a subject edit.

## Timing and confidence

By default the reference spans the source window. Pass one normalized
reference time per source frame in `times` to change speed, repeat a pose
or run part of a gesture backward. A one-frame reference such as
`actor.track.pose[actor.first : actor.first + 1]` holds that frame's bone
directions as the actor moves. `strength` blends angles from the original
pose (0) to the full gesture (1, the default). Interpolation follows the
short arc between successive reference observations.

Scores below `min_confidence` (default 0.5) mark missing observations.
By default any missing required joint fails the request. A positive
`max_gap` permits that many consecutive missing frames bracketed by valid
observations. Source positions interpolate linearly. Reference angles
interpolate between frames where both ends of a bone are observed.
Trim unobserved ends before passing the arrays, even with custom times.
Zero-length bones and off-frame targets fail explicitly. `Subject.deform`
also rejects controls too close to distinguish at the chosen radius.
Choose a radius in source pixels that reaches the original joint locations.
A point outside every target radius keeps its original sampling coordinates,
which can leave a second copy of a moving limb.

These are projected 2D constraints. Out-of-plane rotations, occluded anatomy
and contacts require separate verification. Check the resulting feature
motion and re-track rendered joints before claiming a visible match.
