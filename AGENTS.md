# LSP SDK

## 禁止编辑像素 · Latent-only editing

All LSP edits must run inside the frozen model. Change VAE intermediate
features, latent tensors, attention or sampling states. Gradients may update
those states. Never update model weights.

- Treat original RGB frames and decoder output as read-only. Reading them
  for segmentation, depth, tracking, calibration, loss computation or
  review is allowed. Decoding a loss and backpropagating it to a latent
  tensor is allowed. Masks, paths and geometry may guide model states.
- Never paint, move, warp, recolor, inpaint or composite RGB to implement
  an edit. This includes projecting or filling an RGB draft and encoding it,
  deriving an edit from a modified RGB image, restoring source pixels after
  decoding, alpha blending and seam cleanup. Moving the same work into a
  hook, example, provider or Studio does not make it a latent operation.
- Only decode and encode media for input and delivery. Keep annotations,
  comparison guides and measurements in separate review artifacts. Never
  feed a visual overlay back into a render or present it as model output.
- If a requested operation has no model-internal implementation, fail
  explicitly. Do not substitute a pixel edit. Record the actual intervention
  stages and verify the source and decoder boundaries in regression tests.
  Older mixed results cannot establish latent-only acceptance.

Keep scene-specific subjects, asset paths, coordinates and prompts in the
calling program. A new example must work with a fixed SDK build. If it needs
a core fix, record the failure and add a reusable regression before retrying.

## Changes to model control

- Check the model's native workflow and the public calling surface together.
  Update the capability description, request validation, execution and replay
  paths, and document unsupported combinations. Reject unsupported inputs
  before inference or remote submission. Never silently drop a reference.
- Treat temporal keys, semantic pictures, native model references, source
  frames and calibrated camera views as distinct inputs. Report the ones
  actually used. Count new views by visible coverage, not by repeated frames.
- Separate implementation, offline verification, real model execution and
  visual review. A successful encoder edit cannot certify denoising,
  multimodal generation, or automatic agent iteration.

## Motion demonstrations

- Record the intended screen movement and any timed contacts before rendering.
  For an explicit full crossing, use `MotionGoal.crossing(direction)` unless
  the user gives a different distance. For a precise edit use the requested
  positions and tolerances. Do not force a half-screen move on a small edit.
- Check the final projected path before loading weights. Re-track the saved
  output independently. Report visible travel, direction and contact error
  separately from the distance between the two versions. A failed constraint
  or missing required observation prevents a pass.
- Inspect the body heading, support and shadow, vacated region, background
  geometry and occlusion order. Fix artifacts at their source. Do not silently
  shorten a route, move the whole frame or reverse playback to hide a failure.
- In comparisons, distinguish the original track, target path and observed
  output. Use synchronized clocks and readable guides on both views.
