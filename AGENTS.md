# LSP SDK

## 第一性原理 · First-principles engineering

- **Delete and rebuild before patching.** Remove obsolete scripts, dead flags, and legacy workarounds instead of wrapping them; fix defects at their root equation or seam, and sweep every sibling call site in the same pass.
- **Derive from the model's true math, not API labels.** Verify exact normalization (`(rgb - mean) / std`), coordinate spaces, scheduler sigma curves, dual-clock rates, and VRAM budgets against live library code before designing or calling an edit.
- **Separate smoke checks from acceptance.** Toy resolutions (`384×256`), under-sampled schedules (`steps < 16` on un-distilled H3), and 0-step encoder probes certify tensor wiring only. Visual/auditory acceptance requires native resolution (`1344×768`), sufficient denoising steps (`>= 16`), preserved or verified audio, quantitative temporal-flicker checks, and multi-frame playback + audio review (never certify video from static frames).
- **Lock every failure class structurally (`structure > lint > rule`).** Pair every diagnosed defect with a deterministic regression test or fail-closed runtime guard, and land changes through CI and the Mergify merge queue.

## Colab GPU · 网页申请，CLI 开发

- 先在可见的 Colab 浏览器窗口里选择并申请 H100。浏览器只用于申请资源、
  连接、必要的账号授权及核实会话。不要用本地 CLI 或 REST API 抢卡、
  自动另开运行时或替换已有实例。
- **H100、A100、G4 均可直接使用。** 网页分配到其中任何一款就立即使用。
  H100 缺货时直接接受 A100 或 G4，不再查询 H100 库存、不重试抢卡、
  不换卡、不等待、无需再向用户确认。CLI 只核实并附着已分配的会话。
- 确认账号和运行时标识后，从 CLI 连接浏览器刚获得的同一实例。
  代码编辑、文件同步、依赖安装、运行、调试和结果取回全部在 CLI 完成。
  不在 Colab 页面编写、粘贴或运行代码。CLI 无法附着时保留实例并排查连接。
- 使用远端 H3 权重。不要在用户电脑上加载完整模型。区分离线单元测试、
  实机运行和成片验收。未经用户明确允许，不主动断开、销毁或释放已获资源。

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
