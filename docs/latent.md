# Pause H3 denoising or reuse a post-step grid

Use a validated `Request` and a matching local `Runtime` with the SDK's
`gpu` dependencies. Shot programs manage their own denoising.

## Pause and resume a joint H3 run

For a text-only H3 request using the built-in `renoise` or `transport`
program and no attention selections, save the joint state after a
zero-based step. For example, in a four-step run, `after_step=1` runs
steps 0 and 1. Pause stops before decoding. Resume runs steps 2 and 3
and returns the usual video `Result`.

```python
from lsp.checkpoint import pause, resume

path = "joint-step-1.safetensors"
digest = pause(runtime, request, path, after_step=1)
# Keep the digest separately in a trusted record for the next process.
result = resume(runtime, request, path, expected_digest=digest, capture=True)
assert result.metrics["resumed_from_step"] == 2
assert result.metrics["denoising_steps_run"] == request.capability.steps - 2
```

Pause accepts any step before the last, including steps outside the edit
window. It writes a `lsp.h3-t2va/v2` checkpoint with private (`0o600`)
permissions and refuses to overwrite an existing path. The safetensors file
contains the JSON contract (`request`, `next_step`, `audio: bool`, `weights`,
`sdk`, `torch`, `diffusers`, `device`, and completed `events`), both float32
latent streams (`latents` and `[2, 32, 207]` 40 Hz `audio_latents`),
`prompt_embeds`, and the SDK edit generator state (`edit_rng`). Treat it as
private.

Resume verifies the SHA-256 before parsing the same bytes. Supply the
same request and budget, SDK source, PyTorch and Diffusers versions,
device type, model weights, and `audio` mode (`audio=True` by default, or
`audio=False` if paused on a muted runtime — switching audio mode at resume
is rejected before inference). You can use a fresh runtime. The native
deterministic H3 Euler schedules have no multistep history. Resume rebuilds
both clocks with their original shifts (12 for video, 3 for audio), starts
both at `next_step`, and verifies that both scheduler indices reach the final
step together. It skips text encoding and all completed DiT evaluations. When
`audio=True`, resume runs both video and native 32 kHz stereo audio decoders
and records `checkpoint_audio: True` in `result.metrics`; when `audio=False`,
audio still participates in joint sampling while `decode.audio` is skipped
(`checkpoint_audio: False`). The `events` metric covers the whole trajectory,
`resumed_from_step` identifies the first newly executed step, and
`checkpoint_sha256` records the input digest. CLI replay starts from the
original seed. Use Python `resume` to continue from a saved step.

When `capture=True` on an H3 run (including `resume(..., capture=True)`) with
audio enabled, `Result` also retains the final `[2, 32, 207]` float32 stereo
audio latents. `Result.save()` persists them safely as
`audio_latents.safetensors` beside `sample.safetensors` in the newly created
output directory (refusing existing destinations or symlink targets) and
records the file name and SHA-256 digest in `run.json`. For model-internal
audio latent editing via `audio_hook`, see [sound control](sound.md).

This entry point supports local MiniMax-H3 `t2va` only. It rejects
keyframes, semantic pictures, native references, shot programs,
attention steering, stateful DiT caches and alternative schedulers.
Custom hooks and remote submission are unsupported. The offline
regression checks exact joint-state equality on small random CPU models
with a test decoder. It makes no guarantee of bitwise reproducibility
across accelerator kernels.

## Capture and reinject a video or image grid

The following example uses the [Qwen example](../examples/qwen-image),
whose active steps are 4 through 7. Supply a loaded or local Qwen runtime
and the same request for both runs.

```python
from lsp.latent import Capture, reinject, schedule
from lsp.scene import compose

def damp(grid, step, sigma, inputs):
    return grid * 0.98

capture = Capture(request, step=6)
first = runtime.execute(request, hook=compose(damp, capture))
digest = capture.save("step-6.safetensors")

restore = reinject("step-6.safetensors", request=request, expected_digest=digest)
second = runtime.execute(request, hook=restore)
```

Capture copies the grid at its position in the hook chain. Put it before
an edit to capture the input, or after to capture the result. Use a fresh
capture for each run and call `save` after success. It refuses to overwrite
an existing path. Runtime rejects runs with no effective intervention, so a
read-only capture must accompany an actual edit. Providing a custom hook
replaces the capability's default intervention.

Keep the SHA-256 digest separately in a trusted record. The file holds the
BCTHW grid and a UTF-8 JSON contract in a byte tensor, both in safetensors.
The contract includes the complete request, including prompt, seed, model
revision, scheduler, step count and budget, plus the zero-based post-step
index and sigma. Treat it as private. Loading verifies the digest before
deserializing those same bytes. A clean `Sample` file has a different format.

Reinjection runs sampling from the beginning. At the recorded step it checks
the live inputs, sigma, grid shape and dtype, then returns a fresh copy on the
live device. Other steps pass through. It does not restore optimizer state,
scheduler history or random generators. The callback cannot inspect the live
request's seed, model, external keyframes or other hooks. Use the same
request for hook construction and execution and keep external conditions
consistent. Matching the grid at one step does not guarantee identical output.

## Combine edits across steps

```python
hook = schedule(request, (4, 7, damp), (6, 8, detail_edit))
result = runtime.execute(request, hook=hook)
```

Each window includes its start and excludes its stop. It must fit the
request's active interval. At step 6 both edits run in the given order.
`scene.compose` checks each result for shape, dtype, device and finiteness.
An H3 clean anchor spans the entire active interval because it prepares
context before prediction. A partial window around one is rejected.
Use `compose(hook, anchor)` to apply the anchor last so the locked cells
remain protected after edits or reinjection.
