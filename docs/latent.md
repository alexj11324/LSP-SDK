# Save a post-step latent and inject it on a later run

Use these local hooks with a validated `Request` and a matching
`Runtime`. They use the SDK's `gpu` dependencies and work with CPU
tensors too. Only programs accepting external post-step hooks are eligible.
Shot programs manage their own denoising.

## Capture and reuse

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
