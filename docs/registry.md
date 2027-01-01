# Reuse a versioned program locally

Use a directory you control. Each name and version can be published once.
Keep the returned SHA-256 with your calling project. When sharing programs,
get the expected digest from a trusted source independent of the downloaded file.
The digest identifies the validated declaration. Model weights, input assets,
Python hooks and credentials stay out of the registry.

## One capability

Run from the repository root with the SDK installed. Export once, then change the
inputs or seed on each invocation.

```sh
digest=$(lsp registry export examples/move-object --directory ./library)
lsp registry load move-object 0.1.0 --directory ./library --sha256 "$digest"
lsp registry run move-object 0.1.0 --directory ./library --sha256 "$digest" \
  --inputs examples/move-object/inputs.json --seed 72 --max-steps 0 \
  --source source.mp4 --capture --output runs/first
```

Export accepts a capability directory, a manifest or an existing `.lsp` package.
Load prints the checked declaration. Run uses the same local runtime, model
requirements and input contracts as `lsp run`. Pass keyframes where supported.
For a Python caller, use `Registry.load(name, version, expected_digest=digest)`
to inspect a declaration. Supply a configured `runtime=` to `Registry.run` for
keyframes or an existing adapter.

## Chain source edits

Register each dependency before exporting the sequence. Assign a name to each
step's input. Repeating a name shares the same input across steps.

```python
import json
from pathlib import Path
from lsp import Capability
from lsp.registry import Registry, ShotSequence, ShotStep

library = Registry("library")
steps = []
inputs = {}
for name in ("reframe", "change-setting"):
    folder = Path("examples") / name
    cap = Capability.load(folder)
    steps.append(ShotStep(id=cap.id, version=cap.version,
                          sha256=library.export(cap), input=name))
    inputs[name] = json.loads((folder / "inputs.json").read_text())

sequence = ShotSequence(
    schema_id="lsp.shot-sequence/v1", id="camera-and-setting", version="1.0.0",
    sdk=cap.sdk, model=cap.model, total_steps=30, steps=tuple(steps),
)
digest = library.export(sequence)
result = library.run(
    sequence.id, sequence.version, expected_digest=digest, inputs=inputs,
    seed=72, budget={"max_inference_steps": 30}, source="source.mp4", capture=True,
)
result.save("runs/second")
```

For CLI use, write `sequence.model_dump_json()` and `json.dumps(inputs)` to
files. In a library containing the dependencies, publish the sequence once
with `lsp registry export sequence.json --sequence --directory ./library`.
Use its name, version, digest and combined inputs file with `lsp registry run`.

A sequence declares 2–16 portable H3 source edits on a single model revision
and SDK version. Nested sequences and executable manifest fields are rejected.
Each lookup verifies dependency identities and digests and the sum of declared
denoising steps. Run validates all requests, input names, matching resolutions
and the caller's total budget before executing any step. Zero-step edits still
use compute. Tracking quality and source-dependent checks belong to the runtime.

Each step uses the same seed. Intermediate results are captured and saved in
a temporary directory. The next step reads the preceding 124-frame shot and
its sample. For continuation, this passes the new shot alone. The runtime may
use latents from before local RGB corrections. Only the final result survives,
with its sample when requested. The saved `run.json` records the sequence,
inputs, source hashes and budget under `shot_sequence` alongside the final
step's normal report. Rerun the sequence with the original source and pinned
digest. Single-step `lsp replay` cannot reconstruct temporary intermediates.
