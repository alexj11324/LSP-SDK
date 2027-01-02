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
requirements and input contracts as `lsp run`, including `--no-audio` and
`--int8-offload` for MiniMax H3. Pass keyframes, `--picture` or `--reference`
where supported. For a Python caller, use
`Registry.load(name, version, expected_digest=digest)` to inspect a declaration.
Supply a configured `runtime=` to `Registry.run` for keyframes, audio/offload
options or an existing adapter.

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
a temporary directory on model-internal latents (legacy captures with
`sample_stage` or `rgb_seam_width` are rejected). Each subsequent step reads
the preceding 124-frame segment and its sample while preserving any accumulated
earlier prefix from prior continuations. For example, chaining two 124-frame
`continue` steps with 22-frame overlaps yields a complete 328-frame
`sequence.mp4` (`124 + 102 + 102` frames) with synchronized audio joined on the
same frame clock (`join_audio`), without dropping the first segment or
duplicating overlap frames. A subsequent single-segment edit (such as `reframe`,
`move-object` or `change-setting`) after a continuation likewise preserves the
earlier accumulated prefix and synced soundtrack in `sequence.mp4`. If a
subsequent cut would undercut the incoming overlap (`cut < incoming_overlap`),
sequence assembly fails closed instead of silently truncating the prefix.

Only the final result survives, with its sample (and `audio_latents.safetensors`
when audio capture is active) when requested. The saved `run.json` records the
sequence, inputs, source hashes and budget under `shot_sequence` alongside the
final step's normal report. Rerun the sequence with the original source and
pinned digest. Single-step `lsp replay` cannot reconstruct temporary
intermediates.

## Pin a trusted local Python composition

Use a capability or shot sequence for the portable operations above. For a custom
combination of subject movement, camera and appearance edits, keep the Python
implementation under your control. Register its binding once from a reviewed
source module. For example, let `my_edits.py` define a strict Pydantic
`EditInputs` model (`ConfigDict(strict=True, extra="forbid")`) and a synchronous
top-level function with this signature:

```python
def compose_shot(inputs: EditInputs, *, source, seed, budget, capture, runtime):
    # Validate the supplied shot and references before starting inference.
    return edit_scene(source, inputs, seed=seed, budget=budget,
                      capture=capture, runtime=runtime)
```

Here `edit_scene` is your implementation. Include the files it depends on
explicitly. Paths come from your own calling project.

```python
from pathlib import Path
from lsp import MODELS
from lsp.registry import LocalProgram, Registry
from my_edits import EditInputs, compose_shot

library = Registry("library")
binding = LocalProgram(
    id="tracked-appearance", version="1.0.0", model=MODELS["minimax-h3"],
    scope="One H3 shot with supplied subject tracks and a camera path",
    total_steps=30, function=compose_shot, input_schema=EditInputs,
    dependencies={"scene_helper": Path("scene_helper.py")},
)
digest = library.export(binding)  # Once. Keep this value independently.
```

In the next project, recreate the binding from your reviewed code. Pass new
source material and a JSON-compatible dictionary of shot-specific inputs.

```python
manifest = library.load(binding.id, binding.version, expected_digest=digest)
result = library.run(
    binding.id, binding.version, local=binding, expected_digest=digest,
    inputs=new_inputs, source=new_shot, seed=72,
    budget={"max_inference_steps": 30}, capture=True,
)
```

Only `local.json` is published. It records the scope, model revision, total
steps, function identifier and digests of the SDK Python sources, function
module, live code, input schema, schema module and explicitly listed files.
Reading it never imports a program or resolves a dependency path. Run recomputes
these pins before calling the supplied function. Use a new version after changing
code. Even a Python build change may change the code digest.

Only trusted Python callers can supply the binding. There is no CLI execution,
remote submission, sandbox or automatic replay for these compositions. The
registry validates the seed, capture flag, requested budget and input schema. A
supplied runtime must match the pinned model. Without one, the function receives
`None`. It receives the declared step ceiling even when the caller allows more.
The function must enforce that ceiling across its own calls and report the
sources and controls it actually used. Scope is descriptive. Keep source hashes,
weights, environment and execution records separately. Undeclared helpers,
mutable globals and external state are outside these checks.
