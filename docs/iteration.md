# Revise a latent program locally

Use `lsp.iteration.iterate` to try several programs with a fixed seed and revisable inputs.
The caller supplies the author and evaluator. Both run in the local Python process.
The author receives the goal and the earlier attempts, including evaluator feedback
and rejected proposals. The evaluator receives the goal and the rendered `Result`.

This example uses a local reviewer. Run it from the SDK checkout with the GPU
dependencies and hardware needed for Qwen Image. Each review opens the generated
image in the system viewer. Enter a score, then type `stronger`, `weaker` or
`stop` to guide the next proposal.

```python
import json
from pathlib import Path

from lsp import Capability, Runtime
from lsp.iteration import Candidate, Evaluation, iterate

example = Path("examples/qwen-image")
initial = Capability.load(example)
runtime = Runtime.local(initial.model.id, initial.model.revision)


def author(goal, trace):
    if not trace:
        return Candidate(initial)
    previous = trace[-1]
    if previous.error:
        return Candidate(initial)
    data = previous.capability.model_dump()
    change = 0.1 if previous.evaluation.feedback == "stronger" else -0.1
    data["program"]["strength"] += change
    return Candidate(Capability.model_validate(data))


def evaluate(goal, result):
    print(goal)
    result.frames[0].show()
    score = float(input("Score (higher is better): "))
    feedback = input("stronger, weaker, or stop: ").strip()
    return Evaluation(score=score, feedback=feedback, stop=feedback == "stop")


outcome = iterate(
    runtime,
    goal="Place the red mug inside the target region while keeping the table intact.",
    inputs=json.loads((example / "inputs.json").read_text()),
    seed=42,
    author=author,
    evaluator=evaluate,
    max_attempts=3,
    max_total_steps=36,
)
for attempt in outcome.trace:
    print(attempt.model_dump_json(exclude_none=True))
if outcome.best:
    outcome.best.result.save("best-mug")
```

An LLM-backed author can parse a proposed manifest with
`Capability.model_validate_json(response_text)` and return `Candidate(capability)`.
Choose what to share with your provider. Never evaluate generated Python.
For your own trusted local function, return `Candidate(capability, hook=my_hook)`.
The runtime calls `my_hook(grid, step, sigma, inputs)` during the program's step
interval and checks the returned tensor. The hook stays in memory and must be
supplied again for replay. A capability export alone cannot reproduce it.

Every proposal counts toward `max_attempts`. Invalid proposals and proposals that
exceed the remaining steps are recorded and can be revised without a render.
Each accepted proposal reserves its full inference steps before execution, even
on failure. Without a source, the loop stops when fewer than two steps remain.
With a source, zero-step edits remain eligible until the attempt limit.
The evaluator can stop the loop. An author’s validation, value or type error
allows revision. Other callback failures and runtime failures stop the loop. The trace
records the failed stage and exception type. These limits cover SDK attempts and
inference steps. Set any provider token, time and cost limits in the callbacks.

The highest finite score wins, with ties going to the first result. If no run
was scored, `outcome.best` is `None`. The trace omits frames and Python callbacks.
A score or stop decision leaves the capability's validation status `pending`.
Independent testing on unseen inputs is a separate step.

## Revise the request

Pass a complete `Inputs` instance in `Candidate(..., inputs=...)` to change the
path, selection or protected subjects. Omission always selects the initial
inputs. Each proposal is validated again, including instances built with
`model_copy`. An incompatible adapter, source or shot hook consumes one attempt
and zero inference steps. An error after entering the runtime reserves the
whole run.

```python
from lsp import Inputs
from lsp.iteration import Candidate

def revise(previous, new_path):
    fields = previous.inputs.model_dump()
    fields["path"] = tuple(new_path)
    return Candidate(previous.capability, inputs=Inputs.model_validate(fields))
```

An author can use `trace[-1].inputs` and `trace[-1].evaluation.feedback` after
a scored run. Rejected attempts may lack inputs or a capability. The winning
`outcome.best.candidate` includes the validated inputs, even for the default
proposal. Return that candidate again with the same runtime, seed and source
to reuse the request. Traces include prompts and selections. Review them before
sharing.

## Enforce the original motion goal

For a source edit, supply a [goal](goals.md) in the original inputs. A
candidate that changes or drops it is rejected before execution. After a
render the loop encodes the result in a temporary directory and [tracks the
output](observation.md). Pass `motion_tracker=` to choose a trusted tracker
instead of SAM2. A missed constraint skips scoring and returns
`trace[-1].observation` with the measured path, missed frames and signed
target offsets. The author can revise the program on the next attempt.
The loop cannot turn a failed motion check into a pass using a high score.
A tracker or encoding exception stops the loop. Keep a separate record of
any rejected media the application needs after the attempt.

## Check measured motion

Measure the subject independently in the source and rendered frames, for example
with `lsp.motion.track_centroids` on separate mask tracks. Keep the evaluation
targets fixed while revising the proposed path. Supply the expected frame count
from the clip contract. Each track must contain one normalized `(x, y)` per
frame in order. Missing or invalid points raise an error. The checker cannot
verify tracker identity or detect fabricated or interpolated measurements.

```python
from lsp.iteration import PathTarget, check_trajectory

report = check_trajectory(
    observed=((0.25, 0.5), (0.5, 0.5), (0.75, 0.5)),
    source=((0.25, 0.5), (0.2, 0.5), (0.15, 0.5)),
    frames=3, fps=24, size=(384, 256),
    targets=[
        PathTarget(frame=1, xy=(0.5, 0.5), tolerance_px=3),
        PathTarget(seconds=2/24, xy=(0.75, 0.5), tolerance_px=3),
    ],
)
assert report.hit and report.travel_px == 192
```

Frames start at zero. Times round to the nearest frame, ties forward.
`frames` and `errors_px` list the checked indices and distances in target order.
Every target must fall within its tolerance for `hit`. The total measured path
length is `travel_px`. The largest same-frame distance from the original subject
is `max_separation_px`. A static subject can satisfy a position check, so apply
separate motion or separation thresholds in your evaluator when needed.
