# Revise a latent program locally

Use `lsp.iteration.iterate` to try several programs against the same input and seed.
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
on failure. The loop stops when fewer than two steps remain, the evaluator asks
to stop, or a callback or runtime fails outside proposal validation. The trace
records the failed stage and exception type. These limits cover SDK attempts and
inference steps. Set any provider token, time and cost limits in the callbacks.

The highest finite score wins, with ties going to the first result. If no run
was scored, `outcome.best` is `None`. The trace omits frames and Python callbacks.
A score or stop decision leaves the capability's validation status `pending`.
Independent testing on unseen inputs is a separate step.
