# Remember a hidden object and reuse its appearance

`SceneMemory` keeps named samples and their state. You can export selected entries to another project. Supply the facts and the swaps yourself. For example, start with a [clean Wan sample](scene.md) named `opening` that shows a ball on the left before the cups cover it.

```python
from lsp.memory import SceneMemory, reuse_span

regions = {
    "left":   (0.00, 0.50, 0.25, 0.75),
    "middle": (0.375, 0.50, 0.625, 0.75),
    "right":  (0.75, 0.50, 1.00, 0.75),
}
memory = SceneMemory()
for position, region in regions.items():
    memory.save(position, opening, ball=position == "left", origin=region)

memory.swap("left", "middle")
memory.swap("middle", "right")
state = {position: memory.recall(position) for position in regions}
reveal = next(pos for pos, (_, facts) in state.items() if facts["ball"])
sample, facts = state[reveal]
assert reveal == "right" and facts["origin"] == regions["left"]
```

Saving replaces the slot. Both save and recall copy the entire CPU sample and its facts. Use small, copyable values. A swap moves both together without changing the source coordinates. Missing positions raise `KeyError`.

## Align the reveal with a later shot

Use the same pinned model as the sample. This hook transfers latent frames 0 and 1 from the opening to frames 3 and 4 of a new shot. Omit `length` to insert just one keyframe.

```python
from lsp import Capability, Inputs, Runtime

data = Capability.load("examples/wan").model_dump()
data["program"].update(start=data["steps"] - 1, stop=data["steps"])
cap = Capability.model_validate(data)
hook = reuse_span(
    sample, cap,
    source=Inputs(prompt="opening", target_region=facts["origin"]),
    source_frame=0, target_frame=3, length=2, strength=1.0,
)
runtime = Runtime.local(cap.model.id, cap.model.revision)
result = runtime.run(
    cap, inputs={"prompt": "A cup lifts to reveal a ball", "target_region": regions[reveal]},
    seed=42, budget={"max_inference_steps": cap.steps}, hook=hook,
)
```

The two `Inputs` regions use normalized coordinates. Each can follow its own path over its full clip. The hook crops the source at each selected time, resizes it bilinearly to the destination if needed and blends it there. A strength of 1 replaces the patch. Cells outside the destination stay unchanged. Decoding can affect neighboring pixels.

Frame indices are zero-based latent indices. Wan has five for 17 decoded frames. Qwen has one and accepts static regions only. The hook runs locally on the final clean step and leaves earlier steps untouched. It does not infer swaps, condition earlier denoising, or process audio. See [scene editing](scene.md) for combining hooks and repairing boundaries.

## Carry selected subjects or scenes into a different project

Record a clean sample and the source selection together. An optional path on the selection follows the subject over the clip. Give it a short, non-sensitive prompt. Everything supplied in `source` is stored.

```python
from lsp import Inputs
from lsp.memory import SceneMemory

memory = SceneMemory()
memory.save(
    "red-cup", opening,
    source=Inputs(prompt="cup", target_region=(0, 0, 0.25, 0.25),
                  path=((0, 0.125, 0.125), (1, 0.625, 0.125))),
    identity="red cup with a chip", pose={"handle": "left"},
    references=["prop-catalog:cup-03"],
)
memory.save("kitchen", opening, lighting="overcast")
memory.dump("take-1", names=["red-cup", "kitchen"])

# Copy the directory into the next project. Use the same model and resolution.
library = SceneMemory.load("take-1")
sample, state = library.recall("red-cup")
assert state["pose"]["handle"] == "left"
hook = library.reuse("red-cup", cap, source_frame=1, target_frame=3, length=2)
```

Pass this hook to `runtime.run` as above. Its new `inputs` control destination and motion. A slot without a saved `source` can still be recalled and used with an explicit `reuse_span` selection. The facts describe what you recorded. The SDK does not recognize people, estimate poses or enforce identity across generations.

Use a new directory for each snapshot. Select names explicitly, or pass `names=memory.names` for all. Version 1 stores a JSON manifest and one numbered SafeTensors file per selected slot. The **whole clean grid** travels with the selection, including areas outside it. Only share samples and facts you intend to disclose. Use finite JSON data for facts. Tuples become arrays. References remain values, so use portable identifiers instead of private paths. No referenced files are opened or bundled. Loading checks the format, version, selection, per-file SHA-256, supported model and latent grid. Checksums detect accidental changes and do not authenticate a sender.

## Find a returning subject among several candidates

Start with two clean samples, `opening` and `later`, from the same pinned model and resolution. Review the subject in the opening shot and mark when its selection is reliable. Give each possible match in the later shot its own selection. A selection can follow a path. Omit shot-only controls such as `protect`, `rigid_layers` and `regions`. Use half-open **decoded** frame intervals local to each sample, such as [`track.visible`](analysis.md) from a single-shot analysis. Remove intervals where the tracker switched subjects.

```python
from lsp import Inputs
from lsp.memory import SceneMemory, SubjectView

memory = SceneMemory()
memory.remember(
    "cup", opening,
    SubjectView(
        selection=Inputs(prompt="cup", target_region=(0, 0, 0.25, 0.25)),
        visible=((1, 5), (9, 13)),
    ),
    state={"lid": "open", "contents": "ball"},
)
memory.dump("cup-memory", names=["cup"])

library = SceneMemory.load("cup-memory")
candidates = {
    "left": SubjectView(Inputs(prompt="two cups", target_region=(0, 0, 0.25, 0.25)), ((5, 17),)),
    "right": SubjectView(Inputs(prompt="two cups", target_region=(0.75, 0, 1, 0.25)), ((9, 17),)),
}
match = library.match("cup", later, candidates, min_similarity=0.85, min_margin=0.05)
print(match.scores)
if match.candidate is None:
    raise LookupError(match.reason)

_, facts = library.recall("cup")
print(match.candidate, facts["state"], match.source_frame, match.target_frame)
hook = match.reuse(cap, strength=0.5)
```

`remember` stores the sample, its `source` selection, `subject_visible` intervals and your facts in the same slot. A reference needs at least one nonzero descriptor from a fully visible sampling window. For example, Wan latent frame 1 requires decoded frames 1 through 4. H3 starts a new window at each 17-frame boundary. A still uses `((0, 1),)`.

The matcher averages each selected latent patch into a 2×2 grid per channel. For each usable candidate window it takes the highest cosine similarity to any trusted window, then averages these scores across the candidate. `scores` lists the scored candidates in descending order. Names, prompts, stored facts and RGB values do not enter the score. Candidates without usable windows are omitted. If none remain, the reason is `no_evidence`. A top score below `min_similarity` gives `low_similarity`. A lead over the runner-up smaller than `min_margin` gives `ambiguous`. Both thresholds must be positive. The defaults above are heuristics. Calibrate them on your material and review similar-looking objects, shared backgrounds and large pose changes. This comparison cannot verify a person's identity.

A rejected match cannot produce a hook. An accepted match selects the strongest pair of **latent** frames. Use the final-step capability above and pass `inputs=match.target.model_dump(mode="json")` and `hook=hook` to `runtime.run`. The hook checks those inputs and transfers one patch into the new run. Reproduce the later shot's setup to keep that location meaningful. Facts remain available to your program. The matcher leaves both samples and all analysis tracks unchanged.

## Join successive H3 continuations

```python
from lsp.contracts import ShotProgram
from lsp.memory import stitch_shots

continue_22 = ShotProgram(op="continue", overlap=22)
sequence = stitch_shots(
    first.frames,
    [(continue_22, second.frames), (continue_22, third.frames)],
)
assert len(sequence) == 328
```

Use each actual [continuation program](h3.md#continue-a-shot) and its 124 decoded frames at 24 fps. Each program cuts the **preceding shot** at `after_frames` (default 124) and drops the repeated prefix of the new shot. Supported overlaps are 5, 22, 39, 56, 73 and 90 decoded frames. A cut cannot move back into a prefix already discarded at an earlier join. Use equal-size images and each result's `frames` rather than its accumulated `sequence`. The function joins frame references in memory. It does not run the model, verify frame timestamps, infer continuity from pixels or blend seams.

## Transfer a sparse latent delta across runs

Use `extract_delta` and `apply_delta` to capture a localized edit between two
matching samples (`before` and `after`) and apply it onto another shot—either
in place or at a shifted temporal offset—without editing RGB pixels.

```python
from lsp.memory import LatentDelta, apply_delta, extract_delta

delta = extract_delta(
    before_sample,
    after_sample,
    mask=local_mask,
    frames=(10, 14),
    threshold=0.01,
    note="wrist boundary fix",
)
digest = delta.save("wrist-fix.safetensors")

restored = LatentDelta.load("wrist-fix.safetensors", expected_digest=digest)
updated, report = apply_delta(
    target_sample,
    restored,
    target_frame=20,
    strength=1.0,
    protect=locked_mask,
)
assert report["outside_changed_cells"] == 0
```

`extract_delta` computes `after.grid - before.grid`, restricts it to optional
`mask` (boolean latent THW or H3 pixel THW) and `frames=(start, stop)`, and
zeroes entries with `abs(delta) <= threshold`. `LatentDelta` records
`changed_cells`, `total_cells`, `changed_fraction`, `max_abs_delta`, and
`source_frames`.

`LatentDelta.save(path)` writes a single `.safetensors` file with embedded JSON
metadata atomically (`O_EXCL`, mode `0o600`, no pickle) and returns its SHA-256
digest. `LatentDelta.load(path, expected_digest=...)` rejects symlinks, digest
mismatches, and metadata/tensor tampering. `apply_delta` scales by `strength`,
enforces model/shape/finiteness checks, zeroes updates on `protect`, and reports
exact `changed_cells`, `outside_changed_cells` (always `0`), and
`protected_blocked_cells`.
