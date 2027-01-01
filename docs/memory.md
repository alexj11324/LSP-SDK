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
