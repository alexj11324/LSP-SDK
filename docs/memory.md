# Remember a hidden object and reuse its appearance

`SceneMemory` keeps named positions in the current Python process. Supply the facts and the swaps yourself. For example, start with a [clean Wan sample](scene.md) named `opening` that shows a ball on the left before the cups cover it.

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
