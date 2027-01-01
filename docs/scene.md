# Editing a source and reusing scene state

The SDK exposes trusted local functions for image and video experiments. The implementation follows the concepts in [CMU's public walkthrough](https://latent-space-programming.github.io/) and [skill descriptions](https://github.com/latent-space-programming/latent-space-programming.github.io/blob/main/diagrams.js). The operators here are independent implementations. Their formulas and performance have not been matched to the authors' experiments.

## Move an object in an existing clip

Run the [Wan generator](../README.md#run-locally-on-a-gpu), then use its 17-frame output if it contains a single clearly visible red ball.

```sh
python examples/move_ball.py runs/video/video.mp4 runs/moved
```

The example measures the centroid of red pixels in each input frame. It plans a straight path, then changes features inside the first causal convolution of the frozen Wan VAE encoder. The selected region moves rigidly while the surrounding features stretch to fill the gap. The original pixels are never composited into the output. The decoder reconstructs the edited video. Check the output and the per-frame centers in `run.json`. A red distractor, a different framing or a busy background can break this simple tracker. The example has no physics solver or depth estimate.

## Keep a named reference across runs

`encode` takes one 384×256 PIL frame for Qwen or 17 for Wan. Its optional `edit_features(features, offset)` receives a BCTHW feature chunk and the first source frame index. It must return the same shape, dtype and device. `Sample` holds a detached CPU copy of clean normalized latents. Store it alongside application state. For example, keep an object's last visible appearance while your application continues to update its position off screen. The SDK does not infer those facts.

```python
from lsp.scene import encode, decode

memory = {"red-ball": encode(vae, model, frames)}
preview = decode(vae, memory["red-ball"])
```

Use the VAE for the same pinned model on its target device as in [move_ball.py](../examples/move_ball.py). A Wan sample has five latent frames for 17 decoded frames. For reuse across samples, call `sample.reuse(source_frame=0, target_frame=4, strength=0.8)` as a hook on the final step only. It copies the corresponding region in the same spatial coordinates. To move a reference, combine with [feature transport](transport.md).

## Repair a region

With the `memory` above and a Wan runtime, edit only the moving region in latent frames 1 through 3. Start after step 15 and keep anchoring until the final update.

```python
import json
from pathlib import Path
from lsp import Capability, Runtime

data = Capability.load("examples/wan").model_dump()
data["program"].update(start=15, stop=data["steps"])
cap = Capability.model_validate(data)
runtime = Runtime.local(cap.model.id, cap.model.revision)
repair = memory["red-ball"].repair(cap, seed=42, frames=(1, 4), feather=1)
result = runtime.run(
    cap, inputs=json.loads(Path("examples/wan/inputs.json").read_text()),
    seed=42, budget={"max_inference_steps": cap.steps}, hook=repair,
)
result.save("runs/repaired")
```

The initial replacement uses seeded flow noise. Each subsequent post-step keeps the solver prediction inside the moving mask and restores the reference outside at the next scheduler sigma. Feathering tapers inside the boundary. The last sigma is zero. This preserves unmasked latents, with no guarantee of identical decoded pixels. The UniPC solver retains its previous update history.

Use `lsp.scene.compose(first_hook, second_hook)` to apply several edits in order. All hooks share the capability's interval. Schedule final-only hooks explicitly, for example by checking `sigma == 0` in your callback. Treat samples and run reports as private data. Only trusted local Python can supply hooks. The CLI and remote worker accept declarative programs only.
