# Temporal self-attention for Wan

Use `temporal_attention` around one local Wan run to encourage an object at moving positions to retain features from the first latent frame. The hook adds a positive bias to the selected query–key logits before softmax in Wan's native self-attention. Each selected later query sees every selected first-frame key with its relative odds multiplied by `exp(bias)`. Other logits and text cross-attention receive no direct edits.

From the SDK repository root, with the `gpu` extra and a CUDA device supporting BF16, run the following example. The existing motion-path capability still applies its own post-step latent edits.

```python
import json
from pathlib import Path

import torch
from lsp import Capability, Runtime
from lsp.attention import temporal_attention

cap = Capability.load("examples/wan")
inputs = json.loads(Path("examples/wan/inputs.json").read_text())
runtime = Runtime.local(cap.model.id, cap.model.revision)
pipe = runtime.adapter.load()

mask = torch.zeros((5, 16, 24), dtype=torch.bool)
for frame, center in enumerate((5, 9, 12, 15, 19)):
    mask[frame, 6:10, center - 2 : center + 2] = True

with temporal_attention(
    pipe, layers=(0, 1), start=2, stop=6, mask=mask, bias=2.0
) as events:
    result = runtime.run(
        cap, inputs=inputs, seed=42, budget={"max_inference_steps": cap.steps}
    )
print(events)
result.save("wan-attention-run")
```

The boolean mask uses `[latent frame, patch row, patch column]`. The SDK's 17 frames at 256 × 384 encode to a 5 × 32 × 48 latent grid. Wan's 1 × 2 × 2 patches produce 5 × 16 × 24 tokens. Frame zero selects reference keys. The remaining frames select queries independently, so the region can move, change size or disappear.

Block indices and scheduler steps start at zero. The interval includes `start` and excludes `stop`. Each `(step, block)` event records one biased forward pass, twice per step and block with classifier-free guidance. Missing or repeated passes raise an error on normal exit. Exceptions remove the hooks and propagate. Use a dedicated pipeline during the context. The runtime records these calls in `attention_events` and disables CLI replay because the mask is external to the exported capability.

This implementation targets the SDK's single Wan 2.1 T2V transformer, batch size one, flow UniPC and the native Diffusers attention processor. It shares one dense model-dtype bias across layers and heads, capped at 4,096 tokens (64 MiB for float32). The SDK grid uses about 7 MiB in BF16. CPU tests use randomly initialized Wan weights with precomputed embeddings and latent output. Visual consistency with pretrained weights remains unverified.
