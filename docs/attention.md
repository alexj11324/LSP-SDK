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

## MiniMax-H3 trajectory and text K/V attention

`lsp.h3_attention` provides latent-only attention hooks for Diffusers 0.44 MiniMax-H3 (`t2va` and `fl2va`; Ref2VA is rejected before inference). In addition to discrete `temporal_attention`, `text_attention`, and portable `steer_request`, two continuous CMU-style steering hooks are available:

### Trajectory-following Gaussian attention bias (`trajectory_attention`)

`trajectory_attention` biases target video queries (`t >= history`) toward reference `keys` in early latent frames along a continuous target `(x, y)` trajectory `path`:

```python
from lsp.h3_attention import trajectory_attention

with trajectory_attention(
    pipe,
    layers=(2, 5),
    start=0,
    stop=20,
    keys=[(0, 4, 3), (1, 4, 4)],          # or 2D/3D bool mask, or {group: keys}
    path=[(0.2, 0.5), (0.8, 0.3)],        # normalized [0, 1] by default, or patch coords with coord_space="patch"
    coord_space="normalized",             # "normalized" (cell-center x*W - 0.5), "patch", or "auto"
    sigma_patch=1.5,
    strength=2.0,                         # constant, per-frame sequence, or callable strength(t)
    min_sigma=0.48,                       # only active while scheduler sigma >= min_sigma
    history=2,
) as events:
    result = runtime.run(cap, inputs=inputs, seed=42, budget={"max_inference_steps": 30})
```

- At each active step (`start <= step < stop` and `scheduler.sigmas[step] >= min_sigma`), query patch `(t, y, x)` receives bias `strength(t) * exp(-d^2 / (2 * sigma_patch^2))` against the selected reference `keys`, where `d` is Euclidean patch distance to `path[t]`.
- `coord_space` defaults to `"normalized"`, mapping `[0, 1]` coordinates to patch cell centers `x * width - 0.5` and failing closed on values outside `[0, 1]`. Pass `coord_space="patch"` for patch indices, or `coord_space="auto"` for unambiguous inference (ambiguous integer `[0, 1]` pairs fail closed). Normalized `[0, 1]` timestamps interpolate along H3's causal clock via `ops.time_at(frame, frames, clock="h3_latent")` on native H3 latent counts (`37..102`).
- Multi-frame `history > 1` works with or without FL2VA condition keyframes: frame `0` keys resolve from the first-frame condition rows when present (`count > 0`) and frames `1..history-1` resolve from generated rows. Invalid condition alignments fail closed.
- Only unlocked query rows receiving nonzero bias are recomputed (in chunks of 64 to bound attention-mask memory); text, audio, condition, history, locked clean, and zero-bias rows stay bit-for-bit unchanged.
- Yields `AttentionEvent(step, layer, active_queries, max_bias, sigma)` records for every `(step, layer)` in `[start, stop) x layers`, recording gated-off steps (`sigma < min_sigma`) with `active_queries=0, max_bias=0.0` and verifying exact call coverage on context exit.

### Text K/V token amplification (`boost_text_kv`)

`boost_text_kv` amplifies a unique prompt phrase's K/V tokens on masked video patches with optional continuous spatial falloff (`weight_map` in `[0, 1]`, shape `(T, H, W)` or `(H, W)`):

```python
from lsp.h3_attention import boost_text_kv

with boost_text_kv(
    pipe,
    prompt="A skater under a warm street lamp.",
    phrase="warm street lamp",
    layers=(3, 6),
    start=0,
    stop=18,
    mask=mask,
    copies=4.0,
    weight_map=lamp_falloff,   # bias at query q is weight_map[q] * log(copies)
    min_sigma=0.48,
) as events:
    result = runtime.run(cap, inputs=inputs, seed=42, budget={"max_inference_steps": 30})
```

- Mathematically, adding `copies - 1` identical post-RoPE copies of phrase K/V tokens in softmax attention is identical to adding `log(copies)` to their attention logits; continuous `weight_map[q] * log(copies)` generalizes this smoothly across space and time.
- Pass `duplicate_kv=True` with integer `copies >= 2` (and `weight_map=None` or binary weights) to explicitly concatenate extra post-RoPE phrase K/V tokens and verify numerical equivalence.
- Validates the prompt and phrase against live `Qwen3-VL` tokenization and H3 `token_tags`, respects `min_sigma` noise gating, skips locked clean rows, and leaves unmasked video, text, audio, and condition rows untouched.
- Offline tests in `tests/test_cmu_attention.py` validate exact Gaussian bias, noise gating, FL2VA multi-frame history, chunked BF16 execution, and logit-bias vs explicit K/V duplication equivalence on miniature H3 and Qwen3-VL models without loading pretrained weights.
