# Masked decoder feedback

Use a trusted local Python hook to change a latent by differentiating an RGB loss through the frozen VAE. The hook supports the pinned Qwen Image, Wan 2.1 and MiniMax H3 adapters. The example steers a rectangle toward red. It has no object detector and cannot tell whether that rectangle contains a mug or a ball.

Run from the SDK root with the GPU extra installed and a supported CUDA device. Set `name = "wan"` for the video example and its moving mask.

```python
import json
from pathlib import Path

from lsp import Capability, Runtime
from lsp.refine import decoder_refine, red_loss

name = "qwen-image"
root = Path("examples") / name
data = Capability.load(root).model_dump()
data["program"].update(start=data["steps"] - 1, stop=data["steps"])
cap = Capability.model_validate(data)
runtime = Runtime.local(cap.model.id, cap.model.revision)
result = runtime.run(
    cap,
    inputs=json.loads((root / "inputs.json").read_text()),
    seed=42,
    budget={"max_inference_steps": cap.steps},
    hook=decoder_refine(runtime, red_loss, iterations=2, max_delta=0.05),
)
result.save(f"refined-{name}")
```

The hook replaces the manifest operation and strength during the selected post-step interval. Start with the final step. Earlier latents are still noisy, so their decoded previews can be misleading. Each iteration adds a full VAE decode and a backward pass, which require additional time and memory beyond the denoising step budget.

## Writing a loss

Pass a callable accepting `pixels` and `mask`. Pixels are float32 RGB in [0, 1] with shape `(1, 3, frames, height, width)`. The Boolean mask has one channel and follows `target_region` and the optional video path at decoded resolution. Return one finite floating-point scalar connected to the pixels by differentiable PyTorch operations. For example, to encourage a brighter region, minimize its negative mean.

```python
def brighten(pixels, mask):
    return -pixels.masked_select(mask).mean()
```

The hook unpacks Qwen's 2×2 patches, keeps Wan's temporal grid, and reverses per-channel normalization in the VAE's dtype. It enables autograd locally on a fresh latent copy and only requests its gradient. Every iteration masks the gradient on the latent grid, normalizes by its largest absolute entry, and takes a descent step. Cells outside the mask stay unchanged. Decoding can still influence neighboring pixels.

`iterations` ranges from 1 to 8. `max_delta` lies in (0, 1] and bounds the absolute change of each latent element across all iterations **per callback**. A bounded step need not lower every loss. Saturation and low precision can also produce an unchanged latent, which the runtime rejects if no selected callback had any effect.

The run report marks a custom hook. Keep the hook source, loss and settings with your experiment because the manifest does not serialize Python code. The hosted worker and CLI replay cannot execute this hook. Offline CPU tests use reduced, randomly initialized Diffusers VAEs and scheduler fixtures. They establish gradient flow and layout handling only. The [H3 return example](gpu-check.md#minimax-h3-on-colab-g4) performed decoder feedback on a real clip. Full-frame optimization at native resolution has a different memory cost.

## Keep a local structure stable in an H3 sample

Use `refine_region` after an edit when you have an aligned reference for a
specific structure, such as a window beside a moving subject. Supply all 124
reference frames as RGB PIL images or a CPU uint8 THWC array. Only pixels in
the nonempty boolean THW mask contribute to the score. Exclude the intended
movement from this objective.

```python
import torch
from lsp.camera import subject_mask
from lsp.refine import refine_region

mask = torch.zeros((124, *sample.size[::-1]), dtype=torch.bool)
mask[48:57, 32:112, 16:80] = True
# moving_subject is a matching THW boolean track.
mask &= ~moving_subject
editable = subject_mask(mask.float()) & ~subject_mask(moving_subject.float())
if editable.any():
    fitted, report = refine_region(
        vae, sample, reference_frames, mask,
        editable=editable, iterations=2, max_delta=0.04,
    )
```

Without `editable`, the function selects every H3 latent cell touched by
the mask in its causal time window and 16×16 spatial patch. An explicit
nonempty boolean latent THW mask replaces that selection. Only those latent
cells may change. Decoder attention, spatial tiles and temporal overlap can
still affect pixels outside the objective. Check surrounding frames separately.

The function freezes the VAE in evaluation mode and uses its float32 weights.
Each pass measures normalized MSE after rounding the selected RGB values to
8 bits. Gradient steps use the unrounded values. The best candidate in the
sample's original precision wins only on strict improvement. Saturation, a
tight delta bound or low latent precision can leave the original unchanged.
The report includes `before_mse`, `after_mse`, `applied`, `max_abs_delta`,
the number of selected `frames` and the number of update `iterations`.

The pinned decoder advances by five latent tokens per 17 output frames.
Feedback decodes seven tokens at full spatial extent for each selected block.
If the selection touches its leading five-frame cross-fade, it also includes
the previous block in the same decode, for twelve tokens total. The final
block includes the remaining five frames. Blocks accumulate gradients one at
a time, which can repeat work for overlapping selections. Each update needs a
forward and checkpointed backward pass plus a final score pass for the run.
Small pixel masks still require full spatial decodes. Native-resolution
activation memory can be substantial. The offline score comparison uses a
reduced, randomly initialized H3 and does not establish a GPU memory budget.
