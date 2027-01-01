# Local feature transport

Use `FeatureTransport` as a trusted Python hook with the SDK's GPU extra. Run this example from the repository root on a supported CUDA machine.

```python
import json
from pathlib import Path

from lsp import Capability, Inputs, Runtime
from lsp.transport import FeatureTransport

cap = Capability.load("examples/wan")
inputs = json.loads(Path("examples/wan/inputs.json").read_text())
hook = FeatureTransport(
    source_path=((0, 0.5, 0.5), (1, 0.7, 0.5)),
    reference_frame=0,
    strength=cap.program.strength,
    feather=0.25,
)
print(hook.plan(Inputs.model_validate_json(json.dumps(inputs)), frames=5))

runtime = Runtime.local(cap.model.id, cap.model.revision)
result = runtime.run(
    cap, inputs=inputs, seed=42,
    budget={"max_inference_steps": cap.steps}, hook=hook,
)
result.save("transport-run")
```

The hook runs during the capability's post-step interval and replaces its built-in operation. Save `hook.model_dump_json()` with the experiment to reproduce the hook settings. The capability digest and CLI replay do not cover custom Python hooks.

- Each keyframe is `(time, x, y)` in [0, 1], measured from the upper left. Paths start at time 0 and end at 1. The plan linearly interpolates the two centers at each latent frame. The bundled Wan adapter has five latent frames for 17 output frames.
- The source defaults to the grid center. Omit `reference_frame` to follow `source_path` in each frame. With an anchor, the hook reads the source at that zero-based latent frame and reuses its appearance even if later source frames are occluded. Each denoising step reads its own snapshot. Nothing is cached across steps or runs.
- The target follows `inputs.path`, or stays at the center of `inputs.target_region` for a still image or an empty path. The region sets the patch width and height. Bilinear sampling uses cell centers. A smoothstep mask fades inward from each edge over `feather` times the corresponding half-size. Both `strength` and `feather` are in (0, 1].
- The hook copies features. It leaves cells outside the destination and samples beyond the source grid unchanged. It does not erase the original object, locate it automatically, or infer which foreground objects should occlude it. A patch narrower than a latent cell can miss all cell centers. The runtime rejects an entirely ineffective intervention.

The CPU tests check tensor behavior. Visual fidelity, object tracking and identity retention require separate model evaluation.

## Encoder edits

Pass the callback from `move_features(transport, inputs, frame_count, matte=mask, background=plate)` to [encode](scene.md). Supply a THW foreground opacity in [0, 1] and a callable returning a clean BCTHW plate from a feature chunk and its offset. Samples are premultiplied by opacity before interpolation. A zero destination opacity restores the plate. Without either argument, the legacy full-field transform stretches the surrounding features and is unsuitable for a locked camera.

For a causal 3×3×3 stem, `separate_time=True` applies the editor independently to each kernel tap over the full sequence with offset zero. It uses more memory than chunked editing. A callback must return consistent results across taps. The three responses are shifted back into their original temporal alignment and summed with the bias exactly once.

For a camera move, `parallax(disparity, camera_offsets, foreground)` takes a nonnegative THW relative inverse depth field, one normalized (x, y) offset per frame and a THW boolean subject mask. It inverse-samples background features while keeping the subject fixed. The caller provides depth and segmentation. Invalid samples fall back to existing features. Supply a disocclusion mask to `Sample.repair` to regenerate those regions. This approximation does not reconstruct 3D geometry.
