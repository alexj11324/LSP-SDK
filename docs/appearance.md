# Grade an H3 shot during encoding

`grade` accepts the same PIL source frames and encoder stem as [scene encoding](scene.md). It returns three feature editors. Use a soft THW matte in [0, 1] for the area that should receive the change.

```python
from lsp import MODELS
from lsp.appearance import grade
from lsp.scene import encode

n = len(frames)
t = [i / (n - 1) for i in range(n)]
edits = grade(
    frames, vae.encoder.conv_in, mask=matte,
    exposure=[0.5 * u for u in t], saturation=0.85,
    rgb_gain=(1.1, 1, 0.9),
    light_position=[(0.2 + 0.6 * u, 0.4) for u in t],
    light_radius=0.18, light_ev=1,
    reference=reference_image, reference_mix=0.3,
)
sample = encode(vae, MODELS["minimax-h3"], frames, edit_features=edits, separate_time=True)
```

Each control can be constant or a sequence of one value per source frame. A position or gain uses one pair or triple per frame. Keep the frames, matte and stem unchanged until encoding finishes.

- The optional PIL reference shifts each selected frame's mask-weighted mean toward the reference image's mean in linear RGB. Mix ranges from 0 to 1. This preserves local differences before clipping. A tight reference crop works best.
- Saturation ranges from 0 (Rec. 709 grayscale) to 8. RGB channel gains range from 0 to 16. Both default to 1.
- Exposure and light strength are additive stops from −16 to 16 each. A light at normalized `(x, y)` drops to half its stop adjustment at the specified radius, measured in image heights (0.000001 to 16). Positive y points down. The falloff is radial and ignores depth, shadows and occlusion.
- The matte blends the resulting sRGB change before the stem's spatial filter. The filter reaches one pixel past a mask edge. Each kernel slice projects its own normalized change into the corresponding causal feature response. The encoder handles temporal shifts, clip boundaries and tiling. Only the current edit chunk needs accelerator workspace.

The operation leaves source frames and weights intact. Subsequent encoding and decoding can alter neighboring pixels. A 2D lighting adjustment cannot recover clipped highlights or reconstruct unseen geometry.
