# Adjust H3 encoder features

`grade` accepts the same PIL source frames and encoder stem as [scene encoding](scene.md). Only the frame count and dimensions are read from the source. The three editors operate at `vae.encoder.conv_in.causal_features` (the `GRADE_STAGE` constant), before combining the temporal taps and adding the stem bias. Use a soft THW matte in [0, 1] for the area that should receive the change.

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

## Feature controls

Keep the matte and stem fixed while encoding. Supply one value per control or a sequence indexed by source frame. The names are retained for compatibility. These controls act on learned features and cannot guarantee particular RGB values, photographic exposure or physical relighting.

- An optional original RGB PIL reference (at least 2×2) goes through the same H3 input normalization, padding and frozen spatial kernels at its native size. For each temporal tap, `reference_mix` in [0, 1] shifts the masked feature mean toward the corresponding reference channel mean. Full mix with a binary selection and neutral gains matches those feature means. Only the channel statistics are transferred. A nondefault mix requires a reference.
- `rgb_gain` takes three gains in [0, 16]. Each output channel receives a weighted average using its frozen filter's squared energy on the three input axes. The default is (1, 1, 1).
- `saturation` in [0, 8] scales channels in proportion to filter energy sensitive to differences between input channels. At zero, purely opponent filters are suppressed, while filters with equal input weights remain unchanged. The default is 1.
- `exposure` and `light_ev` each range from −16 to 16 in log₂ photometric stops. Because the H3 encoder normalizes RGB inputs by `(rgb - mean) / std`, multiplicative controls shift each causal tap response into black-anchored linear coordinates `(response + K * (mean / std)) * scale - K * (mean / std)` using only the frozen stem weights and fixed normalization constants. For uniform `exposure` on reflect-padded features, `+1` matches doubling linear RGB (`2^ev * rgb`) without darkening negative normalized activations or reading source pixels. The radial contribution falls to half at `light_radius` in image heights (0.000001 to 16). The normalized `light_position` uses positive x right and y down.

The soft matte interpolates only the incoming and adjusted feature tensors at each location. No edit is applied to source images, model weights or decoder output. Later model layers can propagate changes outside the mask. Measure any desired output effect separately.
