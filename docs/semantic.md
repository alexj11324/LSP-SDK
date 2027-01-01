# Direct appearance changes to moving regions

Use `Appearance` in a local [H3](h3.md) scene to give a background, weather,
lighting, material or style its own spatial and temporal scope. Supply a single
prompt and identify the phrases to route to particular patches. The model
receives the original frames through the encoder. The edit changes sampling
states and attention inside the frozen model.

```python
from lsp.control import Scene
from lsp.semantic import Appearance

scene = Scene("source.mp4")
# sky, pavement and foreground are boolean [frames, height, width] tracks.
look = (
    Appearance(
        "A street under winter clouds at dusk with wet cobblestones.",
        steps=30, layers=(2, 5), start=10, stop=26,
    )
    .region("winter clouds", sky, strength=0.75)
    .region("wet cobblestones", pavement, frames=(39, 124), strength=0.45, bias=2)
    .protect(foreground)
)
result = scene.render(appearance=look, seed=42, max_steps=30)
```

## Selection and protection

- Use 124 frames at 24 fps. Masks follow the output view and can change on
  every frame. Omitting a region mask selects the entire view. The optional
  `frames=(first, stop)` interval includes the first frame and excludes the stop.
  Scene rendering can also resolve a tracked subject as a mask.
- A single selected pixel claims its whole 32 × 32 patch for that H3 causal
  window. H3 groups the first frame of each 17-frame clip alone, then groups
  four frames at a time. A rule starting on frame 3 can affect frames 1–4.
  Later rules win at patch resolution. A single protected pixel vetoes its
  patch for that window, including protection passed to `Scene.render` and
  identity locks. A fully excluded region raises an error.
- The region's `strength` in (0, 1] releases all four latent cells in each
  selected patch when the sampling noise level reaches that threshold.
  Larger values release earlier. All other cells stay anchored to the encoded
  draft at the final denoising step. Protection applies to the sampling pass.
  A separately requested [grade](appearance.md) changes the draft first.

## What the model receives

Every region phrase must appear exactly once, span complete tokenizer tokens
and occupy a distinct part of the prompt. At selected layers and steps,
generated video queries receive a positive logit bias for their own phrase.
They receive negative infinity for each other region's phrase, giving those
keys zero direct attention weight. Queries outside every region exclude all
regional phrases. Text, audio and keyframe queries keep their native attention.
The default affects layer 0 for every denoising step. Layer and step indices
start at zero and `stop` is exclusive.

These constraints cover direct attention at the selected blocks. Contextual
prompt embeddings, other layers and the decoder can propagate information
across regions. A locked latent does not guarantee identical output pixels.
Inspect the decoded result separately for semantic quality and visible changes.

Use `appearance` and `redraw` in separate renders. Ref2VA and conflicting
attention hooks on the same step and layer are unsupported. This is a trusted
local program. Preserve the calling code and input tracks to rerun it. The
inner sampler request alone cannot reconstruct the masks.

With boolean tracks, `look.compile(scene.frames.shape[:3]).report()` previews
patch counts and causal windows per region without model weights. The completed
run also reports matched prompt token counts, mask digests and verified
`[step, layer]` calls shared by the regions. Offline tests exercise random
miniature H3 and Qwen3-VL models. They validate routing and sampling boundaries
without measuring pretrained visual quality.
