# Recovering moving-camera backgrounds

`background_taps(frames, foreground, stem)` retains the fixed-camera return
value, a visibility mask and three spatial responses. For a translating
camera, supply the observed **background image** displacement per frame.
Measure from the first frame of this window, positive right and down, in
fractions of image width and height. The first displacement must be zero.

```python
from lsp.camera import background_taps

# dx and dy are measured cumulative image shifts in pixels, not camera positions.
offsets = [(dx / width, dy / height) for dx, dy in measured_shifts]
background = background_taps(frames, foreground, vae.encoder.conv_in, offsets=offsets)
reliable, tap = background(delay=0, offset=3, count=2)
```

Use equal-sized uint8 RGB frames and THW foreground probabilities in [0, 1].
Include any other moving occluders in the mask. Rebase offsets when slicing
a longer track. The provider uses the same local source-frame index as the
feature editor, before adding the temporal delay. Delays 0, 1 and 2 select
the current and two preceding spatial kernel slices, respectively. The
returned Boolean mask has shape `[count, 1, H, W]`. The response has shape
`[count, C, H, W]` on the stem's device and in its dtype, without bias.
Use the response only where the mask is true.

## How the donor features are built

The frozen encoder receives up to 21 evenly spaced, unedited source frames.
Its usual input normalization and spatial padding are applied to each
frame. Each causal slice of the stem produces a separate bank of spatial
responses. The bias belongs to the final temporal sum and is omitted here.

The foreground mask excludes donors within five pixels of an occluder.
Only after convolution are responses aligned to the first view. Each
channel uses the temporal median of its clear responses. A donor must agree
with those medians across all channels and delays, within 8% of each
filter's maximum response range. At least three donors and at least 60% of
the clear observations must agree. The response bank is built in output
channel chunks to avoid retaining all frames for all channels at once.

Without offsets the result is a Boolean support mask of shape
`[1, H, W]` and three independent feature tensors of shape `[1, C, H, W]`.
With offsets the provider reprojects the requested feature bank into each
view. It excludes unsupported interpolation footprints, neighbors of
unsupported positions and shifted borders whose model padding does not
match. No composite image is created or fed back through the encoder.

A single translation cannot align rotation, zoom, parallax or independently
moving scenery. Persistently hidden detail has no measured support. The
camera editor can estimate missing features in the model and report areas
for denoising. An estimated feature is never reported as an observed donor.
