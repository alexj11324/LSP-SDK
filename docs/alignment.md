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

Up to 21 evenly spaced frames are aligned to the first view. A background
sample needs at least three agreeing observations and at least 60% agreement
among clear views. The provider retains a single RGB plate and its support,
then reprojects and filters only the requested chunk. Out-of-view pixels,
partial footprints crossing the image boundary and unsupported neighbors
of the spatial kernel are excluded. Unlike static edge continuation, this
mode trusts only observed texture.

A single translation cannot align rotation, zoom, parallax or independently
moving scenery. Areas beyond the first view and persistently hidden details
stay unsupported. The caller must fill or repair these regions separately.
