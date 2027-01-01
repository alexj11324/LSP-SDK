# Semantic picture references for MiniMax H3

Use an ordered list of PIL images to describe people, objects or settings.
Mention each reference by number in the prompt. For example, `Use the outfit
from <Picture 1> in the room from <Picture 2>.` The SDK copies the images as
RGB when creating the runtime.

```python
from PIL import Image
from lsp import MODELS, Runtime

model = MODELS["minimax-h3"]
with Image.open("outfit.png") as outfit, Image.open("room.png") as room:
    runtime = Runtime.local(model.id, model.revision, pictures=[outfit, room])
```

The Diffusers Qwen3-VL encoder processes the pictures in order before the
prompt. If you also supply `first_frame` or `last_frame`, their visual labels
follow the pictures, first then last. Only those keyframes enter the VAE as
timed conditions. An attention program requiring a first frame still needs
one. Reference images guide the model without guaranteeing exact identity,
pose or spatial placement.

Local `run`, `registry run` and `replay` accept repeated `--picture` options.
Supply the original images on replay, in the same order. The CLI applies
EXIF orientation before RGB conversion. The run report stores SHA-256
fingerprints of RGB dimensions and pixels in `pictures`. File names and
encoded image bytes are not recorded there.

```sh
lsp run examples/minimax-h3 --inputs inputs.json --max-steps 30 \
  --picture outfit.png --picture room.png --output first
lsp replay first/run.json --max-steps 30 \
  --picture outfit.png --picture room.png --output again
```

This path requires an H3 denoising pass. A source shot can use pictures when
its guided pass actually runs. An encoder-only edit or skipped repair cannot
apply them. Larger images and longer reference lists increase the number of
visual tokens and model memory usage.
