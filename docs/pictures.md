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

## Native H3 image references

Use `references=[subject, scene]` instead of `pictures` to select the
[MiniMax H3 Ref2VA workflow](https://github.com/MiniMax-AI/MiniMax-H3) in Diffusers.
It loads the pinned model's `transformer_ref` partition. Qwen3-VL reads the
images in order as `<Picture 1>`, `<Picture 2>`, and so on. The video VAE
also encodes each image at its own aspect ratio. Its rows condition every
denoising step. Local callbacks receive only the generated video grid.
They leave the reference prefix and the separate audio stream untouched.

```python
from PIL import Image
from lsp import MODELS, Runtime

model = MODELS["minimax-h3"]
with Image.open("subject.png") as subject, Image.open("scene.png") as scene:
    runtime = Runtime.local(model.id, model.revision, references=[subject, scene])
```

Pass one to nine PIL images with aspect ratios from 1:4 through 4:1.
The released workflow scales each image to a 2048-pixel short edge before
encoding, independently of the target canvas. Budget memory accordingly.
Use a generation program without attention selections. The repository's
`examples/minimax-h3` manifest includes attention and cannot run unchanged
with native references. This mode rejects shot edits, clean anchors, custom
attention, first and last frames, and semantic `pictures`.

Use repeated `--reference` arguments with local `run`, `registry run` or
`replay`. The ordered RGB fingerprints live in `run.json` under
`references`, separately from `pictures`. Replay rejects missing, changed
or reordered images before loading the model.

The [reference example](../examples/references) uses two images in prompt
order. The planner validates explicit numbered media tags such as
`<Picture 2>`. The first image supplies the subject and the second the
location. This is a prompt convention. The model can still mix attributes.

```sh
lsp plan examples/references --inputs examples/references/inputs.json --references 2 --max-steps 30
lsp run examples/references --inputs examples/references/inputs.json \
  --reference subject.png --reference scene.png --max-steps 30 --output take
lsp replay take/run.json --reference subject.png --reference scene.png \
  --max-steps 30 --output another-take
```

The inline RunPod worker supports timed keyframes only. Use the local SDK on
the GPU host for native references and semantic pictures. These are image
inputs. The public H3 model's reference video and audio modes are outside
this adapter's current contract. Use [view guides](viewguide.md) when
the task depends on observing a surface from another angle.
