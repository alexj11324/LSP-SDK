# LSP SDK

Program a frozen image or video model from Python. [Redirect a tracked subject](examples/move-object), move the camera through a shot, redraw selected regions, or carry motion into the next clip. Save the program as a `.lsp` file and run it on another scene.

[Quick start](#quick-start) · [H3 recipes](docs/h3.md) · [Python API](#use-python) · [Colab and RunPod](docs/clients.md) · [Engineering review](docs/engineering-review.md) · [GPU runs](docs/gpu-check.md)

**Historical gallery.** The clips and comparisons below come from earlier SDK revisions. Some edits included RGB edge correction after decoding. The current SDK edits model states only. These assets document the earlier runs and do not validate the current pipeline. See the [engineering review](docs/engineering-review.md) for current evidence.

[![Night Mail — the keeper follows a golden paper crane, then turns toward the lighthouse](docs/assets/night-mail-story.webp)](https://raw.githubusercontent.com/alexj11324/LSP-SDK/main/docs/assets/night-mail-story.mp4)

**Night Mail** &nbsp; · &nbsp; MiniMax H3 &nbsp; · &nbsp; 1344 × 768 &nbsp; · &nbsp; 9.42 seconds at 24 fps

[Download the full MP4](https://raw.githubusercontent.com/alexj11324/LSP-SDK/main/docs/assets/night-mail-story.mp4) · [Original artwork](examples/night-mail/first.png) · [First shot](examples/night-mail) · [Continuation](examples/continue-shot) · [Run it yourself](docs/h3.md#generate-the-shots)

The first frame came from OpenAI ImageGen. MiniMax H3 generated the keeper's movements. The first program guided attention toward her face and added a little noise over the water. The second carried the last 22 frames into the next shot. The two clips share that context and join into one 226-frame sequence.

## Change the camera, keep the performance

Watch the lamp and lighthouse on the left of each view during the first shot. The keeper stays in place while the waterfront shifts behind her.

[![Synchronized comparison of the source shot on the left and the new camera path on the right](docs/assets/night-mail-compare.webp)](https://raw.githubusercontent.com/alexj11324/LSP-SDK/088b13dfb9e364d430c6f93aed3b002459e22928/docs/assets/night-mail-reframed.mp4)

**Left**  [Source MP4](https://raw.githubusercontent.com/alexj11324/LSP-SDK/088b13dfb9e364d430c6f93aed3b002459e22928/docs/assets/night-mail.mp4) &nbsp; · &nbsp; **Right**  [Reframed MP4](https://raw.githubusercontent.com/alexj11324/LSP-SDK/088b13dfb9e364d430c6f93aed3b002459e22928/docs/assets/night-mail-reframed.mp4) &nbsp; · &nbsp; [Camera path](examples/reframe/night-mail.json)

## Redraw the sky on a timer

[![Harbor Lights side by side. The right view adds a coral firework behind the original paper crane](docs/assets/harbor-sky-compare.webp)](https://raw.githubusercontent.com/alexj11324/LSP-SDK/main/docs/assets/harbor-fireworks.mp4)

**Left** · [Harbor Lights](https://raw.githubusercontent.com/alexj11324/LSP-SDK/088b13dfb9e364d430c6f93aed3b002459e22928/docs/assets/harbor.mp4) &nbsp; · &nbsp; **Right** · [Fireworks edit](https://raw.githubusercontent.com/alexj11324/LSP-SDK/main/docs/assets/harbor-fireworks.mp4) &nbsp; · &nbsp; [Timing and regions](docs/h3.md#change-a-setting)

Harbor Lights starts from text. The [edit](examples/change-setting) holds the opening in place, then gradually releases two regions of the sky. Watch the crane cross the keeper's face while a firework opens over the hills. The [earlier attempt](docs/h3.md#change-a-setting) produced a second crane when the model could redraw the entire background.

## Reuse the camera program on Harbor Lights

The second run used the same [camera program](examples/reframe/capability.json) with a different path, a new subject box and a second track for the crane as it enters the frame. These four images show frame 62 of the camera edit.

| Source | Tracked subjects |
| --- | --- |
| [![Keeper and crane at the harbor](docs/assets/harbor-input.webp)](https://raw.githubusercontent.com/alexj11324/LSP-SDK/088b13dfb9e364d430c6f93aed3b002459e22928/docs/assets/harbor.mp4) | ![The white mask covers the keeper and the crane](docs/assets/harbor-foreground.png) |
| **Relative depth** | **New camera path** |
| ![The foreground and waterfront occupy different depth planes](docs/assets/harbor-depth.png) | [![The camera moves behind the tracked subjects](docs/assets/harbor-output.webp)](https://raw.githubusercontent.com/alexj11324/LSP-SDK/088b13dfb9e364d430c6f93aed3b002459e22928/docs/assets/harbor-reframed.mp4) |

[Source MP4](https://raw.githubusercontent.com/alexj11324/LSP-SDK/088b13dfb9e364d430c6f93aed3b002459e22928/docs/assets/harbor.mp4) · [Reframed MP4](https://raw.githubusercontent.com/alexj11324/LSP-SDK/088b13dfb9e364d430c6f93aed3b002459e22928/docs/assets/harbor-reframed.mp4) · [Inputs](examples/reframe/inputs.json) · [How the edit works](docs/h3.md#inside-the-camera-edit)

The current camera program moves features inside the frozen video encoder. It uses visible background features from other frames to fill gaps and leaves the decoder output untouched. Fine hair, moving fabric and details that were never visible can still show artifacts.

### What changed at the edge of the lamp?

![Same crop from two SDK revisions, showing a doubled lamp contour on the left and a single lamp on the right](docs/assets/lamp-tracking.png)

**Left** · The crane tracker also picked up the lamp and held part of it still. **Right** · The [updated tracker](src/lsp/vision.py) resolves overlapping masks before the camera moves the lamp and its support together. Both crops show frame 62 of the [same camera path](examples/camera-return/inputs.json).

## Quick start

Use Python 3.11 or newer. The CLI can inspect and package programs without Torch, a GPU or an account.

```sh
git clone https://github.com/alexj11324/LSP-SDK.git
cd LSP-SDK
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
lsp models list
lsp validate examples/reframe
digest=$(lsp export examples/reframe --output camera.lsp)
lsp import camera.lsp --sha256 "$digest" --output imported-camera
```

A capability contains a pinned model, a program and its execution limits. It carries no weights or executable Python. For third-party packages, obtain the expected digest independently. Use a new path for every export and run.

## Plan before rendering

Check the target, input roles, model and backend without downloading weights.
The [motion example](examples/move-object) requires a large leftward move,
contact at 3 seconds and a return point. The planner checks the proposed path.
[Measure the exported shot](docs/observation.md) to see what actually moved.

```sh
lsp models support minimax-h3
lsp plan examples/move-object --source --inputs examples/move-object/inputs.json --max-steps 0
lsp plan examples/references --inputs examples/references/inputs.json --references 2 --max-steps 30
```

Use [the control guide](docs/control.md) to combine independent objects, a
virtual camera and local repair. [Calibrated views](docs/viewguide.md) supply
visibility and source coordinates for routing encoded reference latents. See
[the engineering review](docs/engineering-review.md) for current limits,
support matrix and verification evidence.

## Run locally on a GPU

With a BF16-capable NVIDIA GPU, try the camera edit directly on an included MP4. This path loads the tracker, depth estimator and video autoencoder. It uses zero diffusion steps and still consumes GPU time.

```sh
python -m pip install -e '.[gpu]'
lsp run examples/reframe --source docs/assets/night-mail.mp4 \
  --inputs examples/reframe/night-mail.json --max-steps 0 --capture \
  --output runs/night-camera
```

Open `runs/night-camera/video.mp4`. Inspect the masks, depth images and `run.json` for the source checksum, camera offsets and parameter digests. With `--capture`, the directory also contains `sample.safetensors` for another edit.

| Goal | Example | Guide |
| --- | --- | --- |
| Animate a still or start from text | [Night Mail](examples/night-mail) · [Harbor Lights](examples/minimax-h3) | [Generate the shots](docs/h3.md#generate-the-shots) |
| Use ordered subject and location references | [H3 Ref2VA](examples/references) | [Image roles](docs/pictures.md) |
| Route calibrated views into target cameras | `lsp.from_views` | [Visibility and latent routing](docs/viewguide.md) |
| Control H3 stereo audio latents or soundtrack muxing | Joint H3 audio | [Sound control](docs/sound.md) |
| Read film clips with explicit timebases and checks | Film ingest | [Media ingest](docs/media.md) |
| Change where a subject travels in a fixed shot | [Move object](examples/move-object) | [Timed paths, protected areas and custom tracking](examples/move-object/README.md#compose-and-constrain) |
| Move linked parts together and return to the first viewpoint | [Camera return](examples/camera-return) | [Decoder feedback](docs/refine.md) |
| Generate only newly exposed scenery | [Repair occlusion](examples/repair-occlusion) | [Local repair](docs/h3.md#repair-newly-visible-areas) |
| Change the sky on a timer | [Change setting](examples/change-setting) | [Region control](docs/h3.md#change-a-setting) |
| Continue an existing take | [Continue shot](examples/continue-shot) | [Clean overlap](docs/h3.md#continue-a-shot) |
| Edit an image or run a short video | [Qwen Image](examples/qwen-image) · [Wan](examples/wan) | [GPU checks](docs/gpu-check.md) |

## Use Python

```python
import json
from pathlib import Path
from lsp import Capability, Runtime

example = Path("examples/reframe")
cap = Capability.load(example)
runtime = Runtime.local(cap.model.id, cap.model.revision)
result = runtime.run(
    cap,
    source="docs/assets/harbor.mp4",
    inputs=json.loads((example / "inputs.json").read_text()),
    seed=42,
    budget={"max_inference_steps": 0},
    capture=True,
)
print(result.save("runs/harbor-camera"))
```

Register a [versioned capability, shot sequence or trusted Python composition](docs/registry.md) to rerun it with new inputs. For custom programs, use [media ingest](docs/media.md), [scene analysis](docs/analysis.md), [motion planning](docs/motion.md), [feature transport](docs/transport.md), [local denoising](docs/scene.md), [sound control](docs/sound.md), [attention](docs/attention.md), [decoder feedback](docs/refine.md) and [scene memory](docs/memory.md). The [iteration loop](docs/iteration.md) accepts an author and an evaluator from your application. Python hooks run with your process privileges and require trusted code.

This SDK follows [CMU's public LSP examples](https://latent-space-programming.github.io/). See [the implementation notes](docs/h3.md#references) for public references and [the engineering review](docs/engineering-review.md) for the current support matrix. [LSP Studio](https://github.com/alexj11324/LSP-Studio) is a separate application.

## RunPod Serverless

Build the worker with `docker build --platform linux/amd64 -t lsp-worker:0.1.0 .`. Configure an existing queue with the image, a BF16-capable GPU and a writable model cache. Set `RUNPOD_ENDPOINT_ID` and `RUNPOD_API_KEY` on the caller. Submitting a job can incur charges.

```sh
lsp submit examples/wan --inputs examples/wan/inputs.json \
  --seed 42 --max-steps 30 --timeout-ms 1800000
```

Keep the job ID for [status, polling and cancellation](docs/clients.md). The inline worker accepts generation requests and optional H3 keyframes. Source-video edits run on the GPU host. A live Serverless deployment remains unverified.

## Development status

This is a developer preview. Historical examples have run-specific evidence and known limits. Check a new render independently after changing the implementation. Check [the engineering review](docs/engineering-review.md) and [the historical GPU notes](docs/gpu-check.md) before planning a deployment.

Run `python -m unittest discover -s tests` with the GPU extra installed for offline CPU checks. The two opt-in pretrained checks use a CUDA host and download weights. Documentation-only changes skip the SDK workflow.

## Community Refer Link
https://linux.do/
