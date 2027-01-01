# LSP SDK

LSP runs versioned programs that edit image or video latents during denoising. The Python runtime, CLI and RunPod worker share a [request contract](src/lsp/contracts.py). Local execution needs no LSP account.

**Experimental preview.** Both examples have `validation: pending`. Both pipelines and the Wan encoder edit ran on a [Colab A100](docs/gpu-check.md). RunPod Serverless deployment remains unverified. Research benchmarks, baseline comparisons and holdout evaluation are deferred. A change in latent values alone does not establish object placement or motion control. See the [MVP plan](docs/MVP_PLAN.md) for proposed work.

The SDK owns the shared contracts and runtime. [LSP Studio](https://github.com/alexj11324/LSP-Studio) owns the user interface and hosted Agent.

## Try the CLI without a GPU

From the repository root with Python 3.11 or newer, run the following in a virtual environment.

```sh
python -m pip install -e .
lsp models list
lsp models inspect wan
lsp schema
lsp validate examples/qwen-image
digest=$(lsp export examples/wan --output motion.lsp)
lsp import motion.lsp --sha256 "$digest" --output imported-motion
```

A `.lsp` file contains the JSON capability and its digest. For third-party imports, obtain the expected digest independently from a trusted source. Use fresh paths for exports and output directories.

## Run locally on a GPU

Use an NVIDIA CUDA GPU with BF16 support. For an existing Colab runtime, see [CLI upload and download](docs/clients.md#google-colab). The first run downloads pinned model weights from Hugging Face unless already cached. Allow space for the weights and host memory for Qwen CPU offload on GPUs below 64 GiB. Minimum working memory and execution times have yet to be measured.

```sh
python -m pip install -e '.[gpu]'
lsp run examples/qwen-image --inputs examples/qwen-image/inputs.json --seed 42 --max-steps 12 --output runs/image
lsp run examples/wan --inputs examples/wan/inputs.json --seed 42 --max-steps 30 --output runs/video
lsp replay runs/image/run.json --max-steps 12 --output runs/replay
```

The same Qwen example in Python uses the model ID and revision from the manifest.

```python
import json
from pathlib import Path
from lsp import Capability, Runtime

example = Path("examples/qwen-image")
cap = Capability.load(example)
runtime = Runtime.local(cap.model.id, cap.model.revision)
result = runtime.run(
    cap,
    inputs=json.loads((example / "inputs.json").read_text()),
    seed=42,
    budget={"max_inference_steps": 12},
)
print(result.save("runs/python"))
```

Each run writes `image.png` (384 × 256) or `video.mp4` (17 frames at 8 fps, same dimensions) and `run.json`. The report includes the prompt, seed, model revision, intervention deltas, environment, parameter hashes before and after inference, and media checksum. Keep it private if inputs are sensitive. Replay reruns the request and rejects custom Python hooks. Outputs may vary across devices.

- `target_region` is a normalized `[left, top, right, bottom]` box. Wan also accepts a center `path` of `[time, x, y]` points with strictly increasing times from 0 to 1.
- `transport` blends a central latent patch into the target. `renoise` mixes in seeded noise using the scheduler's next sigma. Both run after zero-based denoising steps in `[start, stop)`.
- A capability specifies 2–50 steps. `--max-steps` rejects requests above the limit without shortening the run.

## Program the model locally

A trusted Python hook receives a copy of the latent grid, the zero-based step, the next flow sigma and the validated inputs. Return a finite tensor with unchanged shape, dtype and device. The grid is BCTHW. Qwen packs each 2×2 latent patch into the channel dimension. The runtime calls a supplied hook in place of the declarative operation. Python callbacks run with the caller's privileges. Do not run untrusted code.

| Goal | Interface |
| --- | --- |
| Track and project a path with specified camera motion and acceleration | [motion](docs/motion.md) |
| Save scene facts, swap hidden objects or transfer a keyframe span | [SceneMemory and reuse_span](docs/memory.md) |
| Move patches, apply parallax or follow a reference frame | [FeatureTransport](docs/transport.md) |
| Change features in the VAE encoder, store a scene, reuse a keyframe or repair a moving region | [encode, Sample, compose](docs/scene.md) |
| Link later patches to the first frame inside Wan attention | [temporal_attention](docs/attention.md) |
| Optimize selected latents through the frozen decoder | [decoder_refine](docs/refine.md) |
| Author, render, evaluate and revise within a step budget | [iterate](docs/iteration.md) |
| Invoke a versioned capability from a hosted service | [Client](docs/clients.md) |

Try a second pass on the Wan clip when it contains a single visible red ball.

```sh
python examples/move_ball.py runs/video/video.mp4 runs/moved
```

This independent implementation follows [CMU's public description](https://latent-space-programming.github.io/). The [revised G4 example](docs/gpu-check.md) combines tracked foreground motion with background anchoring, local repair, attention and decoder feedback. Its assumptions are specific to a red ball on a stationary table. The SDK provides the execution loop. Applications provide their own author and evaluator, including any LLM integration.

## RunPod Serverless

Build a Linux worker image from the repository root. The Docker build includes SDK code and dependencies only. Keep credentials and weights outside the image.

```sh
docker build --platform linux/amd64 -t lsp-worker:0.1.0 .
```

For deployment, push the image to a registry accessible to your RunPod queue endpoint and select a BF16-capable GPU. Keep the default `python -m lsp.worker` command. Provide a writable Hugging Face cache (`HF_HOME`) and model download access, or prepopulate the cache with the pinned revisions. Allow time for loading and hashing weights.

Submitting jobs can incur charges. Set `RUNPOD_ENDPOINT_ID` and `RUNPOD_API_KEY` in the caller's environment. The CLI prints a job ID. Save it for [polling and cancellation](docs/clients.md).

```sh
lsp submit examples/wan --inputs examples/wan/inputs.json --seed 42 --max-steps 30 --timeout-ms 1800000
```

The worker accepts a serialized `Request` under `input` and returns `report` and base64 `media`. It rejects media over 6,000,000 bytes before encoding.

## Tests and licenses

With the `gpu` extra installed, `python -m unittest discover -s tests` runs offline client and CPU fixture tests. These tests do not download weights. To run the two pretrained worker checks on a dedicated CUDA host, set `LSP_GPU_TESTS=1` and run `python -m unittest discover -s tests -p test_gpu.py`. This incurs model download and GPU costs.

The SDK uses [Apache-2.0](LICENSE). The [model registry](src/lsp/contracts.py) records Apache-2.0 for [Qwen-Image](https://huggingface.co/Qwen/Qwen-Image/tree/75e0b4be04f60ec59a75f475837eced720f823b6) and [Wan 2.1 T2V 1.3B Diffusers](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers/tree/0fad780a534b6463e45facd96134c9f345acfa5b). Review the terms of each model, weight file and dependency before use or redistribution.
