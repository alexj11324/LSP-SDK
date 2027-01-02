# Hosted LSP, Runpod and Colab clients

The Python clients in `lsp_client` are synchronous and require Python 3.11+ and HTTPX. Neither client needs local model weights or GPU dependencies. Keep credentials on the calling server, out of inputs, logs and source control.

## CLI runtime flags (`--no-audio`, `--int8-offload`, `--seconds` / `--frames`)

MiniMax H3 decodes native 32 kHz stereo audio by default (`audio=True`) and defaults to `124` frames (`5.17 s` at 24 fps). Use `--no-audio` to mute explicitly (keeping both streams in the joint denoiser while skipping `decode.audio`), `--int8-offload` to enable `torchao` INT8 weight-only quantization with group offloading on local CUDA hosts (requires the `int8` extra), and `--seconds` or `--frames` (Python `h3_model(seconds=...|frames=...)`) to select native variable H3 duration along `17 * n + 5` from `124` to `345` frames (`5.17..14.38 s`, `37..102` video latents, `207..575` audio latents).

| Entry point | `--no-audio` / `audio=False` | `--int8-offload` / `int8_offload=True` | `--seconds` / `--frames` | Notes |
| --- | --- | --- | --- | --- |
| `lsp run` | Supported (H3) | Supported (local H3) | Supported (H3, `124..345` frames) | Sets `audio=False` / `int8_offload=True` on `Runtime.local(...)` and resolves `h3_model(...)` |
| `lsp replay` | Supported (H3) | Supported (local H3) | From `run.json` | Fails closed if `frames`, `audio`, `int8_offload` or `weights_source` differs from `run.json` |
| `lsp plan` | Supported (H3) | Supported (local H3) | Supported (H3, `124..345` frames) | Validates flags before loading weights; rejects `--int8-offload` on `--backend runpod` |
| `lsp submit` | Supported (H3) | Rejected | Supported (H3, `124..345` frames) | Forwards `audio=False` and resolved H3 duration to RunPod; INT8 offload is local-only |
| `lsp registry run` | Supported (H3) | Supported (local H3) | From registered manifest | Applies the same local runtime flags to single capabilities and shot sequences |
| `RunPod.submit` / `wait_verified` | `audio=False` | Unsupported | Via `h3_model(seconds=...\|frames=...)` in payload | Pass the same `audio=` flag and payload to both `submit` and `wait_verified` |
| `scripts/colab.py` | Runtime option inside remote script | Enabled in `--mode model` | Runtime option inside remote script | Sets `LSP_H3_COMMUNITY_ONLY=1` and loads pinned community INT8 weights in `--mode model` |

Passing `--no-audio`, `--int8-offload`, `--seconds`, or `--frames` on non-H3 models (`wan`, `qwen-image`) or requesting `--int8-offload` on RunPod fails validation before inference or remote submission.

## Invoke a hosted capability

This client targets the [proposed v1 Studio API](MVP_PLAN.md#84-公共-rest-与调用客户端拟议). It requires a compatible deployment. Set `LSP_API_URL` to the service root without `/v1`, or pass `base_url` explicitly. Use HTTPS except for local development on loopback. There is no default public host.

```python
import os
from dataclasses import asdict
from lsp_client import Client, Job

client = Client(api_key=os.environ["LSP_API_KEY"])
job = client.capabilities.run(
    capability_id="spatial-placement",
    version="0.1.0",
    inputs={"prompt": "two objects", "target_region": [0.2, 0.2, 0.5, 0.5]},
    idempotency_key=os.environ["LSP_OPERATION_ID"],
)
saved = asdict(job)  # Persist this record before polling.
result = client.jobs.wait(Job(**saved), timeout=300)
```

The client posts `{"inputs": ...}` to the versioned capability's `/runs` route and reads `job_id` or `id` from the response. `client.jobs.get(job)` returns one status response. `wait` returns the complete successful response.

After a restart, use a client configured for the same deployment and restore the saved handle with `Job(**saved)`. It contains the ID and a matching relative path, either `/v1/jobs/{id}` or `/v1/runs/{id}`. The client always sends credentials to its configured origin. Bare IDs still work for compatibility, but default to `jobs` unless that client instance remembers a `runs` route. A bare ID cannot disambiguate resources with the same ID.

Each hosted write has an `Idempotency-Key`. For retries across processes or lost responses, persist a unique key **before** the first request and pass it again with the same payload. Omitting the key generates a new UUID per call. The server must enforce deduplication. For cancellation, use `client.jobs.cancel(job.id, idempotency_key=...)` with a separate key. A `cancel_requested` response means cancellation is pending. Check the subsequent job status for confirmation. The client only implements the `/v1/jobs/{id}/cancel` endpoint. Use it only with an ID the service accepts as a job.

A successful status reflects the deployment's response. The proposed API gives this client no verified capability or input digest, artifact integrity guarantee, enforced price ceiling or final billing receipt. Reconcile charges with the service. Neither a polling timeout nor an idempotency key establishes a spending limit.

## Submit to an existing Runpod Serverless queue

Submitting a job can incur provider charges. This example uses the [SDK worker](../README.md#runpod-serverless) on an authorized queue endpoint. Run it from the repository root. The client wraps the serialized request in the provider's `input` field.

```python
import os
from pathlib import Path
from lsp import Capability, Inputs, Request
from lsp_client import RunPod

example = Path("examples/wan")
request = Request(
    capability=Capability.load(example),
    inputs=Inputs.model_validate_json((example / "inputs.json").read_bytes()),
    seed=42,
    max_inference_steps=30,
)
provider = RunPod(os.environ["RUNPOD_ENDPOINT_ID"], os.environ["RUNPOD_API_KEY"])
payload = request.model_dump(mode="json")
job_id = provider.submit(payload, timeout_ms=1_800_000)
print(job_id, flush=True)
output = provider.wait_verified(job_id, payload, timeout=1800)
```

For MiniMax H3 generation jobs, native 32 kHz stereo audio decoding is enabled by default and duration defaults to `124` frames (`5.17 s`). Pass `audio=False` to both `provider.submit(..., audio=False)` and `provider.wait_verified(..., audio=False)` (or `--no-audio` to `lsp submit`) to mute the worker output explicitly, and use `h3_model(seconds=...|frames=...)` (or `--seconds` / `--frames` on `lsp submit`) for native variable durations (`17 * n + 5`, `124..345` frames = `5.17..14.38 s` at 24 fps, subject to the worker's 6,000,000-byte media cap). Local `--int8-offload` is not supported on the RunPod queue worker.

Save the returned ID and original payload securely before polling. `wait_verified` checks this SDK worker's normalized request (including inputs, seed and step budget), capability digest, keyframe digests, audio mode, media filename and SHA-256 of the decoded bytes. It returns the worker's `report` and base64-encoded `media` in the same dictionary as `wait`. Invalid results raise `ValueError`. The unsigned report establishes consistency only. This check does not decode the image or video format, attest to inference or establish charges.

For other queue handlers, `provider.wait(job_id)` returns the output dictionary without these SDK-specific checks. `provider.status(job_id)` and `provider.cancel(job_id)` return the provider's full response. Check for `CANCELLED` to confirm cancellation.

The [execution policy](https://docs.runpod.io/serverless/endpoints/send-requests#execution-policies) limits active processing to `timeout_ms` (5,000 through 604,800,000 milliseconds). Queue time counts toward the provider's separate job lifetime. The client leaves that lifetime at its provider default. See the [operation reference](https://docs.runpod.io/serverless/endpoints/operation-reference) and [job states](https://docs.runpod.io/serverless/endpoints/job-states).

## Send an H3 keyframe

Install the `images` extra on a client that sends local images. Use the Night Mail capability and its inputs in the example above. Pass `first_frame=Path("examples/night-mail/first.png")` to `provider.submit`, or pass `--first-frame` to `lsp submit`. An optional `last_frame` can specify the ending. Pass the same unchanged frame files (and matching `audio=` setting) as keyword arguments to `wait_verified` so it can recompute the RGB digests and validate the audio mode. The queue worker accepts these temporal keyframes only, with no separate semantic picture input or native Ref2VA references. Local stills must be static PNG, JPEG or WebP files up to 12 MB and two megapixels each. Together the encoded RGB fields must fit in 9,000,000 bytes. The worker caps output media at 6,000,000 bytes before base64 encoding.

The queue does not accept local paths to source videos. Use the same [shot program](h3.md) in a Python process on a GPU host with access to the input files.

## Polling, retries and errors

- Both `wait` methods poll immediately, then back off from one to eight seconds. During polling, HTTP 429, 502, 503 and 504 are retried within the wait budget. A numeric `Retry-After` header can lengthen the delay.
- Local `timeout` is in seconds. `TimeoutError` stops polling only. The remote job may still run and incur costs. Resume with the same ID or request cancellation explicitly.
- A failed, cancelled or timed-out job raises `lsp_client.JobError`. Its `.job` contains the full status response and may include sensitive details. Unexpected response shapes raise `TypeError` or `ValueError`.
- Other HTTP errors and transport failures propagate as `httpx.HTTPError`. Single status requests and all writes are attempted once. If a Runpod submission has an uncertain outcome, reconcile it with the provider before resubmitting to avoid duplicate work.

## Google Colab (`scripts/colab.py`)

Connect a CUDA GPU (H100, A100 or G4) in the Colab browser first, then attach from the CLI using [scripts/colab.py](../scripts/colab.py). The helper strictly attaches to an existing browser-allocated GPU—it never requests, replaces, or disconnects a runtime. If zero GPUs are active it exits without requesting one; if multiple GPUs are active it requires `--endpoint` to pick the existing session. Transport failures are masked so private Colab URLs or tokens are never printed.

`scripts/colab.py` packages the SDK sources deterministically, verifies the transfer SHA-256 on the remote host, sets `LSP_H3_COMMUNITY_ONLY=1`, installs missing GPU/INT8 dependencies into `/content/lsp-sdk-8/deps`, and reuses loaded H3 components across calls in kernel globals (`_lsp_colab`, `lsp_runtime`, `lsp_vae`):

- `--mode model` (default): loads the pinned community INT8 H3 pipeline with `int8_offload=True` and prepares `lsp_runtime` and `lsp_vae`.
- `--mode vae`: loads only the pinned community FP32 H3 VAE into `lsp_vae` (for encoder/decoder-only edits or probes).
- `--mode sync`: syncs the SDK archive only without loading model weights.

Use `--run <script.py>` to execute a local Python file on the attached GPU. Pass repeatable `--extra <path>` options to sync sibling helper scripts or data files into the same remote script directory (`/content/lsp-sdk-8/scripts/<digest>/`) with `__file__` pointing to the remote entry script, so `Path(__file__).with_name(...)` resolves identically to local execution. Forward CLI arguments to the remote script's `sys.argv` after `--` (or with `--run-args`):

```sh
# Sync the SDK and load community INT8 H3 into the existing browser-assigned GPU
python scripts/colab.py --mode model

# Run a local script alongside a sibling helper and pass CLI arguments
python scripts/colab.py --mode vae \
  --run path/to/check_modules.py \
  --extra path/to/probe_memory.py \
  -- --source /content/clip.mp4 --box 0.1 0.2 0.3 0.4 --output /content/out
```

Use `colab download -s <session> <remote_path> <local_path>` to copy rendered artifacts (`video.mp4`, `run.json`, `sequence.mp4`) back to local storage before the session expires. The job consumes Colab compute units until you release the runtime. No cloud credentials are stored inside the SDK.
