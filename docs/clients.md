# Hosted LSP and Runpod clients

Both clients are synchronous and require Python 3.11+ and HTTPX. They are independent of the local model runtime. Keep credentials on the calling server, out of inputs, logs and source control.

## Invoke a hosted capability

This client targets the [proposed v1 Studio API](MVP_PLAN.md#84-公共-rest-与调用客户端拟议). It requires a compatible deployment. Set `LSP_API_URL` to the service root without `/v1`, or pass `base_url` explicitly. Use HTTPS except for local development on loopback. There is no default public host.

```python
import os
from lsp_client import Client

client = Client(api_key=os.environ["LSP_API_KEY"])
job = client.capabilities.run(
    capability_id="spatial-placement",
    version="0.1.0",
    inputs={"prompt": "two objects", "target_region": [0.2, 0.2, 0.5, 0.5]},
    idempotency_key=os.environ["LSP_OPERATION_ID"],
)
result = client.jobs.wait(job.id, timeout=300)
```

The client posts `{"inputs": ...}` to the versioned capability's `/runs` route and reads `job_id` or `id` from the response. `client.jobs.get(job.id)` returns one status response. `wait` returns the complete successful response. Polls use `/v1/jobs/{id}` by default. If the service returns a matching `/v1/runs/{id}` status URL, use the same client instance for subsequent polls. The client always sends its credentials to the configured origin.

Each hosted write has an `Idempotency-Key`. For retries across processes or lost responses, persist a unique key **before** the first request and pass it again with the same payload. Omitting the key generates a new UUID per call. The server must enforce deduplication. For cancellation, use `client.jobs.cancel(job.id, idempotency_key=...)` with a separate key. A `cancel_requested` response means cancellation is pending. Check the subsequent job status for confirmation.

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
job_id = provider.submit(request.model_dump(mode="json"), timeout_ms=1_800_000)
print(job_id, flush=True)
output = provider.wait(job_id, timeout=1800)
```

Save the returned ID before polling. `provider.status(job_id)` and `provider.cancel(job_id)` return the provider's full response. `wait` returns the completed job's `output` object, which contains `report` and base64-encoded `media` for this worker. Check the response for `CANCELLED` to confirm cancellation.

The [execution policy](https://docs.runpod.io/serverless/endpoints/send-requests#execution-policies) limits active processing to `timeout_ms` (5,000 through 604,800,000 milliseconds). Queue time counts toward the provider's separate job lifetime. The client leaves that lifetime at its provider default. See the [operation reference](https://docs.runpod.io/serverless/endpoints/operation-reference) and [job states](https://docs.runpod.io/serverless/endpoints/job-states).

## Send an H3 keyframe

Install the `images` extra on a client that sends local images. Use the Night Mail capability and its inputs in the example above. Pass `first_frame=Path("examples/night-mail/first.png")` to `provider.submit`, or pass `--first-frame` to `lsp submit`. An optional `last_frame` can specify the ending. Local stills must be static PNG, JPEG or WebP files up to 12 MB and two megapixels each. Together the encoded RGB fields must fit in 9,000,000 bytes. The worker caps output media at 6,000,000 bytes before base64 encoding.

The queue does not accept local paths to source videos. Use the same [shot program](h3.md) in a Python process on a GPU host with access to the input files.

## Polling, retries and errors

- Both `wait` methods poll immediately, then back off from one to eight seconds. During polling, HTTP 429, 502, 503 and 504 are retried within the wait budget. A numeric `Retry-After` header can lengthen the delay.
- Local `timeout` is in seconds. `TimeoutError` stops polling only. The remote job may still run and incur costs. Resume with the same ID or request cancellation explicitly.
- A failed, cancelled or timed-out job raises `lsp_client.JobError`. Its `.job` contains the full status response and may include sensitive details. Unexpected response shapes raise `TypeError` or `ValueError`.
- Other HTTP errors and transport failures propagate as `httpx.HTTPError`. Single status requests and all writes are attempted once. If a Runpod submission has an uncertain outcome, reconcile it with the provider before resubmitting to avoid duplicate work.

## Google Colab

On an existing authorized CUDA Colab runtime, use the same local Python API. Install the GPU dependencies in a separate environment to avoid changing the notebook's preinstalled PyTorch stack. An NVIDIA A100 with 40 GiB was used for the Wan smoke run. Keep model storage out of the source archive.

For example, from the SDK root with an existing named CLI session in `COLAB_SESSION`, use the following commands. The job consumes Colab compute units until the runtime is released.

```sh
work=$(mktemp -d)
zip -q -X "$work/sdk.zip" LICENSE NOTICE pyproject.toml src/lsp/*.py src/lsp/whitebox.LICENSE src/lsp_client/*.py examples/*/*.json examples/*.py examples/night-mail/first.png
colab upload -s "$COLAB_SESSION" "$work/sdk.zip" /content/sdk.zip
colab exec -s "$COLAB_SESSION" --timeout 1800 <<'PY'
import subprocess
subprocess.run("""
set -e
cd /content
mkdir lsp-run
cd lsp-run
unzip -q ../sdk.zip
python -m venv .venv
.venv/bin/python -m pip install '.[gpu]'
.venv/bin/lsp run examples/wan --inputs examples/wan/inputs.json --max-steps 30 --output video
""", shell=True, check=True)
PY
colab download -s "$COLAB_SESSION" /content/lsp-run/video/video.mp4 "$work/video.mp4"
colab download -s "$COLAB_SESSION" /content/lsp-run/video/run.json "$work/run.json"
```

The example uses a fresh directory and leaves the existing session under your control. Copy your run directory to persistent storage before the session expires. No cloud credentials are needed inside the SDK.
