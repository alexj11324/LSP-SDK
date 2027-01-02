"""Synchronous clients for hosted LSP capabilities and Runpod queue endpoints."""

import base64
import hashlib
import hmac
import json
import math
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import httpx

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


def _identifier(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(
        r"[a-zA-Z0-9_-][a-zA-Z0-9_.+-]*", value
    ):
        raise ValueError("Expected a non-empty identifier or version")
    return value


class JobError(RuntimeError):
    def __init__(self, job: dict):
        self.job = job
        super().__init__(f"Job ended with status {job['status']}")


class _API:
    _success = ("completed", "validated")
    _failure = ("failed", "cancelled", "partial", "budget_exhausted", "timed_out")
    _pending = ("queued", "running", "evaluating", "iterating", "cancel_requested")

    def __init__(self, base_url: str, api_key: str):
        url = httpx.URL(base_url)
        local = url.scheme == "http" and url.host in {"localhost", "127.0.0.1", "::1"}
        if (
            not url.host
            or (url.scheme != "https" and not local)
            or url.userinfo
            or url.query
            or url.fragment
        ):
            raise ValueError("Set an HTTPS base_url or use HTTP on localhost")
        if not api_key.strip():
            raise ValueError("An API key is required")
        self._base_url = base_url.rstrip("/")
        self._auth = {"Authorization": f"Bearer {api_key}"}

    def _request(
        self, method: str, path: str, *, key=None, body=None, timeout=15
    ) -> dict:
        headers = self._auth if key is None else {**self._auth, "Idempotency-Key": key}
        response = httpx.request(
            method, self._base_url + path, headers=headers, json=body, timeout=timeout
        )
        data = response.raise_for_status().json()
        if not isinstance(data, dict):
            raise TypeError("Expected a JSON object")
        return data

    def _wait(self, path: str, timeout: float) -> dict:
        if not math.isfinite(timeout) or timeout < 0:
            raise ValueError("timeout must be finite and non-negative")
        deadline = time.monotonic() + timeout
        delay = 1
        while (remaining := deadline - time.monotonic()) > 0:
            retry = delay
            try:
                job = self._request("GET", path, timeout=min(15, remaining))
            except httpx.TimeoutException:
                if time.monotonic() >= deadline:
                    break
                raise
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code not in {429, 502, 503, 504}:
                    raise
                after = exc.response.headers.get("Retry-After", "")
                if after.isdecimal():
                    retry = max(delay, float(after))
            else:
                if time.monotonic() >= deadline:
                    break
                status = job.get("status")
                if status in self._success:
                    return job
                if status in self._failure:
                    raise JobError(job)
                if status not in self._pending:
                    raise ValueError("Missing or unknown job status")
            time.sleep(max(0, min(retry, deadline - time.monotonic())))
            delay = min(delay * 2, 8)
        raise TimeoutError("Polling timed out. The remote job may still be running.")


class RunPod(_API):
    _success = ("COMPLETED",)
    _failure = ("FAILED", "CANCELLED", "TIMED_OUT")
    _pending = ("IN_QUEUE", "IN_PROGRESS")

    def __init__(self, endpoint_id: str, api_key: str):
        super().__init__(
            f"https://api.runpod.ai/v2/{_identifier(endpoint_id)}", api_key
        )

    def submit(
        self,
        payload: dict,
        timeout_ms: int,
        *,
        first_frame: Path | None = None,
        last_frame: Path | None = None,
        audio: bool | None = None,
    ) -> str:
        if not isinstance(payload, dict):
            raise TypeError("payload must be an object")
        if not isinstance(timeout_ms, int) or not 5_000 <= timeout_ms <= 604_800_000:
            raise ValueError(
                "timeout_ms must be between 5000 and 604800000 milliseconds"
            )
        if audio is not None and type(audio) is not bool:
            raise ValueError("audio must be a boolean")
        if "audio" in payload:
            if type(payload["audio"]) is not bool:
                raise ValueError("audio must be a boolean")
            if audio is not None and audio != payload["audio"]:
                raise ValueError("conflicting audio option")
            effective_audio = payload["audio"]
        else:
            effective_audio = audio
        if first_frame is not None or last_frame is not None:
            from lsp.keyframes import attach

            payload = attach(payload, first_frame, last_frame, audio=effective_audio)
        elif "capability" in payload:
            from lsp.keyframes import parse_request

            parse_request(payload, with_frames=False, audio=effective_audio)
            if effective_audio is not None and "audio" not in payload:
                payload = {**payload, "audio": effective_audio}
        elif effective_audio is not None and "audio" not in payload:
            payload = {**payload, "audio": effective_audio}
        body = {"input": payload, "policy": {"executionTimeout": timeout_ms}}
        return _identifier(self._request("POST", "/run", body=body).get("id"))

    def status(self, job_id: str) -> dict:
        return self._request("GET", f"/status/{_identifier(job_id)}")

    def wait(self, job_id: str, timeout: float = 300) -> dict:
        job = self._wait(f"/status/{_identifier(job_id)}", timeout)
        if not isinstance(job.get("output"), dict):
            raise TypeError("Expected a JSON object in Runpod output")
        return job["output"]

    def wait_verified(
        self,
        job_id: str,
        payload: dict,
        timeout: float = 300,
        *,
        first_frame: Path | None = None,
        last_frame: Path | None = None,
        audio: bool | None = None,
    ) -> dict:
        """Wait for this SDK's worker and verify its report against the original inputs."""
        from lsp.contracts import is_h3
        from lsp.keyframes import attach, decode, parse_audio, parse_request
        from lsp.runtime import _image_digest

        if not isinstance(payload, dict):
            raise TypeError("payload must be an object")
        if audio is not None and type(audio) is not bool:
            raise ValueError("audio must be a boolean")
        payload_audio = parse_audio(payload)
        if payload_audio is not None and audio is not None and audio != payload_audio:
            raise ValueError("conflicting audio option")
        requested_audio = payload_audio if payload_audio is not None else audio
        frames = {}
        if first_frame is not None or last_frame is not None:
            frames = attach(payload, first_frame, last_frame, audio=requested_audio)[
                "keyframes"
            ]
        req = parse_request(payload, with_frames=bool(frames), audio=requested_audio)
        expected = {
            k: _image_digest(v)
            for k, v in decode(req, frames, audio=requested_audio).items()
        }
        h3 = is_h3(req.capability.model)
        expected_audio = h3 if requested_audio is None else requested_audio
        job = self._wait(f"/status/{_identifier(job_id)}", timeout)
        if job.get("id", job_id) != job_id or job.get("error"):
            raise ValueError("Runpod returned a different job or reported an error")
        output = job.get("output")
        if not isinstance(output, dict) or output.keys() != {"report", "media"}:
            raise ValueError("Expected an SDK worker result")
        report = output["report"]
        if not isinstance(report, dict) or report.get("error") or "status" in report:
            raise ValueError("Missing or failed SDK report")
        weights_before = report.get("weights_before")
        weights_after = report.get("weights_after")
        if (
            not isinstance(weights_before, str)
            or not isinstance(weights_after, str)
            or not _SHA256_HEX_RE.fullmatch(weights_before)
            or not _SHA256_HEX_RE.fullmatch(weights_after)
            or not hmac.compare_digest(weights_before, weights_after)
        ):
            raise ValueError(
                "Worker reported missing, invalid, or changed model weights"
            )
        if report.get("custom_hook") is not False:
            raise ValueError("Worker report must confirm custom_hook is False")
        if report.get("capability_digest") != req.capability.digest:
            raise ValueError("Capability digest mismatch")
        # Compare the full JSON contract, including seed and step budget. Python equates True and 1.
        if json.dumps(report.get("request"), sort_keys=True) != json.dumps(
            req.model_dump(mode="json"), sort_keys=True
        ):
            raise ValueError("Worker request mismatch")
        if (
            report.get("keyframes", {}) != expected
            or report.get("pictures", []) != []
            or report.get("references", []) != []
        ):
            raise ValueError("Worker reference mismatch")
        plan = report.get("execution_plan")
        if plan is not None:
            if not isinstance(plan, dict) or plan.get("audio") is not expected_audio:
                raise ValueError("Worker audio plan mismatch")
        elif requested_audio is not None:
            raise ValueError("Worker report missing audio plan confirmation")
        audio_source = report.get("audio_source")
        if audio_source is not None:
            expected_source = "generated" if expected_audio else "silent"
            if audio_source != expected_source:
                raise ValueError("Worker audio source mismatch")
        elif requested_audio is not None and h3:
            raise ValueError("Worker report missing audio source confirmation")
        if not expected_audio and report.get("audio") is not None:
            raise ValueError("Worker returned unexpected audio")
        name = "image.png" if req.capability.model.frames == 1 else "video.mp4"
        encoded = output["media"]
        if (
            report.get("media") != name
            or not isinstance(encoded, str)
            or not 0 < len(encoded) <= 8_000_000
        ):
            raise ValueError("Invalid inline media")
        media = base64.b64decode(encoded, validate=True)
        if not media or hashlib.sha256(media).hexdigest() != report.get("sha256"):
            raise ValueError("Media digest mismatch")
        return output

    def cancel(self, job_id: str) -> dict:
        return self._request("POST", f"/cancel/{_identifier(job_id)}")


@dataclass(frozen=True)
class Job:
    id: str
    status_url: str

    def __post_init__(self):
        job_id = _identifier(self.id)
        if self.status_url not in (f"/v1/jobs/{job_id}", f"/v1/runs/{job_id}"):
            raise ValueError("Status path must match the job or run ID")


def _key(value: str | None) -> str:
    if value is None:
        return str(uuid4())
    if not value.strip():
        raise ValueError("idempotency_key must not be empty")
    return value


class _Jobs:
    def __init__(self, api: _API):
        self._api = api
        self._run_ids: set[str] = set()

    def _path(self, job_id: str | Job) -> str:
        if isinstance(job_id, Job):
            return job_id.status_url
        resource = "runs" if job_id in self._run_ids else "jobs"
        return f"/v1/{resource}/{_identifier(job_id)}"

    def get(self, job_id: str | Job) -> dict:
        return self._api._request("GET", self._path(job_id))

    def wait(self, job_id: str | Job, timeout: float = 300) -> dict:
        return self._api._wait(self._path(job_id), timeout)

    def cancel(self, job_id: str, *, idempotency_key: str | None = None) -> dict:
        return self._api._request(
            "POST", f"/v1/jobs/{_identifier(job_id)}/cancel", key=_key(idempotency_key)
        )


class _Capabilities:
    def __init__(self, api: "Client"):
        self._api = api

    def run(
        self,
        capability_id: str,
        version: str,
        inputs: dict,
        *,
        idempotency_key: str | None = None,
    ) -> Job:
        if not isinstance(inputs, dict):
            raise TypeError("inputs must be an object")
        path = f"/v1/capabilities/{_identifier(capability_id)}/versions/{_identifier(version)}/runs"
        job = self._api._request(
            "POST", path, key=_key(idempotency_key), body={"inputs": inputs}
        )
        job_id = _identifier(job.get("job_id", job.get("id")))
        path = httpx.URL(job.get("status_url", f"/v1/jobs/{job_id}")).path
        handle = Job(job_id, path)
        # Preserve bare-ID compatibility. A persisted handle carries its own route.
        if path == f"/v1/runs/{job_id}":
            self._api.jobs._run_ids.add(job_id)
        else:
            self._api.jobs._run_ids.discard(job_id)
        return handle


class Client(_API):
    def __init__(self, api_key: str, base_url: str | None = None):
        super().__init__(base_url or os.getenv("LSP_API_URL", ""), api_key)
        self.capabilities = _Capabilities(self)
        self.jobs = _Jobs(self)
