"""Synchronous clients for hosted LSP capabilities and Runpod queue endpoints."""

import math
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import httpx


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
    ) -> str:
        if not isinstance(payload, dict):
            raise TypeError("payload must be an object")
        if not isinstance(timeout_ms, int) or not 5_000 <= timeout_ms <= 604_800_000:
            raise ValueError(
                "timeout_ms must be between 5000 and 604800000 milliseconds"
            )
        if first_frame is not None or last_frame is not None:
            from lsp.keyframes import attach

            payload = attach(payload, first_frame, last_frame)
        elif "capability" in payload:
            from lsp.keyframes import parse_request

            parse_request(payload, with_frames=False)
        body = {"input": payload, "policy": {"executionTimeout": timeout_ms}}
        return _identifier(self._request("POST", "/run", body=body).get("id"))

    def status(self, job_id: str) -> dict:
        return self._request("GET", f"/status/{_identifier(job_id)}")

    def wait(self, job_id: str, timeout: float = 300) -> dict:
        job = self._wait(f"/status/{_identifier(job_id)}", timeout)
        if not isinstance(job.get("output"), dict):
            raise TypeError("Expected a JSON object in Runpod output")
        return job["output"]

    def cancel(self, job_id: str) -> dict:
        return self._request("POST", f"/cancel/{_identifier(job_id)}")


@dataclass(frozen=True)
class Job:
    id: str
    status_url: str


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

    def _path(self, job_id: str) -> str:
        resource = "runs" if job_id in self._run_ids else "jobs"
        return f"/v1/{resource}/{_identifier(job_id)}"

    def get(self, job_id: str) -> dict:
        return self._api._request("GET", self._path(job_id))

    def wait(self, job_id: str, timeout: float = 300) -> dict:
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
        if httpx.URL(job.get("status_url", "")).path == f"/v1/runs/{job_id}":
            self._api.jobs._run_ids.add(job_id)
        return Job(job_id, self._api.jobs._path(job_id))


class Client(_API):
    def __init__(self, api_key: str, base_url: str | None = None):
        super().__init__(base_url or os.getenv("LSP_API_URL", ""), api_key)
        self.capabilities = _Capabilities(self)
        self.jobs = _Jobs(self)
