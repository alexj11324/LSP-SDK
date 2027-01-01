import json
import os
import unittest
from unittest.mock import patch

import httpx

from lsp_client import Client, JobError, RunPod


class ClientTests(unittest.TestCase):
    def setUp(self):
        self.requests = []
        self.responses = []

        def respond(request):
            self.requests.append(request)
            return self.responses.pop(0)

        http = self.enterContext(httpx.Client(transport=httpx.MockTransport(respond)))
        self.enterContext(patch("lsp_client.httpx.request", http.request))
        self.sleep = self.enterContext(patch("lsp_client.time.sleep"))
        self.pod = RunPod("endpoint", "provider-key")
        self.host = Client("hosted-key", "https://studio.example/")

    def reply(self, data, code=200, **headers):
        self.responses.append(httpx.Response(code, json=data, headers=headers))

    def test_hosted_run_and_wait(self):
        self.reply({"job_id": "j1", "status_url": "/v1/jobs/j1"}, 202)
        self.reply({"status": "queued"})
        self.reply({"status": "running"})
        result = {"status": "completed", "metrics": {"score": 0.6}}
        self.reply(result)
        with patch.dict(os.environ, LSP_API_URL="https://studio.example"):
            client = Client(api_key="hosted-key")
        job = client.capabilities.run(
            "place", "0.1.0", {"seed": 42}, idempotency_key="request-1"
        )
        self.assertEqual(client.jobs.wait(job.id, timeout=10), result)
        submit, *polls = self.requests
        self.assertEqual(submit.method, "POST")
        self.assertEqual(submit.url.path, "/v1/capabilities/place/versions/0.1.0/runs")
        self.assertEqual(submit.headers["authorization"], "Bearer hosted-key")
        self.assertEqual(submit.headers["idempotency-key"], "request-1")
        self.assertEqual(json.loads(submit.content), {"inputs": {"seed": 42}})
        self.assertEqual(
            [(r.method, r.url.path) for r in polls], [("GET", "/v1/jobs/j1")] * 3
        )
        self.assertEqual([c.args[0] for c in self.sleep.call_args_list], [1, 2])

    def test_hosted_status_uses_own_origin_and_cancel_is_only_a_request(self):
        self.reply({"id": "r2", "status_url": "https://elsewhere.example/v1/runs/r2"})
        self.reply({"status": "running"})
        self.reply({"status": "cancel_requested"})
        job = self.host.capabilities.run("place", "0.1.0", {})
        self.assertEqual(self.host.jobs.get(job.id)["status"], "running")
        self.assertEqual(self.host.jobs.cancel(job.id)["status"], "cancel_requested")
        run, get, cancel = self.requests
        self.assertEqual(str(get.url), "https://studio.example/v1/runs/r2")
        self.assertEqual(
            (cancel.method, cancel.url.path), ("POST", "/v1/jobs/r2/cancel")
        )
        self.assertNotEqual(
            run.headers["idempotency-key"], cancel.headers["idempotency-key"]
        )

    def test_runpod_queue_and_cancel_contract(self):
        self.reply({"id": "job-u1", "status": "IN_QUEUE"})
        self.reply({"status": "IN_PROGRESS"})
        self.reply({"status": "COMPLETED", "output": {"artifact": "image"}})
        self.reply({"status": "IN_QUEUE"})
        self.reply({"status": "CANCELLED"})
        job_id = self.pod.submit({"seed": 42}, timeout_ms=90_000)
        self.assertEqual(self.pod.wait(job_id), {"artifact": "image"})
        self.assertEqual(self.pod.status("other"), {"status": "IN_QUEUE"})
        self.assertEqual(self.pod.cancel("other"), {"status": "CANCELLED"})
        self.assertEqual(
            [(r.method, r.url.path) for r in self.requests],
            [
                ("POST", "/v2/endpoint/run"),
                ("GET", "/v2/endpoint/status/job-u1"),
                ("GET", "/v2/endpoint/status/job-u1"),
                ("GET", "/v2/endpoint/status/other"),
                ("POST", "/v2/endpoint/cancel/other"),
            ],
        )
        for request in self.requests:
            self.assertEqual(request.url.host, "api.runpod.ai")
            self.assertEqual(request.headers["authorization"], "Bearer provider-key")
        self.assertEqual(
            json.loads(self.requests[0].content),
            {"input": {"seed": 42}, "policy": {"executionTimeout": 90_000}},
        )

    def test_only_polling_retries_transient_http_errors(self):
        self.reply({}, 429, **{"Retry-After": "4"})
        self.reply({}, 503)
        self.reply({"status": "COMPLETED", "output": {}})
        self.assertEqual(self.pod.wait("job"), {})
        self.assertEqual([c.args[0] for c in self.sleep.call_args_list], [4, 2])
        self.reply({}, 503)
        with self.assertRaises(httpx.HTTPStatusError):
            self.pod.submit({}, 5_000)
        self.reply({}, 429)
        with self.assertRaises(httpx.HTTPStatusError):
            self.host.capabilities.run("place", "0.1.0", {})
        self.assertEqual(len(self.requests), 5)

    def test_deadline_does_not_cancel_or_resubmit(self):
        self.reply({"status": "IN_QUEUE"})
        with (
            patch("lsp_client.time.monotonic", side_effect=[0, 0, 0.25, 0.25, 1]),
            self.assertRaises(TimeoutError),
        ):
            self.pod.wait("job", timeout=1)
        self.sleep.assert_called_once_with(0.75)
        self.assertEqual([r.method for r in self.requests], ["GET"])

    def test_late_response_cannot_extend_the_deadline(self):
        self.reply({"status": "COMPLETED", "output": {}})
        with (
            patch("lsp_client.time.monotonic", side_effect=[0, 0, 2]),
            self.assertRaises(TimeoutError),
        ):
            self.pod.wait("job", timeout=1)
        self.assertEqual(self.requests[0].extensions["timeout"]["read"], 1)

    def test_unconfirmed_cancellation_keeps_polling(self):
        self.reply({"status": "cancel_requested"})
        self.reply({"status": "cancelled"})
        with self.assertRaises(JobError) as error:
            self.host.jobs.wait("job")
        self.assertEqual(error.exception.job["status"], "cancelled")
        self.assertEqual(len(self.requests), 2)

    def test_failure_and_malformed_responses(self):
        for status in ("FAILED", "CANCELLED", "TIMED_OUT"):
            self.reply({"status": status, "error": "private details"})
            with self.assertRaises(JobError) as error:
                self.pod.wait("job")
            self.assertEqual(error.exception.job["status"], status)
            self.assertNotIn("private details", str(error.exception))
        for data in (
            [],
            {},
            {"status": "unexpected"},
            {"status": "COMPLETED", "output": []},
        ):
            self.reply(data)
            with self.assertRaises((TypeError, ValueError)):
                self.pod.wait("job")
        self.reply({})
        with self.assertRaises(ValueError):
            self.pod.submit({}, 5_000)

    def test_invalid_inputs_never_reach_the_network(self):
        for timeout in (4_999, 604_800_001, 10_000.5):
            with self.assertRaises(ValueError):
                self.pod.submit({}, timeout)
        for value in ("", "..", "../other", "a?b", "a#b", "%2f"):
            with self.assertRaises(ValueError):
                self.pod.cancel(value)
            with self.assertRaises(ValueError):
                self.host.capabilities.run("place", value, {})
        with self.assertRaises(ValueError):
            Client("key", "http://studio.example")
        with self.assertRaises(ValueError):
            self.host.jobs.wait("job", float("nan"))
        self.assertEqual(self.requests, [])
