import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

from lsp import MODELS, Request, Runtime
from lsp.runtime import Result
from lsp.worker import handler
from lsp_client import RunPod


def request():
    example = Path(__file__).resolve().parents[1] / "examples" / "night-mail"
    return {
        "capability": json.loads((example / "capability.json").read_text()),
        "inputs": json.loads((example / "inputs.json").read_text()),
        "seed": 42,
        "max_inference_steps": 30,
    }


class WorkerImages(unittest.TestCase):
    @unittest.skipUnless(find_spec("PIL"), "requires Pillow")
    def test_submit_to_worker(self):
        from PIL import Image

        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        first, last = tmp / "first.png", tmp / "last.png"
        exif = Image.Exif()
        exif[274] = 6
        Image.new("RGBA", (3, 2), "red").save(first, exif=exif)
        Image.new("RGB", (2, 3), "blue").save(last)
        pod = RunPod("endpoint", "provider-key")
        payload = request()
        with patch.object(pod, "_request", return_value={"id": "job"}) as send:
            pod.submit(payload, 5000, first_frame=first, last_frame=last)
        job = json.loads(json.dumps(send.call_args.kwargs["body"]))
        self.assertNotIn("keyframes", payload)
        self.assertNotIn(str(tmp), json.dumps(job))

        def execute(runtime, req):
            adapter = runtime.adapter
            self.assertEqual(adapter.keyframes["first_frame"].size, (2, 3))
            self.assertEqual(
                adapter.keyframes["first_frame"].getpixel((0, 0)), (255, 0, 0)
            )
            self.assertEqual(
                adapter.keyframes["last_frame"].getpixel((0, 0)), (0, 0, 255)
            )
            return Result(
                [Image.new("RGB", (2, 3))],
                {
                    "request": req.model_dump(mode="json"),
                    "keyframes": adapter.keyframe_digests,
                },
                adapter.model.revision,
            )

        with patch.object(Runtime, "execute", execute):
            report = handler(job)["report"]
        self.assertEqual(
            report["request"],
            Request.model_validate_json(json.dumps(payload)).model_dump(mode="json"),
        )
        self.assertEqual(set(report["keyframes"]), {"first_frame", "last_frame"})
        self.assertNotIn("rgb_base64", json.dumps(report))
        self.assertIn("keyframes", job["input"])

    def test_invalid_references_fail_before_loading(self):
        payload = request()
        valid = {"width": 1, "height": 1, "rgb_base64": "AAAA"}
        with patch.object(Runtime, "local") as local:
            with self.assertRaisesRegex(ValueError, "first frame"):
                handler({"input": payload})
            for invalid in (
                None,
                [],
                {"last_frame": valid},
                {"other": valid},
                {"first_frame": "/tmp/file"},
                {"first_frame": "https://example.org"},
                {"first_frame": dict(valid, width=True)},
                {"first_frame": dict(valid, height=4097)},
                {"first_frame": dict(valid, width=2000, height=2000)},
                {"first_frame": dict(valid, rgb_base64="AA==")},
                {"first_frame": dict(valid, rgb_base64="????")},
                {"first_frame": dict(valid, rgb_base64="AAAAx")},
                {"first_frame": dict(valid, rgb_base64=1234)},
                {"first_frame": dict(valid, url="https://example.org")},
            ):
                with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                    handler({"input": {**payload, "keyframes": invalid}})
            large = {"width": 1200, "height": 1000, "rgb_base64": "A" * 4_800_000}
            payload["keyframes"] = {"first_frame": large, "last_frame": large}
            with self.assertRaisesRegex(ValueError, "inline limit"):
                handler({"input": payload})
            payload["capability"].update(
                model=MODELS["wan"].model_dump(mode="json"), attention=None
            )
            payload["inputs"]["resolution"] = "384x256"
            with self.assertRaisesRegex(ValueError, "MiniMax H3"):
                handler({"input": payload})
            local.assert_not_called()

    def test_old_worker_request_needs_no_image_decoder(self):
        payload = request()
        payload["capability"]["attention"] = None
        with patch.object(Runtime, "local", side_effect=RuntimeError("ready")) as local:
            with self.assertRaisesRegex(RuntimeError, "ready"):
                handler({"input": payload})
            spec = MODELS["minimax-h3"]
            local.assert_called_once_with(spec.id, spec.revision)

    def test_source_only_program_rejected_before_queueing(self):
        example = Path(__file__).resolve().parents[1] / "examples" / "reframe"
        payload = request()
        for field in ("capability", "inputs"):
            payload[field] = json.loads((example / f"{field}.json").read_text())
        pod = RunPod("endpoint", "provider-key")
        with (
            patch.object(pod, "_request") as send,
            patch.object(Runtime, "local") as local,
        ):
            with self.assertRaisesRegex(TypeError, "source clips"):
                pod.submit(payload, 5000)
            with self.assertRaisesRegex(TypeError, "source clips"):
                handler({"input": payload})
            send.assert_not_called()
            local.assert_not_called()

    @unittest.skipUnless(find_spec("PIL"), "requires Pillow")
    def test_reject_before_submission(self):
        from PIL import Image

        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        image = tmp / "invalid.png"
        pod = RunPod("endpoint", "provider-key")
        with patch.object(pod, "_request") as send:
            Image.new("RGB", (4097, 1)).save(image)
            with self.assertRaisesRegex(ValueError, "dimensions"):
                pod.submit(request(), 5000, first_frame=image)
            with self.assertRaisesRegex(ValueError, "first frame"):
                pod.submit(request(), 5000, last_frame=image)
            Image.new("RGB", (1, 1)).save(image, format="GIF")
            with self.assertRaises(Image.UnidentifiedImageError):
                pod.submit(request(), 5000, first_frame=image)
            send.assert_not_called()
