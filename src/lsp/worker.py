import base64
import json
import tempfile
from pathlib import Path

from .contracts import Request
from .runtime import Runtime


def handler(job):
    req = Request.model_validate_json(json.dumps(job["input"]))
    spec = req.capability.model
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "output"
        result = Runtime.local(spec.id, spec.revision).execute(req)
        media = result.save(out)
        if media.stat().st_size > 6_000_000:
            raise ValueError("media exceeds inline limit")
        return {
            "report": json.loads((out / "run.json").read_text()),
            "media": base64.b64encode(media.read_bytes()).decode(),
        }


if __name__ == "__main__":
    import runpod

    runpod.serverless.start({"handler": handler})
