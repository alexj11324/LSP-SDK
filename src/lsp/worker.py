import base64
import json
import tempfile
from pathlib import Path

from .community import community_only
from .contracts import is_h3
from .keyframes import decode, parse_audio, parse_request
from .runtime import Runtime
from .specs import get_registration
from .support import capabilities, preflight


def handler(job):
    if not isinstance(job["input"], dict):
        raise TypeError("expected a request object")
    payload = job["input"].copy()
    frames = payload.pop("keyframes", {})
    audio = parse_audio(payload)
    payload.pop("audio", None)
    req = parse_request(payload, with_frames=bool(frames), audio=audio)
    images = decode(req, frames, audio=audio)
    spec = req.capability.model
    if is_h3(spec) and community_only():
        raise ValueError(
            "RunPod worker does not support LSP_H3_COMMUNITY_ONLY community INT8 offload"
        )
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "output"
        options = dict(images)
        if audio is not None:
            options["audio"] = audio
        reg = get_registration(spec)
        if reg.codec.variable_duration and spec.frames != reg.model.frames:
            options["frames"] = spec.frames
        with Runtime.local(spec.id, spec.revision, **options) as runtime:
            result = runtime.execute(req)
        result.metrics["execution_plan"] = preflight(
            req,
            backend="runpod",
            first_frame="first_frame" in images,
            last_frame="last_frame" in images,
            audio=audio,
        )
        media = result.save(out)
        if (
            media.stat().st_size
            > capabilities(spec, backend="runpod")["max_output_bytes"]
        ):
            raise ValueError("media exceeds inline limit")
        return {
            "report": json.loads((out / "run.json").read_text()),
            "media": base64.b64encode(media.read_bytes()).decode(),
        }


if __name__ == "__main__":
    import runpod

    runpod.serverless.start({"handler": handler})
