"""Inline RGB keyframes. Only the submitting machine parses image files."""

import base64
import json
from pathlib import Path

from .contracts import Request, ShotProgram
from .support import capabilities, preflight


def parse_audio(payload):
    if not isinstance(payload, dict) or "audio" not in payload:
        return None
    audio = payload["audio"]
    if type(audio) is not bool:
        raise ValueError("audio must be a boolean")
    return audio


def _resolve_audio(payload, audio):
    if audio is not None and type(audio) is not bool:
        raise ValueError("audio must be a boolean")
    payload_audio = parse_audio(payload)
    if payload_audio is not None:
        if audio is not None and audio != payload_audio:
            raise ValueError("conflicting audio option")
        return payload_audio
    return audio


def _check_frames(req, frames, *, audio=None):
    if not isinstance(frames, dict) or frames.keys() - {"first_frame", "last_frame"}:
        raise ValueError("invalid keyframes")
    if audio is not None and type(audio) is not bool:
        raise ValueError("audio must be a boolean")
    preflight(
        req,
        backend="runpod",
        first_frame="first_frame" in frames,
        last_frame="last_frame" in frames,
        audio=audio,
    )


def _check_size(width, height):
    if (
        any(type(n) is not int or not 1 <= n <= 4096 for n in (width, height))
        or width * height > 2_000_000
    ):
        raise ValueError("invalid keyframe dimensions")


def _check_budget(frames):
    if sum(len(frame["rgb_base64"]) for frame in frames.values()) > 9_000_000:
        raise ValueError("keyframes exceed inline limit")


def parse_request(payload, *, with_frames, audio=None):
    if not isinstance(payload, dict):
        raise TypeError("expected a request object")
    effective_audio = _resolve_audio(payload, audio)
    clean = (
        {k: v for k, v in payload.items() if k != "audio"}
        if "audio" in payload
        else payload
    )
    raw = json.dumps(clean, ensure_ascii=False, separators=(",", ":")).encode()
    if with_frames and len(raw) > 500_000:
        raise ValueError("request exceeds inline limit")
    req = Request.model_validate_json(raw)
    if isinstance(req.capability.program, ShotProgram):
        raise TypeError("source clips must run locally on the GPU host")
    if (
        effective_audio is not None
        and not capabilities(req.capability.model, backend="runpod")["audio"]
    ):
        raise ValueError(
            "audio control is only supported on audio-capable models (e.g. MiniMax H3)"
        )
    if not with_frames:
        _check_frames(req, {}, audio=effective_audio)
    return req


def attach(payload, first_frame, last_frame, *, audio=None):
    from PIL import Image, ImageOps

    effective_audio = _resolve_audio(payload, audio)
    req = parse_request(payload, with_frames=True, audio=effective_audio)
    paths = {
        name: path
        for name, path in (("first_frame", first_frame), ("last_frame", last_frame))
        if path is not None
    }
    _check_frames(req, paths, audio=effective_audio)
    frames = {}
    for name, path in paths.items():
        path = Path(path)
        if not path.is_file() or path.stat().st_size > 12_000_000:
            raise ValueError("expected a local keyframe file up to 12 MB")
        with Image.open(path, formats=("PNG", "JPEG", "WEBP")) as image:
            _check_size(*image.size)
            if getattr(image, "is_animated", False):
                raise ValueError("expected a still keyframe")
            rgb = ImageOps.exif_transpose(image).convert("RGB")
            frames[name] = {
                "width": rgb.width,
                "height": rgb.height,
                "rgb_base64": base64.b64encode(rgb.tobytes()).decode(),
            }
    _check_budget(frames)
    result = {**payload, "keyframes": frames}
    if effective_audio is not None:
        result["audio"] = effective_audio
    return result


def decode(req, frames, *, audio=None):
    _check_frames(req, frames, audio=audio)
    for frame in frames.values():
        if not isinstance(frame, dict) or frame.keys() != {
            "width",
            "height",
            "rgb_base64",
        }:
            raise ValueError("expected inline RGB keyframe")
        width, height, encoded = frame["width"], frame["height"], frame["rgb_base64"]
        _check_size(width, height)
        if (
            not isinstance(encoded, str)
            or len(encoded) != 4 * width * height
            or "=" in encoded
        ):
            raise ValueError("invalid RGB keyframe length")
    _check_budget(frames)
    images = {}
    for name, frame in frames.items():
        from PIL import Image

        data = base64.b64decode(frame["rgb_base64"], validate=True)
        images[name] = Image.frombytes("RGB", (frame["width"], frame["height"]), data)
    return images
