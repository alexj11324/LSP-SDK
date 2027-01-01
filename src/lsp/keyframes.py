"""Inline RGB keyframes. Only the submitting machine parses image files."""

import base64
import json
from pathlib import Path

from .contracts import MODELS, Request, ShotProgram


def _check_frames(req, frames):
    if not isinstance(frames, dict) or frames.keys() - {"first_frame", "last_frame"}:
        raise ValueError("invalid keyframes")
    if frames and req.capability.model != MODELS["minimax-h3"]:
        raise ValueError("keyframes require MiniMax H3")
    attention = req.capability.attention
    if frames and attention and (attention.history or 1) > 1:
        raise ValueError("multi-frame history requires video context without stills")
    if (
        attention
        and (attention.require_first_frame or "last_frame" in frames)
        and "first_frame" not in frames
    ):
        raise ValueError("attention requires a first frame for this run")


def _check_size(width, height):
    if (
        any(type(n) is not int or not 1 <= n <= 4096 for n in (width, height))
        or width * height > 2_000_000
    ):
        raise ValueError("invalid keyframe dimensions")


def _check_budget(frames):
    if sum(len(frame["rgb_base64"]) for frame in frames.values()) > 9_000_000:
        raise ValueError("keyframes exceed inline limit")


def parse_request(payload, *, with_frames):
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
    if with_frames and len(raw) > 500_000:
        raise ValueError("request exceeds inline limit")
    req = Request.model_validate_json(raw)
    if isinstance(req.capability.program, ShotProgram):
        raise TypeError("source clips must run locally on the GPU host")
    return req


def attach(payload, first_frame, last_frame):
    from PIL import Image, ImageOps

    req = parse_request(payload, with_frames=True)
    paths = {
        name: path
        for name, path in (("first_frame", first_frame), ("last_frame", last_frame))
        if path is not None
    }
    _check_frames(req, paths)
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
    return {**payload, "keyframes": frames}


def decode(req, frames):
    _check_frames(req, frames)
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
