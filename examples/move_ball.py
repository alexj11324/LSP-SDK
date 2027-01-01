"""Move a visible red ball in the Wan example using encoder features only."""

import argparse
import hashlib
from pathlib import Path
from types import SimpleNamespace

import imageio_ffmpeg
import numpy as np
import torch
from diffusers import AutoencoderKLWan
from PIL import Image

from lsp import MODELS, Inputs
from lsp.runtime import Result, weights
from lsp.scene import decode, encode
from lsp.transport import FeatureTransport, move_features


def locate(frame):
    r, g, b = np.asarray(frame).astype(float).transpose(2, 0, 1)
    y, x = np.where((r > 150) & (r > 1.7 * g) & (r > 1.7 * b))
    if len(x) < 300:
        raise ValueError("no clear red patch")
    return float(x.mean() / frame.width), float(y.mean() / frame.height)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    stream = imageio_ffmpeg.read_frames(str(args.source))
    size = next(stream)["size"]
    if size != (384, 256):
        raise ValueError("expected 384x256")
    frames = [Image.frombytes("RGB", size, raw) for _, raw in zip(range(18), stream)]
    model = MODELS["wan"]
    if len(frames) != model.frames:
        raise ValueError("expected 17 frames")
    path = tuple((i / (model.frames - 1), *locate(f)) for i, f in enumerate(frames))
    movement = FeatureTransport(source_path=path)
    inputs = Inputs(
        prompt="Move the red ball from left to right",
        target_region=(0.35, 0.25, 0.65, 0.75),
        path=((0, 0.22, 0.54), (1, 0.78, 0.54)),
    )
    vae = AutoencoderKLWan.from_pretrained(
        model.id,
        revision=model.revision,
        subfolder="vae",
        torch_dtype=torch.float32,
        use_safetensors=True,
    ).to("cuda")
    components = SimpleNamespace(components={"vae": vae})
    before = weights(components)
    sample = encode(
        vae, model, frames, edit_features=move_features(movement, inputs, model.frames)
    )
    output = decode(vae, sample)
    after = weights(components)
    if after != before:
        raise RuntimeError("VAE weights changed")
    report = {
        "model": model.model_dump(),
        "custom_hook": True,
        "edit": "encoder.conv_in",
        "inputs": inputs.model_dump(),
        "source_sha256": hashlib.sha256(args.source.read_bytes()).hexdigest(),
        "source_path": path,
        "output_centers": [locate(f) for f in output],
        "weights_before": before,
        "weights_after": after,
    }
    print(Result(output, report, model.revision).save(args.output))


if __name__ == "__main__":
    main()
