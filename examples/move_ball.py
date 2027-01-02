"""Move a red ball with masked feature transport and localized Wan repair."""

import argparse
import hashlib
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import imageio_ffmpeg
import numpy as np
import torch
from diffusers import AutoencoderKLWan
from PIL import Image

from lsp import MODELS, Capability, Inputs, Runtime
from lsp.attention import temporal_attention
from lsp.audio import _local, read_regular_bytes
from lsp.motion import plan_path, track_centroids
from lsp.ops import region_mask
from lsp.refine import decoder_refine
from lsp.runtime import weights
from lsp.scene import encode
from lsp.transport import FeatureTransport, move_features


def red_mask(frame):
    r, g, b = np.asarray(frame).astype(float).transpose(2, 0, 1)
    mask = (r > 150) & (r > 1.7 * g) & (r > 1.7 * b)
    if mask.sum() < 300:
        raise ValueError("no clear red patch")
    return mask


@dataclass(frozen=True)
class Scene:
    radius: float
    left: float
    right: float
    top: float
    slope: float

    @classmethod
    def measure(cls, first_frame, centers, masks):
        height, width = masks[0].shape
        radius = float(np.sqrt(np.median([m.sum() for m in masks]) / np.pi))
        cx, cy = centers[0][0] * width, centers[0][1] * height
        # Leave space for the rightward shadow and sample unoccluded grain at both ends.
        left, right = cx - 1.2 * radius, cx + 1.9 * radius
        if (
            left < radius
            or right > width - radius
            or cy < radius
            or cy + radius > height
        ):
            raise ValueError("need visible tabletop on both sides of the ball")
        red = np.asarray(first_frame, dtype=float)[:, :, 0]
        edge = np.diff(red, axis=0).argmax(axis=0)
        margin = width // 10
        slope = float(
            (np.median(edge[-margin:]) - np.median(edge[:margin])) / (width - margin)
        )
        return cls(radius, left, right, cy - 1.4 * radius, slope)


def table_plate(features, offset, *, scene):
    # Mirror clean wood along the grain into the occluded strip.
    shape = features.shape
    features = features[:, :, :1]
    _, _, _, h, w = shape
    y, x = torch.meshgrid(
        torch.arange(h, device=features.device),
        torch.arange(w, device=features.device),
        indexing="ij",
    )

    def reflect(edge):
        u = 2 * edge - x
        v = y + (u - x) * scene.slope
        grid = torch.stack(((u + 0.5) * 2 / w - 1, (v + 0.5) * 2 / h - 1), -1)
        return (
            torch.nn.functional.grid_sample(
                features[0].transpose(0, 1),
                grid.expand(features.shape[2], -1, -1, -1),
                padding_mode="reflection",
                align_corners=False,
            )
            .transpose(0, 1)
            .unsqueeze(0)
        )

    left, right = scene.left, scene.right
    # Avoid sampling the outermost convolution padding on either mirrored strip.
    lo = max(2 * right - w + 3, left)
    hi = min(2 * left - 3, right)
    if lo >= hi:
        raise ValueError("not enough visible background to fill occlusion")
    plate = torch.lerp(
        reflect(left), reflect(right), ((x - lo) / (hi - lo)).clamp(0, 1)
    )
    fade = scene.radius * 0.2
    alpha = (
        ((x - left) / fade).clamp(0, 1)
        * ((right - x) / fade).clamp(0, 1)
        * ((y - scene.top) / fade).clamp(0, 1)
    )
    return torch.lerp(features, plate, alpha).expand(shape)


def ball_matte(path, radius):
    y, x = torch.meshgrid(torch.arange(256), torch.arange(384), indexing="ij")
    masks = []
    for _, u, v in path:
        dx, dy = (x - u * 384) / radius, (y - v * 256) / radius
        ball = (1.12 - (dx**2 + (dy / 1.04) ** 2).sqrt()).mul(10).clamp(0, 1)
        contact = (
            (1 - ((dx - 0.4) / 1.55) ** 2 - ((dy - 1) / 0.33) ** 2).mul(1.6).clamp(0, 1)
        )
        masks.append(torch.maximum(ball, contact))
    return torch.stack(masks)


def roll_texture(features, path, target, radius):
    # No-slip angular displacement. Keep lighting at the silhouette and the shadow stationary.
    _, _, _, h, w = features.shape
    y, x = torch.meshgrid(
        torch.arange(h, device=features.device),
        torch.arange(w, device=features.device),
        indexing="ij",
    )
    centers = features.new_tensor(path)[:, 1:, None, None]
    dx = x + 0.5 - centers[:, 0] * w
    dy = y + 0.5 - centers[:, 1] * h
    angle = features.new_tensor(
        [(u - target[0][1]) * w / radius for _, u, _ in target]
    )[:, None, None]
    u = dx * angle.cos() + dy * angle.sin() + centers[:, 0] * w
    v = dy * angle.cos() - dx * angle.sin() + centers[:, 1] * h
    rotated = torch.nn.functional.grid_sample(
        features[0].transpose(0, 1),
        torch.stack((2 * u / w - 1, 2 * v / h - 1), -1),
        align_corners=False,
    )
    alpha = ((0.91 - (dx.square() + dy.square()).sqrt() / radius) * 7).clamp(0, 1)
    return torch.lerp(features, rotated.transpose(0, 1).unsqueeze(0), alpha)


def polish(sample, inputs, root, scene):
    data = Capability.load(root).model_dump()
    data["program"].update(
        op="renoise", start=data["steps"] - 4, stop=data["steps"], strength=1.0
    )
    cap = Capability.model_validate(data)
    runtime = Runtime.local(cap.model.id, cap.model.revision)
    pipe = runtime.adapter.load()
    # Repair only the revealed strip and protect the moving ball and contact shadow.
    y, x = torch.meshgrid(torch.arange(32), torch.arange(48), indexing="ij")
    holes = torch.stack(
        [
            (x * 8 >= scene.left)
            & (x * 8 < scene.right)
            & (y * 8 >= scene.top)
            & (
                ((x + 0.5 - u * 48) ** 2 + (y + 0.5 - v * 32) ** 2)
                > (scene.radius / 8 + 1.5) ** 2
            )
            for _, u, v in inputs.path[::4]
        ]
    )
    repair = sample.repair(cap, seed=42, mask=holes)
    mask = region_mask(sample.grid, inputs)[0, 0, :, ::2, ::2]
    losses = []

    def edge_loss(rgb, region):
        y, x = torch.meshgrid(
            torch.arange(256, device=rgb.device),
            torch.arange(384, device=rgb.device),
            indexing="ij",
        )
        reference = torch.stack(
            [
                (
                    (
                        scene.radius
                        - ((x + 0.5 - u * 384) ** 2 + (y + 0.5 - v * 256) ** 2).sqrt()
                    )
                    / 3
                    + 0.5
                ).clamp(0, 1)
                for _, u, v in inputs.path
            ]
        )
        red = torch.sigmoid((rgb[0, 0] - rgb[0, 1] - 0.36) * 12)
        loss = ((red - reference).square() * region[0, 0]).mean()
        losses.append(float(loss.detach()))
        return loss

    adjust = decoder_refine(runtime, edge_loss, iterations=3, max_delta=0.08)

    def edit(grid, step, sigma, params):
        clean = repair(grid, step, sigma, params)
        return adjust(clean, step, sigma, params) if sigma == 0 else clean

    with temporal_attention(
        pipe,
        layers=(2, 5),
        start=cap.program.start + 1,
        stop=cap.steps,
        mask=mask,
        bias=1.5,
    ):
        result = runtime.run(
            cap,
            inputs=inputs.model_dump(),
            seed=42,
            budget={"max_inference_steps": cap.steps},
            hook=edit,
        )
    result.metrics["edge_loss"] = losses
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source_path = _local(args.source)
    source_digest = hashlib.sha256(read_regular_bytes(source_path)).hexdigest()
    stream = imageio_ffmpeg.read_frames(
        str(source_path),
        input_params=[
            "-protocol_whitelist",
            "file",
            "-f",
            "mov",
            "-enable_drefs",
            "0",
            "-xerror",
        ],
    )
    try:
        size = next(stream)["size"]
        if size != (384, 256):
            raise ValueError("expected 384x256")
        frames = [
            Image.frombytes("RGB", size, raw) for _, raw in zip(range(18), stream)
        ]
    finally:
        stream.close()
    model = MODELS["wan"]
    if len(frames) != model.frames:
        raise ValueError("expected 17 frames")
    masks = [red_mask(f) for f in frames]
    centers = track_centroids(masks)
    scene = Scene.measure(frames[0], centers, masks)
    path = tuple((i / (model.frames - 1), *c) for i, c in enumerate(centers))
    movement = FeatureTransport(source_path=path)
    rx, ry = scene.radius * 1.1 / 384, scene.radius * 1.23 / 256
    inputs = Inputs(
        prompt="Move the red ball from left to right",
        target_region=(0.5 - rx, 0.5 - ry, 0.5 + rx, 0.5 + ry),
        path=plan_path((0.22, 0.54), (0.78, 0.54), model.frames),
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
    move = move_features(
        movement,
        inputs,
        model.frames,
        matte=ball_matte(path, scene.radius),
        background=partial(table_plate, scene=scene),
    )

    def transport(x, offset):
        return move(roll_texture(x, path, inputs.path, scene.radius), offset)

    sample = encode(
        vae,
        model,
        frames,
        separate_time=True,
        edit_features=transport,
    )
    after = weights(components)
    if after != before:
        raise RuntimeError("VAE weights changed")
    result = polish(sample, inputs, Path(__file__).parent / "wan", scene)
    report = {
        "model": model.model_dump(),
        "custom_hook": True,
        "edit": "encoder.conv_in",
        "inputs": inputs.model_dump(),
        "source_sha256": source_digest,
        "source_path": path,
        "scene": vars(scene),
        "output_centers": track_centroids([red_mask(f) for f in result.frames]),
        "encoder_weights_before": before,
        "encoder_weights_after": after,
    }
    result.metrics.update(report)
    print(result.save(args.output))


if __name__ == "__main__":
    main()
