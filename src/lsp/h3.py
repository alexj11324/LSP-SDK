"""MiniMax-H3 video-only workflow, using Modular Diffusers' public step callback."""

import torch
from diffusers import ComponentsManager
from diffusers.modular_pipelines import insert_step_callback
from diffusers.modular_pipelines.minimax_h3.before_denoise import patchify_video_latents
from diffusers.modular_pipelines.minimax_h3.modular_blocks_minimax_h3 import (
    MiniMaxH3Blocks,
)
from huggingface_hub import snapshot_download


def load_pipeline(model, *, keyframes=False):
    blocks = MiniMaxH3Blocks().get_workflow("fl2va" if keyframes else "t2va")
    # Keep the joint denoiser and both clocks, but never decode or return audio.
    blocks.sub_blocks.pop("decode.audio")
    manager = ComponentsManager()
    parts = [
        "text_encoder",
        "processor",
        "tokenizer",
        "transformer",
        "scheduler",
        "audio_scheduler",
        "vae",
    ]
    root = snapshot_download(
        model.id,
        revision=model.revision,
        allow_patterns=[
            "modular_model_index.json",
            "model_index.json",
            "LICENSE",
            *[f"{p}/*" for p in parts],
        ],
    )
    pipe = blocks.init_pipeline(root, components_manager=manager)
    insert_step_callback(pipe)
    pipe.load_components(
        names=parts,
        pretrained_model_name_or_path=root,
        local_files_only=True,
        dtype={"default": torch.bfloat16, "vae": torch.float32},
    )
    manager.enable_auto_cpu_offload(device="cuda", memory_reserve_margin="16GB")
    return pipe


def generate(pipe, request, callback, *, first_frame=None, last_frame=None):
    model = request.capability.model
    steps = request.capability.steps
    width, height = request.inputs.size
    _, channels, frames, h, w = request.latent_shape
    images = {}
    if first_frame is not None:
        images["image"] = first_frame
    if last_frame is not None:
        images["last_image"] = last_frame

    def edit(pipe, i, t, values):
        packed = values["latents"]
        count = values["num_condition_video_rows"]
        rows = packed[count:]
        if (
            tuple(pipe.patch_size) != (1, 2, 2)
            or rows.shape != (frames * h * w // 4, channels * 4)
            or count != len(images) * h * w // 4
        ):
            raise ValueError("unsupported H3 video row layout")
        grid = (
            rows.reshape(frames, h // 2, w // 2, channels, 2, 2)
            .permute(3, 0, 1, 4, 2, 5)
            .reshape(request.latent_shape)
        )
        result = callback(pipe, i, t, {"latents": grid})
        if not result:
            return {}
        updated = patchify_video_latents(result["latents"], pipe.patch_size)
        if count:
            updated = torch.cat((packed[:count], updated))
        return {"latents": updated}

    return pipe(
        prompt=request.inputs.prompt,
        height=height,
        width=width,
        **images,
        num_frames=model.frames,
        generator=torch.Generator().manual_seed(request.seed),
        # The H3 grid includes the terminal sigma, so N+1 points cost N evaluations.
        num_inference_steps=steps + 1,
        callback_on_step_end=edit,
        output_type="pil",
        output="videos",
    )[0]
