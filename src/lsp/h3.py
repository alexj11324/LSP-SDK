"""MiniMax-H3 video-only workflow, using Modular Diffusers' public step callback."""

from contextlib import contextmanager

import torch
from diffusers import ComponentsManager
from diffusers.modular_pipelines import insert_step_callback
from diffusers.modular_pipelines.minimax_h3 import MiniMaxH3ImageReference
from diffusers.modular_pipelines.minimax_h3.before_denoise import patchify_video_latents
from diffusers.modular_pipelines.minimax_h3.encoders import (
    MiniMaxH3FL2VATextEncoderStep,
)
from diffusers.modular_pipelines.minimax_h3.modular_blocks_minimax_h3 import (
    MiniMaxH3Blocks,
)
from diffusers.modular_pipelines.modular_pipeline_utils import InputParam
from huggingface_hub import snapshot_download

from .ops import checked


class _PictureEncoder(MiniMaxH3FL2VATextEncoderStep):
    """Use H3's vision presentation without making additional timed video rows."""

    @property
    def inputs(self):
        return [
            InputParam.template("prompt"),
            InputParam("pictures", type_hint=list, required=True),
        ]

    def get_block_state(self, state):
        block = super().get_block_state(state)
        # Only this block sees the combined list. The VAE keeps the original keyframes.
        block.keyframes = [*block.pictures, *(state.get("keyframes") or [])]
        return block


def _workflow(*, keyframes, pictures, references=False):
    if references:
        if keyframes or pictures:
            raise ValueError("Ref2VA takes only native references")
        return MiniMaxH3Blocks().get_workflow("ref2va")
    blocks = MiniMaxH3Blocks().get_workflow("fl2va" if keyframes else "t2va")
    if pictures:
        blocks.sub_blocks["text_encoder"] = _PictureEncoder()
    return blocks


def load_pipeline(model, *, keyframes=False, pictures=False, references=False):
    blocks = _workflow(keyframes=keyframes, pictures=pictures, references=references)
    # Keep the joint denoiser and both clocks, but never decode or return audio.
    blocks.sub_blocks.pop("decode.audio")
    manager = ComponentsManager()
    parts = [
        "text_encoder",
        "processor",
        "tokenizer",
        "transformer_ref" if references else "transformer",
        "scheduler",
        "audio_scheduler",
        "vae",
    ]
    if references:
        # Diffusers' reference encoder reads audio VAE normalization even for stills.
        parts.append("audio_vae")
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


def _grid(rows, shape):
    _, channels, frames, h, w = shape
    if rows.shape != (frames * h * w // 4, channels * 4):
        raise ValueError("unsupported H3 video row layout")
    return (
        rows.reshape(frames, h // 2, w // 2, channels, 2, 2)
        .permute(3, 0, 1, 4, 2, 5)
        .reshape(shape)
    )


@contextmanager
def clean_context(pipe, request, anchor, info):
    """Prime the generated rows before prediction using H3's actual initial draw."""
    program = request.capability.program
    if anchor.seed != request.seed or program.stop != request.capability.steps:
        raise ValueError(
            "clean anchors need the request seed and a window ending at the final step"
        )
    if anchor.post is not None or hasattr(pipe, "_lsp_clean_rows"):
        raise RuntimeError("clean anchor already active")
    shape = request.latent_shape
    _, _, frames, h, w = shape
    frame_size = h * w // 4
    scheduler = pipe.scheduler
    noise = None

    def prepare(module, args, kwargs):
        nonlocal noise
        i = scheduler.step_index or 0
        packed = kwargs["hidden_states"]
        count = packed.shape[1] - frames * frame_size
        if (
            tuple(pipe.patch_size) != (1, 2, 2)
            or packed.shape[0] != 1
            or count not in (0, frame_size, 2 * frame_size)
            or kwargs["video_indices"].shape != (packed.shape[1],)
        ):
            raise ValueError("unsupported H3 video row layout")
        rows = packed[0, count:]
        if i == 0:
            noise = _grid(rows, shape).clone()
        if i < program.start:
            return
        video = kwargs["video_indices"][count:]
        times = kwargs["timestep"][kwargs["timestep_indices"]]
        t = scheduler.timesteps[i]
        if not torch.equal(times[video], t.expand_as(video)):
            raise ValueError("unexpected generated video timesteps before anchoring")
        if i == program.start:
            grid = _grid(rows, shape)
            sigma = float(scheduler.sigmas[i])
            initial, locked, anchor.post = anchor.prepare(
                grid,
                noise,
                i,
                sigma,
                request.inputs,
                grid.new_tensor(pipe.keyframe_noise_aug),
            )
            checked(grid, initial)
            # A packed H3 row shares one timestep across all four latent cells.
            fixed = locked.reshape(frames, h // 2, 2, w // 2, 2).all((2, 4)).flatten()
            pipe._lsp_clean_rows = fixed
            info.update(
                step=i,
                sigma=sigma,
                delta=float((initial - grid).abs().mean()),
                locked_patches=int(fixed.sum()),
            )
            # The loop passes latents[None] and steps the same backing storage.
            rows.copy_(patchify_video_latents(initial, pipe.patch_size))
        times[video[pipe._lsp_clean_rows]] = t.clamp_min(pipe.keyframe_noise_aug)
        kwargs["timestep"], kwargs["timestep_indices"] = torch.unique(
            times, return_inverse=True
        )

    try:
        with pipe.transformer.register_forward_pre_hook(
            prepare, with_kwargs=True, prepend=True
        ):
            yield
    finally:
        anchor.post = None
        if hasattr(pipe, "_lsp_clean_rows"):
            del pipe._lsp_clean_rows


def generate(
    pipe,
    request,
    callback,
    *,
    first_frame=None,
    last_frame=None,
    pictures=(),
    references=(),
):
    model = request.capability.model
    steps = request.capability.steps
    width, height = request.inputs.size
    h, w = request.latent_shape[-2:]
    images = {}
    if first_frame is not None:
        images["image"] = first_frame
    if last_frame is not None:
        images["last_image"] = last_frame

    keyframe_rows = len(images) * h * w // 4
    if references:
        if (
            images
            or pictures
            or getattr(pipe, "transformer_ref", None) is None
            or "references" not in pipe.default_call_parameters
        ):
            raise ValueError("expected a dedicated H3 Ref2VA pipeline")
        images["references"] = [
            MiniMaxH3ImageReference(image=image) for image in references
        ]
    elif pictures:
        if "pictures" not in pipe.default_call_parameters:
            raise ValueError("H3 pipeline does not support semantic pictures")
        images["pictures"] = list(pictures)

    def edit(pipe, i, t, values):
        packed = values["latents"]
        count = values["num_condition_video_rows"]
        rows = packed[count:]
        # Ref2VA uses each encoded image's own geometry, not the output canvas.
        if references:
            if count < len(references) or values["num_condition_audio_rows"] != 0:
                raise ValueError("unexpected H3 image reference layout")
        elif count != keyframe_rows:
            raise ValueError("unsupported H3 video row layout")
        if tuple(pipe.patch_size) != (1, 2, 2):
            raise ValueError("unsupported H3 patch size")
        grid = _grid(rows, request.latent_shape)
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
