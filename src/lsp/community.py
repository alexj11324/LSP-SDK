"""Load only the pinned, pre-quantized community distribution of MiniMax H3."""

import json
import os
from pathlib import Path

from .contracts import is_h3

COMMUNITY_REPO = "abhishekchohan/minimax-h3-int8"
COMMUNITY_REVISION = "b06d1d16e2c113035df3d21b05a619a9a9d194bb"


def community_only():
    return os.environ.get("LSP_H3_COMMUNITY_ONLY") == "1"


def community_source():
    return {"repo": COMMUNITY_REPO, "revision": COMMUNITY_REVISION}


def _snapshot(transformer=None, *, audio=True):
    from huggingface_hub import snapshot_download

    files = [
        "vae/config.json",
        "vae/diffusion_pytorch_model*.safetensors",
        "vae/diffusion_pytorch_model.safetensors.index.json",
    ]
    if transformer is not None:
        files += [
            f"{transformer}/config.json",
            f"{transformer}/diffusion_pytorch_model.bin",
            "text_encoder/config.json",
            "text_encoder/generation_config.json",
            "text_encoder/model.safetensors",
            "processor/*.json",
            "processor/merges.txt",
            "tokenizer/*.json",
            "tokenizer/merges.txt",
            "scheduler/scheduler_config.json",
            "audio_scheduler/scheduler_config.json",
        ]
        if audio or transformer == "transformer_ref":
            files += [
                "audio_vae/config.json",
                "audio_vae/diffusion_pytorch_model.safetensors",
            ]
    return Path(
        snapshot_download(
            COMMUNITY_REPO,
            revision=COMMUNITY_REVISION,
            allow_patterns=files,
            token=False,
        )
    )


def _int8_config(directory):
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    quant = config.get("quantization_config", {})
    kind = quant.get("quant_type", {}).get("default", {})
    if (
        quant.get("quant_method") != "torchao"
        or kind.get("_type") != "Int8WeightOnlyConfig"
        or kind.get("_version") != 2
    ):
        raise ValueError(f"expected pre-quantized torchao INT8 v2 in {directory.name}")
    return config


def _transformer(directory):
    import torch
    from accelerate import init_empty_weights
    from diffusers import MiniMaxH3Transformer3DModel
    from torchao.quantization import Int8Tensor

    config = _int8_config(directory)
    # The upstream name in the conversion config is not the weight source.
    config.pop("_name_or_path", None)
    # torchao registers its Int8Tensor for weights-only loading at import time.
    state = torch.load(
        directory / "diffusion_pytorch_model.bin",
        weights_only=True,
        map_location="cpu",
        mmap=True,
    )
    if not isinstance(state, dict) or not all(
        isinstance(key, str)
        and type(value) in (torch.Tensor, torch.nn.Parameter, Int8Tensor)
        for key, value in state.items()
    ):
        raise ValueError("expected an H3 tensor state dictionary")
    # Keep the computed, non-persistent RoPE buffer real. Assign the mapped parameters directly.
    with init_empty_weights(include_buffers=False):
        transformer = MiniMaxH3Transformer3DModel.from_config(config)
    transformer.requires_grad_(False).load_state_dict(state, strict=True, assign=True)
    return transformer


def _vae(root):
    import torch
    from diffusers import AutoencoderKLMiniMaxH3

    vae = (
        AutoencoderKLMiniMaxH3.from_pretrained(
            root / "vae",
            local_files_only=True,
            use_safetensors=True,
            dtype=torch.float32,
        )
        .eval()
        .requires_grad_(False)
        .to("cuda")
    )
    vae._lsp_weights_source = community_source()
    vae._lsp_int8_offload = False
    return vae


def load_community_vae():
    return _vae(_snapshot())


def load_community_pipeline(
    model, *, keyframes=False, pictures=False, references=False, audio=True
):
    if not is_h3(model):
        raise ValueError("community INT8 weights require MiniMax H3")

    import torch
    from diffusers import AutoencoderKLMiniMaxH3Audio, MiniMaxH3Scheduler
    from diffusers.modular_pipelines import insert_step_callback
    from transformers import (
        Qwen2TokenizerFast,
        Qwen3VLForConditionalGeneration,
        Qwen3VLProcessor,
    )

    from .h3 import _workflow
    from .offload import attach_h3_int8

    blocks = _workflow(
        keyframes=keyframes, pictures=pictures, references=references, audio=audio
    )
    name = "transformer_ref" if references else "transformer"
    root = _snapshot(name, audio=audio)
    _int8_config(root / "text_encoder")
    # Use the installed H3 blocks and classes without resolving a repository's pipeline index.
    pipe = blocks.init_pipeline()
    insert_step_callback(pipe)
    pipe.update_components(
        tokenizer=Qwen2TokenizerFast.from_pretrained(
            root / "tokenizer", local_files_only=True
        ),
        processor=Qwen3VLProcessor.from_pretrained(
            root / "processor", local_files_only=True
        ),
        scheduler=MiniMaxH3Scheduler.from_pretrained(
            root / "scheduler", local_files_only=True
        ),
        audio_scheduler=MiniMaxH3Scheduler.from_pretrained(
            root / "audio_scheduler", local_files_only=True
        ),
        vae=_vae(root),
    )
    if audio or references:
        # Ref2VA reads the audio statistics even for still images.
        audio_vae = AutoencoderKLMiniMaxH3Audio.from_pretrained(
            root / "audio_vae",
            local_files_only=True,
            use_safetensors=True,
            dtype=torch.float32,
        )
        pipe.update_components(
            audio_vae=audio_vae.eval().requires_grad_(False).to("cuda")
        )
    encoder = Qwen3VLForConditionalGeneration.from_pretrained(
        root / "text_encoder",
        local_files_only=True,
        use_safetensors=True,
        dtype=torch.bfloat16,
    )
    pipe = attach_h3_int8(pipe, name, _transformer(root / name), encoder)
    pipe._lsp_weights_source = community_source()
    pipe._lsp_int8_offload = True
    return pipe
