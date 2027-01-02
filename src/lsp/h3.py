"""Backward-compatible MiniMax-H3 facade delegating to ``lsp.adapters.h3`` and ``lsp.adapters.base``."""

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
from diffusers.modular_pipelines.minimax_h3.modular_pipeline import (
    audio_latent_num_frames,
)
from diffusers.modular_pipelines.modular_pipeline_utils import InputParam
from huggingface_hub import snapshot_download

from .adapters.base import SchedulePlan, _align_affine_from_probe, _park_for_dit
from .adapters.h3 import (
    H3Adapter,
    H3DenoiserAdapter,
    _extract_clean_guide_state,
    _grid,
    _PictureEncoder,
    _run_scheduled_context,
    _scheduler_flow_shift,
    _shift_threshold_tensor,
    _workflow,
    clean_context,
    generate,
    scheduled_context,
    shift_threshold,
)
from .adapters.h3 import load_pipeline as _adapter_load_pipeline
from .community import community_only


def load_pipeline(
    model,
    *,
    keyframes=False,
    pictures=False,
    references=False,
    audio=True,
    int8_offload=False,
    text_encoder=None,
):
    """Load MiniMax-H3 pipeline, forwarding module globals so legacy patches stay effective."""
    return _adapter_load_pipeline(
        model,
        keyframes=keyframes,
        pictures=pictures,
        references=references,
        audio=audio,
        int8_offload=int8_offload,
        text_encoder=text_encoder,
        _snapshot_download=snapshot_download,
        _components_manager_cls=ComponentsManager,
        _community_only=community_only,
    )


__all__ = [
    "ComponentsManager",
    "H3Adapter",
    "H3DenoiserAdapter",
    "InputParam",
    "MiniMaxH3Blocks",
    "MiniMaxH3FL2VATextEncoderStep",
    "MiniMaxH3ImageReference",
    "SchedulePlan",
    "_PictureEncoder",
    "_align_affine_from_probe",
    "_extract_clean_guide_state",
    "_grid",
    "_park_for_dit",
    "_run_scheduled_context",
    "_scheduler_flow_shift",
    "_shift_threshold_tensor",
    "_workflow",
    "audio_latent_num_frames",
    "clean_context",
    "community_only",
    "generate",
    "insert_step_callback",
    "load_pipeline",
    "patchify_video_latents",
    "scheduled_context",
    "shift_threshold",
    "snapshot_download",
]
