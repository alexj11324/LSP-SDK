"""Pause and resume local, text-only MiniMax-H3 joint denoising."""

import hashlib
from dataclasses import dataclass, field
from importlib.metadata import version
from pathlib import Path
from typing import Literal

import torch
from diffusers import MiniMaxH3ModularPipeline, MiniMaxH3Scheduler
from diffusers.modular_pipelines.minimax_h3.encoders import MiniMaxH3TextEncoderStep
from diffusers.modular_pipelines.modular_pipeline import PipelineState
from pydantic import Field
from safetensors.torch import load, save

from .adapters.h3 import generate
from .audio import read_regular_bytes, write_private_exclusive
from .contracts import Contract, Program, Request, is_h3
from .ops import checked
from .runtime import DiffusersAdapter, _sdk_digest
from .specs import get_codec
from .support import capabilities


class _Event(Contract):
    step: int
    sigma: float = Field(ge=0, le=1)
    delta: float = Field(ge=0)


class _State(Contract):
    schema_id: Literal["lsp.h3-t2va/v2"]
    request: Request
    next_step: int
    weights: str
    sdk: str
    torch: str
    diffusers: str
    device: str
    audio: bool
    events: tuple[_Event, ...]


def _validate(state, tensors):
    request = state.request
    if not 0 < state.next_step < request.capability.steps:
        raise ValueError("checkpoint must leave at least one denoising step")
    program = request.capability.program
    if not isinstance(program, Program) or [
        event.step for event in state.events
    ] != list(range(program.start, min(state.next_step, program.stop))):
        raise ValueError("incomplete H3 checkpoint events")
    if tensors.keys() != {"latents", "audio_latents", "prompt_embeds", "edit_rng"}:
        raise ValueError("incomplete H3 checkpoint")
    codec = get_codec(request.capability.model)
    if codec.audio is None:
        raise ValueError("checkpoint requires an audio-capable model")
    audio_shape = (
        codec.audio.channels,
        codec.audio.latent_channels,
        codec.audio.audio_latents(request.capability.model.frames, codec.fps),
    )
    for key, shape in (
        ("latents", request.latent_shape),
        ("audio_latents", audio_shape),
    ):
        tensor = tensors[key]
        if tensor.shape != shape or tensor.dtype != torch.float32:
            raise ValueError(f"invalid H3 {key} layout")
        checked(tensor, tensor)
    embeds, rng = tensors["prompt_embeds"], tensors["edit_rng"]
    if embeds.ndim != 3 or embeds.shape[0] != 1 or not embeds.numel():
        raise ValueError("invalid H3 prompt embeddings")
    checked(embeds, embeds)
    if (
        rng.dtype != torch.uint8
        or rng.ndim != 1
        or bool(rng.numel()) != bool(state.events)
    ):
        raise ValueError("invalid H3 edit generator state")


@dataclass
class _Checkpoint:
    request: Request
    path: Path
    next_step: int
    state: _State | None = None
    tensors: dict = field(default_factory=dict)

    @property
    def paused(self):
        return self.state is None

    def prepare(self, pipe, weights):
        if not isinstance(pipe, MiniMaxH3ModularPipeline):
            raise TypeError("checkpoint requires a native MiniMax-H3 pipeline")
        # Diffusers copies the blocks, so changes stay local even if a step raises.
        self.blocks = pipe.blocks.sub_blocks
        self.audio = "decode.audio" in self.blocks
        if self.state is not None and self.audio != self.state.audio:
            raise ValueError("checkpoint audio mode differs")
        if (
            type(self.blocks.get("text_encoder")) is not MiniMaxH3TextEncoderStep
            or "decode.video" not in self.blocks
            or "denoise.denoise" not in self.blocks
            or "step_callback" not in self.blocks["denoise.denoise"].sub_blocks
            or getattr(pipe, "_lsp_attention_slots", None)
            or hasattr(pipe, "_lsp_clean_rows")
            or pipe.transformer.is_cache_enabled
        ):
            raise ValueError("checkpoint requires the native uncached H3 t2va workflow")
        for scheduler, shift in ((pipe.scheduler, 12), (pipe.audio_scheduler, 3)):
            if (
                type(scheduler) is not MiniMaxH3Scheduler
                or scheduler.config.stochastic_sampling
                or scheduler.config.euler_update_form != "blend"
                or scheduler.shift != shift
            ):
                raise ValueError(
                    "checkpoint requires both deterministic H3 Euler schedules"
                )
        self.weights = weights
        self.device = pipe._execution_device
        if self.paused:
            self.sdk = _sdk_digest()
            return [], None
        if weights != self.state.weights or self.device.type != self.state.device:
            raise ValueError("checkpoint weights or device differ")
        embeds = self.tensors["prompt_embeds"]
        if (
            embeds.shape[-1] != pipe.transformer.config.text_dim
            or embeds.dtype != pipe.text_encoder.dtype
        ):
            raise ValueError("checkpoint prompt embeddings differ from the model")
        events = [event.model_dump() for event in self.state.events]
        rng = None
        if events:
            rng = torch.Generator(device=self.device)
            if self.tensors["edit_rng"].shape != rng.get_state().shape:
                raise ValueError("invalid H3 edit generator state")
            rng.set_state(self.tensors["edit_rng"])
        return events, rng

    def generate(self, pipe, request, callback, *, audio_latents=False):
        return generate(
            pipe, request, callback, checkpoint=self, audio_latents=audio_latents
        )

    def run(self, pipe, options):
        blocks = self.blocks
        state = PipelineState(options)
        if self.paused:
            del blocks["decode.video"]
            blocks.pop("decode.audio", None)
        else:
            del blocks["text_encoder"]
            embeds = self.tensors["prompt_embeds"]
            state.set("prompt_embeds", embeds.to(self.device))
            state.set("text_token_tags", torch.full((embeds.shape[1],), pipe.text_tag))
            for key in ("latents", "audio_latents"):
                state.set(key, self.tensors[key])
        steps = self.request.capability.steps
        start, stop = (0, self.next_step) if self.paused else (self.next_step, steps)
        for name, block in blocks.items():
            if name != "denoise.denoise":
                pipe, state = block(pipe, state)
                continue
            # Preserve absolute indices for the row timestep plan and SDK intervention windows.
            loop = block.get_block_state(state)
            for scheduler in (pipe.scheduler, pipe.audio_scheduler):
                if len(scheduler.timesteps) != steps:
                    raise ValueError("unexpected H3 schedule length")
                scheduler.set_begin_index(start)
            for i in range(start, stop):
                pipe, loop = block.loop_step(pipe, loop, i=i, t=loop.timesteps[i])
            if (
                pipe.scheduler.step_index != stop
                or pipe.audio_scheduler.step_index != stop
            ):
                raise RuntimeError("incomplete joint H3 denoising")
            block.set_block_state(state, loop)
        if self.paused:
            self.tensors = state.get(["latents", "audio_latents", "prompt_embeds"])
            return None
        return state

    def save(self, events, rng):
        self.tensors["edit_rng"] = (
            rng.get_state() if rng is not None else torch.empty(0, dtype=torch.uint8)
        )
        state = _State(
            schema_id="lsp.h3-t2va/v2",
            request=self.request,
            next_step=self.next_step,
            weights=self.weights,
            sdk=self.sdk,
            torch=version("torch"),
            diffusers=version("diffusers"),
            device=self.device.type,
            audio=self.audio,
            events=tuple(events),
        )
        return _write_checkpoint(self.path, state, self.tensors)


def _write_checkpoint(path: Path, state: _State, tensors: dict) -> str:
    _validate(state, tensors)
    payload = {key: value.detach().cpu().contiguous() for key, value in tensors.items()}
    payload["contract"] = torch.frombuffer(
        bytearray(state.model_dump_json(), "utf8"), dtype=torch.uint8
    )
    data = save(payload)
    return write_private_exclusive(path, data)


def _load_verified(path, *, expected_digest: str, request: Request | None = None):
    data = read_regular_bytes(path)
    if (
        not isinstance(expected_digest, str)
        or hashlib.sha256(data).hexdigest() != expected_digest
    ):
        raise ValueError("untrusted H3 checkpoint")
    tensors = load(data)
    contract = tensors.pop("contract", None)
    if contract is None or contract.dtype != torch.uint8 or contract.ndim != 1:
        raise ValueError("invalid H3 checkpoint contract")
    state = _State.model_validate_json(bytes(contract.tolist()))
    if request is not None and state.request != request:
        raise ValueError("H3 checkpoint belongs to another request")
    if (
        state.sdk != _sdk_digest()
        or state.torch != version("torch")
        or state.diffusers != version("diffusers")
    ):
        raise ValueError("checkpoint requires the same SDK, torch and diffusers")
    _validate(state, tensors)
    return state, tensors


def _apply_latent_edit(original: torch.Tensor, edit, name: str):
    if edit is None:
        return original, 0.0
    if callable(edit):
        updated = edit(original.clone())
    elif isinstance(edit, torch.Tensor):
        updated = edit
    else:
        raise TypeError(f"{name} must be a tensor or callable")
    checked(original, updated)
    detached = updated.detach().clone().contiguous()
    delta = float((detached.float() - original.float()).abs().mean())
    return detached, delta


def _fork_checkpoint(
    path,
    dest,
    *,
    expected_digest: str,
    edit_latents=None,
    edit_audio_latents=None,
) -> tuple[str, float]:
    state, tensors = _load_verified(path, expected_digest=expected_digest)
    dest_path = Path(dest)
    if dest_path.exists() or dest_path.is_symlink():
        raise FileExistsError(dest_path)
    updated_latents, video_delta = _apply_latent_edit(
        tensors["latents"], edit_latents, "edit_latents"
    )
    updated_audio, audio_delta = _apply_latent_edit(
        tensors["audio_latents"], edit_audio_latents, "edit_audio_latents"
    )
    forked = {
        "latents": updated_latents,
        "audio_latents": updated_audio,
        "prompt_embeds": tensors["prompt_embeds"].detach().clone(),
        "edit_rng": tensors["edit_rng"].detach().clone(),
    }
    digest = _write_checkpoint(dest_path, state, forked)
    return digest, video_delta + audio_delta


def fork_checkpoint(
    path,
    dest,
    *,
    expected_digest: str,
    edit_latents=None,
    edit_audio_latents=None,
) -> str:
    """Branch a verified H3 checkpoint into a new file without modifying the original.

    Preserves the frozen contract, prompt embeddings, edit RNG, and both video and
    audio scheduler clocks. Validates shape, float32 dtype, CPU device and finiteness
    on edited tensors, and writes ``dest`` atomically with ``O_EXCL`` mode ``0o600``.
    """
    digest, _ = _fork_checkpoint(
        path,
        dest,
        expected_digest=expected_digest,
        edit_latents=edit_latents,
        edit_audio_latents=edit_audio_latents,
    )
    return digest


def _execute(runtime, checkpoint, capture):
    request = checkpoint.request
    cap = request.capability
    with runtime._lock:
        if runtime._tainted:
            raise RuntimeError("model parameters changed; create a fresh runtime")
        plan = runtime.plan(request, capture=capture)
        caps = capabilities(cap.model, backend="local")
        if (
            not isinstance(runtime.adapter, DiffusersAdapter)
            or "t2va-text-only" not in caps["resume_workflows"]
            or not is_h3(cap.model)
            or not isinstance(cap.program, Program)
            or cap.selections
            or plan["workflow"] != "t2va"
            or plan["pictures"]
        ):
            raise ValueError(
                "checkpoint requires local H3 t2va without conditions or attention"
            )
        result = runtime._execute(request, None, capture, None, checkpoint=checkpoint)
        if not checkpoint.paused:
            from .community import community_only, community_source

            pipe = getattr(runtime.adapter, "pipe", None)
            stamped_source = getattr(pipe, "_lsp_weights_source", None)
            stamped_int8 = getattr(pipe, "_lsp_int8_offload", None)
            if stamped_source is not None:
                weights_source = dict(stamped_source)
            else:
                community = community_only()
                weights_source = (
                    community_source()
                    if community
                    else {"repo": cap.model.id, "revision": cap.model.revision}
                )
            int8_flag = (
                stamped_int8
                if isinstance(stamped_int8, bool)
                else bool(
                    getattr(runtime.adapter, "int8_offload", False) or community_only()
                )
            )
            result.metrics.update(
                execution_plan=plan,
                sdk_source_sha256=checkpoint.state.sdk,
                checkpoint_audio=checkpoint.state.audio,
                resumed_from_step=checkpoint.next_step,
                denoising_steps_run=cap.steps - checkpoint.next_step,
                weights_source=weights_source,
                int8_offload=int8_flag,
            )
        return result


def pause(runtime, request: Request, path, *, after_step: int) -> str:
    """Stop after a zero-based joint step, save before decoding and return the SHA-256."""
    if not isinstance(request, Request):
        raise TypeError("expected a validated Request")
    if (
        type(after_step) is not int
        or not 0 <= after_step < request.capability.steps - 1
    ):
        raise ValueError("checkpoint must leave at least one denoising step")
    path = Path(path)
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    return _execute(runtime, _Checkpoint(request, path, after_step + 1), False)


def resume(runtime, request: Request, path, *, expected_digest: str, capture=False):
    """Continue a verified checkpoint through its selected native decoders."""
    state, tensors = _load_verified(
        path, expected_digest=expected_digest, request=request
    )
    checkpoint = _Checkpoint(request, Path(path), state.next_step, state, tensors)
    result = _execute(runtime, checkpoint, capture)
    result.metrics["checkpoint_sha256"] = expected_digest
    return result
