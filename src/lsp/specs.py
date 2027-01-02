"""Pure-Python model specifications, plugin protocols, and thread-safe model registry.

This module intentionally has zero runtime imports of heavy optional dependencies
(``torch``, ``numpy``, ``PIL``, ``imageio_ffmpeg``, ``diffusers``, ``transformers``)
so minimal ``import lsp`` stays lightweight and dependency-free.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from fractions import Fraction
from threading import RLock
from typing import TYPE_CHECKING, Any, Literal, Protocol, get_args, runtime_checkable

from .contracts import (
    _H3_PINNED_MODEL,
    _QWEN_PINNED_MODEL,
    _WAN_PINNED_MODEL,
    H3_AUDIO_HOP_SAMPLES,
    H3_AUDIO_LATENT_RATE,
    H3_AUDIO_SAMPLE_RATE,
    H3_FPS,
    H3_MAX_FRAMES,
    H3_MIN_FRAMES,
    MODELS,
    Model,
    ShotProgram,
    h3_audio_latents,
    h3_frames,
    h3_video_latents,
    is_valid_h3_frames,
)

if TYPE_CHECKING:
    import torch

_KEY_RE = re.compile(r"^[a-z][a-z0-9._-]{0,63}$")
_VALID_PIXEL_NORMS = frozenset({"minus_one_to_one", "imagenet", "custom"})
_PRESET_PIXEL_NORMS: dict[
    str, tuple[tuple[float, float, float], tuple[float, float, float]]
] = {
    "minus_one_to_one": ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    "imagenet": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
}
_VALID_VAE_STATS = frozenset({"config_mean_std", "config_scaling_shift", "none"})
_VALID_VELOCITY_DIRECTIONS = frozenset({"data", "noise"})


def _is_pos_int(value: object) -> bool:
    return type(value) is int and value > 0


def _is_nonneg_int(value: object) -> bool:
    return type(value) is int and value >= 0


def _is_finite_real(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _norm_triple(
    value: object, *, label: str, positive: bool = False
) -> tuple[float, float, float]:
    if not isinstance(value, (tuple, list)) or len(value) != 3:
        raise ValueError(f"{label} must be a 3-tuple of finite numbers")
    out: list[float] = []
    for item in value:
        if not _is_finite_real(item):
            raise ValueError(f"{label} values must be finite numbers, got {item!r}")
        fval = float(item)
        if positive and fval <= 0:
            raise ValueError(f"{label} values must be positive, got {item!r}")
        out.append(fval)
    return (out[0], out[1], out[2])


def _h3_frame_end(index: int) -> int:
    """Last pixel frame in each MiniMax-H3 causal window of 1, 4, 4, 4, 4 frames."""
    return 17 * (index // 5) + 4 * (index % 5)


def _h3_audio_latents_fn(video_frames: int, fps: float) -> int:
    if fps != H3_FPS:
        raise ValueError(f"MiniMax H3 requires {H3_FPS} fps, got {fps!r}")
    return h3_audio_latents(video_frames)


@dataclass(frozen=True)
class AudioCodecSpec:
    """Audio latent codec specification for audiovisual generative models."""

    channels: int
    latent_channels: int
    sample_rate: int
    latent_rate: int
    hop_samples: int
    latent_frames_fn: Callable[[int, float], int] | None = None
    schema_id: str = "lsp.audio/v1"

    def __post_init__(self) -> None:
        for name in (
            "channels",
            "latent_channels",
            "sample_rate",
            "latent_rate",
            "hop_samples",
        ):
            val = getattr(self, name)
            if not _is_pos_int(val):
                raise ValueError(f"AudioCodecSpec.{name} must be a positive integer")
        if self.latent_frames_fn is not None and not callable(self.latent_frames_fn):
            raise TypeError("AudioCodecSpec.latent_frames_fn must be callable or None")
        if not isinstance(self.schema_id, str) or not self.schema_id.strip():
            raise ValueError("AudioCodecSpec.schema_id must be a non-empty string")

    def audio_latents(self, video_frames: int, fps: float) -> int:
        """Return audio latent slot count for ``video_frames`` at ``fps``."""
        if not _is_pos_int(video_frames):
            raise ValueError(
                f"video_frames must be a positive integer, got {video_frames!r}"
            )
        if not _is_finite_real(fps) or fps <= 0:
            raise ValueError(f"fps must be a positive finite number, got {fps!r}")
        if self.latent_frames_fn is not None:
            count = self.latent_frames_fn(video_frames, fps)
        elif type(fps) is int:
            count = round(Fraction(video_frames * self.latent_rate, fps))
        else:
            ratio = video_frames * self.latent_rate / float(fps)
            if not math.isfinite(ratio):
                raise ValueError(
                    f"audio latent count overflow for video_frames={video_frames}, fps={fps!r}"
                )
            count = round(ratio)
        if not _is_pos_int(count):
            raise ValueError(f"invalid audio latent frame count: {count!r}")
        return count

    def audio_samples(self, video_frames: int, fps: float) -> int:
        """Return PCM sample count for ``video_frames`` at ``fps``."""
        return self.audio_latents(video_frames, fps) * self.hop_samples


@dataclass(frozen=True)
class PixelNormSpec:
    """RGB pixel normalization specification expected by a model's VAE."""

    kind: Literal["minus_one_to_one", "imagenet", "custom"]
    mean: tuple[float, float, float] | None = None
    std: tuple[float, float, float] | None = None

    def __post_init__(self) -> None:
        if self.kind not in _VALID_PIXEL_NORMS:
            raise ValueError(
                f"PixelNormSpec.kind must be one of {sorted(_VALID_PIXEL_NORMS)}, got {self.kind!r}"
            )
        preset = _PRESET_PIXEL_NORMS.get(self.kind)
        if preset is not None:
            expected_mean, expected_std = preset
            mean = (
                expected_mean
                if self.mean is None
                else _norm_triple(self.mean, label="mean")
            )
            std = (
                expected_std
                if self.std is None
                else _norm_triple(self.std, label="std", positive=True)
            )
            if mean != expected_mean or std != expected_std:
                raise ValueError(
                    f"PixelNormSpec(kind={self.kind!r}) requires mean={expected_mean}, "
                    f"std={expected_std}; use kind='custom' for custom statistics"
                )
        else:
            if self.mean is None or self.std is None:
                raise ValueError("custom PixelNormSpec requires both mean and std")
            mean = _norm_triple(self.mean, label="mean")
            std = _norm_triple(self.std, label="std", positive=True)
        object.__setattr__(self, "mean", mean)
        object.__setattr__(self, "std", std)


MINUS_ONE_TO_ONE_PIXEL_NORM = PixelNormSpec(
    kind="minus_one_to_one",
    mean=(0.5, 0.5, 0.5),
    std=(0.5, 0.5, 0.5),
)
IMAGENET_PIXEL_NORM = PixelNormSpec(
    kind="imagenet",
    mean=(0.485, 0.456, 0.406),
    std=(0.229, 0.224, 0.225),
)


@dataclass(frozen=True)
class CodecSpec:
    """VAE geometry, temporal clock, frame rules, and optional audio codec contract."""

    name: str
    fps: int
    latent_channels: int
    spatial_compression: int
    temporal_compression: int
    patch_size: tuple[int, int, int]
    min_frames: int
    max_frames: int
    default_frames: int
    variable_duration: bool
    supported_resolutions: tuple[tuple[int, int], ...]
    native_resolution: tuple[int, int]
    pixel_norm: PixelNormSpec
    vae_channels_attr: str = "z_dim"
    vae_stats_source: Literal["config_mean_std", "config_scaling_shift", "none"] = (
        "config_mean_std"
    )
    pixel_unshuffle_factor: int = 1
    stem_taps: int = 1
    stem_clip_length: int | None = None
    frame_validator: Callable[[int], bool] | None = None
    frame_snapper: Callable[..., int] | None = None
    video_latents_fn: Callable[[int], int] | None = None
    frame_end_fn: Callable[[int], int] | None = None
    audio: AudioCodecSpec | None = None
    velocity_direction: Literal["data", "noise"] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("CodecSpec.name must be a non-empty string")
        for attr in (
            "fps",
            "latent_channels",
            "spatial_compression",
            "temporal_compression",
            "min_frames",
            "max_frames",
            "default_frames",
            "pixel_unshuffle_factor",
            "stem_taps",
        ):
            if not _is_pos_int(getattr(self, attr)):
                raise ValueError(f"CodecSpec.{attr} must be a positive integer")
        if (
            not isinstance(self.patch_size, tuple)
            or len(self.patch_size) != 3
            or not all(_is_pos_int(p) for p in self.patch_size)
        ):
            raise ValueError("CodecSpec.patch_size must be a 3-tuple of positive ints")
        _, ph, pw = self.patch_size
        if (
            ph % self.pixel_unshuffle_factor != 0
            or pw % self.pixel_unshuffle_factor != 0
        ):
            raise ValueError(
                f"CodecSpec.patch_size spatial dims {(ph, pw)} must be divisible by "
                f"pixel_unshuffle_factor={self.pixel_unshuffle_factor}"
            )
        if not (self.min_frames <= self.default_frames <= self.max_frames):
            raise ValueError(
                "CodecSpec requires min_frames <= default_frames <= max_frames"
            )
        if type(self.variable_duration) is not bool:
            raise TypeError("CodecSpec.variable_duration must be a boolean")
        if not self.variable_duration and not (
            self.min_frames == self.default_frames == self.max_frames
        ):
            raise ValueError(
                "fixed-duration CodecSpec requires min_frames == default_frames == max_frames"
            )
        stride = self.spatial_compression * self.pixel_unshuffle_factor
        if (
            not isinstance(self.supported_resolutions, tuple)
            or not self.supported_resolutions
        ):
            raise ValueError(
                "CodecSpec.supported_resolutions must be a non-empty tuple"
            )
        seen_res: set[tuple[int, int]] = set()
        for res in self.supported_resolutions:
            if (
                not isinstance(res, tuple)
                or len(res) != 2
                or not all(_is_pos_int(d) for d in res)
            ):
                raise ValueError(
                    f"invalid resolution {res!r}; expected (width, height) positive ints"
                )
            w, h = res
            if w % stride != 0 or h % stride != 0:
                raise ValueError(
                    f"resolution {res!r} is not divisible by grid spatial stride {stride}"
                )
            if (w // self.spatial_compression) % pw != 0 or (
                h // self.spatial_compression
            ) % ph != 0:
                raise ValueError(
                    f"resolution {res!r} latent grid "
                    f"({w // self.spatial_compression}, {h // self.spatial_compression}) "
                    f"is not divisible by patch_size spatial dims ({pw}, {ph})"
                )
            if res in seen_res:
                raise ValueError(f"duplicate supported resolution {res!r}")
            seen_res.add(res)
        if self.native_resolution not in seen_res:
            raise ValueError(
                f"native_resolution {self.native_resolution!r} must be in supported_resolutions"
            )
        if not isinstance(self.pixel_norm, PixelNormSpec):
            raise TypeError("CodecSpec.pixel_norm must be a PixelNormSpec")
        if (
            not isinstance(self.vae_channels_attr, str)
            or not self.vae_channels_attr.strip()
        ):
            raise ValueError("CodecSpec.vae_channels_attr must be a non-empty string")
        if self.vae_stats_source not in _VALID_VAE_STATS:
            raise ValueError(
                f"CodecSpec.vae_stats_source must be one of {sorted(_VALID_VAE_STATS)}"
            )
        if self.stem_clip_length is not None and not _is_pos_int(self.stem_clip_length):
            raise ValueError(
                "CodecSpec.stem_clip_length must be a positive integer or None"
            )
        for fn_attr in (
            "frame_validator",
            "frame_snapper",
            "video_latents_fn",
            "frame_end_fn",
        ):
            fn = getattr(self, fn_attr)
            if fn is not None and not callable(fn):
                raise TypeError(f"CodecSpec.{fn_attr} must be callable or None")
        if self.audio is not None and not isinstance(self.audio, AudioCodecSpec):
            raise TypeError("CodecSpec.audio must be an AudioCodecSpec or None")
        if (
            self.velocity_direction is not None
            and self.velocity_direction not in _VALID_VELOCITY_DIRECTIONS
        ):
            raise ValueError(
                "CodecSpec.velocity_direction must be 'data', 'noise', or None"
            )
        if not self.is_valid_frames(self.default_frames):
            raise ValueError(
                f"CodecSpec.default_frames={self.default_frames} failed frame validation"
            )
        t_lat = self.video_latents(self.default_frames)
        windows = self.latent_windows(self.default_frames)
        if len(windows) != t_lat:
            raise ValueError(
                f"CodecSpec {self.name!r} temporal mismatch for "
                f"default_frames={self.default_frames}: "
                f"video_latents={t_lat} != len(latent_windows)={len(windows)}"
            )

    @property
    def grid_channels(self) -> int:
        """Channel count in LSP's packed 5D BCTHW grid."""
        return self.latent_channels * (self.pixel_unshuffle_factor**2)

    @property
    def grid_spatial_stride(self) -> int:
        """Effective pixel-to-grid spatial downsample stride."""
        return self.spatial_compression * self.pixel_unshuffle_factor

    @property
    def grid_patch_size(self) -> tuple[int, int, int]:
        """Transformer patch size in LSP's packed 5D BCTHW grid coordinates."""
        pt, ph, pw = self.patch_size
        return (
            pt,
            ph // self.pixel_unshuffle_factor,
            pw // self.pixel_unshuffle_factor,
        )

    def is_valid_frames(self, frames: int) -> bool:
        """Return True iff ``frames`` is a valid frame count for this codec."""
        if type(frames) is not int:
            return False
        if not (self.min_frames <= frames <= self.max_frames):
            return False
        if self.frame_validator is not None:
            return bool(self.frame_validator(frames))
        if not self.variable_duration:
            return frames == self.default_frames
        if self.temporal_compression > 1:
            return (frames - 1) % self.temporal_compression == 0
        return True

    def snap_frames(
        self,
        *,
        frames: int | None = None,
        seconds: float | None = None,
        exact: bool = False,
    ) -> int:
        """Resolve a valid frame count from ``frames`` or ``seconds``."""
        if type(exact) is not bool:
            raise TypeError("exact must be a boolean")
        if seconds is not None and frames is not None:
            raise ValueError("specify either seconds or frames, not both")
        if seconds is None and frames is None:
            return self.default_frames
        if self.frame_snapper is not None:
            resolved = self.frame_snapper(seconds=seconds, frames=frames, exact=exact)
            if not self.is_valid_frames(resolved):
                raise ValueError(
                    f"{self.name} frame_snapper produced invalid frame count {resolved!r}"
                )
            return resolved
        if frames is not None:
            if type(frames) is not int:
                raise ValueError("frames must be an integer")
            if exact:
                if not self.is_valid_frames(frames):
                    raise ValueError(
                        f"{self.name} frames {frames} is not valid in "
                        f"[{self.min_frames}, {self.max_frames}]"
                    )
                return frames
            if not self.variable_duration:
                if frames == self.default_frames:
                    return frames
                raise ValueError(f"{self.name} does not support variable duration")
            if frames < self.min_frames or frames > self.max_frames:
                raise ValueError(
                    f"{self.name} frames must be in "
                    f"[{self.min_frames}, {self.max_frames}], got {frames}"
                )
            for candidate in range(frames, self.max_frames + 1):
                if self.is_valid_frames(candidate):
                    return candidate
            raise ValueError(
                f"{self.name} frames {frames} cannot snap within "
                f"[{self.min_frames}, {self.max_frames}]"
            )
        if exact:
            raise ValueError("exact=True requires explicit frames, not seconds")
        if not self.variable_duration:
            raise ValueError(f"{self.name} does not support variable duration")
        if not _is_finite_real(seconds) or seconds <= 0:
            raise ValueError(
                f"{self.name} duration must be a positive finite number of seconds, "
                f"got {seconds!r}"
            )
        raw_frames = seconds * self.fps
        if not math.isfinite(raw_frames):
            raise ValueError(
                f"{self.name} duration {seconds!r}s overflows frame count at "
                f"{self.fps} fps"
            )
        target = round(raw_frames)
        if target < self.min_frames or target > self.max_frames:
            raise ValueError(
                f"{self.name} duration {seconds!r}s ({target} frames at {self.fps} fps) "
                f"outside [{self.min_frames}, {self.max_frames}] frames"
            )
        for candidate in range(target, self.max_frames + 1):
            if self.is_valid_frames(candidate):
                return candidate
        for candidate in range(target, self.min_frames - 1, -1):
            if self.is_valid_frames(candidate):
                return candidate
        raise ValueError(
            f"{self.name} duration {seconds!r}s has no valid frame count in "
            f"[{self.min_frames}, {self.max_frames}]"
        )

    def video_latents(self, frames: int) -> int:
        """Return latent temporal frame count for ``frames`` pixel frames."""
        if not self.is_valid_frames(frames):
            raise ValueError(
                f"{self.name} invalid frame count: {frames!r} "
                f"(valid range [{self.min_frames}, {self.max_frames}])"
            )
        if self.video_latents_fn is not None:
            latents = self.video_latents_fn(frames)
        elif frames == 1 or self.temporal_compression == 1:
            latents = frames
        else:
            if (frames - 1) % self.temporal_compression != 0:
                raise ValueError(
                    f"{self.name} frames {frames} incompatible with "
                    f"temporal_compression={self.temporal_compression}"
                )
            latents = (frames - 1) // self.temporal_compression + 1
        if not _is_pos_int(latents):
            raise ValueError(f"invalid video latent frame count: {latents!r}")
        return latents

    def grid_shape(
        self, frames: int, size: tuple[int, int]
    ) -> tuple[int, int, int, int, int]:
        """Return canonical 5D BCTHW grid shape for ``frames`` at pixel ``size=(W, H)``."""
        if (
            not isinstance(size, tuple)
            or len(size) != 2
            or not all(_is_pos_int(d) for d in size)
            or size not in self.supported_resolutions
        ):
            raise ValueError("unsupported model resolution")
        width, height = size
        t_lat = self.video_latents(frames)
        stride = self.grid_spatial_stride
        return (1, self.grid_channels, t_lat, height // stride, width // stride)

    def size_from_grid(self, grid_shape: Sequence[int]) -> tuple[int, int]:
        """Return pixel ``(width, height)`` corresponding to a 5D BCTHW ``grid_shape``."""
        if (
            isinstance(grid_shape, (str, bytes, bytearray, Mapping))
            or not isinstance(grid_shape, Sequence)
            or len(grid_shape) != 5
            or not all(_is_pos_int(d) for d in grid_shape)
        ):
            raise ValueError("expected a 5D BCTHW grid shape of positive integers")
        stride = self.grid_spatial_stride
        return (grid_shape[4] * stride, grid_shape[3] * stride)

    def time_at(self, index: int, latent_frames: int) -> float:
        """Return normalized time in ``[0, 1]`` for latent frame ``index``."""
        if not _is_nonneg_int(index) or not _is_pos_int(latent_frames):
            raise ValueError("expected nonnegative index and positive latent_frames")
        if index >= latent_frames:
            raise ValueError(
                f"latent frame index {index} out of range for {latent_frames} frames"
            )
        if latent_frames <= 1:
            return 0.0
        if self.frame_end_fn is not None:
            end_last = self.frame_end_fn(latent_frames - 1)
            if end_last <= 0:
                return 0.0
            return self.frame_end_fn(index) / end_last
        return index / (latent_frames - 1)

    def latent_windows(self, pixel_frames: int) -> tuple[slice, ...]:
        """Return contiguous pixel-frame slices mapped to each latent frame."""
        if not _is_pos_int(pixel_frames):
            raise ValueError("pixel_frames must be a positive integer")
        if self.frame_end_fn is not None:
            windows: list[slice] = []
            start = 0
            while start < pixel_frames:
                stop = self.frame_end_fn(len(windows)) + 1
                if stop <= start or stop > pixel_frames:
                    raise ValueError(
                        f"{self.name} clip of {pixel_frames} frames ends inside a causal window"
                    )
                windows.append(slice(start, stop))
                start = stop
            return tuple(windows)
        if self.temporal_compression == 1:
            return tuple(slice(i, i + 1) for i in range(pixel_frames))
        if (pixel_frames - 1) % self.temporal_compression != 0:
            raise ValueError(
                f"{self.name} clip of {pixel_frames} frames ends inside a causal window"
            )
        windows = [slice(0, 1)]
        start = 1
        while start < pixel_frames:
            stop = start + self.temporal_compression
            windows.append(slice(start, stop))
            start = stop
        return tuple(windows)


@dataclass(frozen=True)
class StepClock:
    """Normalized denoiser step state shared across step callbacks and adapters."""

    step: int
    total_steps: int
    sigma: float
    next_sigma: float | None = None
    timestep: float | None = None
    audio_sigma: float | None = None

    def __post_init__(self) -> None:
        if not _is_nonneg_int(self.step):
            raise ValueError("StepClock.step must be a nonnegative integer")
        if not _is_nonneg_int(self.total_steps):
            raise ValueError("StepClock.total_steps must be a nonnegative integer")
        if not _is_finite_real(self.sigma):
            raise ValueError("StepClock.sigma must be finite")
        for attr in ("next_sigma", "timestep", "audio_sigma"):
            val = getattr(self, attr)
            if val is not None and not _is_finite_real(val):
                raise ValueError(f"StepClock.{attr} must be finite or None")


@runtime_checkable
class DenoiserHookAdapter(Protocol):
    """Plugin interface bridging model-specific denoiser layouts and schedulers to BCTHW."""

    def validate_scheduler(self, pipe: Any, model: Model) -> None: ...

    def unpack_latents(self, latents: torch.Tensor, request: Any) -> torch.Tensor: ...

    def pack_latents(self, grid: torch.Tensor, request: Any) -> torch.Tensor: ...

    def step_clock(
        self, pipe: Any, step_index: int, timestep: Any, values: dict[str, Any]
    ) -> StepClock: ...

    def on_latent_replaced(self, pipe: Any, step_index: int, delta: float) -> None: ...


@dataclass(frozen=True)
class AttentionCapabilities:
    """Capabilities supported by a model's AttentionAdapter implementation."""

    temporal_self_attention: bool = False
    text_cross_attention: bool = False
    trajectory_attention: bool = False
    spatial_mask_isolation: bool = False
    max_layers: int = 0
    max_history: int = 1
    supports_cfg_passes: bool = False

    def __post_init__(self) -> None:
        for attr in (
            "temporal_self_attention",
            "text_cross_attention",
            "trajectory_attention",
            "spatial_mask_isolation",
            "supports_cfg_passes",
        ):
            if type(getattr(self, attr)) is not bool:
                raise TypeError(f"AttentionCapabilities.{attr} must be a boolean")
        if not _is_nonneg_int(self.max_layers):
            raise ValueError("AttentionCapabilities.max_layers must be nonnegative")
        if not _is_pos_int(self.max_history):
            raise ValueError("AttentionCapabilities.max_history must be positive")


@dataclass(frozen=True)
class PreparedStep:
    """Per-step attention steering state prepared before transformer attention blocks run."""

    step: int
    sigma: float | None = None
    active: bool = True
    passes_per_step: int = 1
    payload: Any = None

    def __post_init__(self) -> None:
        if not _is_nonneg_int(self.step):
            raise ValueError("PreparedStep.step must be a nonnegative integer")
        if self.sigma is not None and not _is_finite_real(self.sigma):
            raise ValueError("PreparedStep.sigma must be finite or None")
        if type(self.active) is not bool:
            raise TypeError("PreparedStep.active must be a boolean")
        if not _is_pos_int(self.passes_per_step):
            raise ValueError("PreparedStep.passes_per_step must be a positive integer")


@runtime_checkable
class AttentionAdapter(Protocol):
    """Plugin interface for model-specific transformer attention steering."""

    @property
    def capabilities(self) -> AttentionCapabilities: ...

    def matches_pipe(self, pipe: Any) -> bool: ...

    def transformer_blocks(self, pipe: Any) -> Sequence[torch.nn.Module]: ...

    def prepare_step(
        self,
        pipe: Any,
        step: int,
        timestep: Any,
        hidden_states: torch.Tensor,
    ) -> PreparedStep: ...

    def install(
        self,
        pipe: Any,
        *,
        layers: Sequence[int],
        start: int,
        stop: int,
        **options: Any,
    ) -> AbstractContextManager[list[Any]]: ...


@dataclass(frozen=True)
class ModelRegistration:
    """Complete dynamic registration record binding a pinned Model to its plugin interfaces."""

    key: str
    model: Model
    codec: CodecSpec
    adapter_factory: Callable[..., Any]
    denoiser: DenoiserHookAdapter | None = None
    attention: AttentionAdapter | None = None
    denoiser_factory: Callable[[], DenoiserHookAdapter] | None = None
    attention_factory: Callable[[], AttentionAdapter] | None = None
    capabilities_fn: Callable[..., dict[str, Any]] | None = None
    offload_block_attr: str | None = None
    offload_phases: tuple[str, ...] = ("text_encoder", "dit", "video_vae")
    generator_name: str = ""
    distilled: bool = False
    min_acceptance_steps: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not _KEY_RE.fullmatch(self.key):
            raise ValueError(
                f"invalid model registration key {self.key!r}; expected lowercase slug"
            )
        if not isinstance(self.model, Model):
            raise TypeError("ModelRegistration.model must be a Model instance")
        validated_model = Model.model_validate(self.model.model_dump())
        for attr in ("id", "revision", "adapter", "layout", "scheduler"):
            val = getattr(validated_model, attr)
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f"Model.{attr} must be a non-empty string")
        object.__setattr__(self, "model", validated_model)
        if not isinstance(self.codec, CodecSpec):
            raise TypeError("ModelRegistration.codec must be a CodecSpec")
        if validated_model.frames != self.codec.default_frames:
            raise ValueError(
                f"model.frames={validated_model.frames} must equal "
                f"codec.default_frames={self.codec.default_frames} "
                f"for codec {self.codec.name!r}"
            )
        if not self.codec.is_valid_frames(validated_model.frames):
            raise ValueError(
                f"model.frames={validated_model.frames} is not valid for codec {self.codec.name!r}"
            )
        if not callable(self.adapter_factory):
            raise TypeError("ModelRegistration.adapter_factory must be callable")
        if self.denoiser is not None and self.denoiser_factory is not None:
            raise ValueError("specify either denoiser or denoiser_factory, not both")
        if self.attention is not None and self.attention_factory is not None:
            raise ValueError("specify either attention or attention_factory, not both")
        if self.denoiser is not None and not isinstance(
            self.denoiser, DenoiserHookAdapter
        ):
            raise TypeError(
                "ModelRegistration.denoiser must implement DenoiserHookAdapter"
            )
        if self.attention is not None and not isinstance(
            self.attention, AttentionAdapter
        ):
            raise TypeError(
                "ModelRegistration.attention must implement AttentionAdapter"
            )
        if self.denoiser_factory is not None and not callable(self.denoiser_factory):
            raise TypeError(
                "ModelRegistration.denoiser_factory must be callable or None"
            )
        if self.attention_factory is not None and not callable(self.attention_factory):
            raise TypeError(
                "ModelRegistration.attention_factory must be callable or None"
            )
        if self.capabilities_fn is not None and not callable(self.capabilities_fn):
            raise TypeError(
                "ModelRegistration.capabilities_fn must be callable or None"
            )
        if self.offload_block_attr is not None and (
            not isinstance(self.offload_block_attr, str)
            or not self.offload_block_attr.strip()
        ):
            raise ValueError(
                "ModelRegistration.offload_block_attr must be a non-empty string or None"
            )
        if (
            not isinstance(self.offload_phases, tuple)
            or not self.offload_phases
            or not all(isinstance(p, str) and p.strip() for p in self.offload_phases)
            or len(set(self.offload_phases)) != len(self.offload_phases)
        ):
            raise ValueError(
                "ModelRegistration.offload_phases must be a non-empty tuple of unique phase names"
            )
        if not isinstance(self.generator_name, str):
            raise TypeError("ModelRegistration.generator_name must be a string")
        if type(self.distilled) is not bool:
            raise TypeError("ModelRegistration.distilled must be a boolean")
        if self.min_acceptance_steps is None:
            object.__setattr__(
                self, "min_acceptance_steps", 0 if self.distilled else 16
            )
        elif not _is_nonneg_int(self.min_acceptance_steps):
            raise ValueError(
                "ModelRegistration.min_acceptance_steps must be a nonnegative integer"
            )


def _default_diffusers_adapter_factory(model: Model, **options: Any) -> Any:
    from .runtime import DiffusersAdapter

    return DiffusersAdapter(model, **options)


def _h3_adapter_factory(model: Model, **options: Any) -> Any:
    from .adapters.h3 import H3Adapter

    return H3Adapter(model, **options)


def _h3_denoiser_factory() -> DenoiserHookAdapter:
    from .adapters.h3 import H3DenoiserAdapter

    return H3DenoiserAdapter()


def _h3_attention_factory() -> AttentionAdapter:
    from .h3_attention import get_h3_attention_adapter

    return get_h3_attention_adapter()


def _wan_adapter_factory(model: Model, **options: Any) -> Any:
    from .adapters.wan import wan_adapter_factory

    return wan_adapter_factory(model, **options)


def _wan_denoiser_factory() -> DenoiserHookAdapter:
    from .adapters.wan import get_wan_denoiser_adapter

    return get_wan_denoiser_adapter()


def _wan_attention_factory() -> AttentionAdapter:
    from .adapters.wan import get_wan_attention_adapter

    return get_wan_attention_adapter()


def _wan22_capabilities(model: Model, *, backend: str = "local") -> dict[str, Any]:
    local = backend == "local"
    return {
        "keyframes": ["first_frame"],
        "semantic_pictures": False,
        "native_reference_images": 0,
        "calibrated_views": False,
        "resume_workflows": ["t2v-text-only"] if local else [],
        "int8_offload": False,
        "audio": False,
        "audio_hooks": False,
    }


def _qwen_image_adapter_factory(model: Model, **options: Any) -> Any:
    from .adapters.qwen_image import QwenImageAdapter

    return QwenImageAdapter(model, **options)


def _qwen_image_denoiser_factory() -> DenoiserHookAdapter:
    from .adapters.qwen_image import QwenImageDenoiserAdapter

    return QwenImageDenoiserAdapter()


def _h3_capabilities(model: Model, *, backend: str = "local") -> dict[str, Any]:
    local = backend == "local"
    return {
        "source_operations": list(get_args(ShotProgram.model_fields["op"].annotation))
        if local
        else [],
        "keyframes": ["first_frame", "last_frame"],
        "semantic_pictures": local,
        "native_reference_images": 9 if local else 0,
        "calibrated_views": local,
        "resume_workflows": ["t2va-text-only"] if local else [],
        "int8_offload": local,
        "audio": True,
        "audio_hooks": local,
    }


H3_AUDIO_CODEC = AudioCodecSpec(
    channels=2,
    latent_channels=32,
    sample_rate=H3_AUDIO_SAMPLE_RATE,
    latent_rate=H3_AUDIO_LATENT_RATE,
    hop_samples=H3_AUDIO_HOP_SAMPLES,
    latent_frames_fn=_h3_audio_latents_fn,
    schema_id="lsp.h3-audio/v1",
)

H3_CODEC = CodecSpec(
    name="minimax-h3",
    fps=H3_FPS,
    latent_channels=24,
    spatial_compression=16,
    temporal_compression=4,
    patch_size=(1, 2, 2),
    min_frames=H3_MIN_FRAMES,
    max_frames=H3_MAX_FRAMES,
    default_frames=H3_MIN_FRAMES,
    variable_duration=True,
    supported_resolutions=((384, 256), (1344, 768)),
    native_resolution=(1344, 768),
    pixel_norm=IMAGENET_PIXEL_NORM,
    vae_channels_attr="latent_channels",
    vae_stats_source="config_mean_std",
    pixel_unshuffle_factor=1,
    stem_taps=3,
    stem_clip_length=17,
    frame_validator=is_valid_h3_frames,
    frame_snapper=h3_frames,
    video_latents_fn=h3_video_latents,
    frame_end_fn=_h3_frame_end,
    audio=H3_AUDIO_CODEC,
    velocity_direction="data",
)

QWEN_IMAGE_CODEC = CodecSpec(
    name="qwen-image",
    fps=1,
    latent_channels=16,
    spatial_compression=8,
    temporal_compression=1,
    patch_size=(1, 2, 2),
    min_frames=1,
    max_frames=1,
    default_frames=1,
    variable_duration=False,
    supported_resolutions=((384, 256),),
    native_resolution=(384, 256),
    pixel_norm=MINUS_ONE_TO_ONE_PIXEL_NORM,
    vae_channels_attr="z_dim",
    vae_stats_source="config_mean_std",
    pixel_unshuffle_factor=2,
    stem_taps=1,
    stem_clip_length=None,
    audio=None,
    velocity_direction="noise",
)

WAN_CODEC = CodecSpec(
    name="wan",
    fps=8,
    latent_channels=16,
    spatial_compression=8,
    temporal_compression=4,
    patch_size=(1, 2, 2),
    min_frames=17,
    max_frames=17,
    default_frames=17,
    variable_duration=False,
    supported_resolutions=((384, 256),),
    native_resolution=(384, 256),
    pixel_norm=MINUS_ONE_TO_ONE_PIXEL_NORM,
    vae_channels_attr="z_dim",
    vae_stats_source="config_mean_std",
    pixel_unshuffle_factor=1,
    stem_taps=1,
    stem_clip_length=None,
    audio=None,
    velocity_direction=None,
)

WAN22_TI2V_CODEC = CodecSpec(
    name="wan22-ti2v-5b",
    fps=24,
    latent_channels=48,
    spatial_compression=16,
    temporal_compression=4,
    patch_size=(1, 2, 2),
    min_frames=17,
    max_frames=121,
    default_frames=49,
    variable_duration=True,
    supported_resolutions=((384, 256), (832, 480), (1280, 704)),
    native_resolution=(1280, 704),
    pixel_norm=MINUS_ONE_TO_ONE_PIXEL_NORM,
    vae_channels_attr="z_dim",
    vae_stats_source="config_mean_std",
    pixel_unshuffle_factor=1,
    stem_taps=1,
    stem_clip_length=None,
    audio=None,
    velocity_direction="noise",
)

_WAN22_TI2V_PINNED_MODEL = Model(
    id="Wan-AI/Wan2.2-TI2V-5B-Diffusers",
    revision="b8fff7315c768468a5333511427288870b2e9635",
    adapter="wan22-ti2v-5b@0.1.0",
    layout="BCTHW",
    frames=49,
    scheduler="UniPCMultistepScheduler",
    license="Apache-2.0",
)

_LOCK = RLock()
_REGISTRATIONS: dict[str, ModelRegistration] = {}
_DENOISER_CACHE: dict[str, tuple[ModelRegistration, DenoiserHookAdapter]] = {}
_ATTENTION_CACHE: dict[str, tuple[ModelRegistration, AttentionAdapter]] = {}
_BUILTIN_KEYS: frozenset[str] = frozenset(
    {"minimax-h3", "qwen-image", "wan", "wan22-ti2v-5b"}
)


def _matches_registration(model: object, reg: ModelRegistration) -> bool:
    if not isinstance(model, Model):
        return False
    if type(model.frames) is not int:
        return False
    base = reg.model
    if (
        model.id != base.id
        or model.revision != base.revision
        or model.adapter != base.adapter
        or model.layout != base.layout
        or model.scheduler != base.scheduler
        or model.license != base.license
        or model.hook != base.hook
    ):
        return False
    if not reg.codec.variable_duration:
        return model.frames == base.frames and reg.codec.is_valid_frames(model.frames)
    return reg.codec.is_valid_frames(model.frames)


def _resolve_denoiser(reg: ModelRegistration) -> DenoiserHookAdapter | None:
    if reg.denoiser is not None:
        return reg.denoiser
    factory = reg.denoiser_factory
    if factory is None:
        return None
    with _LOCK:
        cached = _DENOISER_CACHE.get(reg.key)
        if cached is not None and cached[0] is reg:
            return cached[1]
    instance = factory()
    if not isinstance(instance, DenoiserHookAdapter):
        raise TypeError(
            f"denoiser_factory for {reg.key!r} must return a DenoiserHookAdapter"
        )
    with _LOCK:
        if _REGISTRATIONS.get(reg.key) is reg:
            existing = _DENOISER_CACHE.get(reg.key)
            if existing is not None and existing[0] is reg:
                return existing[1]
            _DENOISER_CACHE[reg.key] = (reg, instance)
    return instance


def _resolve_attention(reg: ModelRegistration) -> AttentionAdapter | None:
    if reg.attention is not None:
        return reg.attention
    factory = reg.attention_factory
    if factory is None:
        return None
    with _LOCK:
        cached = _ATTENTION_CACHE.get(reg.key)
        if cached is not None and cached[0] is reg:
            return cached[1]
    instance = factory()
    if not isinstance(instance, AttentionAdapter):
        raise TypeError(
            f"attention_factory for {reg.key!r} must return an AttentionAdapter"
        )
    with _LOCK:
        if _REGISTRATIONS.get(reg.key) is reg:
            existing = _ATTENTION_CACHE.get(reg.key)
            if existing is not None and existing[0] is reg:
                return existing[1]
            _ATTENTION_CACHE[reg.key] = (reg, instance)
    return instance


def register_model(
    registration: ModelRegistration, *, replace: bool = False, force: bool = False
) -> None:
    """Register a model plugin dynamically and synchronize ``contracts.MODELS``."""
    if not isinstance(registration, ModelRegistration):
        raise TypeError("expected a ModelRegistration")
    if type(replace) is not bool:
        raise TypeError("replace must be a boolean")
    if type(force) is not bool:
        raise TypeError("force must be a boolean")
    with _LOCK:
        if registration.key in _BUILTIN_KEYS and not force:
            raise ValueError(
                f"cannot modify built-in model {registration.key!r} without force=True"
            )
        if registration.key in _REGISTRATIONS and not replace:
            raise ValueError(f"model {registration.key!r} is already registered")
        identity = (registration.model.id, registration.model.revision)
        for existing_key, existing in _REGISTRATIONS.items():
            if (
                existing_key != registration.key
                and (
                    existing.model.id,
                    existing.model.revision,
                )
                == identity
            ):
                raise ValueError(
                    f"model {identity!r} is already registered under key {existing_key!r}"
                )
        _REGISTRATIONS[registration.key] = registration
        _DENOISER_CACHE.pop(registration.key, None)
        _ATTENTION_CACHE.pop(registration.key, None)
        MODELS[registration.key] = registration.model


def unregister_model(key: str, *, force: bool = False) -> None:
    """Unregister a dynamically registered model (built-ins require ``force=True``)."""
    if not isinstance(key, str):
        raise TypeError("model key must be a string")
    if type(force) is not bool:
        raise TypeError("force must be a boolean")
    with _LOCK:
        if key in _BUILTIN_KEYS and not force:
            raise ValueError(
                f"cannot unregister built-in model {key!r} without force=True"
            )
        if key not in _REGISTRATIONS:
            raise ValueError(f"unknown model {key!r}")
        del _REGISTRATIONS[key]
        _DENOISER_CACHE.pop(key, None)
        _ATTENTION_CACHE.pop(key, None)
        MODELS.pop(key, None)


def get_registration(model_or_key: str | Model) -> ModelRegistration:
    """Look up the pinned ``ModelRegistration`` for a registry key or ``Model``."""
    with _LOCK:
        if isinstance(model_or_key, str):
            reg = _REGISTRATIONS.get(model_or_key)
            if reg is None:
                raise ValueError(f"unknown model {model_or_key!r}")
            return reg
        if isinstance(model_or_key, Model):
            for reg in _REGISTRATIONS.values():
                if _matches_registration(model_or_key, reg):
                    return reg
            raise ValueError("unsupported model, revision, license or adapter")
    raise TypeError("expected a model key string or Model instance")


def find_registration(model_id: str, revision: str) -> ModelRegistration | None:
    """Atomically look up a registered model by pinned ``(model_id, revision)``."""
    if not isinstance(model_id, str) or not isinstance(revision, str):
        raise TypeError("model_id and revision must be strings")
    target = (model_id, revision)
    with _LOCK:
        for reg in _REGISTRATIONS.values():
            if (reg.model.id, reg.model.revision) == target:
                return reg
    return None


def get_model(key: str) -> Model:
    """Return the pinned default ``Model`` contract for ``key``."""
    if not isinstance(key, str):
        raise TypeError("model key must be a string")
    return get_registration(key).model


def get_codec(model_or_key: str | Model) -> CodecSpec:
    """Return the ``CodecSpec`` for a registered model key or ``Model``."""
    return get_registration(model_or_key).codec


def get_denoiser_adapter(model_or_key: str | Model) -> DenoiserHookAdapter | None:
    """Return the ``DenoiserHookAdapter`` (if configured) for a registered model."""
    return _resolve_denoiser(get_registration(model_or_key))


def get_attention_adapter(pipe_or_model: Any) -> AttentionAdapter | None:
    """Return the ``AttentionAdapter`` matching a registered model or live pipeline."""
    if pipe_or_model is None:
        raise TypeError("expected a pipeline, model key, or Model instance")
    if isinstance(pipe_or_model, (str, Model)):
        return _resolve_attention(get_registration(pipe_or_model))
    tagged = getattr(pipe_or_model, "_lsp_model", None)
    if tagged is not None:
        return _resolve_attention(get_registration(tagged))
    with _LOCK:
        registrations = tuple(_REGISTRATIONS.values())
    for reg in registrations:
        try:
            adapter = _resolve_attention(reg)
        except ImportError:
            continue
        if adapter is None:
            continue
        matcher = getattr(adapter, "matches_pipe", None)
        if callable(matcher) and matcher(pipe_or_model):
            return adapter
    return None


def get_adapter_factory(model_or_key: str | Model) -> Callable[..., Any]:
    """Return the adapter factory callable for a registered model."""
    return get_registration(model_or_key).adapter_factory


def is_registered_model(model: object) -> bool:
    """Return True iff ``model`` matches a registered model contract and valid frame count."""
    if not isinstance(model, Model):
        return False
    with _LOCK:
        return any(_matches_registration(model, reg) for reg in _REGISTRATIONS.values())


def list_registered_models() -> tuple[str, ...]:
    """Return the keys of all currently registered models in registration order."""
    with _LOCK:
        return tuple(_REGISTRATIONS.keys())


def model_with_frames(
    key_or_model: str | Model,
    *,
    frames: int | None = None,
    seconds: float | None = None,
    exact: bool = False,
) -> Model:
    """Return a pinned ``Model`` contract resolved to the requested duration."""
    reg = get_registration(key_or_model)
    resolved = reg.codec.snap_frames(frames=frames, seconds=seconds, exact=exact)
    if not reg.codec.is_valid_frames(resolved):
        raise ValueError(
            f"{reg.key} resolved frame count {resolved!r} failed validation"
        )
    return reg.model.model_copy(update={"frames": resolved})


def _register_builtins() -> None:
    register_model(
        ModelRegistration(
            key="minimax-h3",
            model=_H3_PINNED_MODEL,
            codec=H3_CODEC,
            adapter_factory=_h3_adapter_factory,
            denoiser_factory=_h3_denoiser_factory,
            attention_factory=_h3_attention_factory,
            capabilities_fn=_h3_capabilities,
            offload_block_attr="transformer_blocks",
            offload_phases=("text_encoder", "dit", "video_vae", "audio_vae"),
            generator_name="MiniMax H3",
            distilled=False,
            min_acceptance_steps=16,
        ),
        replace=True,
        force=True,
    )
    register_model(
        ModelRegistration(
            key="qwen-image",
            model=_QWEN_PINNED_MODEL,
            codec=QWEN_IMAGE_CODEC,
            adapter_factory=_qwen_image_adapter_factory,
            denoiser_factory=_qwen_image_denoiser_factory,
            offload_block_attr="transformer_blocks",
            offload_phases=("text_encoder", "dit", "video_vae"),
            generator_name="Qwen-Image",
            distilled=False,
            min_acceptance_steps=0,
        ),
        replace=True,
        force=True,
    )
    register_model(
        ModelRegistration(
            key="wan",
            model=_WAN_PINNED_MODEL,
            codec=WAN_CODEC,
            adapter_factory=_wan_adapter_factory,
            denoiser_factory=_wan_denoiser_factory,
            attention_factory=_wan_attention_factory,
            offload_block_attr="blocks",
            offload_phases=("text_encoder", "dit", "video_vae"),
            generator_name="Wan2.1",
            distilled=False,
            min_acceptance_steps=0,
        ),
        replace=True,
        force=True,
    )
    register_model(
        ModelRegistration(
            key="wan22-ti2v-5b",
            model=_WAN22_TI2V_PINNED_MODEL,
            codec=WAN22_TI2V_CODEC,
            adapter_factory=_wan_adapter_factory,
            denoiser_factory=_wan_denoiser_factory,
            attention_factory=_wan_attention_factory,
            capabilities_fn=_wan22_capabilities,
            offload_block_attr="blocks",
            offload_phases=("text_encoder", "dit", "video_vae"),
            generator_name="Wan2.2-TI2V-5B",
            distilled=False,
            min_acceptance_steps=20,
        ),
        replace=True,
        force=True,
    )


_register_builtins()

__all__ = [
    "H3_AUDIO_CODEC",
    "H3_CODEC",
    "IMAGENET_PIXEL_NORM",
    "MINUS_ONE_TO_ONE_PIXEL_NORM",
    "QWEN_IMAGE_CODEC",
    "WAN22_TI2V_CODEC",
    "WAN_CODEC",
    "AttentionAdapter",
    "AttentionCapabilities",
    "AudioCodecSpec",
    "CodecSpec",
    "DenoiserHookAdapter",
    "ModelRegistration",
    "PixelNormSpec",
    "PreparedStep",
    "StepClock",
    "find_registration",
    "get_adapter_factory",
    "get_attention_adapter",
    "get_codec",
    "get_denoiser_adapter",
    "get_model",
    "get_registration",
    "is_registered_model",
    "list_registered_models",
    "model_with_frames",
    "register_model",
    "unregister_model",
]
