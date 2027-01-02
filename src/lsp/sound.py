"""Latent-only sound programming for MiniMax-H3's stereo 40 Hz audio stream.

All edits act on normalized Audio-VAE latents ``[2, 32, T]``, denoising hooks, or
gradients through the frozen Audio-VAE decoder. Waveforms are read only for encoding,
loss evaluation, or read-only diagnostics.
"""

from __future__ import annotations

import inspect
import itertools
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction

import torch
import torch.nn.functional as F

from .contracts import (
    MODELS,
    Model,
)
from .offload import ensure_audio_vae_onloaded
from .ops import checked
from .specs import (
    H3_AUDIO_CODEC,
    H3_CODEC,
    AudioCodecSpec,
    CodecSpec,
    find_registration,
    get_codec,
    model_with_frames,
)

H3_AUDIO_CHANNELS = H3_AUDIO_CODEC.channels
H3_AUDIO_LATENT_CHANNELS = H3_AUDIO_CODEC.latent_channels
H3_AUDIO_LATENT_FRAMES = H3_AUDIO_CODEC.audio_latents(
    H3_CODEC.default_frames, H3_CODEC.fps
)
H3_AUDIO_LATENT_RATE = H3_AUDIO_CODEC.latent_rate
H3_AUDIO_SAMPLE_RATE = H3_AUDIO_CODEC.sample_rate
H3_AUDIO_HOP_SAMPLES = H3_AUDIO_CODEC.hop_samples


def _require_audio_codec(model: Model) -> tuple[CodecSpec, AudioCodecSpec]:
    try:
        codec = get_codec(model)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "audio operations require a registered audio-capable model (e.g. MiniMax H3)"
        ) from exc
    if codec.audio is None:
        raise ValueError(
            f"{codec.name} does not support native audio latents "
            "(requires an audio-capable model such as MiniMax H3)"
        )
    return codec, codec.audio


def _require_int(value, name: str, *, minimum: int | None = None) -> int:
    if type(value) is not int:
        raise ValueError(f"{name} must be an integer")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value


def _require_real(
    value,
    name: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
    strict_min: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite real number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    if minimum is not None and (result <= minimum if strict_min else result < minimum):
        op = ">" if strict_min else ">="
        raise ValueError(f"{name} must be {op} {minimum}")
    if maximum is not None and result > maximum:
        raise ValueError(f"{name} must be <= {maximum}")
    return result


def seconds_to_slot(seconds: float, *, latent_rate: int = H3_AUDIO_LATENT_RATE) -> int:
    """Map clip time in seconds to the nearest 40 Hz audio latent slot."""
    sec = _require_real(seconds, "seconds", minimum=0.0)
    rate = _require_int(latent_rate, "latent_rate", minimum=1)
    return round(sec * rate)


def slot_to_seconds(slot: int, *, latent_rate: int = H3_AUDIO_LATENT_RATE) -> float:
    """Map an audio latent slot index to clip time in seconds."""
    idx = _require_int(slot, "slot", minimum=0)
    rate = _require_int(latent_rate, "latent_rate", minimum=1)
    return idx / rate


def frame_to_slot(
    frame: int,
    *,
    fps: float = 24,
    lead_slots: int = 0,
    latent_rate: int = H3_AUDIO_LATENT_RATE,
) -> int:
    """Map a video frame to its audio latent slot with optional attack lead.

    Matches ``round(frame * latent_rate / fps) - lead_slots``, clamped to ``>= 0``.
    At 24 fps / 40 Hz with ``lead_slots=8``, frames ``[18, 46, 80]`` map to
    slots ``[22, 69, 125]``.
    """
    f = _require_int(frame, "frame", minimum=0)
    rate = _require_int(latent_rate, "latent_rate", minimum=1)
    lead = _require_int(lead_slots, "lead_slots")
    if type(fps) is int:
        if fps <= 0:
            raise ValueError("fps must be > 0")
        raw = round(Fraction(f * rate, fps))
    else:
        fps_f = _require_real(fps, "fps", minimum=0.0, strict_min=True)
        raw = round(f * rate / fps_f)
    return max(0, raw - lead)


def slot_to_frame(
    slot: int,
    *,
    fps: float = 24,
    lead_slots: int = 0,
    latent_rate: int = H3_AUDIO_LATENT_RATE,
) -> int:
    """Map an audio latent slot back to the nearest video frame index."""
    idx = _require_int(slot, "slot", minimum=0)
    rate = _require_int(latent_rate, "latent_rate", minimum=1)
    lead = _require_int(lead_slots, "lead_slots")
    shifted = idx + lead
    if shifted < 0:
        return 0
    if type(fps) is int:
        if fps <= 0:
            raise ValueError("fps must be > 0")
        return round(Fraction(shifted * fps, rate))
    fps_f = _require_real(fps, "fps", minimum=0.0, strict_min=True)
    return round(shifted * fps_f / rate)


def slot_to_sample(slot: int, *, hop_samples: int = H3_AUDIO_HOP_SAMPLES) -> int:
    """Map an audio latent slot index to its starting 32 kHz PCM sample."""
    idx = _require_int(slot, "slot", minimum=0)
    hop = _require_int(hop_samples, "hop_samples", minimum=1)
    return idx * hop


def sample_to_slot(sample: int, *, hop_samples: int = H3_AUDIO_HOP_SAMPLES) -> int:
    """Map a 32 kHz PCM sample index to the containing audio latent slot."""
    pos = _require_int(sample, "sample", minimum=0)
    hop = _require_int(hop_samples, "hop_samples", minimum=1)
    return pos // hop


def frame_span_to_slots(
    start_frame: int,
    stop_frame: int,
    *,
    fps: float = 24,
    lead_slots: int = 0,
    latent_rate: int = H3_AUDIO_LATENT_RATE,
    total: int | None = None,
) -> tuple[int, int]:
    """Convert a half-open video frame interval ``[start_frame, stop_frame)`` to slots."""
    first = _require_int(start_frame, "start_frame", minimum=0)
    last = _require_int(stop_frame, "stop_frame", minimum=1)
    if first >= last:
        raise ValueError("start_frame must be strictly less than stop_frame")
    start = frame_to_slot(
        first, fps=fps, lead_slots=lead_slots, latent_rate=latent_rate
    )
    stop = frame_to_slot(last, fps=fps, lead_slots=lead_slots, latent_rate=latent_rate)
    if stop <= start:
        stop = start + 1
    if total is not None:
        limit = _require_int(total, "total", minimum=1)
        start = min(start, limit)
        stop = min(stop, limit)
        if start >= stop:
            raise ValueError("frame span falls outside audio latent length")
    return start, stop


def _as_audio_grid(
    source: AudioSample | torch.Tensor,
    *,
    channels: int = H3_AUDIO_CHANNELS,
    latent_channels: int = H3_AUDIO_LATENT_CHANNELS,
) -> torch.Tensor:
    tensor = source.grid if isinstance(source, AudioSample) else source
    if not isinstance(tensor, torch.Tensor) or not tensor.is_floating_point():
        raise TypeError("expected an AudioSample or floating-point latent tensor")
    if (
        tensor.ndim != 3
        or tensor.shape[0] != channels
        or tensor.shape[1] != latent_channels
        or tensor.shape[2] < 1
    ):
        raise ValueError(
            f"expected audio latents of shape ({channels}, {latent_channels}, T) with T >= 1"
        )
    cpu = tensor.detach().to(device="cpu", dtype=torch.float32, copy=True).contiguous()
    if not torch.isfinite(cpu).all():
        raise ValueError("non-finite audio latents")
    return cpu


def _module_device_dtype(module: torch.nn.Module) -> tuple[torch.device, torch.dtype]:
    device = getattr(module, "device", None)
    dtype = getattr(module, "dtype", None)
    first = next(module.parameters(), None)
    if device is None:
        device = first.device if first is not None else torch.device("cpu")
    if dtype is None:
        dtype = first.dtype if first is not None else torch.float32
    return torch.device(device), dtype


def _validate_audio_vae(
    audio_vae,
    *,
    require_encode: bool = False,
    require_decode: bool = False,
    audio_spec: AudioCodecSpec = H3_AUDIO_CODEC,
) -> tuple[torch.device, torch.dtype, torch.Tensor, torch.Tensor]:
    if not isinstance(audio_vae, torch.nn.Module):
        raise TypeError("audio_vae must be a torch.nn.Module")
    if require_encode and not callable(getattr(audio_vae, "encode", None)):
        raise TypeError("audio_vae must implement encode")
    if require_decode and not callable(getattr(audio_vae, "decode", None)):
        raise TypeError("audio_vae must implement decode")
    if audio_vae.training or any(p.requires_grad for p in audio_vae.parameters()):
        raise ValueError("audio VAE must be frozen in eval mode")
    config = getattr(audio_vae, "config", None)
    if config is None or not all(
        hasattr(config, attr) for attr in ("latents_mean", "latents_std")
    ):
        raise ValueError("audio VAE config must provide latents_mean and latents_std")
    expected_ch = audio_spec.latent_channels
    expected_sr = audio_spec.sample_rate
    latent_channels = getattr(config, "latent_channels", None)
    if latent_channels is not None and latent_channels != expected_ch:
        raise ValueError(
            f"expected {expected_ch} audio latent channels, got {latent_channels}"
        )
    sampling_rate = getattr(config, "sampling_rate", None)
    if sampling_rate is not None and sampling_rate != expected_sr:
        raise ValueError(f"expected {expected_sr} Hz audio VAE, got {sampling_rate}")
    device, dtype = _module_device_dtype(audio_vae)
    if dtype not in (torch.float32, torch.bfloat16, torch.float16):
        raise ValueError("unsupported audio VAE dtype")
    mean = torch.as_tensor(config.latents_mean, device=device, dtype=torch.float32)
    std = torch.as_tensor(config.latents_std, device=device, dtype=torch.float32)
    if (
        mean.shape != (expected_ch,)
        or std.shape != (expected_ch,)
        or not torch.isfinite(mean).all()
        or not torch.isfinite(std).all()
        or not (std > 0).all()
    ):
        raise ValueError("invalid audio VAE normalization statistics")
    return (
        device,
        dtype,
        mean.view(1, expected_ch, 1),
        std.view(1, expected_ch, 1),
    )


def _accepts_kwarg(fn: Callable, name: str) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return name in params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )


def _encode_posterior_mode(
    audio_vae,
    x: torch.Tensor,
    *,
    audio_spec: AudioCodecSpec = H3_AUDIO_CODEC,
) -> torch.Tensor:
    encoded = (
        audio_vae.encode(x, return_dict=False)
        if _accepts_kwarg(audio_vae.encode, "return_dict")
        else audio_vae.encode(x)
    )
    if hasattr(encoded, "latent_dist"):
        posterior = encoded.latent_dist
    elif isinstance(encoded, tuple) and encoded:
        posterior = encoded[0]
    else:
        posterior = encoded
    raw = posterior.mode() if hasattr(posterior, "mode") else posterior
    if (
        not isinstance(raw, torch.Tensor)
        or not raw.is_floating_point()
        or raw.ndim != 3
        or raw.shape[:2] != (audio_spec.channels, audio_spec.latent_channels)
        or raw.shape[2] < 1
        or not torch.isfinite(raw).all()
    ):
        raise ValueError("audio VAE encode produced invalid stereo latents")
    return raw.float()


def _decode_tensor(audio_vae, z: torch.Tensor) -> torch.Tensor:
    decoded = (
        audio_vae.decode(z, return_dict=False)
        if _accepts_kwarg(audio_vae.decode, "return_dict")
        else audio_vae.decode(z)
    )
    if isinstance(decoded, tuple) and decoded:
        return decoded[0]
    if hasattr(decoded, "sample"):
        return decoded.sample
    return decoded


def _prepare_waveform(
    waveform: torch.Tensor, *, channels: int = H3_AUDIO_CHANNELS
) -> torch.Tensor:
    if not isinstance(waveform, torch.Tensor):
        raise TypeError("waveform must be a torch.Tensor")
    if waveform.dtype != torch.float32:
        raise ValueError("waveform must have dtype float32")
    if (
        waveform.ndim != 2
        or waveform.shape[0] not in (1, channels)
        or waveform.shape[1] < 1
    ):
        raise ValueError(
            f"waveform must be nonempty mono [1, N] or {channels}-channel [{channels}, N]"
        )
    if not torch.isfinite(waveform).all():
        raise ValueError("waveform contains non-finite samples")
    if waveform.shape[0] == 1 and channels > 1:
        return waveform.expand(channels, -1).contiguous()
    return waveform.contiguous()


def _align_waveform_samples(stereo: torch.Tensor, target_samples: int) -> torch.Tensor:
    """Align a stereo float32 waveform to ``target_samples`` via trim or smooth edge-fade."""
    current = int(stereo.shape[1])
    if current == target_samples:
        return stereo
    if current > target_samples:
        return stereo[:, :target_samples].contiguous()
    pad = target_samples - current
    t = torch.arange(1, pad + 1, dtype=torch.float32, device=stereo.device) / float(
        pad + 1
    )
    taper = 0.5 * (1.0 + torch.cos(math.pi * t))
    if current == 1:
        tail = stereo.expand(-1, pad)
    else:
        cycle = torch.cat((stereo.flip(-1), stereo), dim=-1)
        repeats = math.ceil(pad / cycle.shape[-1])
        tail = cycle.repeat(1, repeats)[:, :pad]
    return torch.cat((stereo, tail * taper), dim=1).contiguous()


def _parse_channels(
    channels, *, num_channels: int = H3_AUDIO_CHANNELS
) -> tuple[int, ...]:
    n_ch = _require_int(num_channels, "num_channels", minimum=1)
    if channels is None:
        return tuple(range(n_ch))
    if type(channels) is int:
        if not 0 <= channels < n_ch:
            raise ValueError(f"channel index must be in [0, {n_ch})")
        return (channels,)
    if isinstance(channels, (list, tuple, set)):
        selected = tuple(channels)
        if (
            not selected
            or any(type(c) is not int or not 0 <= c < n_ch for c in selected)
            or len(set(selected)) != len(selected)
        ):
            raise ValueError(f"channels must be unique indices in [0, {n_ch})")
        return tuple(sorted(selected))
    raise TypeError("channels must be None, an int, or a sequence of channel indices")


def _cosine_or_linear_ramp(steps: int, kind: str) -> torch.Tensor:
    t = torch.arange(1, steps + 1, dtype=torch.float32) / float(steps + 1)
    if kind == "linear":
        return t
    if kind == "cosine":
        return 0.5 * (1.0 - torch.cos(math.pi * t))
    raise ValueError(f"unsupported fade kind: {kind!r}")


def fade_envelope(
    length: int,
    *,
    fade_in: int = 0,
    fade_out: int = 0,
    kind: str = "cosine",
) -> torch.Tensor:
    """Build a smooth ``[1, 1, length]`` envelope in ``[0, 1]`` for latent blending."""
    n = _require_int(length, "length", minimum=1)
    n_in = _require_int(fade_in, "fade_in", minimum=0)
    n_out = _require_int(fade_out, "fade_out", minimum=0)
    if kind not in ("cosine", "linear"):
        raise ValueError(f"unsupported fade kind: {kind!r}")
    env = torch.ones(n, dtype=torch.float32)
    if n_in > 0:
        span = min(n_in, n)
        ramp = _cosine_or_linear_ramp(n_in, kind)[:span]
        env[:span] *= ramp
    if n_out > 0:
        span = min(n_out, n)
        ramp = _cosine_or_linear_ramp(n_out, kind)[:span].flip(0)
        env[-span:] *= ramp
    return env.view(1, 1, n)


def audio_release(
    windows,
    *,
    total: int = H3_AUDIO_LATENT_FRAMES,
    ramp: int = 0,
    channels=None,
    num_channels: int = H3_AUDIO_CHANNELS,
) -> torch.Tensor:
    """Build a ``[num_channels, total]`` float32 release map in ``[0, 1]``.

    ``0`` strictly locks unselected spans and channels. Positive values open target
    windows ``(start, stop)`` or ``(start, stop, level)`` with an optional boundary
    taper inside each window so unselected slots remain strictly zero.
    """
    n_total = _require_int(total, "total", minimum=1)
    n_ramp = _require_int(ramp, "ramp", minimum=0)
    n_channels = _require_int(num_channels, "num_channels", minimum=1)
    selected_channels = _parse_channels(channels, num_channels=n_channels)
    release = torch.zeros((n_channels, n_total), dtype=torch.float32)
    for item in windows:
        if not isinstance(item, (tuple, list)) or len(item) not in (2, 3):
            raise ValueError(
                "each window must be (start, stop) or (start, stop, level)"
            )
        start = _require_int(item[0], "window start", minimum=0)
        stop = _require_int(item[1], "window stop", minimum=1)
        if not 0 <= start < stop <= n_total:
            raise ValueError(
                f"window [{start}, {stop}) out of bounds for total={n_total}"
            )
        level = (
            _require_real(item[2], "window level", minimum=0.0, maximum=1.0)
            if len(item) == 3
            else 1.0
        )
        if level == 0.0:
            continue
        length = stop - start
        if n_ramp > 0:
            in_env = torch.ones(length, dtype=torch.float32)
            out_env = torch.ones(length, dtype=torch.float32)
            span = min(n_ramp, length)
            taper = _cosine_or_linear_ramp(n_ramp, "cosine")[:span]
            in_env[:span] = taper
            out_env[-span:] = taper.flip(0)
            window_vals = torch.minimum(in_env, out_env) * level
        else:
            window_vals = torch.full((length,), level, dtype=torch.float32)
        for ch in selected_channels:
            release[ch, start:stop] = torch.maximum(
                release[ch, start:stop], window_vals
            )
    return release


@dataclass(frozen=True)
class AudioSample:
    """Normalized CPU float32 audio latents ``[C_audio, C_lat, T]`` for an audio-capable model."""

    grid: torch.Tensor
    model: Model = MODELS["minimax-h3"]
    sample_rate: int | None = None
    latent_rate: int | None = None

    def __post_init__(self):
        _, audio_spec = _require_audio_codec(self.model)
        sr = audio_spec.sample_rate if self.sample_rate is None else self.sample_rate
        lr = audio_spec.latent_rate if self.latent_rate is None else self.latent_rate
        if type(sr) is not int or sr != audio_spec.sample_rate:
            raise ValueError(f"expected sample_rate={audio_spec.sample_rate}")
        if type(lr) is not int or lr != audio_spec.latent_rate:
            raise ValueError(f"expected latent_rate={audio_spec.latent_rate}")
        object.__setattr__(self, "sample_rate", sr)
        object.__setattr__(self, "latent_rate", lr)
        object.__setattr__(
            self,
            "grid",
            _as_audio_grid(
                self.grid,
                channels=audio_spec.channels,
                latent_channels=audio_spec.latent_channels,
            ),
        )

    @property
    def frames(self) -> int:
        return int(self.grid.shape[2])

    @property
    def slots(self) -> int:
        return int(self.grid.shape[2])

    @property
    def shape(self) -> tuple[int, int, int]:
        return (
            int(self.grid.shape[0]),
            int(self.grid.shape[1]),
            int(self.grid.shape[2]),
        )

    @property
    def duration_s(self) -> float:
        return self.frames / self.latent_rate

    @property
    def num_samples(self) -> int:
        _, audio_spec = _require_audio_codec(self.model)
        return self.frames * audio_spec.hop_samples

    def save(self, path, *, fps: int | None = None) -> str:
        """Persist audio latents via ``lsp.audio.save_audio_latents``."""
        from . import audio as audio_mod

        saver = getattr(audio_mod, "save_audio_latents", None)
        if not callable(saver):
            raise NotImplementedError(
                "lsp.audio.save_audio_latents is not available in this build"
            )
        codec, audio_spec = _require_audio_codec(self.model)
        resolved_fps = codec.fps if fps is None else fps
        expected_slots = audio_spec.audio_latents(self.model.frames, codec.fps)
        save_kwargs = {
            "model": self.model,
            "fps": resolved_fps,
            "sample_rate": self.sample_rate,
            "latent_rate": self.latent_rate,
        }
        if _accepts_kwarg(saver, "allow_variable_frames"):
            save_kwargs["allow_variable_frames"] = self.frames != expected_slots
        elif self.frames != expected_slots:
            save_kwargs["model"] = None
        return saver(self.grid, path, **save_kwargs)

    @classmethod
    def load(
        cls,
        path,
        *,
        expected_digest: str | None = None,
        model: Model | None = None,
        allow_variable_frames: bool = False,
    ) -> AudioSample:
        """Load persisted audio latents via ``lsp.audio.load_audio_latents``."""
        from . import audio as audio_mod

        loader = getattr(audio_mod, "load_audio_latents", None)
        if not callable(loader):
            raise NotImplementedError(
                "lsp.audio.load_audio_latents is not available in this build"
            )
        load_kwargs = {"expected_digest": expected_digest, "model": model}
        if allow_variable_frames and _accepts_kwarg(loader, "allow_variable_frames"):
            load_kwargs["allow_variable_frames"] = True
        tensor, meta = loader(path, **load_kwargs)
        if model is not None:
            expected_model = model
        else:
            expected_model = MODELS["minimax-h3"]
            if isinstance(meta, dict):
                meta_id = meta.get("model")
                meta_rev = meta.get("revision")
                reg = (
                    find_registration(meta_id, meta_rev)
                    if isinstance(meta_id, str)
                    and isinstance(meta_rev, str)
                    and meta_rev
                    else None
                )
                if reg is not None:
                    expected_model = reg.model
                if meta.get("frames"):
                    try:
                        meta_frames = int(meta["frames"])
                    except (TypeError, ValueError) as exc:
                        raise ValueError(
                            "invalid audio latents frames metadata"
                        ) from exc
                    base_codec = get_codec(expected_model)
                    if not base_codec.is_valid_frames(meta_frames):
                        raise ValueError("invalid audio latents frames metadata")
                    expected_model = model_with_frames(
                        expected_model, frames=meta_frames, exact=True
                    )
        _, audio_spec = _require_audio_codec(expected_model)
        sample_rate = audio_spec.sample_rate
        latent_rate = audio_spec.latent_rate
        if isinstance(meta, dict):
            meta_model = meta.get("model")
            if isinstance(meta_model, Model):
                if meta_model != expected_model:
                    raise ValueError("audio latents model mismatch")
            elif (
                isinstance(meta_model, str)
                and meta_model
                and meta_model != expected_model.id
            ):
                raise ValueError("audio latents model mismatch")
            meta_rev = meta.get("revision")
            if (
                isinstance(meta_rev, str)
                and meta_rev
                and meta_rev != expected_model.revision
            ):
                raise ValueError("audio latents revision mismatch")
            if "sample_rate" in meta:
                try:
                    sample_rate = int(meta["sample_rate"])
                except (TypeError, ValueError) as exc:
                    raise ValueError("invalid audio latents sample_rate") from exc
            if "latent_rate" in meta:
                try:
                    latent_rate = int(meta["latent_rate"])
                except (TypeError, ValueError) as exc:
                    raise ValueError("invalid audio latents latent_rate") from exc
        return cls(
            tensor,
            model=expected_model,
            sample_rate=sample_rate,
            latent_rate=latent_rate,
        )

    def guide(self, release, *, seed: int) -> Callable:
        """Build an ``audio_hook(stereo, step, audio_sigma, inputs)`` for ``Runtime.execute``.

        Holds slots where ``release == 0`` or ``audio_sigma > release`` to
        ``torch.lerp(clean, noise, audio_sigma)`` using isolated ``seed`` noise.
        Unselected windows stay locked and condition prefixes stay untouched.
        """
        levels = torch.as_tensor(release)
        channels = self.shape[0]
        if (
            levels.shape != (channels, self.frames)
            or not levels.is_floating_point()
            or not torch.isfinite(levels).all()
            or (levels < 0).any()
            or (levels > 1).any()
            or type(seed) is not int
            or not 0 <= seed < 2**63
        ):
            raise ValueError(
                f"expected a [{channels}, {self.frames}] float release map in [0, 1] and a valid seed"
            )
        threshold_cpu = levels.detach().to(device="cpu", dtype=torch.float32, copy=True)
        noise_cpu = torch.randn(
            self.grid.shape,
            dtype=torch.float32,
            generator=torch.Generator().manual_seed(seed),
        )

        def audio_hook(stereo, step, audio_sigma, inputs):
            sigma = _require_real(audio_sigma, "audio_sigma", minimum=0.0, maximum=1.0)
            checked(stereo, stereo)
            if stereo.shape != self.grid.shape:
                raise ValueError(
                    f"expected audio latents of shape {self.grid.shape}, got {tuple(stereo.shape)}"
                )
            clean = checked(
                stereo, self.grid.to(device=stereo.device, dtype=stereo.dtype)
            )
            threshold = threshold_cpu[:, None, :].to(
                device=stereo.device, dtype=stereo.dtype
            )
            if sigma == 0.0:
                source = clean
            else:
                noise = noise_cpu.to(device=stereo.device, dtype=stereo.dtype)
                source = torch.lerp(clean, noise, sigma)
            hold = (threshold == 0) | (sigma > threshold)
            return checked(stereo, torch.where(hold, source, stereo))

        return audio_hook

    def lock(self, *, seed: int) -> Callable:
        """All-zero release hook for lock-sound, edit-video/motion runs."""
        zeros = torch.zeros((self.shape[0], self.frames), dtype=torch.float32)
        return self.guide(zeros, seed=seed)


def lock_video(sample, *, seed: int, clean: bool = True) -> Callable:
    """Convenience video hook holding video latents fixed for lock-video, edit-sound runs."""
    from .scene import Sample

    if not isinstance(sample, Sample):
        raise TypeError("lock_video requires a video Sample")
    zeros = torch.zeros(sample.grid.shape[2:], dtype=torch.float32)
    return sample.guide(zeros, seed=seed, clean=clean)


_ensure_audio_vae_onloaded = ensure_audio_vae_onloaded


def encode_audio(
    audio_vae,
    waveform: torch.Tensor,
    *,
    sample_rate: int | None = None,
    model: Model = MODELS["minimax-h3"],
    align_to_slots: bool = True,
) -> AudioSample:
    """Encode a mono/stereo float32 waveform through a frozen Audio-VAE.

    When ``align_to_slots=True`` (default), aligns the waveform length cleanly to
    exact audio-hop slots (snapping full-clip waveforms within one hop of
    ``audio_spec.audio_samples(model.frames, codec.fps)`` via trim or smooth edge-fade).
    """
    codec, audio_spec = _require_audio_codec(model)
    resolved_sr = audio_spec.sample_rate if sample_rate is None else sample_rate
    if type(resolved_sr) is not int or resolved_sr != audio_spec.sample_rate:
        raise ValueError(f"encode_audio requires sample_rate={audio_spec.sample_rate}")
    if type(align_to_slots) is not bool:
        raise TypeError("align_to_slots must be a boolean")
    _ensure_audio_vae_onloaded(audio_vae, backward=False)
    device, _dtype, mean, std = _validate_audio_vae(
        audio_vae, require_encode=True, audio_spec=audio_spec
    )
    stereo = _prepare_waveform(waveform, channels=audio_spec.channels)
    hop = audio_spec.hop_samples
    target_slots: int | None = None
    if align_to_slots:
        expected_samples = audio_spec.audio_samples(model.frames, codec.fps)
        n_samples = int(stereo.shape[1])
        if abs(n_samples - expected_samples) <= hop:
            target_samples = expected_samples
        else:
            target_samples = max(1, round(n_samples / hop)) * hop
        stereo = _align_waveform_samples(stereo, target_samples)
        target_slots = target_samples // hop
    batch = stereo.to(device=device, dtype=torch.float32)[:, None, :]
    with torch.no_grad():
        raw = _encode_posterior_mode(audio_vae, batch, audio_spec=audio_spec)
        if target_slots is not None and raw.shape[2] != target_slots:
            raise ValueError(
                f"audio VAE encode produced {raw.shape[2]} slots, expected {target_slots}"
            )
        normalized = (raw - mean) / std
    return AudioSample(
        normalized,
        model=model,
        sample_rate=resolved_sr,
        latent_rate=audio_spec.latent_rate,
    )


def decode_audio(audio_vae, sample: AudioSample) -> tuple[torch.Tensor, int]:
    """Decode normalized audio latents directly through a frozen Audio-VAE."""
    if not isinstance(sample, AudioSample):
        raise TypeError("decode_audio requires an AudioSample")
    _, audio_spec = _require_audio_codec(sample.model)
    _ensure_audio_vae_onloaded(audio_vae, backward=False)
    device, _dtype, mean, std = _validate_audio_vae(
        audio_vae, require_decode=True, audio_spec=audio_spec
    )
    expected_shape = (
        audio_spec.channels,
        1,
        sample.frames * audio_spec.hop_samples,
    )
    with torch.no_grad():
        latents = sample.grid.to(device=device, dtype=torch.float32) * std + mean
        decoded = _decode_tensor(audio_vae, latents)
        if (
            not isinstance(decoded, torch.Tensor)
            or not decoded.is_floating_point()
            or tuple(decoded.shape) != expected_shape
            or not torch.isfinite(decoded).all()
        ):
            raise ValueError(
                f"audio VAE decode must return finite tensor of shape {expected_shape}"
            )
        waveform = (
            decoded[:, 0, :]
            .detach()
            .to(device="cpu", dtype=torch.float32, copy=True)
            .contiguous()
        )
    return waveform, sample.sample_rate


def select_window(
    sample: AudioSample | torch.Tensor, start: int, stop: int
) -> torch.Tensor:
    """Slice ``[C_audio, C_lat, stop - start]`` normalized audio latents."""
    if isinstance(sample, AudioSample):
        grid = _as_audio_grid(
            sample, channels=sample.shape[0], latent_channels=sample.shape[1]
        )
    else:
        grid = _as_audio_grid(sample)
    first = _require_int(start, "start", minimum=0)
    last = _require_int(stop, "stop", minimum=1)
    if not 0 <= first < last <= grid.shape[2]:
        raise ValueError(
            f"slice [{first}, {last}) out of bounds for length {grid.shape[2]}"
        )
    return grid[:, :, first:last].clone().contiguous()


def tile_room_tone(
    sample: AudioSample,
    *,
    start: int,
    stop: int,
    total: int | None = None,
) -> AudioSample:
    """Build a seamless ping-pong room-tone latent bed ``concat(room, reverse(room))``."""
    if not isinstance(sample, AudioSample):
        raise TypeError("tile_room_tone requires an AudioSample")
    target = sample.frames if total is None else _require_int(total, "total", minimum=1)
    room = select_window(sample, start, stop)
    cycle = torch.cat((room, torch.flip(room, dims=(-1,))), dim=-1)
    repeats = math.ceil(target / cycle.shape[-1])
    tiled = cycle.repeat(1, 1, repeats)[:, :, :target].contiguous()
    return AudioSample(
        tiled,
        model=sample.model,
        sample_rate=sample.sample_rate,
        latent_rate=sample.latent_rate,
    )


def retime_audio(
    window: AudioSample | torch.Tensor, *, target_slots: int
) -> torch.Tensor:
    """Temporally interpolate ``[C_audio, C_lat, T]`` audio latents to ``target_slots``."""
    if isinstance(window, AudioSample):
        grid = _as_audio_grid(
            window, channels=window.shape[0], latent_channels=window.shape[1]
        )
    else:
        grid = _as_audio_grid(window)
    target = _require_int(target_slots, "target_slots", minimum=1)
    source_len = grid.shape[2]
    if source_len == target:
        return grid.clone()
    if source_len == 1:
        return grid.expand(grid.shape[0], grid.shape[1], target).clone()
    if target == 1:
        return grid.mean(dim=-1, keepdim=True).contiguous()
    return F.interpolate(
        grid, size=target, mode="linear", align_corners=False
    ).contiguous()


def _validate_protect(
    protect, total: int, *, channels: int = H3_AUDIO_CHANNELS
) -> torch.Tensor | None:
    if protect is None:
        return None
    mask = torch.as_tensor(protect, device="cpu")
    if mask.dtype != torch.bool or mask.shape != (channels, total):
        raise ValueError(
            f"protect must be a boolean tensor of shape ({channels}, {total})"
        )
    return mask.detach().clone()


def insert_audio(
    base: AudioSample,
    donor: AudioSample | torch.Tensor,
    *,
    at_slot: int | None = None,
    at_frame: int | None = None,
    fps: float = 24,
    lead_slots: int = 0,
    donor_start: int = 0,
    length: int | None = None,
    gain: float = 1.0,
    fade_in: int = 2,
    fade_out: int = 4,
    protect=None,
) -> tuple[AudioSample, dict]:
    """Blend a donor audio latent span into ``base`` at a slot or aligned video frame."""
    if not isinstance(base, AudioSample):
        raise TypeError("base must be an AudioSample")
    if (at_slot is None) == (at_frame is None):
        raise ValueError("specify exactly one of at_slot or at_frame")
    channels, latent_channels, total = base.shape
    donor_grid = _as_audio_grid(
        donor, channels=channels, latent_channels=latent_channels
    )
    donor_total = int(donor_grid.shape[2])
    gain_f = _require_real(gain, "gain", minimum=0.0, maximum=1.0)
    d_start = _require_int(donor_start, "donor_start", minimum=0)
    if d_start >= donor_total:
        raise ValueError("donor_start must be < donor length")
    if at_slot is not None:
        target_slot = _require_int(at_slot, "at_slot", minimum=0)
        aligned_frame = slot_to_frame(
            target_slot,
            fps=fps,
            lead_slots=lead_slots,
            latent_rate=base.latent_rate,
        )
    else:
        aligned_frame = _require_int(at_frame, "at_frame", minimum=0)
        target_slot = frame_to_slot(
            aligned_frame,
            fps=fps,
            lead_slots=lead_slots,
            latent_rate=base.latent_rate,
        )
    if target_slot >= total:
        raise ValueError(
            f"target slot {target_slot} is outside base audio length {total}"
        )
    avail_donor = donor_total - d_start
    avail_base = total - target_slot
    if length is None:
        span_len = min(avail_donor, avail_base)
        truncated = avail_donor > avail_base
    else:
        req_len = _require_int(length, "length", minimum=1)
        if req_len > avail_donor:
            raise ValueError("requested length exceeds available donor slots")
        span_len = min(req_len, avail_base)
        truncated = req_len > avail_base
    stop_slot = target_slot + span_len
    protect_mask = _validate_protect(protect, total, channels=channels)

    env = fade_envelope(span_len, fade_in=fade_in, fade_out=fade_out)
    weight = env * gain_f  # [1, 1, span_len]

    out = base.grid.clone()
    base_slice = base.grid[:, :, target_slot:stop_slot]
    donor_slice = donor_grid[:, :, d_start : d_start + span_len]
    blended = torch.lerp(base_slice, donor_slice, weight)

    window_mask = torch.zeros((channels, total), dtype=torch.bool)
    window_mask[:, target_slot:stop_slot] = True
    editable = (
        window_mask & (~protect_mask) if protect_mask is not None else window_mask
    )

    editable_slice = editable[:, None, target_slot:stop_slot]
    out[:, :, target_slot:stop_slot] = torch.where(editable_slice, blended, base_slice)

    diff = out != base.grid
    outside_changed = int(diff[~editable[:, None, :].expand_as(diff)].sum().item())
    protected_changed = (
        int(diff[protect_mask[:, None, :].expand_as(diff)].sum().item())
        if protect_mask is not None
        else 0
    )
    if outside_changed != 0 or protected_changed != 0:
        raise RuntimeError("protected or out-of-window audio latent cells changed")

    changed_slots = int(diff.any(dim=1).sum().item())
    editable_slots = int(editable.sum().item())
    protected_slots = (
        int((window_mask & protect_mask).sum().item())
        if protect_mask is not None
        else 0
    )
    max_abs_delta = float((out - base.grid).abs().max().item())

    result = AudioSample(
        out,
        model=base.model,
        sample_rate=base.sample_rate,
        latent_rate=base.latent_rate,
    )
    report = {
        "start_slot": target_slot,
        "stop_slot": stop_slot,
        "length": span_len,
        "donor_start": d_start,
        "donor_stop": d_start + span_len,
        "at_frame": aligned_frame,
        "fps": fps,
        "lead_slots": lead_slots,
        "gain": gain_f,
        "fade_in": fade_in,
        "fade_out": fade_out,
        "truncated": truncated,
        "editable_slots": editable_slots,
        "protected_slots": protected_slots,
        "changed_slots": changed_slots,
        "outside_changed_cells": outside_changed,
        "protected_changed_cells": protected_changed,
        "untouched_verified": outside_changed == 0 and protected_changed == 0,
        "max_abs_delta": max_abs_delta,
    }
    return result, report


def align_events(
    base: AudioSample,
    donor: AudioSample | torch.Tensor | Sequence[AudioSample | torch.Tensor],
    *,
    frames: Sequence[int],
    gains: Sequence[float] | None = None,
    fps: float = 24,
    lead_slots: int = 8,
    donor_start: int = 0,
    fade_in: int = 2,
    fade_out: int = 4,
    protect=None,
) -> tuple[AudioSample, dict]:
    """Place a donor sound event at multiple video frames, truncating before each next attack."""
    if not isinstance(base, AudioSample):
        raise TypeError("base must be an AudioSample")
    frame_list = list(frames)
    if not frame_list:
        raise ValueError("frames must be a nonempty sequence")
    for f in frame_list:
        _require_int(f, "frame", minimum=0)
    if any(a >= b for a, b in itertools.pairwise(frame_list)):
        raise ValueError("frames must be strictly increasing")

    slots = [
        frame_to_slot(f, fps=fps, lead_slots=lead_slots, latent_rate=base.latent_rate)
        for f in frame_list
    ]
    if any(s >= base.frames for s in slots):
        raise ValueError("aligned event slot exceeds base audio length")
    if any(a >= b for a, b in itertools.pairwise(slots)):
        raise ValueError("aligned event slots must be strictly increasing")

    channels, latent_channels, _ = base.shape
    if isinstance(donor, (list, tuple)):
        if len(donor) != len(frame_list):
            raise ValueError("donor sequence length must match frames")
        donors = [
            _as_audio_grid(d, channels=channels, latent_channels=latent_channels)
            for d in donor
        ]
    else:
        single = _as_audio_grid(
            donor, channels=channels, latent_channels=latent_channels
        )
        donors = [single] * len(frame_list)

    if gains is None:
        gain_list = [1.0] * len(frame_list)
    else:
        gain_list = [_require_real(g, "gain", minimum=0.0, maximum=1.0) for g in gains]
        if len(gain_list) != len(frame_list):
            raise ValueError("gains length must match frames")

    d_start = _require_int(donor_start, "donor_start", minimum=0)
    protect_mask = _validate_protect(protect, base.frames, channels=channels)

    current = base
    event_reports = []
    union_window = torch.zeros((channels, base.frames), dtype=torch.bool)
    for idx, (frame_idx, slot_idx, d_grid, gain_val) in enumerate(
        zip(frame_list, slots, donors, gain_list, strict=True)
    ):
        next_slot = slots[idx + 1] if idx + 1 < len(slots) else base.frames
        avail_donor = int(d_grid.shape[2]) - d_start
        if avail_donor <= 0:
            raise ValueError("donor_start must be < donor length")
        ev_len = min(avail_donor, next_slot - slot_idx)
        current, ev_report = insert_audio(
            current,
            d_grid,
            at_frame=frame_idx,
            fps=fps,
            lead_slots=lead_slots,
            donor_start=d_start,
            length=ev_len,
            gain=gain_val,
            fade_in=fade_in,
            fade_out=fade_out,
            protect=protect_mask,
        )
        union_window[:, slot_idx : slot_idx + ev_len] = True
        event_reports.append(ev_report)

    editable = (
        union_window & (~protect_mask) if protect_mask is not None else union_window
    )
    diff = current.grid != base.grid
    outside_changed = int(diff[~editable[:, None, :].expand_as(diff)].sum().item())
    protected_changed = (
        int(diff[protect_mask[:, None, :].expand_as(diff)].sum().item())
        if protect_mask is not None
        else 0
    )
    if outside_changed != 0 or protected_changed != 0:
        raise RuntimeError("protected or out-of-window audio latent cells changed")

    report = {
        "frames": frame_list,
        "slots": slots,
        "fps": fps,
        "lead_slots": lead_slots,
        "events": event_reports,
        "outside_changed_cells": outside_changed,
        "protected_changed_cells": protected_changed,
        "untouched_verified": outside_changed == 0 and protected_changed == 0,
        "max_abs_delta": float((current.grid - base.grid).abs().max().item()),
    }
    return current, report


def reuse_audio(
    donor: AudioSample,
    *,
    windows,
    strength: float = 1.0,
    ramp: int = 0,
    channels=None,
) -> Callable:
    """Final-step (``audio_sigma == 0``) audio latent transfer hook for ``Runtime.execute``."""
    if not isinstance(donor, AudioSample):
        raise TypeError("reuse_audio requires an AudioSample")
    alpha = _require_real(
        strength, "strength", minimum=0.0, maximum=1.0, strict_min=True
    )
    release = audio_release(
        windows,
        total=donor.frames,
        ramp=ramp,
        channels=channels,
        num_channels=donor.shape[0],
    )
    if not (release > 0).any():
        raise ValueError("reuse_audio requires at least one nonempty window")
    weight_cpu = (release * alpha)[:, None, :].contiguous()

    def audio_hook(stereo, step, audio_sigma, inputs):
        sigma = _require_real(audio_sigma, "audio_sigma", minimum=0.0, maximum=1.0)
        checked(stereo, stereo)
        if stereo.shape != donor.grid.shape:
            raise ValueError(
                f"expected audio latents of shape {donor.grid.shape}, got {tuple(stereo.shape)}"
            )
        if sigma != 0.0:
            return stereo
        src = checked(stereo, donor.grid.to(device=stereo.device, dtype=stereo.dtype))
        w = weight_cpu.to(device=stereo.device, dtype=stereo.dtype)
        return checked(stereo, torch.where(w > 0, torch.lerp(stereo, src, w), stereo))

    return audio_hook


def spectral_loss(
    waveform: torch.Tensor,
    target: torch.Tensor,
    *,
    fft_sizes: Sequence[int] = (256, 512, 1024),
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Differentiable multi-resolution STFT log-magnitude + linear-magnitude loss."""
    if not isinstance(waveform, torch.Tensor) or not isinstance(target, torch.Tensor):
        raise TypeError("waveform and target must be torch.Tensors")
    if not waveform.is_floating_point() or not target.is_floating_point():
        raise ValueError("waveform and target must be floating-point tensors")
    if waveform.shape != target.shape or waveform.ndim not in (1, 2, 3):
        raise ValueError("waveform and target must have identical 1D, 2D, or 3D shape")
    if waveform.shape[-1] < 1:
        raise ValueError("waveform must be nonempty")
    if not torch.isfinite(waveform).all() or not torch.isfinite(target).all():
        raise ValueError("waveform and target must be finite")
    sizes = tuple(fft_sizes)
    if not sizes or any(type(n) is not int or n < 2 for n in sizes):
        raise ValueError("fft_sizes must be a nonempty sequence of integers >= 2")

    w = waveform.float()
    t = target.to(device=waveform.device, dtype=torch.float32)

    scale = 1.0
    if mask is not None:
        m = torch.as_tensor(mask, device=w.device)
        if m.dtype == torch.bool:
            if not m.any():
                raise ValueError("spectral_loss mask is empty")
            m_float = m.to(dtype=torch.float32, copy=True)
        elif m.is_floating_point():
            if not torch.isfinite(m).all() or (m < 0).any() or (m > 1).any():
                raise ValueError("spectral_loss float mask must be finite in [0, 1]")
            if not (m > 0).any():
                raise ValueError("spectral_loss mask is empty")
            m_float = m.to(dtype=torch.float32, copy=True)
        else:
            raise TypeError("spectral_loss mask must be boolean or floating-point")
        try:
            m_broad = torch.broadcast_to(m_float, w.shape)
        except RuntimeError as exc:
            raise ValueError(
                "spectral_loss mask is not broadcastable to waveform"
            ) from exc
        w = w * m_broad
        t = t * m_broad
        scale = float(m_broad.mean().clamp_min(1e-6).item())

    w_2d = w.reshape(-1, w.shape[-1])
    t_2d = t.reshape(-1, t.shape[-1])

    eps_sq = 1e-7
    log_eps = 1e-5
    total_loss = w_2d.new_zeros(())
    for n_fft in sizes:
        hop = max(1, n_fft // 4)
        window = torch.hann_window(n_fft, device=w_2d.device, dtype=torch.float32)
        stft_w = torch.stft(
            w_2d,
            n_fft=n_fft,
            hop_length=hop,
            win_length=n_fft,
            window=window,
            center=True,
            pad_mode="constant",
            return_complex=True,
        )
        stft_t = torch.stft(
            t_2d,
            n_fft=n_fft,
            hop_length=hop,
            win_length=n_fft,
            window=window,
            center=True,
            pad_mode="constant",
            return_complex=True,
        )
        mag_w = torch.sqrt(stft_w.real.square() + stft_w.imag.square() + eps_sq)
        mag_t = torch.sqrt(stft_t.real.square() + stft_t.imag.square() + eps_sq)
        lin = (mag_w - mag_t).abs().mean()
        log = (torch.log(mag_w + log_eps) - torch.log(mag_t + log_eps)).abs().mean()
        total_loss = total_loss + lin + log
    return (total_loss / len(sizes)) / scale


def _resolve_refine_mask(
    mask,
    total: int,
    *,
    channels: int = H3_AUDIO_CHANNELS,
    hop_samples: int = H3_AUDIO_HOP_SAMPLES,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if mask is None:
        return torch.ones((channels, total), dtype=torch.bool), None
    m = torch.as_tensor(mask, device="cpu")
    if m.shape == (total,):
        m = m.unsqueeze(0).expand(channels, total)
    elif m.shape != (channels, total):
        raise ValueError(f"mask must have shape ({channels}, {total}) or ({total},)")
    if m.dtype == torch.bool:
        editable = m.detach().clone()
        wave_mask = editable.repeat_interleave(hop_samples, dim=-1)
    elif m.is_floating_point():
        if not torch.isfinite(m).all() or (m < 0).any() or (m > 1).any():
            raise ValueError("float refinement mask must be finite in [0, 1]")
        editable = (m > 0).detach().clone()
        wave_mask = m.detach().to(torch.float32).repeat_interleave(hop_samples, dim=-1)
    else:
        raise TypeError("mask must be boolean or floating-point")
    if not editable.any():
        raise ValueError("refinement mask is empty")
    return editable, wave_mask


def _evaluate_refine_loss(
    loss_fn: Callable | None,
    wav: torch.Tensor,
    target: torch.Tensor,
    fft_sizes: Sequence[int],
    wave_mask: torch.Tensor | None,
) -> torch.Tensor:
    if loss_fn is None:
        return spectral_loss(wav, target, fft_sizes=fft_sizes, mask=wave_mask)
    try:
        sig = inspect.signature(loss_fn)
        params = list(sig.parameters.values())
        positional = [
            p
            for p in params
            if p.kind
            in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            )
        ]
        has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
        has_mask_kw = "mask" in sig.parameters
    except (TypeError, ValueError):
        positional, has_varargs, has_mask_kw = [], False, False
    if has_mask_kw:
        return loss_fn(wav, target, mask=wave_mask)
    if has_varargs or len(positional) >= 3:
        return loss_fn(wav, target, wave_mask)
    return loss_fn(wav, target)


@torch.inference_mode(False)
def refine_audio(
    audio_vae,
    sample: AudioSample,
    target_waveform: torch.Tensor,
    *,
    mask=None,
    iterations: int = 28,
    lr: float = 0.05,
    max_delta: float = 0.25,
    fft_sizes: Sequence[int] = (256, 512, 1024),
    loss_fn: Callable | None = None,
    align_to_slots: bool = True,
) -> tuple[AudioSample, dict]:
    """Optimize audio latents via Adam through a frozen Audio-VAE decoder.

    Restricts updates strictly to ``mask`` slots, bounds L-infinity change to
    ``max_delta``, and keeps the best candidate strictly on loss improvement.
    When ``align_to_slots=True`` (default), aligns target waveforms whose length
    differs from ``sample.frames * 800`` by at most one 800-sample slot (covering
    the 267-sample dual-clock delta on H3 durations where ``frames % 3 != 0``)
    via trim or smooth edge-fade, while rejecting larger duration mismatches.
    """
    if not isinstance(sample, AudioSample):
        raise TypeError("refine_audio requires an AudioSample")
    if type(align_to_slots) is not bool:
        raise TypeError("align_to_slots must be a boolean")
    _, audio_spec = _require_audio_codec(sample.model)
    _ensure_audio_vae_onloaded(audio_vae, backward=True)
    device, _dtype, mean, std = _validate_audio_vae(
        audio_vae, require_decode=True, audio_spec=audio_spec
    )
    iters = _require_int(iterations, "iterations", minimum=1)
    if iters > 256:
        raise ValueError("iterations must be <= 256")
    lr_f = _require_real(lr, "lr", minimum=0.0, strict_min=True)
    delta_limit = _require_real(max_delta, "max_delta", minimum=0.0, strict_min=True)
    if loss_fn is not None and not callable(loss_fn):
        raise TypeError("loss_fn must be callable")
    target_stereo = _prepare_waveform(target_waveform, channels=audio_spec.channels)
    hop = audio_spec.hop_samples
    expected_samples = sample.frames * hop
    if target_stereo.shape[1] != expected_samples:
        if not align_to_slots or abs(target_stereo.shape[1] - expected_samples) > hop:
            raise ValueError(
                f"target_waveform must have {expected_samples} samples, got {target_stereo.shape[1]}"
            )
        target_stereo = _align_waveform_samples(target_stereo, expected_samples)
    editable_cpu, wave_mask_cpu = _resolve_refine_mask(
        mask,
        sample.frames,
        channels=audio_spec.channels,
        hop_samples=hop,
    )

    expected_decoded = (audio_spec.channels, 1, expected_samples)
    with torch.inference_mode(False), torch.enable_grad():
        base = sample.grid.detach().to(device=device, dtype=torch.float32, copy=True)
        target = target_stereo.detach().to(
            device=device, dtype=torch.float32, copy=True
        )
        mean = mean.detach().to(device=device, dtype=torch.float32, copy=True)
        std = std.detach().to(device=device, dtype=torch.float32, copy=True)
        editable_3d = editable_cpu[:, None, :].to(device=device, copy=True)
        wave_mask = (
            wave_mask_cpu.to(device=device, copy=True)
            if wave_mask_cpu is not None
            else None
        )

        delta = torch.zeros_like(base, requires_grad=True)
        optimizer = torch.optim.Adam([delta], lr=lr_f)
        best_delta = torch.zeros_like(base)
        best_step = 0
        before_loss = best_loss = 0.0
        loss_history: list[float] = []
        steps_run = 0

        for step in range(iters + 1):
            grad_enabled = step < iters
            with torch.set_grad_enabled(grad_enabled):
                if grad_enabled:
                    optimizer.zero_grad(set_to_none=True)
                effective = torch.where(editable_3d, delta, torch.zeros_like(delta))
                z = (base + effective) * std + mean
                decoded = _decode_tensor(audio_vae, z)
                if (
                    not isinstance(decoded, torch.Tensor)
                    or not decoded.is_floating_point()
                    or tuple(decoded.shape) != expected_decoded
                    or not torch.isfinite(decoded).all()
                ):
                    raise ValueError(
                        f"audio VAE decode must return finite tensor of shape {expected_decoded}"
                    )
                wav = decoded[:, 0, :]
                value = _evaluate_refine_loss(
                    loss_fn, wav, target, fft_sizes, wave_mask
                )
                if (
                    not isinstance(value, torch.Tensor)
                    or value.ndim != 0
                    or not value.is_floating_point()
                    or not torch.isfinite(value)
                    or (grad_enabled and not value.requires_grad)
                ):
                    raise ValueError(
                        "audio refinement loss must be a finite differentiable scalar"
                    )
                score = float(value.detach().item())
                loss_history.append(score)
                if step == 0:
                    before_loss = best_loss = score
                elif score < best_loss:
                    best_loss = score
                    best_delta = effective.detach().clone()
                    best_step = step
                steps_run = step
                if not grad_enabled or score == 0.0:
                    break
                value.backward()
                if delta.grad is None or not torch.isfinite(delta.grad).all():
                    raise ValueError("missing or non-finite audio latent gradient")
                delta.grad.masked_fill_(~editable_3d, 0.0)
                optimizer.step()
                with torch.no_grad():
                    delta.clamp_(-delta_limit, delta_limit)
                    delta.masked_fill_(~editable_3d, 0.0)

        applied = best_loss < before_loss
        if applied:
            final_grid = (base + best_delta).detach().cpu()
            outside = ~editable_cpu[:, None, :].expand_as(final_grid)
            outside_changed = int(
                (final_grid[outside] != sample.grid[outside]).sum().item()
            )
            if outside_changed != 0:
                raise RuntimeError("audio refinement modified slots outside mask")
            result = AudioSample(
                final_grid,
                model=sample.model,
                sample_rate=sample.sample_rate,
                latent_rate=sample.latent_rate,
            )
            max_abs = float(best_delta.abs().max().item())
        else:
            outside_changed = 0
            result = sample
            max_abs = 0.0

    report = {
        "before_loss": before_loss,
        "after_loss": best_loss,
        "best_step": best_step,
        "iterations": steps_run,
        "applied": applied,
        "max_abs_delta": max_abs,
        "editable_slots": int(editable_cpu.sum().item()),
        "outside_changed_cells": outside_changed,
        "lr": lr_f,
        "max_delta": delta_limit,
        "loss_history": loss_history,
    }
    return result, report


def inspect_audio(
    waveform: torch.Tensor,
    sample_rate: int = H3_AUDIO_SAMPLE_RATE,
    *,
    windows_s: Sequence[tuple[float, float]] | None = None,
    clip_threshold: float = 0.999,
) -> dict:
    """Read-only diagnostics on a ``[C, N]`` float32 waveform. Returns JSON-safe metrics."""
    if not isinstance(waveform, torch.Tensor) or not waveform.is_floating_point():
        raise TypeError("waveform must be a floating-point torch.Tensor")
    if waveform.ndim != 2 or waveform.shape[0] < 1 or waveform.shape[1] < 1:
        raise ValueError("waveform must have shape [C, N] with C >= 1 and N >= 1")
    rate = _require_int(sample_rate, "sample_rate", minimum=1)
    clip_thr = _require_real(
        clip_threshold, "clip_threshold", minimum=0.0, maximum=1.0, strict_min=True
    )
    wav = waveform.detach().to(device="cpu", dtype=torch.float32)
    if not torch.isfinite(wav).all():
        raise ValueError("waveform contains non-finite samples")

    channels, samples = int(wav.shape[0]), int(wav.shape[1])
    duration_s = samples / rate
    rms_per_channel = [float(ch.square().mean().sqrt().item()) for ch in wav]
    peak_per_channel = [float(ch.abs().max().item()) for ch in wav]
    clipping_samples = int((wav.abs() >= clip_thr).sum().item())

    if channels == 2:
        left = wav[0] - wav[0].mean()
        right = wav[1] - wav[1].mean()
        denom = float((left.norm() * right.norm()).item())
        if denom == 0.0:
            stereo_correlation: float | None = 0.0
        else:
            stereo_correlation = float(
                (left.dot(right) / denom).clamp(-1.0, 1.0).item()
            )
    else:
        stereo_correlation = None

    def _boundary_jump(idx: int) -> float:
        lo = max(1, idx - 2)
        hi = min(samples, idx + 3)
        if lo >= hi:
            return 0.0
        return float((wav[:, lo:hi] - wav[:, lo - 1 : hi - 1]).abs().max().item())

    window_rms = []
    boundary_clicks = []
    if windows_s is not None:
        for item in windows_s:
            if not isinstance(item, (tuple, list)) or len(item) != 2:
                raise ValueError("each window in windows_s must be (start_s, stop_s)")
            a = _require_real(item[0], "window start_s", minimum=0.0)
            b = _require_real(item[1], "window stop_s", minimum=0.0)
            if a >= b or a >= duration_s or b > duration_s + 1e-6:
                raise ValueError(
                    f"window [{a}, {b}) out of bounds for duration {duration_s:.6f}s"
                )
            start_idx = max(0, min(samples - 1, round(a * rate)))
            stop_idx = max(start_idx + 1, min(samples, round(b * rate)))
            seg = wav[:, start_idx:stop_idx]
            seg_len = stop_idx - start_idx
            edge = max(1, min(seg_len, seg_len // 4))
            onset = seg[:, :edge]
            tail = seg[:, -edge:]
            window_rms.append(
                {
                    "start_s": a,
                    "stop_s": b,
                    "start_sample": start_idx,
                    "stop_sample": stop_idx,
                    "rms": float(seg.square().mean().sqrt().item()),
                    "rms_per_channel": [
                        float(ch.square().mean().sqrt().item()) for ch in seg
                    ],
                    "onset_rms": float(onset.square().mean().sqrt().item()),
                    "tail_rms": float(tail.square().mean().sqrt().item()),
                    "peak": float(seg.abs().max().item()),
                }
            )
            start_jump = _boundary_jump(start_idx) if start_idx > 0 else 0.0
            stop_jump = _boundary_jump(stop_idx) if stop_idx < samples else 0.0
            boundary_clicks.append(
                {
                    "start_s": a,
                    "stop_s": b,
                    "start_jump": start_jump,
                    "stop_jump": stop_jump,
                    "max_jump": max(start_jump, stop_jump),
                }
            )

    return {
        "channels": channels,
        "sample_rate": rate,
        "samples": samples,
        "duration_s": duration_s,
        "rms_per_channel": rms_per_channel,
        "peak_per_channel": peak_per_channel,
        "clipping_samples": clipping_samples,
        "stereo_correlation": stereo_correlation,
        "window_rms": window_rms,
        "boundary_clicks": boundary_clicks,
    }


__all__ = [
    "H3_AUDIO_CHANNELS",
    "H3_AUDIO_HOP_SAMPLES",
    "H3_AUDIO_LATENT_CHANNELS",
    "H3_AUDIO_LATENT_FRAMES",
    "H3_AUDIO_LATENT_RATE",
    "H3_AUDIO_SAMPLE_RATE",
    "AudioSample",
    "align_events",
    "audio_release",
    "decode_audio",
    "encode_audio",
    "fade_envelope",
    "frame_span_to_slots",
    "frame_to_slot",
    "insert_audio",
    "inspect_audio",
    "lock_video",
    "refine_audio",
    "retime_audio",
    "reuse_audio",
    "sample_to_slot",
    "seconds_to_slot",
    "select_window",
    "slot_to_frame",
    "slot_to_sample",
    "slot_to_seconds",
    "spectral_loss",
    "tile_room_tone",
]
