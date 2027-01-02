"""Attach a local soundtrack to a finished SDK MP4 without re-encoding video."""

import hashlib
import json
import math
import os
import re
import stat
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory, mkstemp

import imageio_ffmpeg

AUDIO_LATENTS_SCHEMA_ID = "lsp.h3-audio/v1"
H3_AUDIO_LATENT_FRAMES = 207
_BLOCKED_DEMUXERS = frozenset({"hls", "applehttp", "concat", "sdp", "tty"})
_BLOCKED_EXTENSIONS = frozenset(
    {
        ".m3u",
        ".m3u8",
        ".ffconcat",
        ".concat",
        ".sdp",
        ".pls",
        ".ans",
        ".art",
        ".asc",
        ".diz",
        ".ice",
        ".nfo",
        ".txt",
        ".vt",
    }
)
_INPUT_DEMUXER_RE = re.compile(r"^Input #0,\s*([^,]+(?:,[^,]+)*),\s*from\b")


def read_regular_bytes(path, *, max_bytes: int | None = None) -> bytes:
    """Read a regular file once without following symlinks."""
    if max_bytes is not None and (type(max_bytes) is not int or max_bytes < 1):
        raise ValueError("max_bytes must be a positive integer")
    target = Path(path)
    if target.is_symlink():
        raise ValueError("expected an existing regular file")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(target, flags)
    except OSError as exc:
        raise ValueError("unable to read regular file") from exc
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("expected an existing regular file")
        with os.fdopen(fd, "rb") as stream:
            fd = -1
            if max_bytes is None:
                return stream.read()
            data = stream.read(max_bytes + 1)
            if len(data) > max_bytes:
                raise ValueError(f"file exceeds maximum size of {max_bytes} bytes")
            return data
    finally:
        if fd >= 0:
            os.close(fd)


def write_private_exclusive(path, data: bytes) -> str:
    """Atomically write mode-0600 bytes without overwriting or following symlinks."""
    dest = Path(path)
    tmp_fd, tmp_name = mkstemp(prefix=".lsp-tmp-", dir=dest.parent)
    tmp_path = Path(tmp_name)
    try:
        os.fchmod(tmp_fd, 0o600)
        with os.fdopen(tmp_fd, "wb") as stream:
            tmp_fd = -1
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(tmp_path, dest)
    finally:
        if tmp_fd >= 0:
            os.close(tmp_fd)
        try:
            os.unlink(tmp_path)
        except FileNotFoundError:
            pass
    return hashlib.sha256(data).hexdigest()


def save_audio_latents(
    tensor,
    path,
    *,
    model=None,
    fps: int | None = None,
    sample_rate: int | None = None,
    latent_rate: int | None = None,
    allow_variable_frames: bool = False,
) -> str:
    """Persist validated stereo/multichannel audio latents exclusively without pickle."""
    import torch
    from safetensors.torch import save

    if not isinstance(tensor, torch.Tensor):
        raise TypeError("expected a torch.Tensor for audio latents")
    if type(allow_variable_frames) is not bool:
        raise TypeError("allow_variable_frames must be a boolean")

    if model is not None:
        from .specs import get_codec

        try:
            codec = get_codec(model)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "audio latents require a registered audio-capable model (e.g. MiniMax H3)"
            ) from exc
        if codec.audio is None:
            raise ValueError(
                f"audio latents require an audio-capable model (e.g. MiniMax H3), got {codec.name}"
            )
        audio_spec = codec.audio
        exp_channels = audio_spec.channels
        exp_latent_channels = audio_spec.latent_channels
        exp_frames = (
            None
            if allow_variable_frames
            else audio_spec.audio_latents(model.frames, codec.fps)
        )
        schema_id = audio_spec.schema_id
        resolved_fps = codec.fps if fps is None else fps
        resolved_sr = audio_spec.sample_rate if sample_rate is None else sample_rate
        resolved_lr = audio_spec.latent_rate if latent_rate is None else latent_rate
        model_id = model.id
        revision = model.revision
        frames_str = str(model.frames)
    else:
        exp_channels = 2
        exp_latent_channels = 32
        exp_frames = None
        schema_id = AUDIO_LATENTS_SCHEMA_ID
        resolved_fps = 24 if fps is None else fps
        resolved_sr = 32000 if sample_rate is None else sample_rate
        resolved_lr = 40 if latent_rate is None else latent_rate
        model_id = "MiniMaxAI/MiniMax-H3"
        revision = ""
        frames_str = ""

    if (
        tensor.dtype != torch.float32
        or tensor.ndim != 3
        or tensor.shape[:2] != (exp_channels, exp_latent_channels)
        or tensor.shape[2] <= 0
    ):
        raise ValueError(
            f"expected float32 audio latents of shape ({exp_channels}, {exp_latent_channels}, T) with T > 0"
        )
    if any(
        type(v) is not int or v <= 0 for v in (resolved_fps, resolved_sr, resolved_lr)
    ):
        raise ValueError("fps, sample_rate and latent_rate must be positive integers")
    if exp_frames is not None and tensor.shape[2] != exp_frames:
        raise ValueError(
            f"{codec.name} audio latents require {exp_frames} latent frames"
        )
    cpu = tensor.detach().cpu().contiguous()
    if not torch.isfinite(cpu).all():
        raise ValueError("non-finite audio latents")
    metadata = {
        "schema_id": schema_id,
        "model": model_id,
        "revision": revision,
        "frames": frames_str,
        "fps": str(resolved_fps),
        "sample_rate": str(resolved_sr),
        "latent_rate": str(resolved_lr),
        "channels": str(exp_channels),
        "latent_channels": str(exp_latent_channels),
    }
    data = save({"audio_latents": cpu}, metadata=metadata)
    return write_private_exclusive(path, data)


def load_audio_latents(
    path,
    *,
    expected_digest: str | None = None,
    model=None,
    allow_variable_frames: bool = False,
) -> tuple:
    """Verify and load persisted audio latents without following symlinks."""
    import torch
    from safetensors import SafetensorError
    from safetensors.torch import load

    from .specs import find_registration, get_codec, list_registered_models

    if type(allow_variable_frames) is not bool:
        raise TypeError("allow_variable_frames must be a boolean")

    data = read_regular_bytes(path)
    if expected_digest is not None and (
        not isinstance(expected_digest, str)
        or hashlib.sha256(data).hexdigest() != expected_digest
    ):
        raise ValueError("untrusted audio latents digest")
    try:
        tensors = load(data)
    except SafetensorError as exc:
        raise ValueError("invalid audio latents safetensors") from exc
    if len(data) < 8:
        raise ValueError("invalid audio latents safetensors")
    header_len = int.from_bytes(data[:8], "little")
    if 8 + header_len > len(data):
        raise ValueError("invalid audio latents header")
    try:
        header = json.loads(data[8 : 8 + header_len].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("invalid audio latents header") from exc
    metadata = header.get("__metadata__") if isinstance(header, dict) else None
    schema_id = metadata.get("schema_id") if isinstance(metadata, dict) else None
    if type(schema_id) is not str or not schema_id:
        raise ValueError("unsupported audio latents schema")

    if model is not None:
        try:
            codec = get_codec(model)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "audio latents require a registered audio-capable model (e.g. MiniMax H3)"
            ) from exc
        if codec.audio is None:
            raise ValueError(
                f"audio latents require an audio-capable model (e.g. MiniMax H3), got {codec.name}"
            )
        audio_spec = codec.audio
        if schema_id != audio_spec.schema_id:
            raise ValueError("unsupported audio latents schema")
        allowed_shapes = {(audio_spec.channels, audio_spec.latent_channels)}
        exp_frames = (
            None
            if allow_variable_frames
            else audio_spec.audio_latents(model.frames, codec.fps)
        )
    else:
        meta_id = metadata.get("model")
        meta_rev = metadata.get("revision")
        resolved_reg = (
            find_registration(meta_id, meta_rev)
            if isinstance(meta_id, str)
            and isinstance(meta_rev, str)
            and meta_id
            and meta_rev
            else None
        )
        if resolved_reg is not None:
            if (
                resolved_reg.codec.audio is None
                or schema_id != resolved_reg.codec.audio.schema_id
            ):
                raise ValueError("unsupported audio latents schema")
            allowed_shapes = {
                (
                    resolved_reg.codec.audio.channels,
                    resolved_reg.codec.audio.latent_channels,
                )
            }
        else:
            known_schemas: dict[str, set[tuple[int, int]]] = {
                AUDIO_LATENTS_SCHEMA_ID: {(2, 32)}
            }
            for key in list_registered_models():
                reg_audio = get_codec(key).audio
                if reg_audio is not None:
                    known_schemas.setdefault(reg_audio.schema_id, set()).add(
                        (reg_audio.channels, reg_audio.latent_channels)
                    )
            if schema_id not in known_schemas:
                raise ValueError("unsupported audio latents schema")
            allowed_shapes = known_schemas[schema_id]
        exp_frames = None

    if set(tensors.keys()) != {"audio_latents"}:
        raise ValueError("expected audio_latents tensor only")
    tensor = tensors["audio_latents"]
    if (
        tensor.dtype != torch.float32
        or tensor.ndim != 3
        or tuple(tensor.shape[:2]) not in allowed_shapes
        or tensor.shape[2] <= 0
    ):
        raise ValueError("invalid audio latents shape or dtype")
    if model is None and (
        metadata.get("channels") is not None
        or metadata.get("latent_channels") is not None
    ):
        try:
            meta_ch = (
                int(metadata["channels"])
                if metadata.get("channels") is not None
                else tensor.shape[0]
            )
            meta_lch = (
                int(metadata["latent_channels"])
                if metadata.get("latent_channels") is not None
                else tensor.shape[1]
            )
        except (TypeError, ValueError) as exc:
            raise ValueError("invalid audio latents channel metadata") from exc
        if (meta_ch, meta_lch) != tuple(tensor.shape[:2]):
            raise ValueError("invalid audio latents shape or dtype")
    if model is not None:
        if exp_frames is not None and tensor.shape[2] != exp_frames:
            raise ValueError(
                f"{codec.name} audio latents require {exp_frames} latent frames"
            )
        if metadata.get("model") != model.id or metadata.get("revision") not in (
            "",
            model.revision,
        ):
            raise ValueError("audio latents model mismatch")
        if metadata.get("frames") not in (None, "", str(model.frames)):
            raise ValueError("audio latents frame count mismatch")
    if not torch.isfinite(tensor).all():
        raise ValueError("non-finite audio latents")
    return tensor.cpu().contiguous(), dict(metadata)


@dataclass
class _Audio:
    rate: int
    channels: int
    samples: int
    start: float = 0.0


def _reject_playlist_input(path: Path) -> None:
    if path.suffix.lower() in _BLOCKED_EXTENSIONS:
        raise ValueError("playlist or script media inputs are not supported")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        raise ValueError("expected an existing local media file") from exc
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("expected an existing local media file")
        head = os.read(fd, 512)
    finally:
        os.close(fd)
    text = head.lstrip(b"\xef\xbb\xbf \t\r\n").decode("latin-1").lower()
    if text.startswith(("#extm3u", "#ext-x-", "ffconcat", "[playlist]")):
        raise ValueError("playlist or script media inputs are not supported")
    if text.startswith(("v=0\n", "v=0\r\n")) and any(
        tag in text for tag in ("\no=", "\ns=", "\nm=", "\nc=")
    ):
        raise ValueError("playlist or script media inputs are not supported")


def _local(path):
    path = Path(path)
    if (
        str(path).startswith(("//", "\\\\"))
        or (not path.drive and re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", str(path)))
        or not path.is_file()
    ):
        raise ValueError("expected an existing local media file")
    resolved = path.resolve()
    _reject_playlist_input(resolved)
    return resolved


def _ffmpeg(args, data=None, *, loglevel="error", return_stderr=False):
    cmd = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        loglevel,
        "-xerror",
    ]
    run = subprocess.run(cmd + args, input=data, capture_output=True, check=False)
    if run.returncode:
        raise RuntimeError(
            f"FFmpeg failed: {run.stderr.decode(errors='replace').strip()}"
        )
    return (run.stdout, run.stderr) if return_stderr else run.stdout


def _check_demuxer(stderr: bytes) -> None:
    for line in stderr.decode(errors="replace").splitlines():
        match = _INPUT_DEMUXER_RE.match(line.strip())
        if match:
            formats = {part.strip().lower() for part in match.group(1).split(",")}
            blocked = sorted(formats & _BLOCKED_DEMUXERS)
            if blocked:
                raise ValueError(
                    f"playlist or script demuxer not supported: {', '.join(blocked)}"
                )
            return


def _input(path, limit=None):
    options = ["-protocol_whitelist", "file"]
    if limit is not None:
        options += ["-t", f"{limit:.9f}"]
    return [*options, "-i", str(path)]


def _inspect(path, limit=None):
    # imageio-ffmpeg ships ffmpeg without ffprobe. Hash compressed video and decode audio to check it.
    rows, stderr = _ffmpeg(
        _input(path, limit)
        + [
            "-map",
            "0:V:0?",  # Ignore cover art on audio files.
            "-map",
            "0:a:0?",
            "-c:v",
            "copy",
            "-c:a",
            "pcm_s16le",
            "-f",
            "framehash",
            "-hash",
            "sha256",
            "pipe:1",
        ],
        loglevel="info",
        return_stderr=True,
    )
    _check_demuxer(stderr)
    headers = {}
    video, audio = [], None
    for row in rows.decode().splitlines():
        if row.startswith(("#media_type ", "#tb ", "#sample_rate ")):
            field, stream, value = row.split(maxsplit=2)
            headers.setdefault(stream[:-1], {})[field] = value
        elif row and not row.startswith("#"):
            stream, dts, pts, duration, size, digest, *_ = row.split(",")
            meta = headers[stream.strip()]
            tick = Fraction(meta["#tb"])
            timestamp = int(pts) * tick
            if meta["#media_type"] == "video":
                video.append(
                    (timestamp, int(dts) * tick, int(duration) * tick, digest.strip())
                )
                continue
            rate = int(meta["#sample_rate"])
            samples = round(int(duration) * tick * rate)
            if samples <= 0 or int(size) <= 0 or int(size) % (2 * samples):
                raise RuntimeError("invalid decoded audio packet")
            channels = int(size) // (2 * samples)
            if audio is None:
                audio = _Audio(rate, channels, 0, float(timestamp))
            if (rate, channels) != (audio.rate, audio.channels) or abs(
                float(timestamp) - audio.start - audio.samples / rate
            ) > 0.05:
                raise ValueError(
                    "audio format changed or timestamps drifted by over 50 ms"
                )
            audio.samples += samples
    if audio is None and any(h.get("#media_type") == "audio" for h in headers.values()):
        raise ValueError("audio stream contains no decodable samples")
    return video, audio


def _generated(source, rate):
    import torch

    if type(rate) is not int or rate <= 0:
        raise ValueError("generated audio requires a positive integer sample_rate")
    if not isinstance(source, torch.Tensor) or not source.is_floating_point():
        raise TypeError("expected a floating audio tensor or a local media path")
    if source.ndim == 3 and source.shape[0] == 1:
        source = source[0]
    if source.ndim == 1:
        source = source[None]
    if source.ndim != 2 or source.shape[0] not in (1, 2) or not source.shape[1]:
        raise ValueError("expected nonempty mono or stereo channel-first audio")
    pcm = source.detach().to(device="cpu", dtype=torch.float32)
    if not torch.isfinite(pcm).all():
        raise ValueError("non-finite audio samples")
    channels, samples = pcm.shape
    raw = pcm.T.contiguous().numpy().astype("<f4", copy=False).tobytes()
    args = ["-f", "f32le", "-ar", str(rate), "-ac", str(channels), "-i", "pipe:0"]
    return _Audio(rate, channels, samples), args, raw


def _track(path, limit):
    video, track = _inspect(path, limit)
    if track is not None:
        if video:
            track.start -= float(min(video)[0])
        if abs(track.start) > 0.05:
            raise ValueError(f"source audio start differs by {track.start:.6f} seconds")
    return track


def _interval(track, offset, duration):
    # Cut only the audio. A short source must leave the video tail intact.
    start = round((offset - track.start) * track.rate)
    first = max(0, start)
    stop = min(track.samples, start + round(duration * track.rate))
    if stop <= first:
        raise ValueError("no audio overlaps the requested video interval")
    filters = f"atrim=start_sample={first}:end_sample={stop},asetpts=PTS-STARTPTS"
    if start < 0:
        filters += f",adelay={-start}S:all=1"
    expected = (stop - start) / track.rate
    return first, stop, filters, expected


def read_audio(source, *, frames, fps=24):
    """Keep aligned PCM in memory so a captured clip can outlive its source directory."""
    import torch

    path = Path(source)
    path = _local(path / "video.mp4" if path.is_dir() else path)
    duration = frames / fps
    track = _track(path, duration + 1)
    if track is None:
        return None, None
    if track.channels not in (1, 2):
        raise ValueError("source soundtrack must be mono or stereo")
    _, _, filters, expected = _interval(track, 0, duration)
    data = _ffmpeg(
        _input(path, duration + 1)
        + ["-map", "0:a:0", "-af", filters, "-f", "f32le", "pipe:1"]
    )
    if len(data) != round(expected * track.rate) * track.channels * 4:
        raise RuntimeError("source audio changed or decoded incompletely")
    pcm = (
        torch.frombuffer(bytearray(data), dtype=torch.float32)
        .reshape(-1, track.channels)
        .T.contiguous()
    )
    if not torch.isfinite(pcm).all():
        raise ValueError("non-finite source audio")
    return pcm, track.rate


def join_audio(prefix, tail, *, cut, overlap, fps=24, sample_rate=32000):
    """Follow the video join in frame time, keeping silent spans on the same clock."""
    import torch

    if (
        any(type(n) is not int or n < 0 for n in (cut, overlap))
        or not fps > 0
        or type(sample_rate) is not int
        or sample_rate <= 0
    ):
        raise ValueError("invalid audio join clock")
    rate = sample_rate

    def stereo(pair):
        pcm, source_rate = pair
        if pcm is None:
            return torch.empty(2, 0)
        if source_rate != rate:
            _, args, raw = _generated(pcm, source_rate)
            data = _ffmpeg(
                args + ["-ar", str(rate), "-ac", "2", "-f", "f32le", "pipe:1"], raw
            )
            return (
                torch.frombuffer(bytearray(data), dtype=torch.float32).reshape(-1, 2).T
            )
        return pcm.expand(2, -1)

    stop = round(cut * rate / fps)
    first = stereo(prefix)[:, :stop]
    second = stereo(tail)[:, round(overlap * rate / fps) :]
    if not second.numel():
        return (first, rate) if first.numel() else (None, None)
    if first.shape[1] < stop:
        gap = stop - first.shape[1]
        short_tail_limit = round(0.015 * rate)
        if first.shape[1] > 0 and gap < short_tail_limit:
            # Smooth cosine bridge across sub-15 ms H3 slot-rounding tails (e.g. 267 samples on F%3==2)
            # instead of inserting a hard zero-silence click at shot joins.
            t = torch.arange(
                1, gap + 1, dtype=first.dtype, device=first.device
            ) / float(gap + 1)
            weight = 0.5 * (1.0 - torch.cos(math.pi * t))
            end_sample = first[:, -1:]
            next_sample = second[:, :1].to(dtype=first.dtype, device=first.device)
            bridge = end_sample * (1.0 - weight) + next_sample * weight
            first = torch.cat((first, bridge), dim=1)
        else:
            first = torch.nn.functional.pad(first, (0, gap))
    return torch.cat((first, second), dim=1), rate


def mux_audio(
    video: Path,
    source,
    *,
    frames: int,
    fps: float,
    sample_rate: int | None = None,
    offset: float = 0.0,
) -> dict:
    """Mux the first local track or channel-first H3 audio, starting at offset seconds.

    Preserve short soundtracks without cutting video. Align start offsets up to
    50 ms using sample trims or delay, and reject larger offsets or clock drift.
    """
    if (
        type(frames) is not int
        or frames <= 0
        or type(fps) not in (int, float)
        or not math.isfinite(fps)
        or fps <= 0
        or type(offset) not in (int, float)
        or not math.isfinite(offset)
        or offset < 0
    ):
        raise ValueError(
            "expected a positive frame count and fps and a nonnegative offset"
        )
    video = _local(video)
    duration = frames / fps
    is_file = isinstance(source, (str, os.PathLike))
    if is_file:
        if sample_rate is not None:
            raise ValueError("sample_rate applies only to generated audio")
        path = _local(source)
        limit = offset + duration + 1
        track = _track(path, limit)
        if track is None:
            return {"status": "no_audio"}
        args, raw = _input(path, limit), None
    else:
        track, args, raw = _generated(source, sample_rate)

    before, existing = _inspect(video)
    if (
        existing
        or len(before) != frames
        or any(
            abs(float(packet[0]) - index / fps) > 0.001
            for index, packet in enumerate(sorted(before))
        )
    ):
        raise ValueError("expected a silent SDK video with the requested frame clock")
    first, stop, filters, expected = _interval(track, offset, duration)
    with TemporaryDirectory(dir=video.parent) as tmp:
        dest = Path(tmp) / "muxed.mp4"
        _ffmpeg(
            _input(video)
            + args
            + [
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:v",
                "copy",
                "-af",
                filters,
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-movflags",
                "+faststart",
                str(dest),
            ],
            raw,
        )
        after, audio = _inspect(dest)
        if after != before:
            raise RuntimeError("video packets or timestamps changed during mux")
        if audio is None or audio.channels != track.channels or abs(audio.start) > 0.05:
            raise RuntimeError("missing, misaligned or incomplete output audio")
        actual = audio.samples / audio.rate
        # AAC can round the last packet up to a complete 1024-sample frame.
        if abs(actual - expected) > 1024 / audio.rate + 0.001:
            raise RuntimeError(
                "output audio duration differs from the requested interval"
            )
        os.replace(dest, video)
    return {
        "status": "muxed",
        "source": "file" if is_file else "generated",
        "codec": "aac",
        "sample_rate": audio.rate,
        "channels": audio.channels,
        "offset": offset,
        "duration": actual,
        "video_duration": duration,
        "source_start_offset": track.start,
        "source_sample_rate": track.rate,
        "source_sample_span": [first, stop],
        "trimmed": bool(first or stop < track.samples),
        "shortfall": max(0.0, duration - expected),
    }
