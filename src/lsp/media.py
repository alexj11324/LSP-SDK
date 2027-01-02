"""Read-only film media probing, aspect-preserving ingest, HDR mapping, timebase alignment, and multimodal reference accounting.

This module prepares local film media strictly for frozen-model input. It never
mutates source files and never implements pixel-based visual edits.
"""

from __future__ import annotations

import bisect
import hashlib
import math
import os
import re
import stat
import subprocess
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from numbers import Real
from os import PathLike
from pathlib import Path
from typing import Literal

import imageio_ffmpeg
import numpy as np

from .audio import _ffmpeg, _input, _local
from .ops import frame_end

HDR_POLICIES: tuple[str, ...] = (
    "tonemap_hable",
    "tonemap_mobius",
    "tonemap_reinhard",
    "tonemap_clip",
    "linear_bt709",
)
RATE_POLICIES: tuple[str, ...] = ("exact", "conform", "resample")
FIT_MODES: tuple[str, ...] = ("letterbox", "crop")
DOWNMIX_MODES: tuple[str, ...] = ("stereo", "mono")

ReferenceRole = Literal[
    "first_frame",
    "last_frame",
    "temporal_anchor",
    "semantic_picture",
    "calibrated_view",
    "native_reference",
    "reference_video",
    "reference_audio",
]
REFERENCE_ROLES: tuple[str, ...] = (
    "first_frame",
    "last_frame",
    "temporal_anchor",
    "semantic_picture",
    "calibrated_view",
    "native_reference",
    "reference_video",
    "reference_audio",
)

H3_CANVAS_HD: tuple[int, int] = (1344, 768)
H3_CANVAS_SMALL: tuple[int, int] = (384, 256)
H3_AUDIO_SAMPLE_RATE: int = 32000
H3_AUDIO_LATENTS_PER_SECOND: int = 40

_HDR_TRANSFERS = frozenset({"smpte2084", "arib-std-b67", "smpte428"})
_HDR_PRIMARIES = frozenset({"bt2020"})
_HDR_SPACES = frozenset({"bt2020nc", "bt2020c", "ictcp"})
_UNKNOWN_COLOR_TOKENS = frozenset({"", "unknown", "unspecified", "reserved"})
_SAFE_COLOR_RE = re.compile(r"^[A-Za-z0-9#]+$")
_SAFE_COLOR_TOKEN_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_FORBIDDEN_DEMUXERS = frozenset({"hls", "concat", "sdp", "tty", "applehttp"})
_DOVI_FOURCC_RE = re.compile(
    r"\b(?:dvhe|dvh1|dvav|dva1|dav1)(?:\.(\d{2}))?\b", re.IGNORECASE
)
_DOVI_TEXT_RE = re.compile(r"\b(?:dovi|dolby\s+vision)\b", re.IGNORECASE)
_DOVI_PROFILE_RE = re.compile(r"\b(?:dv_)?profile\s*[:=]\s*(\d+)\b", re.IGNORECASE)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

_STANDARD_RATES: tuple[Fraction, ...] = (
    Fraction(24000, 1001),
    Fraction(30000, 1001),
    Fraction(48000, 1001),
    Fraction(60000, 1001),
    Fraction(120000, 1001),
    Fraction(15, 1),
    Fraction(24, 1),
    Fraction(25, 1),
    Fraction(30, 1),
    Fraction(48, 1),
    Fraction(50, 1),
    Fraction(60, 1),
    Fraction(120, 1),
)

_CHANNEL_LAYOUT_COUNTS: dict[str, int] = {
    "mono": 1,
    "1 channels": 1,
    "stereo": 2,
    "downmix": 2,
    "2 channels": 2,
    "2.1": 3,
    "3.0": 3,
    "3.0(back)": 3,
    "4.0": 4,
    "quad": 4,
    "quad(side)": 4,
    "3.1": 4,
    "2.2": 4,
    "5.0": 5,
    "5.0(side)": 5,
    "4.1": 5,
    "5.1": 6,
    "5.1(side)": 6,
    "6.0": 6,
    "6.0(front)": 6,
    "hexagonal": 6,
    "6.1": 7,
    "6.1(back)": 7,
    "6.1(front)": 7,
    "7.0": 7,
    "7.0(front)": 7,
    "7.1": 8,
    "7.1(wide)": 8,
    "7.1(wide-side)": 8,
    "7.1(top)": 8,
    "octagonal": 8,
}

_UNIT_SCALE = {"k": 1_000, "M": 1_000_000}


def _reject_playlist_header(path: Path) -> None:
    """Reject playlist/script headers before spawning FFmpeg to prevent local file inclusion."""
    try:
        with path.open("rb") as handle:
            st = os.fstat(handle.fileno())
            if not stat.S_ISREG(st.st_mode):
                raise ValueError("expected a regular local media file")
            head = handle.read(4096)
    except OSError as exc:
        raise ValueError("expected an existing regular local media file") from exc
    trimmed = head.removeprefix(b"\xef\xbb\xbf").lstrip(b" \t\r\n")
    low = trimmed.lower()
    if low.startswith((b"#extm3u", b"#ext-x-", b"ffconcat", b"[playlist]")):
        raise ValueError(
            "playlist or script media inputs are not supported (refusing local file inclusion)"
        )
    if b"\x00" not in head[:512]:
        lines = [ln.strip().lower() for ln in trimmed.splitlines()[:16] if ln.strip()]
        for line in lines:
            if line.startswith((b"#extm3u", b"#ext-x-", b"ffconcat", b"[playlist]")):
                raise ValueError(
                    "playlist or script media inputs are not supported (refusing local file inclusion)"
                )
            if line.startswith(b"#"):
                continue
            break
        if (
            lines
            and lines[0] == b"v=0"
            and any(ln.startswith((b"o=", b"s=", b"m=", b"c=")) for ln in lines[1:])
        ):
            raise ValueError(
                "playlist or script media inputs are not supported (refusing local file inclusion)"
            )


def _file_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _array_digest(array: np.ndarray) -> str:
    data = np.ascontiguousarray(array)
    digest = hashlib.sha256(f"{data.dtype}:{data.shape}".encode())
    digest.update(data)
    return digest.hexdigest()


def _readonly_pixels(frames: np.ndarray) -> np.ndarray:
    return np.asarray(memoryview(np.ascontiguousarray(frames)).toreadonly())


def _split_top_level(text: str, sep: str = ",") -> list[str]:
    parts: list[str] = []
    current: list[str] = []
    paren = 0
    bracket = 0
    for ch in text:
        if ch == "(":
            paren += 1
        elif ch == ")" and paren > 0:
            paren -= 1
        elif ch == "[":
            bracket += 1
        elif ch == "]" and bracket > 0:
            bracket -= 1
        if ch == sep and paren == 0 and bracket == 0:
            parts.append("".join(current).strip())
            current = []
        else:
            current.append(ch)
    parts.append("".join(current).strip())
    return parts


def _parse_hms(text: str) -> float | None:
    match = re.match(r"^(\d+):(\d{2}):(\d{2}(?:\.\d+)?)$", text.strip())
    if not match:
        return None
    hours, minutes, seconds = match.groups()
    return int(hours) * 3600.0 + int(minutes) * 60.0 + float(seconds)


def _parse_ratio(text: str, *, sep: str = ":") -> Fraction | None:
    parts = text.strip().split(sep)
    if len(parts) != 2:
        return None
    try:
        num, den = int(parts[0]), int(parts[1])
    except ValueError:
        return None
    if num <= 0 or den <= 0:
        return None
    return Fraction(num, den)


def _parse_rate_token(text: str) -> Fraction | None:
    match = re.match(r"^(\d+(?:\.\d+)?)([kM])?$", text.strip())
    if not match:
        return None
    value = Fraction(match.group(1))
    unit = match.group(2)
    if unit:
        value *= _UNIT_SCALE[unit]
    return value if value > 0 else None


def _snap_rate(
    candidate: Fraction | None,
    reference: Fraction | None = None,
) -> Fraction | None:
    if candidate is None:
        return reference
    if reference is not None and abs(float(candidate) - float(reference)) <= 0.015:
        return reference
    for std in _STANDARD_RATES:
        if abs(float(candidate) - float(std)) <= 0.005:
            return std
    return candidate


def _normalize_color_token(token: str | None) -> str:
    if not token:
        return "unknown"
    cleaned = token.strip().lower()
    return "unknown" if cleaned in _UNKNOWN_COLOR_TOKENS else cleaned


def _parse_channel_count(layout: str) -> int | None:
    cleaned = layout.strip().lower()
    if cleaned in _CHANNEL_LAYOUT_COUNTS:
        return _CHANNEL_LAYOUT_COUNTS[cleaned]
    match = re.match(r"^(\d+)\s+channels?$", cleaned)
    if match:
        return int(match.group(1))
    match = re.match(r"^(\d+)\.(\d+)(?:\([^)]*\))?$", cleaned)
    if match:
        return int(match.group(1)) + int(match.group(2))
    return None


@lru_cache(maxsize=1)
def _ffmpeg_filters() -> frozenset[str]:
    exe = imageio_ffmpeg.get_ffmpeg_exe()
    run = subprocess.run(
        [exe, "-nostdin", "-hide_banner", "-filters"],
        capture_output=True,
        text=True,
        check=False,
    )
    if run.returncode != 0:
        raise RuntimeError(f"FFmpeg filter query failed: {run.stderr.strip()}")
    names: set[str] = set()
    for line in run.stdout.splitlines():
        match = re.match(r"^\s*[T.S.C]{2,3}\s+([A-Za-z0-9_]+)\s+", line)
        if match:
            names.add(match.group(1))
    return frozenset(names)


def _run_ffmpeg_info(
    args: Sequence[str], *, allow_error: bool = False
) -> subprocess.CompletedProcess[bytes]:
    exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [exe, "-nostdin", "-hide_banner", "-loglevel", "info", *args]
    run = subprocess.run(cmd, capture_output=True, check=False)
    if not allow_error and run.returncode != 0:
        raise RuntimeError(
            f"FFmpeg failed: {run.stderr.decode(errors='replace').strip()}"
        )
    return run


@dataclass(frozen=True)
class VideoStreamInfo:
    """Probed metadata for the primary video stream (oriented display coordinates)."""

    index: int
    stream_index: int
    codec: str
    width: int
    height: int
    coded_width: int
    coded_height: int
    sar: Fraction
    dar: Fraction
    avg_fps: Fraction
    r_fps: Fraction
    timebase: Fraction
    duration: float
    pix_fmt: str
    color_primaries: str
    color_transfer: str
    color_space: str
    color_range: str
    is_hdr: bool
    rotation: int
    vfr_detected: bool
    start_time: float = 0.0
    has_dolby_vision: bool = False
    dolby_vision_profile: int | None = None

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "stream_index": self.stream_index,
            "codec": self.codec,
            "width": self.width,
            "height": self.height,
            "coded_width": self.coded_width,
            "coded_height": self.coded_height,
            "sar": f"{self.sar.numerator}/{self.sar.denominator}",
            "dar": f"{self.dar.numerator}/{self.dar.denominator}",
            "avg_fps": f"{self.avg_fps.numerator}/{self.avg_fps.denominator}",
            "r_fps": f"{self.r_fps.numerator}/{self.r_fps.denominator}",
            "timebase": f"{self.timebase.numerator}/{self.timebase.denominator}",
            "duration": self.duration,
            "pix_fmt": self.pix_fmt,
            "color_primaries": self.color_primaries,
            "color_transfer": self.color_transfer,
            "color_space": self.color_space,
            "color_range": self.color_range,
            "is_hdr": self.is_hdr,
            "rotation": self.rotation,
            "vfr_detected": self.vfr_detected,
            "start_time": self.start_time,
            "has_dolby_vision": self.has_dolby_vision,
            "dolby_vision_profile": self.dolby_vision_profile,
        }


@dataclass(frozen=True)
class AudioStreamInfo:
    """Probed metadata for a single audio stream."""

    index: int
    stream_index: int
    codec: str
    sample_rate: int
    channels: int
    channel_layout: str
    language: str | None = None
    title: str | None = None
    duration: float | None = None

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "stream_index": self.stream_index,
            "codec": self.codec,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "channel_layout": self.channel_layout,
            "language": self.language,
            "title": self.title,
            "duration": self.duration,
        }


@dataclass(frozen=True)
class SubtitleStreamInfo:
    """Probed metadata for a single subtitle stream."""

    index: int
    stream_index: int
    codec: str
    timebase: Fraction | None
    language: str | None = None
    title: str | None = None

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "stream_index": self.stream_index,
            "codec": self.codec,
            "timebase": (
                f"{self.timebase.numerator}/{self.timebase.denominator}"
                if self.timebase is not None
                else None
            ),
            "language": self.language,
            "title": self.title,
        }


@dataclass(frozen=True)
class MediaProbe:
    """Structured read-only inspection result for a local media file."""

    path: Path
    format_name: str
    duration: float
    start_time: float
    video: VideoStreamInfo | None
    audio_streams: tuple[AudioStreamInfo, ...]
    subtitle_streams: tuple[SubtitleStreamInfo, ...]
    sha256: str | None = None

    def to_dict(self) -> dict:
        return {
            "source_name": self.path.name,
            "format_name": self.format_name,
            "duration": self.duration,
            "start_time": self.start_time,
            "video": self.video.to_dict() if self.video is not None else None,
            "audio_streams": [stream.to_dict() for stream in self.audio_streams],
            "subtitle_streams": [stream.to_dict() for stream in self.subtitle_streams],
            "sha256": self.sha256,
        }


def _parse_pix_fmt_and_color(token: str) -> tuple[str, dict[str, str]]:
    color = {
        "color_range": "unknown",
        "color_space": "unknown",
        "color_primaries": "unknown",
        "color_transfer": "unknown",
    }
    match = re.match(r"^([A-Za-z0-9_]+)(?:\((.*)\))?$", token.strip())
    if not match:
        return token.strip(), color
    pix_fmt = match.group(1)
    detail = match.group(2)
    if not detail:
        return pix_fmt, color
    parts = [p.strip() for p in detail.split(",") if p.strip()]
    for part in parts:
        low = part.lower()
        if low in ("tv", "pc", "mpeg", "jpeg"):
            color["color_range"] = "pc" if low in ("pc", "jpeg") else "tv"
            continue
        if low in (
            "progressive",
            "top first",
            "bottom first",
            "top coded first (swapped)",
            "bottom coded first (swapped)",
            "left",
            "center",
            "topleft",
        ):
            continue
        if "/" in low:
            triple = [_normalize_color_token(item) for item in low.split("/")]
            if len(triple) == 3:
                color["color_space"] = triple[0]
                color["color_primaries"] = triple[1]
                color["color_transfer"] = triple[2]
            continue
        # FFmpeg collapses space/primaries/transfer to a single token when all match.
        if any(
            low.startswith(prefix)
            for prefix in ("bt", "smpte", "arib", "iec", "fcc", "film", "ictcp")
        ):
            norm = _normalize_color_token(low)
            if color["color_space"] == "unknown":
                color["color_space"] = norm
            if color["color_primaries"] == "unknown":
                color["color_primaries"] = norm
            if color["color_transfer"] == "unknown":
                color["color_transfer"] = norm
    return pix_fmt, color


def _parse_header_output(stderr_text: str) -> dict:
    format_name = ""
    container_duration = 0.0
    container_start = 0.0
    streams: list[dict] = []
    current: dict | None = None
    in_metadata = False
    in_side_data = False

    input_match = re.search(
        r"^Input #0,\s*([^,]+(?:,[^,]+)*?),\s*from\s+'", stderr_text, re.MULTILINE
    )
    if not input_match:
        raise ValueError(f"failed to inspect local media: {stderr_text.strip()}")
    format_name = input_match.group(1).strip()
    demuxers = {tok.strip().lower() for tok in format_name.split(",") if tok.strip()}
    blocked = sorted(demuxers & _FORBIDDEN_DEMUXERS)
    if blocked:
        raise ValueError(
            f"unsupported playlist/script demuxer {format_name!r} "
            f"(blocked: {', '.join(blocked)})"
        )

    for line in stderr_text.splitlines():
        dur_match = re.match(
            r"^\s*Duration:\s*([^,]+),\s*start:\s*([-+]?\d+(?:\.\d+)?)", line
        )
        if dur_match:
            parsed_dur = _parse_hms(dur_match.group(1))
            if parsed_dur is not None:
                container_duration = parsed_dur
            container_start = float(dur_match.group(2))
            continue

        stream_match = re.match(
            r"^\s*Stream #0:(\d+)(?:\[[^\]]*\])?(?:\(([^)]+)\))?.*?:\s*(Video|Audio|Subtitle):\s*(.*)$",
            line,
        )
        if stream_match:
            s_idx = int(stream_match.group(1))
            lang = stream_match.group(2)
            if lang and lang.lower() == "und":
                lang = None
            kind = stream_match.group(3).lower()
            desc = stream_match.group(4).strip()
            has_dovi = False
            dovi_profile: int | None = None
            fourcc_m = _DOVI_FOURCC_RE.search(desc)
            if fourcc_m:
                has_dovi = True
                if fourcc_m.group(1):
                    dovi_profile = int(fourcc_m.group(1))
            if _DOVI_TEXT_RE.search(desc):
                has_dovi = True
                prof_m = _DOVI_PROFILE_RE.search(desc)
                if prof_m:
                    dovi_profile = int(prof_m.group(1))
            current = {
                "stream_index": s_idx,
                "kind": kind,
                "language": lang,
                "desc": desc,
                "metadata": {},
                "rotation": 0,
                "has_dolby_vision": has_dovi,
                "dolby_vision_profile": dovi_profile,
            }
            streams.append(current)
            in_metadata = False
            in_side_data = False
            continue

        if current is None:
            continue

        if re.match(r"^\s*Metadata:\s*$", line):
            in_metadata = True
            in_side_data = False
            continue
        if re.match(r"^\s*Side data:\s*$", line):
            in_metadata = False
            in_side_data = True
            continue

        rot_match = re.search(
            r"display\s*matrix:\s*rotation of\s*([-+]?\d+(?:\.\d+)?)\s*degrees",
            line,
            re.IGNORECASE,
        )
        if rot_match:
            current["rotation"] = round(float(rot_match.group(1))) % 360
            continue

        if in_side_data:
            if not line.startswith("    "):
                in_side_data = False
            elif _DOVI_TEXT_RE.search(line):
                current["has_dolby_vision"] = True
                prof_m = _DOVI_PROFILE_RE.search(line)
                if prof_m:
                    current["dolby_vision_profile"] = int(prof_m.group(1))
                continue

        if in_metadata:
            kv = re.match(r"^\s{6,}([^:]+?)\s*:\s*(.*)$", line)
            if kv:
                key = kv.group(1).strip().lower()
                val = kv.group(2).strip()
                current["metadata"][key] = val
                if key == "rotate":
                    try:
                        current["rotation"] = round(float(val)) % 360
                    except ValueError:
                        pass
            elif not line.startswith("      "):
                in_metadata = False

    return {
        "format_name": format_name,
        "duration": container_duration,
        "start_time": container_start,
        "streams": streams,
    }


def _probe_video_showinfo(path: Path) -> dict:
    run = _run_ffmpeg_info(
        _input(path)
        + ["-map", "0:V:0", "-vf", "showinfo", "-frames:v", "1", "-f", "null", "-"],
        allow_error=False,
    )
    text = run.stderr.decode(errors="replace")
    info: dict = {}
    for line in text.splitlines():
        if "showinfo" not in line:
            continue
        cfg = re.search(
            r"config in time_base:\s*(\d+/\d+),\s*frame_rate:\s*(\d+/\d+)", line
        )
        if cfg:
            tb = _parse_ratio(cfg.group(1), sep="/")
            fr = _parse_ratio(cfg.group(2), sep="/")
            if tb is not None:
                info["timebase"] = tb
            if fr is not None:
                info["frame_rate"] = fr
            continue
        if " pts_time:" in line and "s:" in line and "pts_time" not in info:
            m_pts = re.search(r"\bpts_time:([-+]?\d+(?:\.\d+)?)", line)
            m_fmt = re.search(r"\bfmt:(\S+)", line)
            m_sar = re.search(r"\bsar:(\d+/\d+)", line)
            m_size = re.search(r"\bs:(\d+)x(\d+)", line)
            if m_pts:
                info["start_time"] = float(m_pts.group(1))
            if m_fmt:
                info["pix_fmt"] = m_fmt.group(1)
            if m_sar:
                sar = _parse_ratio(m_sar.group(1), sep="/")
                if sar is not None:
                    info["sar"] = sar
            if m_size:
                info["width"] = int(m_size.group(1))
                info["height"] = int(m_size.group(2))
            continue
        if "color_range:" in line and "color_range" not in info:
            for key, dest in (
                ("color_range", "color_range"),
                ("color_space", "color_space"),
                ("color_primaries", "color_primaries"),
                ("color_trc", "color_transfer"),
            ):
                m = re.search(rf"\b{key}:(\S+)", line)
                if m:
                    info[dest] = _normalize_color_token(m.group(1))
            continue
        if "side data" in line.lower() and _DOVI_TEXT_RE.search(line):
            info["has_dolby_vision"] = True
            prof_m = _DOVI_PROFILE_RE.search(line)
            if prof_m and "dolby_vision_profile" not in info:
                info["dolby_vision_profile"] = int(prof_m.group(1))
    return info


def _probe_framehash(
    path: Path,
    *,
    has_video: bool,
    has_subtitles: bool,
    sample_frames: int,
) -> tuple[Fraction | None, list[tuple[Fraction, Fraction]], bool, dict[int, Fraction]]:
    maps: list[str] = []
    if has_video:
        maps += ["-map", "0:V:0"]
    if has_subtitles:
        maps += ["-map", "0:s?"]
    if not maps:
        return None, [], False, {}
    args = _input(path) + maps + ["-c", "copy"]
    if has_video:
        args += ["-frames:v", str(sample_frames)]
    args += ["-f", "framehash", "-hash", "sha256", "pipe:1"]
    rows = _ffmpeg(args).decode(errors="replace").splitlines()
    headers: dict[str, dict[str, str]] = {}
    video_packets: list[tuple[Fraction, Fraction]] = []
    for row in rows:
        if row.startswith(("#media_type ", "#tb ")):
            field, stream_key, value = row.split(maxsplit=2)
            headers.setdefault(stream_key[:-1], {})[field] = value
        elif row and not row.startswith("#"):
            parts = row.split(",")
            stream_key = parts[0].strip()
            meta = headers.get(stream_key, {})
            if meta.get("#media_type") == "video" and "#tb" in meta:
                tb = Fraction(meta["#tb"])
                try:
                    dts = int(parts[1].strip()) * tb
                    pts = int(parts[2].strip()) * tb
                except ValueError:
                    continue
                video_packets.append((pts, dts))
    video_tb: Fraction | None = None
    subtitle_tbs: dict[int, Fraction] = {}
    sub_ord = 0
    for key in sorted(headers, key=lambda k: int(k)):
        meta = headers[key]
        mtype = meta.get("#media_type")
        tb_val = Fraction(meta["#tb"]) if "#tb" in meta else None
        if mtype == "video" and video_tb is None:
            video_tb = tb_val
        elif mtype == "subtitle":
            if tb_val is not None:
                subtitle_tbs[sub_ord] = tb_val
            sub_ord += 1
    capped = has_video and len(video_packets) >= sample_frames
    return video_tb, video_packets, capped, subtitle_tbs


def _detect_vfr(
    packets: list[tuple[Fraction, Fraction]],
    *,
    capped: bool,
    timebase: Fraction,
    avg_fps: Fraction,
    r_fps: Fraction,
) -> bool:
    if avg_fps > 0 and r_fps > 0:
        hi = max(float(avg_fps), float(r_fps))
        if abs(float(avg_fps) - float(r_fps)) / hi > 0.015:
            return True
    if len(packets) < 3:
        return False
    if capped:
        # Exclude trailing frames whose B-frame predecessors may not have been demuxed yet.
        max_dts = max(dts for _, dts in packets)
        pts_list = sorted(pts for pts, _ in packets if pts <= max_dts)
    else:
        pts_list = sorted(pts for pts, _ in packets)
    if len(pts_list) < 3:
        return False
    span = pts_list[-1] - pts_list[0]
    if span <= 0:
        return False
    mean_period = float(span) / (len(pts_list) - 1)
    # Accommodate integer container timebase quantization (e.g., 1 ms in Matroska -> 41/42 ms).
    tick_tol = max(float(timebase) * 2.0, 0.003)
    delta_tol = max(tick_tol, 0.08 * mean_period)
    drift_tol = max(tick_tol * 2.0, 0.015)
    for idx in range(len(pts_list) - 1):
        delta = float(pts_list[idx + 1] - pts_list[idx])
        if abs(delta - mean_period) > delta_tol:
            return True
    t0 = float(pts_list[0])
    for idx, pts in enumerate(pts_list):
        if abs(float(pts) - (t0 + idx * mean_period)) > drift_tol:
            return True
    return False


def _probe_audio_channels_fallback(path: Path, audio_index: int) -> int:
    rows = _ffmpeg(
        _input(path, limit=0.5)
        + [
            "-map",
            f"0:a:{audio_index}",
            "-c:a",
            "pcm_s16le",
            "-frames:a",
            "1",
            "-f",
            "framehash",
            "pipe:1",
        ]
    ).decode(errors="replace")
    rate = None
    tb = None
    for row in rows.splitlines():
        if row.startswith("#tb 0:"):
            tb = Fraction(row.split(":", 1)[1].strip())
        elif row.startswith("#sample_rate 0:"):
            rate = int(row.split(":", 1)[1].strip())
        elif row and not row.startswith("#") and rate and tb:
            parts = row.split(",")
            samples = round(int(parts[3].strip()) * tb * rate)
            size = int(parts[4].strip())
            if samples > 0 and size > 0 and size % (2 * samples) == 0:
                return size // (2 * samples)
    raise ValueError(
        f"unable to determine channel count for audio stream {audio_index}"
    )


def probe_media(
    path: str | PathLike[str],
    *,
    sha256: bool = False,
    sample_frames: int = 120,
) -> MediaProbe:
    """Inspect a local media file strictly read-only using imageio-ffmpeg."""
    if type(sha256) is not bool:
        raise TypeError("sha256 must be a boolean")
    if type(sample_frames) is not int or sample_frames < 4:
        raise ValueError("sample_frames must be an integer >= 4")
    local_path = _local(path)
    _reject_playlist_header(local_path)
    info_run = _run_ffmpeg_info(_input(local_path), allow_error=True)
    header = _parse_header_output(info_run.stderr.decode(errors="replace"))

    raw_videos = [
        s
        for s in header["streams"]
        if s["kind"] == "video" and "(attached pic)" not in s["desc"].lower()
    ]
    raw_audios = [s for s in header["streams"] if s["kind"] == "audio"]
    raw_subs = [s for s in header["streams"] if s["kind"] == "subtitle"]

    video_tb_fh, video_packets, capped, subtitle_tbs = _probe_framehash(
        local_path,
        has_video=bool(raw_videos),
        has_subtitles=bool(raw_subs),
        sample_frames=sample_frames,
    )

    video_info: VideoStreamInfo | None = None
    if raw_videos:
        rv = raw_videos[0]
        parts = _split_top_level(rv["desc"])
        codec = parts[0].split()[0] if parts else "unknown"
        pix_fmt, header_color = (
            _parse_pix_fmt_and_color(parts[1]) if len(parts) > 1 else ("unknown", {})
        )
        coded_w = coded_h = 0
        header_sar: Fraction | None = None
        header_fps: Fraction | None = None
        header_tbr: Fraction | None = None
        header_tbn: Fraction | None = None
        for part in parts[2:]:
            dim_match = re.match(r"^(\d+)x(\d+)(?:\s+\[([^\]]+)\])?", part)
            if dim_match and coded_w == 0:
                coded_w, coded_h = int(dim_match.group(1)), int(dim_match.group(2))
                bracket = dim_match.group(3) or ""
                sar_m = re.search(r"SAR\s+(\d+:\d+)", bracket)
                if sar_m:
                    header_sar = _parse_ratio(sar_m.group(1), sep=":")
                continue
            fps_m = re.match(r"^(\d+(?:\.\d+)?[kM]?)\s+fps\b", part)
            if fps_m:
                header_fps = _parse_rate_token(fps_m.group(1))
                continue
            tbr_m = re.match(r"^(\d+(?:\.\d+)?[kM]?)\s+tbr\b", part)
            if tbr_m:
                header_tbr = _parse_rate_token(tbr_m.group(1))
                continue
            tbn_m = re.match(r"^(\d+(?:\.\d+)?[kM]?)\s+tbn\b", part)
            if tbn_m:
                val = _parse_rate_token(tbn_m.group(1))
                if val is not None:
                    header_tbn = Fraction(1, 1) / val
                continue

        si = _probe_video_showinfo(local_path)
        rotation = rv["rotation"]
        width = si.get("width") or (coded_h if rotation % 180 != 0 else coded_w)
        height = si.get("height") or (coded_w if rotation % 180 != 0 else coded_h)
        if coded_w == 0 or coded_h == 0:
            coded_w, coded_h = width, height
        if width <= 0 or height <= 0:
            raise ValueError("video stream reports invalid dimensions")

        sar = si.get("sar") or header_sar or Fraction(1, 1)
        if rotation % 180 != 0 and "sar" not in si and header_sar is not None:
            sar = Fraction(header_sar.denominator, header_sar.numerator)
        dar = Fraction(width, height) * sar

        si_fps: Fraction | None = si.get("frame_rate")
        if header_fps is not None and si_fps is not None:
            if abs(float(header_fps) - float(si_fps)) <= 0.015:
                avg_fps = si_fps
            else:
                avg_fps = header_fps
        else:
            avg_fps = (
                _snap_rate(header_fps, si_fps)
                or si_fps
                or _snap_rate(header_tbr)
                or Fraction(24, 1)
            )

        if (
            header_tbr is not None
            and si_fps is not None
            and abs(float(header_tbr) - float(si_fps)) <= 0.015
        ):
            r_fps = si_fps
        else:
            r_fps = _snap_rate(header_tbr, avg_fps) or avg_fps

        timebase = si.get("timebase") or video_tb_fh or header_tbn or Fraction(1, 1000)

        stream_dur = _parse_hms(rv["metadata"].get("duration", ""))
        duration = stream_dur if stream_dur is not None else header["duration"]

        pix_fmt_final = si.get("pix_fmt") or pix_fmt
        color_range = si.get("color_range", "unknown")
        if color_range == "unknown":
            color_range = header_color.get("color_range", "unknown")
        color_space = si.get("color_space", "unknown")
        if color_space == "unknown":
            color_space = header_color.get("color_space", "unknown")
        color_primaries = si.get("color_primaries", "unknown")
        if color_primaries == "unknown":
            color_primaries = header_color.get("color_primaries", "unknown")
        color_transfer = si.get("color_transfer", "unknown")
        if color_transfer == "unknown":
            color_transfer = header_color.get("color_transfer", "unknown")

        has_dolby_vision = bool(
            rv.get("has_dolby_vision", False) or si.get("has_dolby_vision", False)
        )
        dolby_vision_profile = (
            rv["dolby_vision_profile"]
            if rv.get("dolby_vision_profile") is not None
            else si.get("dolby_vision_profile")
        )
        is_hdr = (
            color_transfer in _HDR_TRANSFERS
            or color_primaries in _HDR_PRIMARIES
            or color_space in _HDR_SPACES
            or has_dolby_vision
        )
        vfr_detected = _detect_vfr(
            video_packets,
            capped=capped,
            timebase=timebase,
            avg_fps=avg_fps,
            r_fps=r_fps,
        )
        if (
            header_fps is not None
            and si_fps is not None
            and abs(float(header_fps) - float(si_fps))
            / max(float(header_fps), float(si_fps))
            > 0.015
        ):
            vfr_detected = True

        video_info = VideoStreamInfo(
            index=0,
            stream_index=rv["stream_index"],
            codec=codec,
            width=width,
            height=height,
            coded_width=coded_w,
            coded_height=coded_h,
            sar=sar,
            dar=dar,
            avg_fps=avg_fps,
            r_fps=r_fps,
            timebase=timebase,
            duration=duration,
            pix_fmt=pix_fmt_final,
            color_primaries=color_primaries,
            color_transfer=color_transfer,
            color_space=color_space,
            color_range=color_range,
            is_hdr=is_hdr,
            rotation=rotation,
            vfr_detected=vfr_detected,
            start_time=si.get("start_time", header["start_time"]),
            has_dolby_vision=has_dolby_vision,
            dolby_vision_profile=dolby_vision_profile,
        )

    audio_list: list[AudioStreamInfo] = []
    for a_idx, ra in enumerate(raw_audios):
        parts = _split_top_level(ra["desc"])
        codec = parts[0].split()[0] if parts else "unknown"
        sample_rate = 0
        channel_layout = "unknown"
        channels: int | None = None
        for part in parts[1:]:
            hz_m = re.match(r"^(\d+)\s+Hz\b", part)
            if hz_m:
                sample_rate = int(hz_m.group(1))
                continue
            parsed_ch = _parse_channel_count(part)
            if parsed_ch is not None and channels is None:
                channels = parsed_ch
                channel_layout = part.strip()
                continue
        if channels is None:
            channels = _probe_audio_channels_fallback(local_path, a_idx)
        lang = ra["language"] or ra["metadata"].get("language")
        if lang and lang.lower() == "und":
            lang = None
        title = ra["metadata"].get("title")
        dur = _parse_hms(ra["metadata"].get("duration", ""))
        audio_list.append(
            AudioStreamInfo(
                index=a_idx,
                stream_index=ra["stream_index"],
                codec=codec,
                sample_rate=sample_rate,
                channels=channels,
                channel_layout=channel_layout,
                language=lang,
                title=title,
                duration=dur,
            )
        )

    subtitle_list: list[SubtitleStreamInfo] = []
    for s_idx, rs in enumerate(raw_subs):
        parts = _split_top_level(rs["desc"])
        codec = parts[0].split()[0] if parts else "unknown"
        lang = rs["language"] or rs["metadata"].get("language")
        if lang and lang.lower() == "und":
            lang = None
        title = rs["metadata"].get("title")
        subtitle_list.append(
            SubtitleStreamInfo(
                index=s_idx,
                stream_index=rs["stream_index"],
                codec=codec,
                timebase=subtitle_tbs.get(s_idx),
                language=lang,
                title=title,
            )
        )

    digest = _file_sha256(local_path) if sha256 else None
    return MediaProbe(
        path=local_path,
        format_name=header["format_name"],
        duration=header["duration"],
        start_time=header["start_time"],
        video=video_info,
        audio_streams=tuple(audio_list),
        subtitle_streams=tuple(subtitle_list),
        sha256=digest,
    )


def _validate_size(size: tuple[int, int], name: str) -> tuple[int, int]:
    if (
        not isinstance(size, tuple)
        or len(size) != 2
        or any(type(v) is not int or v <= 0 for v in size)
    ):
        raise ValueError(f"{name} must be a (width, height) tuple of positive integers")
    return size


def _is_finite_real(value: object) -> bool:
    return (
        isinstance(value, Real)
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _validate_point(xy: tuple[float, float]) -> tuple[float, float]:
    if (
        not isinstance(xy, (tuple, list))
        or len(xy) != 2
        or any(not _is_finite_real(v) for v in xy)
    ):
        raise ValueError("point must be a finite (x, y) pair")
    return float(xy[0]), float(xy[1])


def _validate_box(
    xyxy: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    if (
        not isinstance(xyxy, (tuple, list))
        or len(xyxy) != 4
        or any(not _is_finite_real(v) for v in xyxy)
    ):
        raise ValueError("box must be a finite (left, top, right, bottom) 4-tuple")
    left, top, right, bottom = (float(v) for v in xyxy)
    if left >= right or top >= bottom:
        raise ValueError("box must satisfy left < right and top < bottom")
    return left, top, right, bottom


@dataclass(frozen=True)
class FramingTransform:
    """Aspect-ratio-preserving framing transform with exact reversible coordinates."""

    source_size: tuple[int, int]
    canvas_size: tuple[int, int]
    fit: Literal["letterbox", "crop"]
    scale: float
    crop_px: tuple[int, int, int, int]
    pad_px: tuple[int, int, int, int]
    content_box_norm: tuple[float, float, float, float]
    sar: Fraction = Fraction(1, 1)
    pad_color: str = "black"

    @property
    def scaled_size(self) -> tuple[int, int]:
        dst_w, dst_h = self.canvas_size
        left, top, right, bottom = self.pad_px
        return dst_w - left - right, dst_h - top - bottom

    @classmethod
    def build(
        cls,
        source_size: tuple[int, int],
        canvas_size: tuple[int, int] = H3_CANVAS_HD,
        *,
        fit: Literal["letterbox", "crop"] = "letterbox",
        crop_box: tuple[float, float, float, float] | None = None,
        sar: Fraction = Fraction(1, 1),
        pad_color: str = "black",
    ) -> FramingTransform:
        src_w, src_h = _validate_size(tuple(source_size), "source_size")
        dst_w, dst_h = _validate_size(tuple(canvas_size), "canvas_size")
        if fit not in FIT_MODES:
            raise ValueError(
                f"unsupported fit mode {fit!r}; expected one of {FIT_MODES} (silent stretching is forbidden)"
            )
        if not isinstance(sar, Fraction) or sar <= 0:
            raise ValueError("sar must be a positive Fraction")
        if not isinstance(pad_color, str) or not _SAFE_COLOR_RE.match(pad_color):
            raise ValueError(f"invalid pad_color {pad_color!r}")

        sar_f = float(sar)
        eff_src_w = src_w * sar_f
        eff_src_h = float(src_h)
        dst_dar = dst_w / dst_h

        if fit == "letterbox":
            if crop_box is not None:
                raise ValueError("crop_box is only supported when fit='crop'")
            scale = min(dst_w / eff_src_w, dst_h / eff_src_h)
            scaled_w = max(1, min(dst_w, round(eff_src_w * scale)))
            scaled_h = max(1, min(dst_h, round(eff_src_h * scale)))
            pad_left = (dst_w - scaled_w) // 2
            pad_right = dst_w - scaled_w - pad_left
            pad_top = (dst_h - scaled_h) // 2
            pad_bottom = dst_h - scaled_h - pad_top
            crop_px = (0, 0, src_w, src_h)
            pad_px = (pad_left, pad_top, pad_right, pad_bottom)
            content_box = (
                pad_left / dst_w,
                pad_top / dst_h,
                (pad_left + scaled_w) / dst_w,
                (pad_top + scaled_h) / dst_h,
            )
            return cls(
                source_size=(src_w, src_h),
                canvas_size=(dst_w, dst_h),
                fit="letterbox",
                scale=scale,
                crop_px=crop_px,
                pad_px=pad_px,
                content_box_norm=content_box,
                sar=sar,
                pad_color=pad_color,
            )

        # fit == "crop"
        if crop_box is None:
            src_dar = eff_src_w / eff_src_h
            if src_dar >= dst_dar:
                crop_h = src_h
                crop_w = max(1, min(src_w, round(src_h * dst_dar / sar_f)))
                crop_x = (src_w - crop_w) // 2
                crop_y = 0
            else:
                crop_w = src_w
                crop_h = max(1, min(src_h, round(eff_src_w / dst_dar)))
                crop_x = 0
                crop_y = (src_h - crop_h) // 2
        else:
            left, top, right, bottom = _validate_box(crop_box)
            if left < 0.0 or top < 0.0 or right > 1.0 or bottom > 1.0:
                raise ValueError("crop_box coordinates must lie in [0, 1]")
            x0 = round(left * src_w)
            y0 = round(top * src_h)
            x1 = round(right * src_w)
            y1 = round(bottom * src_h)
            crop_w = x1 - x0
            crop_h = y1 - y0
            if crop_w <= 0 or crop_h <= 0:
                raise ValueError("crop_box resolves to an empty pixel region")
            crop_x, crop_y = x0, y0
            box_dar = (crop_w * sar_f) / crop_h
            # Allow sub-2px quantization slack for normalized float coordinates, but forbid stretching.
            px_slack = max(2.0 / crop_w, 2.0 / crop_h, 0.015)
            rel_err = abs(box_dar - dst_dar) / dst_dar
            if rel_err > px_slack:
                raise ValueError(
                    f"crop_box display aspect ratio ({box_dar:.4f}) differs from canvas "
                    f"aspect ratio ({dst_dar:.4f}) by {rel_err:.1%}; silent stretching is forbidden"
                )

        scale = dst_w / (crop_w * sar_f)
        return cls(
            source_size=(src_w, src_h),
            canvas_size=(dst_w, dst_h),
            fit="crop",
            scale=scale,
            crop_px=(crop_x, crop_y, crop_w, crop_h),
            pad_px=(0, 0, 0, 0),
            content_box_norm=(0.0, 0.0, 1.0, 1.0),
            sar=sar,
            pad_color=pad_color,
        )

    @classmethod
    def from_probe(
        cls,
        probe: MediaProbe,
        canvas_size: tuple[int, int] = H3_CANVAS_HD,
        *,
        fit: Literal["letterbox", "crop"] = "letterbox",
        crop_box: tuple[float, float, float, float] | None = None,
        pad_color: str = "black",
    ) -> FramingTransform:
        if not isinstance(probe, MediaProbe) or probe.video is None:
            raise ValueError("probe must contain a video stream")
        return cls.build(
            (probe.video.width, probe.video.height),
            canvas_size,
            fit=fit,
            crop_box=crop_box,
            sar=probe.video.sar,
            pad_color=pad_color,
        )

    @classmethod
    def crop_around(
        cls,
        source_size: tuple[int, int],
        canvas_size: tuple[int, int] = H3_CANVAS_HD,
        *,
        center: tuple[float, float] = (0.5, 0.5),
        zoom: float = 1.0,
        sar: Fraction = Fraction(1, 1),
    ) -> FramingTransform:
        """Build an exact aspect-matched crop centered near `center`, clamped in [0, 1]."""
        src_w, src_h = _validate_size(tuple(source_size), "source_size")
        dst_w, dst_h = _validate_size(tuple(canvas_size), "canvas_size")
        cx, cy = _validate_point(center)
        if type(zoom) not in (int, float) or not math.isfinite(zoom) or zoom < 1.0:
            raise ValueError("zoom must be a finite number >= 1.0")
        if not isinstance(sar, Fraction) or sar <= 0:
            raise ValueError("sar must be a positive Fraction")

        sar_f = float(sar)
        src_dar = (src_w * sar_f) / src_h
        dst_dar = dst_w / dst_h
        if src_dar >= dst_dar:
            base_h = src_h / zoom
            base_w = base_h * dst_dar / sar_f
        else:
            base_w = src_w / zoom
            base_h = (base_w * sar_f) / dst_dar

        crop_w = max(1, min(src_w, round(base_w)))
        crop_h = max(1, min(src_h, round(base_h)))
        x0 = round(cx * src_w - crop_w / 2.0)
        y0 = round(cy * src_h - crop_h / 2.0)
        x0 = max(0, min(src_w - crop_w, x0))
        y0 = max(0, min(src_h - crop_h, y0))
        box = (x0 / src_w, y0 / src_h, (x0 + crop_w) / src_w, (y0 + crop_h) / src_h)
        return cls.build(
            (src_w, src_h),
            (dst_w, dst_h),
            fit="crop",
            crop_box=box,
            sar=sar,
        )

    def source_to_canvas_point(self, xy: tuple[float, float]) -> tuple[float, float]:
        sx, sy = _validate_point(xy)
        src_w, src_h = self.source_size
        dst_w, dst_h = self.canvas_size
        crop_x, crop_y, crop_w, crop_h = self.crop_px
        pad_left, pad_top, _, _ = self.pad_px
        scaled_w, scaled_h = self.scaled_size
        ux = (sx * src_w - crop_x) / crop_w
        uy = (sy * src_h - crop_y) / crop_h
        return (pad_left + ux * scaled_w) / dst_w, (pad_top + uy * scaled_h) / dst_h

    def canvas_to_source_point(self, xy: tuple[float, float]) -> tuple[float, float]:
        cx, cy = _validate_point(xy)
        src_w, src_h = self.source_size
        dst_w, dst_h = self.canvas_size
        crop_x, crop_y, crop_w, crop_h = self.crop_px
        pad_left, pad_top, _, _ = self.pad_px
        scaled_w, scaled_h = self.scaled_size
        ux = (cx * dst_w - pad_left) / scaled_w
        uy = (cy * dst_h - pad_top) / scaled_h
        return (crop_x + ux * crop_w) / src_w, (crop_y + uy * crop_h) / src_h

    def source_to_canvas_box(
        self,
        xyxy: tuple[float, float, float, float],
        *,
        clip: bool = True,
    ) -> tuple[float, float, float, float]:
        x0, y0, x1, y1 = _validate_box(xyxy)
        cx0, cy0 = self.source_to_canvas_point((x0, y0))
        cx1, cy1 = self.source_to_canvas_point((x1, y1))
        if clip:
            cx0 = max(0.0, min(1.0, cx0))
            cy0 = max(0.0, min(1.0, cy0))
            cx1 = max(0.0, min(1.0, cx1))
            cy1 = max(0.0, min(1.0, cy1))
            if cx0 >= cx1 or cy0 >= cy1:
                raise ValueError("source box lies completely outside the target canvas")
        return cx0, cy0, cx1, cy1

    def canvas_to_source_box(
        self,
        xyxy: tuple[float, float, float, float],
        *,
        clip: bool = True,
    ) -> tuple[float, float, float, float]:
        x0, y0, x1, y1 = _validate_box(xyxy)
        sx0, sy0 = self.canvas_to_source_point((x0, y0))
        sx1, sy1 = self.canvas_to_source_point((x1, y1))
        if clip:
            sx0 = max(0.0, min(1.0, sx0))
            sy0 = max(0.0, min(1.0, sy0))
            sx1 = max(0.0, min(1.0, sx1))
            sy1 = max(0.0, min(1.0, sy1))
            if sx0 >= sx1 or sy0 >= sy1:
                raise ValueError("canvas box lies completely outside the source frame")
        return sx0, sy0, sx1, sy1

    def ffmpeg_filter(self) -> str:
        """Exact deterministic FFmpeg filter chain matching this transform to pixel precision."""
        src_w, src_h = self.source_size
        dst_w, dst_h = self.canvas_size
        crop_x, crop_y, crop_w, crop_h = self.crop_px
        pad_left, pad_top, pad_right, pad_bottom = self.pad_px
        scaled_w, scaled_h = self.scaled_size
        # Convert to rgb24 before crop/scale/pad so odd pixel bounds are never rounded by 4:2:0 subsampling.
        stages: list[str] = ["format=rgb24"]
        if (crop_x, crop_y, crop_w, crop_h) != (0, 0, src_w, src_h):
            stages.append(f"crop={crop_w}:{crop_h}:{crop_x}:{crop_y}")
        if (scaled_w, scaled_h) != (crop_w, crop_h) or self.sar != Fraction(1, 1):
            stages.append(f"scale={scaled_w}:{scaled_h}:flags=lanczos")
        stages.append("setsar=1")
        if (pad_left, pad_top, pad_right, pad_bottom) != (0, 0, 0, 0):
            stages.append(
                f"pad={dst_w}:{dst_h}:{pad_left}:{pad_top}:color={self.pad_color}"
            )
        return ",".join(stages)

    def to_dict(self) -> dict:
        return {
            "source_size": list(self.source_size),
            "canvas_size": list(self.canvas_size),
            "fit": self.fit,
            "scale": self.scale,
            "crop_px": list(self.crop_px),
            "pad_px": list(self.pad_px),
            "content_box_norm": list(self.content_box_norm),
            "sar": f"{self.sar.numerator}/{self.sar.denominator}",
            "pad_color": self.pad_color,
            "ffmpeg_filter": self.ffmpeg_filter(),
        }


def hdr_ffmpeg_filter(
    video: VideoStreamInfo,
    hdr: str | None,
    *,
    nominal_peak_luminance: float = 100.0,
) -> tuple[str | None, dict]:
    """Build an explicit HDR-to-SDR FFmpeg color chain, failing closed when hdr=None on HDR input."""
    if not isinstance(video, VideoStreamInfo):
        raise TypeError("expected a VideoStreamInfo")
    if (
        type(nominal_peak_luminance) not in (int, float)
        or not math.isfinite(nominal_peak_luminance)
        or nominal_peak_luminance <= 0
    ):
        raise ValueError("nominal_peak_luminance must be a finite positive number")
    if hdr is not None and hdr not in HDR_POLICIES:
        raise ValueError(
            f"unsupported hdr policy {hdr!r}; expected one of {HDR_POLICIES}"
        )

    base_info = {
        "is_hdr": video.is_hdr,
        "has_dolby_vision": video.has_dolby_vision,
        "dolby_vision_profile": video.dolby_vision_profile,
        "color_primaries": video.color_primaries,
        "color_transfer": video.color_transfer,
        "color_space": video.color_space,
        "color_range": video.color_range,
        "policy": hdr,
        "applied": False,
        "nominal_peak_luminance": float(nominal_peak_luminance),
        "filter_chain": None,
    }
    has_hdr10_base = (
        video.color_primaries == "bt2020" and video.color_transfer == "smpte2084"
    )
    has_hlg_base = video.color_transfer == "arib-std-b67"
    if video.dolby_vision_profile == 5 or (
        video.has_dolby_vision and not (has_hdr10_base or has_hlg_base)
    ):
        raise ValueError(
            "Dolby Vision Profile 5 (IPTPQc2) or Dolby Vision stream lacking an "
            "HDR10 (bt2020 + smpte2084) or HLG (arib-std-b67) base layer is "
            f"unsupported (profile={video.dolby_vision_profile}, "
            f"primaries={video.color_primaries}, transfer={video.color_transfer}, "
            f"space={video.color_space}); Profile 5 IPTPQc2 requires dedicated "
            "DoVi RPU mapping to avoid green/purple discoloration."
        )
    if not video.is_hdr:
        base_info["policy"] = (
            "sdr_passthrough" if hdr is None else f"sdr_passthrough(requested={hdr})"
        )
        return None, base_info

    if hdr is None:
        raise ValueError(
            "HDR video detected "
            f"(primaries={video.color_primaries}, transfer={video.color_transfer}, "
            f"space={video.color_space}); refusing silent clipping to SDR. "
            f"Pass an explicit hdr policy from {HDR_POLICIES}."
        )

    available = _ffmpeg_filters()
    for required in ("zscale", "setparams"):
        if required not in available:
            raise RuntimeError(
                f"FFmpeg build lacks the '{required}' filter required for explicit HDR tone mapping"
            )
    needs_tonemap = hdr.startswith("tonemap_")
    if needs_tonemap and "tonemap" not in available:
        raise RuntimeError(
            "FFmpeg build lacks the 'tonemap' filter required for explicit HDR tone mapping"
        )

    pin = video.color_primaries if video.color_primaries != "unknown" else "bt2020"
    min_space = video.color_space if video.color_space != "unknown" else "bt2020nc"
    tin = video.color_transfer if video.color_transfer != "unknown" else "bt709"
    for field_name, token in (
        ("color_primaries", pin),
        ("color_transfer", tin),
        ("color_space", min_space),
    ):
        if not isinstance(token, str) or not _SAFE_COLOR_TOKEN_RE.fullmatch(token):
            raise ValueError(f"unsafe {field_name} token {token!r}")
    npl = f"{float(nominal_peak_luminance):g}"

    stages = [
        f"setparams=color_primaries={pin}:color_trc={tin}:colorspace={min_space}",
        f"zscale=t=linear:npl={npl}",
        "format=gbrpf32le",
        "zscale=p=bt709",
    ]
    if needs_tonemap:
        algo = hdr.removeprefix("tonemap_")
        stages.append(f"tonemap=tonemap={algo}:desat=0")
    stages.extend(["zscale=t=bt709:m=bt709:r=pc", "format=rgb24"])
    chain = ",".join(stages)

    base_info.update(
        {
            "applied": True,
            "input_primaries_used": pin,
            "input_transfer_used": tin,
            "input_space_used": min_space,
            "filter_chain": chain,
        }
    )
    return chain, base_info


@dataclass(frozen=True)
class TimeMapping:
    """Bidirectional clock mapping across output frames, source PTS, H3 latents, and PCM samples."""

    frames: int
    fps: int
    source_fps: Fraction
    rate_policy: Literal["exact", "conform", "resample"]
    speed_ratio: Fraction
    source_pts: tuple[float, ...]
    cut_start_s: float
    cut_end_s: float
    sample_rate: int = H3_AUDIO_SAMPLE_RATE
    audio_latents_per_second: int = H3_AUDIO_LATENTS_PER_SECOND

    def __post_init__(self) -> None:
        if type(self.frames) is not int or self.frames <= 0:
            raise ValueError("frames must be a positive integer")
        if type(self.fps) is not int or self.fps <= 0:
            raise ValueError("fps must be a positive integer")
        if len(self.source_pts) != self.frames:
            raise ValueError("source_pts length must equal frames")
        if type(self.sample_rate) is not int or self.sample_rate <= 0:
            raise ValueError("sample_rate must be a positive integer")
        if (
            type(self.audio_latents_per_second) is not int
            or self.audio_latents_per_second <= 0
        ):
            raise ValueError("audio_latents_per_second must be a positive integer")

    @property
    def duration(self) -> float:
        return self.frames / self.fps

    @property
    def source_duration(self) -> float:
        return self.cut_end_s - self.cut_start_s

    @property
    def video_latent_slices(self) -> int:
        return self.frame_to_video_slice(self.frames - 1) + 1

    @property
    def audio_latent_frames(self) -> int:
        return round(Fraction(self.frames * self.audio_latents_per_second, self.fps))

    @property
    def total_audio_samples(self) -> int:
        return (self.frames * self.sample_rate + self.fps - 1) // self.fps

    def _check_frame(self, frame: int) -> int:
        if type(frame) is not int or not (0 <= frame < self.frames):
            raise ValueError(f"frame index {frame!r} outside [0, {self.frames})")
        return frame

    def frame_to_output_time(self, frame: int) -> float:
        self._check_frame(frame)
        return frame / self.fps

    def output_time_to_frame(self, seconds: float) -> int:
        if type(seconds) not in (int, float) or not math.isfinite(seconds):
            raise ValueError("seconds must be finite")
        if seconds < -1e-6 or seconds > self.duration + 1e-6:
            raise ValueError(
                f"output time {seconds}s outside clip duration [0, {self.duration:.6f}]"
            )
        return max(0, min(self.frames - 1, round(seconds * self.fps)))

    def frame_to_source_pts(self, frame: int) -> float:
        self._check_frame(frame)
        return self.source_pts[frame]

    def source_pts_to_frame(self, pts: float) -> int:
        if type(pts) not in (int, float) or not math.isfinite(pts):
            raise ValueError("pts must be finite")
        half_step = 0.5 / float(self.source_fps)
        lo = min(self.cut_start_s, self.source_pts[0]) - half_step - 1e-6
        hi = max(self.cut_end_s, self.source_pts[-1]) + half_step + 1e-6
        if pts < lo or pts > hi:
            raise ValueError(
                f"source PTS {pts:.6f}s outside cut interval [{self.cut_start_s:.6f}, {self.cut_end_s:.6f}]"
            )
        pos = bisect.bisect_left(self.source_pts, pts)
        if pos == 0:
            return 0
        if pos >= self.frames:
            return self.frames - 1
        before = self.source_pts[pos - 1]
        after = self.source_pts[pos]
        return pos - 1 if abs(pts - before) <= abs(after - pts) else pos

    def frame_to_video_slice(self, frame: int) -> int:
        """Map an output pixel frame to its H3 causal video latent slice (0..36 for 124 frames)."""
        self._check_frame(frame)
        block, offset = divmod(frame, 17)
        return 5 * block + ((offset + 3) // 4)

    def video_slice_to_frames(self, slice_index: int) -> tuple[int, int]:
        """Return the half-open output frame range [start, stop) covered by an H3 video latent slice."""
        total = self.video_latent_slices
        if type(slice_index) is not int or not (0 <= slice_index < total):
            raise ValueError(f"video latent slice {slice_index!r} outside [0, {total})")
        block, offset = divmod(slice_index, 5)
        start = 17 * block + (0 if offset == 0 else 4 * offset - 3)
        stop = min(self.frames, frame_end(slice_index) + 1)
        return start, stop

    def frame_to_audio_latent(self, frame: int) -> int:
        """Map an output frame to its nearest H3 audio latent index (matches lsp.sound.frame_to_slot)."""
        self._check_frame(frame)
        idx = round(Fraction(frame * self.audio_latents_per_second, self.fps))
        return min(self.audio_latent_frames - 1, idx)

    def frame_to_audio_latent_span(self, frame: int) -> tuple[int, int]:
        """Return the half-open H3 audio latent index span [start, stop) overlapping a frame."""
        self._check_frame(frame)
        start = int(frame * self.audio_latents_per_second // self.fps)
        stop = math.ceil((frame + 1) * self.audio_latents_per_second / self.fps)
        total = self.audio_latent_frames
        return min(total - 1, start), min(total, max(start + 1, stop))

    def audio_latent_to_frame(self, audio_latent: int) -> int:
        """Map an H3 audio latent index back to its nearest output frame (matches lsp.sound.slot_to_frame)."""
        total = self.audio_latent_frames
        if type(audio_latent) is not int or not (0 <= audio_latent < total):
            raise ValueError(
                f"audio latent index {audio_latent!r} outside [0, {total})"
            )
        return min(
            self.frames - 1,
            round(Fraction(audio_latent * self.fps, self.audio_latents_per_second)),
        )

    def audio_latent_to_sample_span(self, audio_latent: int) -> tuple[int, int]:
        total = self.audio_latent_frames
        if type(audio_latent) is not int or not (0 <= audio_latent < total):
            raise ValueError(
                f"audio latent index {audio_latent!r} outside [0, {total})"
            )
        start = round(audio_latent * self.sample_rate / self.audio_latents_per_second)
        stop = round(
            (audio_latent + 1) * self.sample_rate / self.audio_latents_per_second
        )
        return start, stop

    def sample_to_audio_latent(self, sample: int) -> int:
        max_samples = round(
            self.audio_latent_frames * self.sample_rate / self.audio_latents_per_second
        )
        if type(sample) is not int or not (0 <= sample < max_samples):
            raise ValueError(
                f"audio sample index {sample!r} outside [0, {max_samples})"
            )
        idx = int(sample * self.audio_latents_per_second // self.sample_rate)
        return min(self.audio_latent_frames - 1, idx)

    def frame_to_audio_sample(self, frame: int) -> int:
        self._check_frame(frame)
        # First integer sample whose timestamp >= frame / fps (exact Galois adjoint of floor).
        return (frame * self.sample_rate + self.fps - 1) // self.fps

    def frame_to_audio_sample_span(self, frame: int) -> tuple[int, int]:
        self._check_frame(frame)
        start = (frame * self.sample_rate + self.fps - 1) // self.fps
        stop = ((frame + 1) * self.sample_rate + self.fps - 1) // self.fps
        return start, stop

    def audio_sample_to_frame(self, sample: int) -> int:
        max_samples = max(
            self.total_audio_samples,
            round(
                self.audio_latent_frames
                * self.sample_rate
                / self.audio_latents_per_second
            ),
        )
        if type(sample) is not int or not (0 <= sample <= max_samples):
            raise ValueError(
                f"audio sample index {sample!r} outside [0, {max_samples}]"
            )
        return min(self.frames - 1, int(sample * self.fps // self.sample_rate))

    def video_slice_to_source_pts_span(self, slice_index: int) -> tuple[float, float]:
        start_f, stop_f = self.video_slice_to_frames(slice_index)
        return self.source_pts[start_f], self.source_pts[stop_f - 1]

    def video_slice_to_audio_latent_span(self, slice_index: int) -> tuple[int, int]:
        start_f, stop_f = self.video_slice_to_frames(slice_index)
        lo, _ = self.frame_to_audio_latent_span(start_f)
        _, hi = self.frame_to_audio_latent_span(stop_f - 1)
        return lo, hi

    def to_dict(self) -> dict:
        return {
            "frames": self.frames,
            "fps": self.fps,
            "source_fps": f"{self.source_fps.numerator}/{self.source_fps.denominator}",
            "rate_policy": self.rate_policy,
            "speed_ratio": f"{self.speed_ratio.numerator}/{self.speed_ratio.denominator}",
            "cut_start_s": self.cut_start_s,
            "cut_end_s": self.cut_end_s,
            "duration_s": self.duration,
            "source_duration_s": self.source_duration,
            "sample_rate": self.sample_rate,
            "audio_latents_per_second": self.audio_latents_per_second,
            "video_latent_slices": self.video_latent_slices,
            "audio_latent_frames": self.audio_latent_frames,
            "first_source_pts": self.source_pts[0],
            "last_source_pts": self.source_pts[-1],
        }


@dataclass(frozen=True)
class FilmClip:
    """Normalized, read-only film clip prepared for frozen-model input."""

    frames: np.ndarray
    fps: int
    size: tuple[int, int]
    audio: tuple[object | None, int | None]
    framing: FramingTransform
    time_map: TimeMapping
    probe: MediaProbe
    provenance: dict


def _parse_showinfo_pts(stderr_text: str) -> dict[str, list[float]]:
    by_filter: dict[str, list[float]] = {}
    for line in stderr_text.splitlines():
        if "pts_time:" not in line or "showinfo" not in line:
            continue
        f_match = re.search(r"\[(Parsed_showinfo_\d+)\s+@", line)
        p_match = re.search(r"\bpts_time:([-+]?\d+(?:\.\d+)?)", line)
        if f_match and p_match:
            by_filter.setdefault(f_match.group(1), []).append(float(p_match.group(1)))
    return by_filter


def _verify_cfr_window(
    pts: Sequence[float],
    *,
    expected_fps: Fraction,
    timebase: Fraction,
    label: str,
) -> None:
    if len(pts) < 2:
        return
    expected_period = 1.0 / float(expected_fps)
    tick_tol = max(float(timebase) * 2.0, 0.003)
    delta_tol = max(tick_tol, 0.08 * expected_period)
    drift_tol = max(tick_tol * 2.0, 0.015)
    t0 = pts[0]
    for idx in range(len(pts) - 1):
        delta = pts[idx + 1] - pts[idx]
        if delta <= 0 or abs(delta - expected_period) > delta_tol:
            raise ValueError(
                f"{label} requires CFR at {expected_fps} fps, but cut window PTS "
                f"interval {delta:.6f}s at frame {idx} deviates from {expected_period:.6f}s "
                "(use rate_policy='resample')"
            )
    for idx, t in enumerate(pts):
        if abs(t - (t0 + idx * expected_period)) > drift_tol:
            raise ValueError(
                f"{label} detected timestamp drift in cut window at frame {idx} "
                "(use rate_policy='resample')"
            )


def _extract_audio_cut(
    path: Path,
    *,
    track: AudioStreamInfo,
    cut_start_s: float,
    cut_end_s: float,
    video_duration_s: float,
    sample_rate: int,
    downmix: Literal["stereo", "mono"] | None,
    tempo_ratio: Fraction,
) -> tuple[object, dict]:
    import torch

    if downmix == "stereo":
        out_channels = 2
        out_layout = "stereo"
    elif downmix == "mono":
        out_channels = 1
        out_layout = "mono"
    else:
        out_channels = track.channels
        out_layout = "mono" if track.channels == 1 else "stereo"

    filters = [
        f"atrim=start={cut_start_s:.9f}:end={cut_end_s:.9f}",
        "asetpts=PTS-STARTPTS",
    ]
    if tempo_ratio != Fraction(1, 1):
        filters.append(f"atempo={float(tempo_ratio):.12f}")
    filters.append(f"aresample={sample_rate}")
    filters.append(f"aformat=sample_fmts=flt:channel_layouts={out_layout}")
    af_chain = ",".join(filters)

    pre_seek = max(0.0, cut_start_s - 10.0) if cut_start_s > 12.0 else None
    cmd = ["-protocol_whitelist", "file"]
    if pre_seek is not None:
        cmd += ["-ss", f"{pre_seek:.6f}"]
    cmd += [
        "-copyts",
        "-i",
        str(path),
        "-map",
        f"0:a:{track.index}",
        "-af",
        af_chain,
        "-f",
        "f32le",
        "pipe:1",
    ]
    raw = _ffmpeg(cmd)
    frame_bytes = out_channels * 4
    if not raw or len(raw) % frame_bytes != 0:
        raise ValueError(
            f"audio stream {track.index} produced no valid PCM samples over "
            f"[{cut_start_s:.3f}s, {cut_end_s:.3f}s]"
        )
    pcm = (
        torch.frombuffer(bytearray(raw), dtype=torch.float32)
        .reshape(-1, out_channels)
        .T.contiguous()
    )
    if not torch.isfinite(pcm).all():
        raise ValueError("decoded audio contains non-finite samples")

    audio_duration_s = pcm.shape[1] / sample_rate
    sync_error_s = abs(audio_duration_s - video_duration_s)
    if sync_error_s > 0.05:
        raise ValueError(
            f"extracted audio duration ({audio_duration_s:.4f}s) differs from video "
            f"duration ({video_duration_s:.4f}s) by {sync_error_s * 1000:.1f} ms (> 50 ms)"
        )
    meta = {
        "status": "downmixed" if downmix is not None else "extracted",
        "track_index": track.index,
        "stream_index": track.stream_index,
        "codec": track.codec,
        "source_channels": track.channels,
        "source_channel_layout": track.channel_layout,
        "source_sample_rate": track.sample_rate,
        "downmix": downmix,
        "output_channels": out_channels,
        "output_sample_rate": sample_rate,
        "samples": int(pcm.shape[1]),
        "duration_s": audio_duration_s,
        "video_duration_s": video_duration_s,
        "sync_error_ms": sync_error_s * 1000.0,
        "tempo_ratio": f"{tempo_ratio.numerator}/{tempo_ratio.denominator}",
        "filter_chain": af_chain,
    }
    return pcm, meta


def ingest_clip(
    source: str | PathLike[str],
    *,
    start: float = 0.0,
    frames: int = 124,
    target_fps: int | Fraction = 24,
    size: tuple[int, int] = H3_CANVAS_HD,
    fit: Literal["letterbox", "crop"] = "letterbox",
    crop_box: tuple[float, float, float, float] | None = None,
    pad_color: str = "black",
    hdr: str | None = None,
    hdr_nominal_peak_luminance: float = 100.0,
    rate_policy: Literal["exact", "conform", "resample"] = "exact",
    audio_track: int | Literal["auto"] | None = "auto",
    downmix: Literal["stereo", "mono"] | None = None,
    sample_rate: int = H3_AUDIO_SAMPLE_RATE,
    sha256: bool = True,
) -> FilmClip:
    """Ingest a local film clip into normalized read-only RGB frames and aligned PCM audio."""
    if type(start) not in (int, float) or not math.isfinite(start) or start < 0:
        raise ValueError("start must be a finite nonnegative number of seconds")
    if type(frames) is not int or frames <= 0:
        raise ValueError("frames must be a positive integer")
    if isinstance(target_fps, Fraction):
        if target_fps <= 0 or target_fps.denominator != 1:
            raise ValueError("target_fps must be a positive integer frame rate")
        fps_int = int(target_fps.numerator)
    elif type(target_fps) is int and target_fps > 0:
        fps_int = target_fps
    else:
        raise ValueError("target_fps must be a positive integer")
    dst_w, dst_h = _validate_size(tuple(size), "size")
    if rate_policy not in RATE_POLICIES:
        raise ValueError(
            f"unsupported rate_policy {rate_policy!r}; expected one of {RATE_POLICIES}"
        )
    if downmix is not None and downmix not in DOWNMIX_MODES:
        raise ValueError(
            f"unsupported downmix {downmix!r}; expected None or one of {DOWNMIX_MODES}"
        )
    if type(sample_rate) is not int or sample_rate <= 0:
        raise ValueError("sample_rate must be a positive integer")
    if (
        audio_track is not None
        and audio_track != "auto"
        and (type(audio_track) is not int or audio_track < 0)
    ):
        raise ValueError(
            "audio_track must be None, 'auto', or a nonnegative integer index"
        )

    local_path = _local(source)
    _reject_playlist_header(local_path)
    probe = probe_media(local_path, sha256=sha256)
    if probe.video is None:
        raise ValueError("source media contains no video stream")
    video = probe.video

    # Validate framing and HDR before touching media decode.
    framing = FramingTransform.from_probe(
        probe,
        (dst_w, dst_h),
        fit=fit,
        crop_box=crop_box,
        pad_color=pad_color,
    )
    hdr_chain, hdr_info = hdr_ffmpeg_filter(
        video,
        hdr,
        nominal_peak_luminance=hdr_nominal_peak_luminance,
    )

    # Validate rate policy before decoding.
    target_rate = Fraction(fps_int, 1)
    source_fps = video.avg_fps
    if rate_policy == "exact":
        if video.vfr_detected:
            raise ValueError(
                "variable frame rate (VFR) source rejected under rate_policy='exact'; "
                "use rate_policy='resample'"
            )
        if source_fps != target_rate:
            raise ValueError(
                f"source frame rate {source_fps} does not match target_fps={fps_int} "
                "under rate_policy='exact' (use rate_policy='conform' for cinema rates "
                "like 24000/1001, or rate_policy='resample')"
            )
        speed_ratio = Fraction(1, 1)
    elif rate_policy == "conform":
        if video.vfr_detected:
            raise ValueError(
                "variable frame rate (VFR) source rejected under rate_policy='conform'; "
                "use rate_policy='resample'"
            )
        speed_ratio = target_rate / source_fps
        if abs(float(speed_ratio) - 1.0) > 0.05:
            raise ValueError(
                f"source frame rate {source_fps} deviates from target_fps={fps_int} by "
                f"{abs(float(speed_ratio) - 1.0):.1%} (> 5% cinema conform limit); "
                "use rate_policy='resample'"
            )
    else:
        speed_ratio = Fraction(1, 1)

    # Validate audio track selection and multi-channel downmix policy fail-closed before video decode.
    selected_audio: AudioStreamInfo | None = None
    if audio_track is None:
        audio_status_default = "muted"
    elif audio_track == "auto":
        if probe.audio_streams:
            selected_audio = probe.audio_streams[0]
            audio_status_default = "selected"
        else:
            audio_status_default = "no_audio"
    else:
        if audio_track >= len(probe.audio_streams):
            raise ValueError(
                f"audio_track={audio_track} out of range (source has "
                f"{len(probe.audio_streams)} audio stream(s))"
            )
        selected_audio = probe.audio_streams[audio_track]
        audio_status_default = "selected"

    if selected_audio is not None and selected_audio.channels > 2 and downmix is None:
        raise ValueError(
            f"audio stream {selected_audio.index} has {selected_audio.channels} channels "
            f"({selected_audio.channel_layout}); explicit downmix='stereo' or "
            "downmix='mono' is required"
        )

    # Build the deterministic single-pass video filtergraph.
    vf_stages: list[str] = []
    if rate_policy in ("exact", "conform"):
        if start > 0.0:
            vf_stages.append(f"trim=start={start:.9f}")
        vf_stages.append("showinfo")
    else:
        pre_trim = max(0.0, start - 0.5)
        if pre_trim > 0.0:
            vf_stages.append(f"trim=start={pre_trim:.9f}")
        vf_stages.append("showinfo")
        vf_stages.append(f"fps=fps={fps_int}:start_time={start:.9f}:round=near")
        vf_stages.append("showinfo")

    if hdr_chain is not None:
        vf_stages.append(hdr_chain)
    vf_stages.append(framing.ffmpeg_filter())
    vf_str = ",".join(vf_stages)

    pre_seek = max(0.0, start - 10.0) if start > 12.0 else None
    cmd = ["-protocol_whitelist", "file"]
    if pre_seek is not None:
        cmd += ["-ss", f"{pre_seek:.6f}"]
    cmd += [
        "-copyts",
        "-i",
        str(local_path),
        "-map",
        "0:V:0",
        "-vf",
        vf_str,
        "-fps_mode",
        "passthrough",
        "-frames:v",
        str(frames),
        "-pix_fmt",
        "rgb24",
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    run = _run_ffmpeg_info(cmd, allow_error=False)
    expected_bytes = frames * dst_w * dst_h * 3
    if len(run.stdout) != expected_bytes:
        got_frames = len(run.stdout) // (dst_w * dst_h * 3)
        raise ValueError(
            f"source clip yielded {got_frames} frame(s) starting at {start:.3f}s, "
            f"fewer than requested frames={frames}"
        )

    pts_by_filter = _parse_showinfo_pts(run.stderr.decode(errors="replace"))
    ordered_keys = sorted(pts_by_filter, key=lambda k: int(k.rsplit("_", 1)[1]))
    if rate_policy in ("exact", "conform"):
        if not ordered_keys or len(pts_by_filter[ordered_keys[0]]) < frames:
            raise RuntimeError(
                "failed to capture exact source PTS timestamps for extracted frames"
            )
        source_pts = tuple(pts_by_filter[ordered_keys[0]][:frames])
        _verify_cfr_window(
            source_pts,
            expected_fps=source_fps,
            timebase=video.timebase,
            label=f"rate_policy={rate_policy!r}",
        )
        cut_start_s = source_pts[0]
        cut_end_s = cut_start_s + float(Fraction(frames, 1) / source_fps)
    else:
        if len(ordered_keys) < 2 or len(pts_by_filter[ordered_keys[1]]) < frames:
            raise RuntimeError("failed to capture resampled source PTS timestamps")
        src_candidates = sorted(pts_by_filter[ordered_keys[0]])
        out_nominal = pts_by_filter[ordered_keys[1]][:frames]
        if not src_candidates:
            raise RuntimeError("no source frames observed during resampling")
        mapped_pts: list[float] = []
        for t_nom in out_nominal:
            pos = bisect.bisect_left(src_candidates, t_nom)
            if pos == 0:
                mapped_pts.append(src_candidates[0])
            elif pos >= len(src_candidates):
                mapped_pts.append(src_candidates[-1])
            else:
                lo_t, hi_t = src_candidates[pos - 1], src_candidates[pos]
                mapped_pts.append(
                    lo_t if abs(t_nom - lo_t) <= abs(hi_t - t_nom) else hi_t
                )
        source_pts = tuple(mapped_pts)
        cut_start_s = out_nominal[0]
        cut_end_s = cut_start_s + frames / fps_int

    arr = np.frombuffer(run.stdout, dtype=np.uint8).reshape(frames, dst_h, dst_w, 3)
    readonly_frames = _readonly_pixels(arr)

    video_duration_s = frames / fps_int
    if selected_audio is None:
        audio_pair: tuple[object | None, int | None] = (None, None)
        audio_meta = {
            "status": audio_status_default,
            "track_index": None,
            "downmix": downmix,
            "output_channels": 0,
            "output_sample_rate": None,
            "samples": 0,
            "duration_s": 0.0,
            "video_duration_s": video_duration_s,
            "sync_error_ms": 0.0,
        }
    else:
        pcm, audio_meta = _extract_audio_cut(
            local_path,
            track=selected_audio,
            cut_start_s=cut_start_s,
            cut_end_s=cut_end_s,
            video_duration_s=video_duration_s,
            sample_rate=sample_rate,
            downmix=downmix,
            tempo_ratio=speed_ratio if rate_policy == "conform" else Fraction(1, 1),
        )
        audio_pair = (pcm, sample_rate)

    time_map = TimeMapping(
        frames=frames,
        fps=fps_int,
        source_fps=source_fps,
        rate_policy=rate_policy,
        speed_ratio=speed_ratio,
        source_pts=source_pts,
        cut_start_s=cut_start_s,
        cut_end_s=cut_end_s,
        sample_rate=sample_rate,
    )

    provenance = {
        "read_only_ingest": True,
        "source_name": local_path.name,
        "source_sha256": probe.sha256,
        "frames_sha256": _array_digest(readonly_frames),
        "cut": {
            "start_requested_s": float(start),
            "cut_start_s": cut_start_s,
            "cut_end_s": cut_end_s,
            "frames": frames,
            "target_fps": fps_int,
            "source_fps": f"{source_fps.numerator}/{source_fps.denominator}",
            "rate_policy": rate_policy,
            "speed_ratio": f"{speed_ratio.numerator}/{speed_ratio.denominator}",
            "vfr_detected": video.vfr_detected,
        },
        "hdr": hdr_info,
        "framing": framing.to_dict(),
        "time_map": time_map.to_dict(),
        "audio": audio_meta,
        "subtitles": [sub.to_dict() for sub in probe.subtitle_streams],
        "video_filter_chain": vf_str,
    }

    return FilmClip(
        frames=readonly_frames,
        fps=fps_int,
        size=(dst_w, dst_h),
        audio=audio_pair,
        framing=framing,
        time_map=time_map,
        probe=probe,
        provenance=provenance,
    )


@dataclass(frozen=True)
class ReferenceCapacity:
    """Per-model and per-workflow reference slot limits."""

    model: str
    workflow: str
    backend: str
    limits: Mapping[str, int]
    aspect_ratio_bounds: tuple[Fraction, Fraction] | None = None

    def max_for(self, role: str) -> int:
        if role not in REFERENCE_ROLES:
            raise ValueError(f"unknown reference role {role!r}")
        return int(self.limits.get(role, 0))

    def to_dict(self) -> dict:
        return {
            "model": self.model,
            "workflow": self.workflow,
            "backend": self.backend,
            "limits": {role: self.max_for(role) for role in REFERENCE_ROLES},
            "aspect_ratio_bounds": (
                [
                    f"{self.aspect_ratio_bounds[0].numerator}/{self.aspect_ratio_bounds[0].denominator}",
                    f"{self.aspect_ratio_bounds[1].numerator}/{self.aspect_ratio_bounds[1].denominator}",
                ]
                if self.aspect_ratio_bounds is not None
                else None
            ),
        }


def _zero_limits(**overrides: int) -> dict[str, int]:
    base = {role: 0 for role in REFERENCE_ROLES}
    base.update(overrides)
    return base


MODEL_REFERENCE_LIMITS: dict[str, ReferenceCapacity] = {
    "minimax-h3:fl2va": ReferenceCapacity(
        model="minimax-h3",
        workflow="fl2va",
        backend="local",
        limits=_zero_limits(
            first_frame=1,
            last_frame=1,
            temporal_anchor=1,
            semantic_picture=8,
            calibrated_view=8,
        ),
    ),
    "minimax-h3:t2va": ReferenceCapacity(
        model="minimax-h3",
        workflow="t2va",
        backend="local",
        limits=_zero_limits(semantic_picture=8),
    ),
    "minimax-h3:ref2va": ReferenceCapacity(
        model="minimax-h3",
        workflow="ref2va",
        backend="local",
        limits=_zero_limits(native_reference=9),
        aspect_ratio_bounds=(Fraction(1, 4), Fraction(4, 1)),
    ),
    "minimax-h3:runpod": ReferenceCapacity(
        model="minimax-h3",
        workflow="fl2va",
        backend="runpod",
        limits=_zero_limits(first_frame=1, last_frame=1),
    ),
    "wan:t2v": ReferenceCapacity(
        model="wan",
        workflow="t2v",
        backend="local",
        limits=_zero_limits(),
    ),
    "qwen-image:image": ReferenceCapacity(
        model="qwen-image",
        workflow="image",
        backend="local",
        limits=_zero_limits(),
    ),
}

_SINGLE_SLOT_ROLES = frozenset({"first_frame", "last_frame", "temporal_anchor"})
_BATCHABLE_ROLES = frozenset(
    {"native_reference", "calibrated_view", "semantic_picture"}
)


@dataclass(frozen=True)
class ReferenceSlot:
    """Explicitly typed multimodal reference with content digest and coverage metadata."""

    slot_id: str
    role: ReferenceRole
    digest: str
    timestamp_s: float | None = None
    view_id: str | None = None
    camera_position: tuple[float, float, float] | None = None
    view_angle_deg: float | None = None
    coverage_weight: float = 1.0
    aspect_ratio: Fraction | None = None
    label: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.slot_id, str) or not self.slot_id.strip():
            raise ValueError("slot_id must be a non-empty string")
        if self.role not in REFERENCE_ROLES:
            raise ValueError(
                f"unknown reference role {self.role!r}; expected one of {REFERENCE_ROLES}"
            )
        if not isinstance(self.digest, str) or not _SHA256_RE.match(self.digest):
            raise ValueError(
                "digest must be a 64-character lowercase SHA-256 hex string"
            )
        if self.timestamp_s is not None and not _is_finite_real(self.timestamp_s):
            raise ValueError("timestamp_s must be finite when provided")
        if self.camera_position is not None and (
            not isinstance(self.camera_position, tuple)
            or len(self.camera_position) != 3
            or any(not _is_finite_real(v) for v in self.camera_position)
        ):
            raise ValueError("camera_position must be a finite 3-tuple of floats")
        if self.view_angle_deg is not None and not _is_finite_real(self.view_angle_deg):
            raise ValueError("view_angle_deg must be finite when provided")
        if not _is_finite_real(self.coverage_weight) or self.coverage_weight <= 0:
            raise ValueError("coverage_weight must be a finite positive number")
        if self.aspect_ratio is not None and (
            not isinstance(self.aspect_ratio, Fraction) or self.aspect_ratio <= 0
        ):
            raise ValueError("aspect_ratio must be a positive Fraction when provided")

    @classmethod
    def from_array(
        cls,
        slot_id: str,
        role: ReferenceRole,
        array: np.ndarray,
        *,
        timestamp_s: float | None = None,
        view_id: str | None = None,
        camera_position: tuple[float, float, float] | None = None,
        view_angle_deg: float | None = None,
        coverage_weight: float = 1.0,
        label: str | None = None,
    ) -> ReferenceSlot:
        data = np.asarray(array)
        if data.ndim != 3 or data.shape[2] != 3 or data.dtype != np.uint8:
            raise ValueError("expected a uint8 HWC RGB array")
        height, width, _ = data.shape
        if width <= 0 or height <= 0:
            raise ValueError("expected a non-empty RGB image")
        return cls(
            slot_id=slot_id,
            role=role,
            digest=_array_digest(data),
            timestamp_s=timestamp_s,
            view_id=view_id,
            camera_position=camera_position,
            view_angle_deg=view_angle_deg,
            coverage_weight=coverage_weight,
            aspect_ratio=Fraction(width, height),
            label=label,
        )

    @classmethod
    def from_image(
        cls,
        slot_id: str,
        role: ReferenceRole,
        image,
        **kwargs,
    ) -> ReferenceSlot:
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
        return cls.from_array(slot_id, role, rgb, **kwargs)

    @classmethod
    def from_bytes(
        cls,
        slot_id: str,
        role: ReferenceRole,
        payload: bytes,
        *,
        timestamp_s: float | None = None,
        view_id: str | None = None,
        camera_position: tuple[float, float, float] | None = None,
        view_angle_deg: float | None = None,
        coverage_weight: float = 1.0,
        aspect_ratio: Fraction | None = None,
        label: str | None = None,
    ) -> ReferenceSlot:
        if not isinstance(payload, (bytes, bytearray)) or not payload:
            raise ValueError("expected non-empty bytes payload")
        return cls(
            slot_id=slot_id,
            role=role,
            digest=hashlib.sha256(payload).hexdigest(),
            timestamp_s=timestamp_s,
            view_id=view_id,
            camera_position=camera_position,
            view_angle_deg=view_angle_deg,
            coverage_weight=coverage_weight,
            aspect_ratio=aspect_ratio,
            label=label,
        )

    def to_dict(self) -> dict:
        return {
            "slot_id": self.slot_id,
            "role": self.role,
            "digest": self.digest,
            "timestamp_s": self.timestamp_s,
            "view_id": self.view_id,
            "camera_position": (
                list(self.camera_position) if self.camera_position is not None else None
            ),
            "view_angle_deg": self.view_angle_deg,
            "coverage_weight": self.coverage_weight,
            "aspect_ratio": (
                f"{self.aspect_ratio.numerator}/{self.aspect_ratio.denominator}"
                if self.aspect_ratio is not None
                else None
            ),
            "label": self.label,
        }


@dataclass(frozen=True)
class ReferencePlan:
    """Deterministic multimodal reference accounting and per-call batching plan."""

    model: str
    workflow: str
    backend: str
    capacity: ReferenceCapacity
    project_total: int
    project_by_role: Mapping[str, int]
    batches: tuple[tuple[ReferenceSlot, ...], ...]
    consumed_per_call: tuple[int, ...]
    consumed_total: int
    deferred: tuple[ReferenceSlot, ...]
    unique_digests: int

    def to_dict(self) -> dict:
        return {
            "model": self.model,
            "workflow": self.workflow,
            "backend": self.backend,
            "capacity": self.capacity.to_dict(),
            "project_total": self.project_total,
            "project_by_role": dict(self.project_by_role),
            "consumed_per_call": list(self.consumed_per_call),
            "consumed_total": self.consumed_total,
            "deferred_ids": [slot.slot_id for slot in self.deferred],
            "unique_digests": self.unique_digests,
            "batches": [[slot.to_dict() for slot in batch] for batch in self.batches],
        }


def _resolve_capacity(
    model: str,
    workflow: str | None,
    backend: str,
    roles_present: set[str],
    role_limits: Mapping[str, int] | None,
) -> ReferenceCapacity:
    if backend not in ("local", "runpod"):
        raise ValueError(
            f"unsupported backend {backend!r}; expected 'local' or 'runpod'"
        )

    if model == "minimax-h3":
        if backend == "runpod":
            if workflow is not None and workflow != "fl2va":
                raise ValueError(
                    f"runpod backend only supports minimax-h3 'fl2va' keyframes, not {workflow!r}"
                )
            cap = MODEL_REFERENCE_LIMITS["minimax-h3:runpod"]
        elif workflow is None:
            if "native_reference" in roles_present:
                other = roles_present - {"native_reference"}
                if other:
                    raise ValueError(
                        "native_reference (H3 Ref2VA) is incompatible with "
                        f"{sorted(other)}"
                    )
                cap = MODEL_REFERENCE_LIMITS["minimax-h3:ref2va"]
            elif roles_present & {
                "first_frame",
                "last_frame",
                "temporal_anchor",
                "calibrated_view",
            }:
                cap = MODEL_REFERENCE_LIMITS["minimax-h3:fl2va"]
            else:
                cap = MODEL_REFERENCE_LIMITS["minimax-h3:t2va"]
        else:
            key = f"minimax-h3:{workflow}"
            if key not in MODEL_REFERENCE_LIMITS:
                raise ValueError(
                    f"unknown minimax-h3 workflow {workflow!r}; expected 'fl2va', 't2va', or 'ref2va'"
                )
            cap = MODEL_REFERENCE_LIMITS[key]
    elif model == "wan":
        if workflow not in (None, "t2v"):
            raise ValueError(f"unsupported workflow {workflow!r} for model 'wan'")
        cap = MODEL_REFERENCE_LIMITS["wan:t2v"]
    elif model == "qwen-image":
        if workflow not in (None, "image"):
            raise ValueError(
                f"unsupported workflow {workflow!r} for model 'qwen-image'"
            )
        cap = MODEL_REFERENCE_LIMITS["qwen-image:image"]
    else:
        raise ValueError(f"unknown model {model!r}")

    if role_limits is not None:
        merged = dict(cap.limits)
        for role, limit in role_limits.items():
            if role not in REFERENCE_ROLES:
                raise ValueError(f"unknown role in role_limits: {role!r}")
            if type(limit) is not int or limit < 0:
                raise ValueError(f"role_limits[{role!r}] must be a nonnegative integer")
            if limit > cap.max_for(role):
                raise ValueError(
                    f"role_limits[{role!r}]={limit} exceeds model capacity {cap.max_for(role)}"
                )
            merged[role] = limit
        cap = ReferenceCapacity(
            model=cap.model,
            workflow=cap.workflow,
            backend=cap.backend,
            limits=merged,
            aspect_ratio_bounds=cap.aspect_ratio_bounds,
        )
    return cap


def _slot_features(slots: Sequence[ReferenceSlot]) -> list[tuple[float, ...]]:
    n = len(slots)
    has_pos = all(s.camera_position is not None for s in slots)
    has_ang = all(s.view_angle_deg is not None for s in slots)
    has_ts = all(s.timestamp_s is not None for s in slots)

    pos_bounds: list[tuple[float, float]] = []
    if has_pos:
        for axis in range(3):
            vals = [
                s.camera_position[axis] for s in slots if s.camera_position is not None
            ]
            lo, hi = min(vals), max(vals)
            pos_bounds.append((lo, max(hi - lo, 1e-9)))

    ts_lo = ts_span = 0.0
    if has_ts:
        ts_vals = [s.timestamp_s for s in slots if s.timestamp_s is not None]
        ts_lo = min(ts_vals)
        ts_span = max(max(ts_vals) - ts_lo, 1e-9)

    features: list[tuple[float, ...]] = []
    for idx, slot in enumerate(slots):
        vec: list[float] = []
        if has_pos and slot.camera_position is not None:
            for axis in range(3):
                lo, span = pos_bounds[axis]
                vec.append((slot.camera_position[axis] - lo) / span)
        if has_ang and slot.view_angle_deg is not None:
            rad = math.radians(slot.view_angle_deg)
            vec.extend((math.cos(rad), math.sin(rad)))
        if has_ts and slot.timestamp_s is not None:
            vec.append((slot.timestamp_s - ts_lo) / ts_span)
        if not vec:
            vec.append(idx / max(n - 1, 1))
        features.append(tuple(vec))
    return features


def _euclid(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b, strict=True)))


def _select_diverse_subset(
    indexed_slots: Sequence[tuple[int, ReferenceSlot]],
    k: int,
) -> tuple[list[tuple[int, ReferenceSlot]], list[tuple[int, ReferenceSlot]]]:
    """Deterministic farthest-point sampling weighted by visible coverage."""
    if k >= len(indexed_slots):
        return list(indexed_slots), []
    if k <= 0:
        return [], list(indexed_slots)

    slots_only = [slot for _, slot in indexed_slots]
    feats = _slot_features(slots_only)
    remaining = list(range(len(indexed_slots)))

    # Seed with the highest-coverage slot, breaking ties by earliest timestamp / ordinal.
    first_local = max(
        remaining,
        key=lambda i: (
            slots_only[i].coverage_weight,
            -(
                slots_only[i].timestamp_s
                if slots_only[i].timestamp_s is not None
                else float(indexed_slots[i][0])
            ),
            -indexed_slots[i][0],
        ),
    )
    chosen_local = [first_local]
    remaining.remove(first_local)

    while len(chosen_local) < k and remaining:
        best = max(
            remaining,
            key=lambda i: (
                min(_euclid(feats[i], feats[c]) for c in chosen_local)
                * slots_only[i].coverage_weight,
                slots_only[i].coverage_weight,
                -indexed_slots[i][0],
            ),
        )
        chosen_local.append(best)
        remaining.remove(best)

    chosen_set = set(chosen_local)
    # Preserve natural input / timeline order within each batch for deterministic prompt binding.
    selected = [indexed_slots[i] for i in sorted(chosen_set)]
    leftover = [
        indexed_slots[i] for i in range(len(indexed_slots)) if i not in chosen_set
    ]
    return selected, leftover


def plan_references(
    slots: Iterable[ReferenceSlot],
    *,
    model: str = "minimax-h3",
    workflow: str | None = None,
    backend: str = "local",
    max_calls: int | None = None,
    strict_capacity: bool = False,
    allow_loop_endpoints: bool = False,
    role_limits: Mapping[str, int] | None = None,
) -> ReferencePlan:
    """Validate, deduplicate, and deterministically batch multimodal references."""
    if type(strict_capacity) is not bool or type(allow_loop_endpoints) is not bool:
        raise TypeError("strict_capacity and allow_loop_endpoints must be booleans")
    if max_calls is not None and (type(max_calls) is not int or max_calls <= 0):
        raise ValueError("max_calls must be None or a positive integer")

    slot_list = tuple(slots)
    if any(not isinstance(slot, ReferenceSlot) for slot in slot_list):
        raise TypeError("all items in slots must be ReferenceSlot instances")

    seen_ids: set[str] = set()
    by_digest: dict[str, list[ReferenceSlot]] = {}
    for slot in slot_list:
        if slot.slot_id in seen_ids:
            raise ValueError(f"duplicate reference slot_id {slot.slot_id!r}")
        seen_ids.add(slot.slot_id)
        by_digest.setdefault(slot.digest, []).append(slot)

    for digest, group in by_digest.items():
        if len(group) > 1:
            is_loop_pair = (
                allow_loop_endpoints
                and len(group) == 2
                and {group[0].role, group[1].role} == {"first_frame", "last_frame"}
            )
            if not is_loop_pair:
                ids = [s.slot_id for s in group]
                raise ValueError(
                    f"duplicate reference content detected: slots {ids} share identical "
                    f"digest {digest[:12]}... (repeated frames cannot be counted as distinct views)"
                )

    roles_present = {slot.role for slot in slot_list}
    capacity = _resolve_capacity(model, workflow, backend, roles_present, role_limits)

    role_counts = Counter(slot.role for slot in slot_list)
    for role, count in role_counts.items():
        limit = capacity.max_for(role)
        if limit == 0:
            raise ValueError(
                f"reference role {role!r} is unsupported for {capacity.model}:{capacity.workflow} "
                f"(backend={capacity.backend})"
            )
        if role in _SINGLE_SLOT_ROLES and count > limit:
            raise ValueError(
                f"role {role!r} received {count} slots, exceeding single-call limit {limit}"
            )
        if strict_capacity and count > limit:
            raise ValueError(
                f"role {role!r} received {count} slots, exceeding strict per-call limit {limit}"
            )

    if capacity.aspect_ratio_bounds is not None:
        lo_ar, hi_ar = capacity.aspect_ratio_bounds
        for slot in slot_list:
            if (
                slot.role == "native_reference"
                and slot.aspect_ratio is not None
                and not (lo_ar <= slot.aspect_ratio <= hi_ar)
            ):
                raise ValueError(
                    f"native_reference {slot.slot_id!r} aspect ratio {slot.aspect_ratio} "
                    f"outside supported bounds [{lo_ar}, {hi_ar}]"
                )

    if not slot_list:
        return ReferencePlan(
            model=capacity.model,
            workflow=capacity.workflow,
            backend=capacity.backend,
            capacity=capacity,
            project_total=0,
            project_by_role={},
            batches=(),
            consumed_per_call=(),
            consumed_total=0,
            deferred=(),
            unique_digests=0,
        )

    # Separate single-shot anchors from batchable multi-slot roles.
    anchors = [
        (idx, slot)
        for idx, slot in enumerate(slot_list)
        if slot.role in _SINGLE_SLOT_ROLES
    ]
    pools: dict[str, list[tuple[int, ReferenceSlot]]] = {
        role: [(idx, slot) for idx, slot in enumerate(slot_list) if slot.role == role]
        for role in REFERENCE_ROLES
        if role in _BATCHABLE_ROLES and role_counts.get(role, 0) > 0
    }

    if not pools:
        needed_calls = 1
    else:
        needed_calls = max(
            math.ceil(len(items) / capacity.max_for(role))
            for role, items in pools.items()
        )
    scheduled_calls = (
        needed_calls if max_calls is None else min(needed_calls, max_calls)
    )

    batches: list[tuple[ReferenceSlot, ...]] = []
    remaining_pools = {role: list(items) for role, items in pools.items()}
    for call_idx in range(scheduled_calls):
        chosen: list[tuple[int, ReferenceSlot]] = []
        if call_idx == 0:
            chosen.extend(anchors)
        for role in REFERENCE_ROLES:
            if role not in remaining_pools or not remaining_pools[role]:
                continue
            limit = capacity.max_for(role)
            selected, leftover = _select_diverse_subset(remaining_pools[role], limit)
            chosen.extend(selected)
            remaining_pools[role] = leftover
        chosen.sort(key=lambda pair: pair[0])
        batches.append(tuple(slot for _, slot in chosen))

    deferred_pairs: list[tuple[int, ReferenceSlot]] = []
    for leftover in remaining_pools.values():
        deferred_pairs.extend(leftover)
    deferred_pairs.sort(key=lambda pair: pair[0])
    deferred = tuple(slot for _, slot in deferred_pairs)

    consumed_per_call = tuple(len(batch) for batch in batches)
    return ReferencePlan(
        model=capacity.model,
        workflow=capacity.workflow,
        backend=capacity.backend,
        capacity=capacity,
        project_total=len(slot_list),
        project_by_role=dict(role_counts),
        batches=tuple(batches),
        consumed_per_call=consumed_per_call,
        consumed_total=sum(consumed_per_call),
        deferred=deferred,
        unique_digests=len(by_digest),
    )


__all__ = [
    "DOWNMIX_MODES",
    "FIT_MODES",
    "H3_AUDIO_LATENTS_PER_SECOND",
    "H3_AUDIO_SAMPLE_RATE",
    "H3_CANVAS_HD",
    "H3_CANVAS_SMALL",
    "HDR_POLICIES",
    "MODEL_REFERENCE_LIMITS",
    "RATE_POLICIES",
    "REFERENCE_ROLES",
    "AudioStreamInfo",
    "FilmClip",
    "FramingTransform",
    "MediaProbe",
    "ReferenceCapacity",
    "ReferencePlan",
    "ReferenceRole",
    "ReferenceSlot",
    "SubtitleStreamInfo",
    "TimeMapping",
    "VideoStreamInfo",
    "hdr_ffmpeg_filter",
    "ingest_clip",
    "plan_references",
    "probe_media",
]
