# Film Media Ingest & Reference Accounting

`lsp.media` prepares local film files strictly for frozen-model input. It
performs read-only inspection, aspect-ratio-preserving framing, explicit HDR
tone mapping, rational timebase and audio alignment, and multimodal reference
planning. Source files are never modified, decoded pixels are returned
read-only, and no pixel-based edits are implemented here.

## Read-only media probing

`probe_media(path, *, sha256=False, sample_frames=120)` validates that `path`
is an existing local file, invokes `imageio-ffmpeg` with
`-protocol_whitelist file`, and returns a frozen `MediaProbe` containing:

- `video` (`VideoStreamInfo | None`): oriented display dimensions (`width`,
  `height`), raw coded dimensions (`coded_width`, `coded_height`), rational
  `sar`, `dar`, `avg_fps`, `r_fps`, `timebase`, `duration`, `pix_fmt`, color
  metadata (`color_primaries`, `color_transfer`, `color_space`, `color_range`),
  `is_hdr`, `rotation`, and `vfr_detected`.
- `audio_streams` (`tuple[AudioStreamInfo, ...]`): 0-based `index`, container
  `stream_index`, `codec`, `sample_rate`, `channels`, `channel_layout`,
  `language`, and `title`.
- `subtitle_streams` (`tuple[SubtitleStreamInfo, ...]`): 0-based `index`,
  container `stream_index`, `codec`, `timebase`, `language`, and `title`.
- `sha256`: optional file SHA-256 digest (always computed on `ingest_clip` by
  default).

```python
from lsp.media import probe_media

info = probe_media("film.mkv", sha256=True)
print(info.video.width, info.video.height, info.video.avg_fps, info.video.is_hdr)
```

No external `ffprobe` binary is required; stream headers, decoded frame
metadata (`showinfo`), and packet timestamps (`framehash`) come directly from
the bundled `imageio-ffmpeg` binary. Container timebase quantization (such as
1 ms ticks in Matroska for `24000/1001` CFR) is handled without false VFR
positives.

## Aspect-preserving framing & reversible coordinates

`FramingTransform` maps between source coordinates and an H3 canvas such as
`(1344, 768)` or `(384, 256)` without distortion. Silent stretching is
forbidden:

- `fit="letterbox"` scales uniformly while honoring `sar`/`dar` and pads with
  an explicit `pad_color` (default `"black"`), preserving the full field of
  view.
- `fit="crop"` scales uniformly and crops either centered or from an explicit
  normalized `crop_box=(left, top, right, bottom)` whose display aspect ratio
  matches the canvas (mismatched boxes fail closed). Use
  `FramingTransform.crop_around(...)` to build an aspect-matched crop around a
  target center.

Every transform exposes reversible normalized coordinate conversions and the
exact deterministic FFmpeg filter string:

```python
from lsp.media import FramingTransform

framing = FramingTransform.build((3840, 1740), (1344, 768), fit="letterbox")
canvas_box = framing.source_to_canvas_box((0.427, 0.500, 0.467, 0.568))
source_box = framing.canvas_to_source_box(canvas_box)
```

`ffmpeg_filter()` converts to `rgb24` before cropping, scaling, and padding so
odd pixel coordinates are never shifted by 4:2:0 chroma subsampling.

## Explicit HDR color mapping

When `probe.video.is_hdr` is `True` (`smpte2084` PQ, `arib-std-b67` HLG,
`smpte428`, or `bt2020` primaries/colorspace), `ingest_clip(..., hdr=None)`
fails closed rather than silently clipping to SDR. Supply an explicit `hdr`
policy:

- `"tonemap_hable"`
- `"tonemap_mobius"`
- `"tonemap_reinhard"`
- `"tonemap_clip"`
- `"linear_bt709"`

Each policy builds an explicit `zscale` (+ `tonemap`) linear-light conversion
chain into BT.709 `rgb24` and records the detected metadata, nominal peak
luminance, and exact filter string in `clip.provenance["hdr"]`.

## Timebase, rate policies, audio alignment & `TimeMapping`

`ingest_clip(...)` extracts a read-only `(frames, H, W, 3)` `uint8` `FilmClip`
and aligned channel-first `float32` PCM audio `[C, N]`:

```python
from lsp.media import ingest_clip

clip = ingest_clip(
    "cinema_hdr.mkv",
    start=12.5,
    frames=124,
    target_fps=24,
    size=(1344, 768),
    fit="letterbox",
    hdr="tonemap_hable",
    rate_policy="conform",
    audio_track="auto",
    downmix="stereo",
    sample_rate=32000,
)
```

Rate policies:

- `"exact"`: requires CFR matching `target_fps`; rejects `24000/1001`, 30 fps,
  and VFR sources.
- `"conform"`: 1:1 frame extraction without drops or duplicates for near-target
  cinema CFR rates within ±5% (e.g. `24000/1001` → `24` with exact
  `speed_ratio = 1001/1000`). Applies the identical `atempo` ratio to the cut
  audio so A/V stays synchronized. Rejects VFR and rates outside ±5%.
- `"resample"`: explicit CFR resampling to `target_fps` for VFR or non-cinema
  rates (e.g. 30/60 fps), recording the matched original `source_pts` per
  output frame.

Audio rules:

- `audio_track=None`: explicit mute (`clip.audio == (None, None)`).
- `audio_track="auto"` or 0-based `int`: selects the audio track. Multi-channel
  tracks (`> 2` channels, e.g. 5.1 E-AC-3) fail closed unless `downmix="stereo"`
  or `downmix="mono"` is explicitly specified.
- Extracted PCM is verified finite and within 50 ms of the video cut duration.

`clip.time_map` (`TimeMapping`) bidirectionally maps:

- output frame (`0..123`) ↔ output seconds ↔ original `source_pts`
- output frame ↔ H3 causal video latent slice (`0..36`, 1-4-4-4-4 windows)
- output frame ↔ H3 audio latent frame (`0..206`, 40 latents/s = 800 samples
  at 32 kHz)
- output frame / audio latent ↔ audio sample index

`clip.provenance` is JSON-serializable and records the source SHA-256, frame
array SHA-256, cut bounds, rate/conform ratio, HDR chain, framing transform,
audio sync report, and probed subtitle metadata.

## Multimodal reference accounting & batching

`ReferenceSlot` and `plan_references(...)` keep reference roles distinct and
fail closed on unsupported combinations or repeated frames:

- Roles: `"first_frame"`, `"last_frame"`, `"temporal_anchor"`,
  `"semantic_picture"`, `"calibrated_view"`, `"native_reference"`,
  `"reference_video"`, `"reference_audio"`.
- Per-model capacities (`MODEL_REFERENCE_LIMITS`):
  - `minimax-h3:fl2va`: up to 1 `first_frame`, 1 `last_frame`, 1
    `temporal_anchor`, 8 `semantic_picture`, 8 `calibrated_view`.
  - `minimax-h3:ref2va`: up to 9 `native_reference` (aspect ratio in `[1/4, 4/1]`),
    incompatible with keyframes, pictures, anchors, or calibrated views.
  - `minimax-h3:runpod`: timed keyframes (`first_frame`, `last_frame`) only.
  - `reference_video` and `reference_audio` fail closed as outside the current
    H3 adapter contract.
- Duplicate content detection: slots sharing an identical SHA-256 content
  digest are rejected so repeated frames cannot be counted as distinct views
  (opt in with `allow_loop_endpoints=True` only for identical `first_frame` and
  `last_frame` loop shots).
- Multi-call batching: when a project supplies more views than one call accepts
  (for example, 16 camera views for a scene walk), `plan_references(...)`
  deterministically selects batches via coverage-weighted farthest-point
  sampling over camera pose, view angle, and timestamp, reporting
  `project_total`, `consumed_per_call`, `consumed_total`, and any `deferred`
  slots when capped by `max_calls`. Pass `strict_capacity=True` to reject
  single-call overflow instead of batching.
