# Engineering Review & Support Matrix

This document records the current SDK capabilities, the strict model-internal editing boundary, audio operating modes, known rejections, and the separation between offline tests, real GPU runs, and independent visual/auditory review.

## 1. Model & workflow support matrix

| Model | Pinned revision | Canvas & clock | Workflows | Local backend | RunPod inline worker |
| --- | --- | --- | --- | --- | --- |
| **MiniMax-H3** (`MiniMaxAI/MiniMax-H3`) | `12253298adb81e36757eabebb81d2ba1c0cc70cc` | `384×256` or `1344×768`, `124..345` frames (`17*n + 5`, `5.17..14.38 s`, default `124`) @ 24 fps (`37..102` video latents, `207..575` audio latents), `MiniMaxH3Scheduler` | `t2va`, `fl2va`, `ref2va`, `vae` | Generation (`renoise`, `transport`), variable duration (`h3_model(seconds=...\|frames=...)`, CLI `--seconds`/`--frames`), shot ops (`reframe`, `reframe-fast`, `change-setting`, `continue`, `move-object`), `first_frame` / `last_frame`, semantic `pictures`, native `references` (1–9 via `transformer_ref`), calibrated `views`, Python `hook`, `audio` (default 32 kHz stereo), `audio_hook`, `capture`, `int8_offload`, joint `checkpoint` (`t2va` text-only) | Generation (`renoise`, `transport`), variable duration (`124..345` frames), `first_frame` / `last_frame`, `audio` (or `audio=False` / `--no-audio`), 6,000,000-byte media cap; **no** source shots, `pictures`, `references`, `views`, hooks, `capture`, `checkpoint`, or `int8_offload` |
| **MiniMax-H3 Community INT8** (`abhishekchohan/minimax-h3-int8`) | `b06d1d16e2c113035df3d21b05a619a9a9d194bb` | Same H3 canvas & clock | Same H3 workflows (`LSP_H3_COMMUNITY_ONLY=1`) | Pre-quantized `torchao` INT8 v2 transformer + Qwen3-VL text encoder with group offloading, FP32 `vae` / `audio_vae`; no fallback to upstream weights when `LSP_H3_COMMUNITY_ONLY=1` is set | Local-only (not used by inline RunPod worker) |
| **Wan 2.1 T2V 1.3B** (`Wan-AI/Wan2.1-T2V-1.3B-Diffusers`) | `0fad780a534b6463e45facd96134c9f345acfa5b` | `384×256`, 17 frames @ 8 fps, `UniPCMultistepScheduler` (flow sigmas) | `t2v` | Generation (`renoise`, `transport`), Python `hook`, `capture`, external attention | Generation (`renoise`, `transport`), 6,000,000-byte media cap; no hooks or capture |
| **Qwen-Image** (`Qwen/Qwen-Image`) | `75e0b4be04f60ec59a75f475837eced720f823b6` | `384×256`, 1 frame, `FlowMatchEulerDiscreteScheduler` | `image` | Generation (`renoise`, `transport`), Python `hook`, `capture` | Generation (`renoise`, `transport`), 6,000,000-byte media cap; no hooks or capture |

Use `lsp models support <name> [--backend local|runpod]` or `lsp.preflight(...)` to verify a request against this contract before loading weights or submitting a remote job.

### Feature surface comparison (MiniMax H3)

| Capability | Local Python / CLI | RunPod inline worker | Notes |
| --- | --- | --- | --- |
| Post-step video hooks (`hook`) | Yes | No | Trusted local code only |
| Portable attention / text cues | Yes (`t2va`, `fl2va`, guided shots) | Yes (`t2va`, `fl2va`) | Rejected on `ref2va`; skipped when `repair` has zero editable cells |
| Variable native duration (`h3_model(seconds=...\|frames=...)`, `--seconds` / `--frames`) | Yes (`124..345` frames) | Yes (subject to 6 MB cap) | `17 * n + 5` (`5.17..14.38 s` @ 24 fps, default `124`); `37..102` video latents, `207..575` audio latents |
| Native audio decoding (32 kHz stereo) | Default (`--no-audio` to mute) | Default (`--no-audio` to mute) | `[2, 32, 207..575]` 40 Hz audio latents (`207` for default 124 frames @ 24 fps) |
| Audio latent hooks (`audio_hook`) & [sound control](sound.md) | Yes (local H3 generation with audio) | No | Protects condition rows; operates on `[2, 32, 207..575]` grid |
| Joint pause/resume (`lsp.checkpoint`) | Yes (`t2va` text-only) | No | Schema `lsp.h3-t2va/v2`; locks `audio: bool` and dual Euler clocks |
| Capture (`--capture`) | Yes | No | Saves `sample.safetensors`, optional `release.safetensors`, and `audio_latents.safetensors` when audio is active |
| INT8 weight-only offload (`--int8-offload`) | Yes (`int8` extra) | No | Upstream quantization or community INT8 snapshot |
| Calibrated multi-view routing (`lsp.from_views`) | Yes (`vae.normalized_latents`) | No | No RGB draft projection; routes encoded reference latents only |

## 2. Strict latent-only boundary & verification ledger

All SDK edits execute strictly inside the frozen model: VAE intermediate features (`encoder.conv_in`), normalized latent grids (`vae.normalized_latents`), attention weights, denoising timesteps/noise schedules, audio latent grids, and frozen-decoder latent gradient updates.

- **Frozen parameters:** Every execution hashes model parameters before and after (`weights_before == weights_after`), including `torchao` INT8 tensor wrappers and scales.
- **Read-only RGB boundary:** Original frames and decoded frames are read-only inputs for segmentation, depth, tracking, calibration, loss computation, and measurement. `Result` hashes decoded frames before delivery encoding (`decoded_frames_sha256`) and refuses to save if frames were mutated. Post-decode RGB edge/seam blending, pixel compositing, RGB draft re-encoding, and visual overlays inside delivered renders are prohibited.
- **Historical mixed-pixel runs do not certify latent-only acceptance:** Earlier gallery MP4s and runs recorded in [historical GPU checks](gpu-check.md) included post-decode RGB edge corrections and predate native audio decoding. They remain historical documentation only.

### Verification ledger

Implementation, offline unit tests, real remote GPU runs, and independent visual/auditory review are tracked separately. Passing one tier never substitutes for a higher tier.

| Tier | Scope | What it verifies | What it does **not** establish |
| --- | --- | --- | --- |
| **1. Offline unit tests (CPU)** | `python -m unittest discover -s tests` | Pydantic contracts, preflight & capability matrix, latent-only guards, legacy capture rejection, replay checks (`weights_source`, `int8_offload`, `audio`), audio mux/join clocks, sound latent window isolation, fail-closed media ingest, joint checkpoint v2 exactness on synthetic/random small CPU models, registry sequence prefix assembly, `scripts/colab.py` bundle/sync/safety invariants | Pretrained weight visual quality, motion fidelity, auditory realism, CUDA/BF16 numerical parity, VRAM usage |
| **2. Real remote GPU execution** | Pinned weights on BF16 CUDA host (e.g. Colab A100/H100/G4 via `scripts/colab.py`) | Real weight loading & frozen-hash parity, actual intervention step execution, memory/timing telemetry, saved `video.mp4` / `sequence.mp4` / `sample.safetensors` / `audio_latents.safetensors` / `run.json` integrity | Perceptual artifact absence, subject identity preservation, natural audio sync, generalization to unseen footage |
| **3. Independent visual & auditory review** | Saved output MP4s inspected outside the render path (`lsp observe`, synchronized comparisons, listening checks) | Observed trajectory & contact errors vs plan, vacated region cleanliness, heading/support/shadow/occlusion order, static background landmarks, real stereo channels/sample rate, onset/tail timing, event sync, and cut/continuation boundaries | Must be re-verified on each fresh export after code, model, or quantization changes |

### Current GPU verification status

- **First real Colab A100 technical pass (`alpine-1207`) — Tier 2 technical execution passed, Tier 3 auditory prompt-adherence noted:** Executed on a real Colab A100 CUDA host with pinned MiniMax-H3 weights (`124` frames, `1344×768`, `24` fps, native `32 kHz` stereo audio decoded and muxed). Joint video+audio checkpoint pause/resume verified cleanly and model parameter digests matched identically before and after execution (`weights_before == weights_after`). **Auditory prompt-adherence note:** despite a `"No music"` instruction in the prompt, the generated audio still contained quiet background strings; this pass certifies technical pipeline execution and checkpoint/frozen-weight integrity only, not prompt adherence or perceptual acceptance.
- **Pending real-GPU visual & module checks:** Real-GPU validation and independent Tier 3 visual/auditory review remain **pending** for variable native H3 durations above `124` frames (`124..345`), latent-only shot edits (`reframe`, `change-setting`, `continue`, `move-object`), continuous spatio-temporal scheduling & hole completion, trajectory/KV attention steering, latent sound editing, and decoder-gradient refinement under current model-only code.

## 3. Audio modes

Decoding audio is distinct from preserving source audio and distinct from controllable latent sound editing.

| Mode | Trigger | How it works | Recorded `audio_source` / artifacts |
| --- | --- | --- | --- |
| **Preserve source audio** | Source-clip edits & continuations with a local soundtrack | Reads aligned source PCM (`read_audio`), joins segments on the exact frame clock (`join_audio`), and muxes into `video.mp4` / `sequence.mp4` with `-c:v copy` (video packets unchanged) | `"source"` (or `"sequence"` on joined `sequence.mp4`); fails closed on multichannel (>2 ch) or >50 ms drift |
| **Native joint generation** | Default on MiniMax H3 generation (`audio=True`) | Joint denoiser generates `[2, 32, 207..575]` 40 Hz audio latents (`207` for default `124` frames, `405` for `243` frames, `575` for `345` frames) alongside `124..345` video frames; native `audio_vae` decodes 32 kHz stereo float32 PCM and muxes AAC into `video.mp4` | `"generated"`; with `--capture`, saves `audio_latents.safetensors` + SHA-256 |
| **Latent sound editing** | `audio_hook=` / `lsp.sound` (see [sound control](sound.md)) | Edits `[2, 32, 207..575]` 40 Hz stereo audio latents inside the frozen H3 pipeline while protecting condition rows and unselected windows; supports video-locked sound edits, audio-locked motion edits, and direct audio latent decode/reuse | `"generated"` + `audio_events` in `run.json`; requires local H3 with audio enabled |
| **Explicit mute** | `--no-audio` or `audio=False` | Drops `decode.audio` while keeping both streams in the joint denoiser; produces a silent MP4 | `"silent"`; checkpoint v2 records `checkpoint_audio: false` |

## 4. Known boundaries & explicit rejections

The SDK fails closed before loading weights or writing artifacts in the following cases:

- **Unsupported reference combinations and model-specific flags:**
  - `Ref2VA` (`references`, 1–9 PIL images with aspect ratio 1:4–4:1) rejects `first_frame`, `last_frame`, semantic `pictures`, shot programs, attention selections, and clean anchors.
  - Prompt tags `<Picture N>` must map to bound inputs (`references`, `pictures`, or timed keyframes); unbound `<Picture N>`, `<Video N>`, and `<Audio N>` tags fail preflight.
  - Calibrated views (`lsp.viewguide`) are separate from semantic pictures and native references; translating a view without axial depth or rendering with missing coverage and no `Redraw` fails explicitly.
  - `--no-audio` (`audio=False`), `--int8-offload`, `--seconds`, and `--frames` are rejected on non-H3 models (`wan`, `qwen-image`), and H3 durations outside `124..345` frames (`5.0..15.0 s`) fail closed.
  - RunPod rejects source clips, `pictures`, `references`, custom hooks, `audio_hook`, `capture`, and `int8_offload`.
- **Replay, checkpoint, and legacy capture mismatches:**
  - Legacy capture directories with nonempty `sample_stage` or nonzero `rgb_seam_width` are rejected as sources for model-only edits.
  - `lsp replay` rejects mismatches in capability digest, inputs, SDK source digest, ordered `keyframes`/`pictures`/`references`, `weights_source`, `int8_offload`, or `audio` mode before loading weights.
  - `lsp.checkpoint.pause` / `resume` supports local MiniMax H3 `t2va` text-only runs with deterministic Euler schedules (shifts 12 and 3) and rejects keyframes, pictures, references, shot programs, attention selections, DiT caches, custom hooks, or audio-mode changes at resume.
- **Empty repair regions skipping attention:**
  - When `reframe` or `move-object` with `repair` yields zero unprotected editable cells, denoising is skipped (`repair_skipped` recorded in `run.json`), attention selections/cues do not run (reported explicitly as skipped rather than active), and semantic pictures raise an error rather than being silently ignored.
- **Fail-closed media ingest ([media.md](media.md)):**
  - Source media is strictly read-only. Non-local URLs, playlist/script demuxers (`hls`, `concat`, `sdp`, `tty`, `applehttp`, `#EXTM3U`, `ffconcat`), variable frame rates (VFR), Dolby Vision Profile 5 (IPTPQc2 lacking an HDR10 or HLG base layer), unsupported HDR/color spaces without explicit mapping, multichannel (>2 channel, e.g. 5.1) audio streams, >50 ms audio start offset or drift, and frame-count/clock mismatches fail closed rather than silently dropping frames, stretching aspect ratio, discoloring HDR, or discarding audio.
- **Long-sequence continuity boundaries ([registry.md](registry.md)):**
  - Multi-continuation sequences preserve the full accumulated prefix and synchronized audio (e.g., two 124-frame `continue` steps with 22-frame overlap yield 328 frames), and subsequent single-segment edits preserve earlier prefix frames. Cuts where `cut < incoming_overlap` (or `overlap > after_frames`) are rejected explicitly.
- **Unverified deployment surfaces:**
  - Live RunPod Serverless Docker builds/queues and hosted Studio REST API deployments are not verified by the offline test suite; validate on target infrastructure with run reports before production use.
