# Sound Latent Programming (`lsp.sound`)

`lsp.sound` provides latent-only editing, dual-stream conditioning, frozen Audio-VAE
spectral refinement, and read-only diagnostics for MiniMax-H3's stereo 40 Hz audio stream.
All edits run inside the frozen Audio-VAE or joint denoiser latents; PCM waveforms are
never spliced, mixed, or post-processed to implement an edit.

## Dual-Clock Mapping

MiniMax-H3 synchronizes three clocks across a standard 124-frame clip:

| Stream | Rate | Standard H3 Length | Shape |
| --- | --- | --- | --- |
| Video frames | 24 fps | 124 frames (`5.167 s`) | `(124, H, W, 3)` |
| Audio latents | 40 Hz (`H3_AUDIO_LATENT_RATE`) | 207 slots (`H3_AUDIO_LATENT_FRAMES`) | `(2, 32, 207)` float32 |
| Stereo PCM | 32 kHz (`H3_AUDIO_SAMPLE_RATE`) | 165,600 samples (`800` samples/slot) | `(2, 165600)` float32 |

Use the deterministic clock converters to map between clocks:

- `seconds_to_slot(seconds)` / `slot_to_seconds(slot)`
- `frame_to_slot(frame, *, fps=24, lead_slots=0)` / `slot_to_frame(slot, *, fps=24, lead_slots=0)`
- `slot_to_sample(slot)` / `sample_to_slot(sample)`
- `frame_span_to_slots(start_frame, stop_frame, *, fps=24, lead_slots=0, total=None)`

With `lead_slots=8` (0.2 s attack anticipation), video frames `[18, 46, 80]` map to audio
latent slots `[22, 69, 125]`.

## `AudioSample` & Frozen Audio-VAE Encode / Decode

`AudioSample` stores normalized CPU `float32` stereo audio latents of shape `(2, 32, T)`:

```python
from lsp.sound import AudioSample, decode_audio, encode_audio

sample = encode_audio(pipe.audio_vae, stereo_waveform)
digest = sample.save("sound.safetensors")
reloaded = AudioSample.load("sound.safetensors", expected_digest=digest)

waveform, sample_rate = decode_audio(pipe.audio_vae, reloaded)
```

- `encode_audio` and `decode_audio` verify that `audio_vae` is frozen in `eval()` mode
  and apply `(z - latents_mean) / latents_std` and `z * latents_std + latents_mean`
  matching Diffusers' `AutoencoderKLMiniMaxH3Audio`.
- `AudioSample.save` and `AudioSample.load` delegate to `lsp.audio.save_audio_latents`
  and `lsp.audio.load_audio_latents` (`lsp.h3-audio/v1`, `O_EXCL`, `0o600`, SHA-256).

## Direct Latent Audio Editing (Zero Diffusion Steps)

Build a seamless room-tone latent bed and place donor sound events aligned to video
frames without running the DiT:

```python
from lsp.sound import align_events, decode_audio, tile_room_tone

bed = tile_room_tone(source_audio, start=0, stop=20, total=207)
edited, report = align_events(
    bed,
    donor_audio,
    frames=[18, 46, 80],
    gains=[1.0, 0.9, 0.85],
    fps=24,
    lead_slots=8,
    fade_in=2,
    fade_out=4,
    protect=protect_mask,  # optional bool [2, 207]
)
waveform, sr = decode_audio(pipe.audio_vae, edited)
```

- `select_window(sample, start, stop)` slices `[2, 32, stop - start]`.
- `tile_room_tone(sample, *, start, stop, total=207)` tiles `concat(room, reverse(room))`
  so turnaround and repeat boundaries have zero latent discontinuity.
- `retime_audio(window, *, target_slots)` linearly interpolates latent slots in time.
- `fade_envelope(length, *, fade_in=0, fade_out=0, kind="cosine")` creates a smooth
  `[1, 1, length]` blend envelope in `[0, 1]`.
- `insert_audio(...)` and `align_events(...)` enforce `protect` masks strictly and verify
  zero change outside editable slots (`report["untouched_verified"] == True`).

## Dual-Stream Locking & Windowed Conditioning

Lock one stream while editing the other during `Runtime.execute`:

```python
from lsp.sound import audio_release, lock_video, reuse_audio

# Lock video, regenerate only audio slots [40, 110)
release = audio_release([(40, 110)], total=207, ramp=4)
result = runtime.execute(
    request,
    hook=lock_video(video_sample, seed=request.seed, clean=True),
    audio_hook=audio_sample.guide(release, seed=101),
    capture=True,
)

# Lock sound, edit video
result = runtime.execute(
    request,
    hook=video_edit_hook,
    audio_hook=audio_sample.lock(seed=101),
    capture=True,
)

# Transfer donor audio latents on the final clean step (audio_sigma == 0)
result = runtime.execute(
    request,
    hook=lock_video(video_sample, seed=request.seed, clean=True),
    audio_hook=reuse_audio(donor_audio, windows=[(22, 69)], strength=1.0, ramp=2),
    capture=True,
)
```

## Frozen Audio-VAE Spectral Adam Refinement

Fit audio latents to a target waveform spectrum using Adam gradients through the frozen
Audio-VAE decoder while locking unselected slots and bounding the L∞ latent shift:

```python
from lsp.sound import refine_audio

refined, report = refine_audio(
    pipe.audio_vae,
    edited,
    target_waveform,
    mask=editable_mask,  # bool or [0, 1] float tensor of shape [2, T] or [T]
    iterations=28,
    lr=0.05,
    max_delta=0.25,
    fft_sizes=(256, 512, 1024),
)
```

`refine_audio` evaluates multi-resolution STFT linear + log-magnitude `spectral_loss`
inside `torch.inference_mode(False)` and `torch.enable_grad()`, restricts gradients and
updates strictly to `mask`, clamps `delta` to `[-max_delta, max_delta]`, and applies the
update only on strict loss improvement (`keep_best`).

## Read-Only Audio Diagnostics

```python
from lsp.sound import inspect_audio

metrics = inspect_audio(waveform, 32000, windows_s=[(0.55, 1.725)])
```

Returns a JSON-serializable dictionary with `channels`, `sample_rate`, `samples`,
`duration_s`, `rms_per_channel`, `peak_per_channel`, `clipping_samples`,
`stereo_correlation`, `window_rms` (including `onset_rms` and `tail_rms`), and
`boundary_clicks` (max adjacent sample jump at each requested window boundary).
