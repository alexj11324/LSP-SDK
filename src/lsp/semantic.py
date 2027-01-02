"""Route prompt fragments to moving H3 patches and release their source latents."""

import hashlib
from contextlib import contextmanager

import torch
from pydantic import Field

from .contracts import H3_MAX_FRAMES, Contract, is_valid_h3_frames
from .regions import _cover, _windows


class _Region(Contract):
    phrase: str = Field(min_length=1, pattern=r"\S")
    mask: object
    strength: float = Field(ge=2**-126, le=1)
    bias: float = Field(ge=2**-126, le=255 * 2**120)
    frames: tuple[int, int] | None = None


def _shifted_sigma_schedule(steps: int, shift: float = 12.0) -> list[float]:
    base = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float32)
    sigmas = shift * base / (1.0 + (shift - 1.0) * base)
    return [float(s) for s in torch.unique_consecutive(sigmas)]


def _has_released_step(
    steps: int, start: int, stop: int, strength: float, *, shift: float = 12.0
) -> bool:
    sigmas = _shifted_sigma_schedule(steps, shift=shift)
    if strength <= 0.0:
        return False
    thr = (
        1.0
        if strength == 1.0
        else float(
            torch.tensor(
                (shift * strength) / (1.0 + (shift - 1.0) * strength),
                dtype=torch.float32,
            )
        )
    )
    return any(sigmas[i + 1] <= thr for i in range(start, min(stop, len(sigmas) - 1)))


class Appearance:
    """One H3 prompt with separate strength and attention for each region."""

    def __init__(self, prompt, *, steps, layers=(0,), start=0, stop=None):
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 1000:
            raise ValueError("expected a nonempty prompt of up to 1000 characters")
        stop = steps if stop is None else stop
        if (
            any(type(i) is not int for i in (start, stop, steps))
            or not 2 <= steps <= 50
            or not 0 <= start < stop <= steps
        ):
            raise ValueError("invalid H3 attention step interval")
        if (
            not isinstance(layers, (list, tuple))
            or not layers
            or any(type(i) is not int or not 0 <= i < 50 for i in layers)
            or len(set(layers)) != len(layers)
        ):
            raise ValueError("select distinct MiniMax-H3 block indices")
        self.prompt, self.steps = prompt, steps
        self.layers, self.start, self.stop = tuple(layers), start, stop
        self._regions, self._protected = [], []

    def region(self, phrase, mask=None, *, strength=0.65, bias=1.5, frames=None):
        """Assign a prompt phrase to a boolean FHW track, optionally within [first, stop)."""
        region = _Region(
            phrase=phrase,
            mask=mask,
            strength=strength,
            bias=bias,
            frames=frames,
        )
        if region.frames is not None:
            first, stop = region.frames
            if not 0 <= first < stop <= H3_MAX_FRAMES:
                raise ValueError("invalid region frame interval")
        left = self.prompt.find(phrase)
        if left < 0 or self.prompt.find(phrase, left + 1) >= 0:
            raise ValueError("phrase must occur exactly once in the prompt")
        for other in self._regions:
            pos = self.prompt.index(other.phrase)
            if pos < left + len(phrase) and left < pos + len(other.phrase):
                raise ValueError("regional prompt phrases must not overlap")
        if not _has_released_step(self.steps, self.start, self.stop, region.strength):
            raise ValueError(
                f"no active released H3 denoising steps in [{self.start}, {self.stop}) "
                f"for {region.phrase!r} at strength={region.strength}"
            )
        self._regions.append(region)
        return self

    def protect(self, mask):
        """Exclude every H3 patch touched by this track from the sampling edit."""
        if mask is None:
            raise ValueError("provide a protection mask")
        self._protected.append(mask)
        return self

    def compile(self, shape, *, protect=None, resolve=None):
        """Resolve output-view FHW masks before inference. Later regions take precedence."""
        if not self._regions:
            raise ValueError("appearance requires at least one region")
        n, h, w = shape
        if (
            not is_valid_h3_frames(n)
            or min(h, w) < 32
            or h % 32
            or w % 32
            or h * w > 1344 * 768
        ):
            raise ValueError(
                "expected a valid H3 frame count (124..345, 17*n+5) on a 32-pixel patch grid"
            )

        def field(value):
            data = resolve(value, shape) if resolve is not None else value
            mask = torch.as_tensor(data, device="cpu")
            if mask.dtype != torch.bool or mask.shape != shape:
                raise ValueError("expected a matching boolean FHW mask")
            return mask

        windows = _windows(n)
        owner = torch.zeros((len(windows), h // 32, w // 32), dtype=torch.long)
        resolved_frames = []
        for i, region in enumerate(self._regions, 1):
            first, stop = (0, n) if region.frames is None else region.frames
            if not 0 <= first < stop <= n:
                raise ValueError("invalid region frame interval")
            resolved_frames.append((first, stop))
            if region.mask is None:
                for j, span in enumerate(windows):
                    if span.start < stop and span.stop > first:
                        owner[j] = i
            else:
                mask = field(region.mask)
                if (first, stop) != (0, n):
                    mask = mask.clone()
                    mask[:first] = mask[stop:] = False
                owner[_cover(mask) > 0] = i
        for mask in self._protected + ([] if protect is None else [protect]):
            owner[_cover(field(mask)) > 0] = 0
        targets = []
        for i, region in enumerate(self._regions, 1):
            patches = owner == i
            if not patches.any():
                raise ValueError(f"no editable H3 patches for {region.phrase!r}")
            if not _has_released_step(
                self.steps, self.start, self.stop, region.strength
            ):
                raise ValueError(
                    f"no active released H3 denoising steps in [{self.start}, {self.stop}) "
                    f"for {region.phrase!r} at strength={region.strength}"
                )
            targets.append((patches, region.bias, (self.prompt, region.phrase)))
        strengths = torch.tensor(
            [0.0] + [r.strength for r in self._regions], dtype=torch.float32
        )
        release = strengths[owner].repeat_interleave(2, 1).repeat_interleave(2, 2)
        return _Plan(self, targets, release, frames=n, resolved_frames=resolved_frames)


class _Plan:
    def __init__(self, program, targets, release, *, frames=124, resolved_frames=None):
        self.prompt, self.steps = program.prompt, program.steps
        self.layers, self.start, self.stop = program.layers, program.start, program.stop
        self.release, self._targets = release, targets
        self._frames = frames
        spans = resolved_frames or [
            (0, frames) if r.frames is None else r.frames for r in program._regions
        ]
        self._regions = [
            {**r.model_dump(mode="json", exclude={"mask"}), "frames": list(span)}
            for r, span in zip(program._regions, spans, strict=True)
        ]
        self._events = []
        self._observed = {}

    @contextmanager
    def attention(self, pipe):
        """Wrap one full encode/denoise call. Record only verified attention passes."""
        from .h3 import _scheduler_flow_shift
        from .h3_attention import _attention

        shift = _scheduler_flow_shift(pipe)
        for region in self._regions:
            if not _has_released_step(
                self.steps, self.start, self.stop, region["strength"], shift=shift
            ):
                raise ValueError(
                    f"no active released H3 denoising steps in [{self.start}, {self.stop}) "
                    f"for {region['phrase']!r} at strength={region['strength']} (shift={shift})"
                )
        self._events, self._observed = [], {}
        with _attention(
            pipe, self.layers, self.start, self.stop, self._targets, isolate=True
        ) as (events, observed):
            offset = len(events)
            yield events
        self._observed = observed
        self._events = [
            [step, layer]
            for step, layer in events[offset:]
            if self.start <= step < self.stop and layer in self.layers
        ]

    def report(self):
        stages, regions = [], []
        if self._observed:
            stages.append("h3.video_to_text_attention")
            if self._observed["clean"]:
                stages.append("h3.clean_latent_release")
        for i, (mask, _, _) in enumerate(self._targets):
            regions.append(
                {
                    **self._regions[i],
                    "prompt_tokens": self._observed["prompt_tokens"][i]
                    if self._observed
                    else None,
                    "patch_mask_sha256": hashlib.sha256(mask.numpy()).hexdigest(),
                    "windows": [
                        {"frames": [span.start, span.stop], "patches": count}
                        for span, count in zip(
                            _windows(self._frames), mask.sum((1, 2)).tolist()
                        )
                        if count
                    ],
                }
            )
        return {
            "prompt": self.prompt,
            "steps": self.steps,
            "layers": list(self.layers),
            "start": self.start,
            "stop": self.stop,
            "regions": regions,
            "attention_events": self._events,
            "stages": stages,
        }
