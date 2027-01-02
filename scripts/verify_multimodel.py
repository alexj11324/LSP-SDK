"""Real-GPU multi-model verification runner for Wan 2.2 TI2V-5B (wan22-ti2v-5b).

Proves cross-architecture generalization on A100-40GB with zero core SDK changes:
1. baseline  - native generation, encode_wan Sample capture, MP4 + review PNGs + assess_media
2. holes     - wan_complete_holes / wan_scheduled_context (expand_timesteps=True, locked_cell_diff == 0.0)
3. attention - unified trajectory_attention (attn1) + boost_text_kv (attn2, cond-only) composition
4. refine    - frozen AutoencoderKLWan autograd + refine_stages + 48ch LatentDelta + RepairPair/SFT export
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import imageio_ffmpeg
import numpy as np
import torch

from lsp.adapters.wan import (
    WAN22_KEY,
    WAN22_REPO,
    WAN22_REVISION,
    WAN22_TI2V_CODEC,
    decode_wan,
    encode_wan,
    load_wan_pipeline,
    wan22_model,
    wan_complete_holes,
    wan_scheduled_context,
)
from lsp.attention import boost_text_kv, trajectory_attention
from lsp.audio import _local, write_private_exclusive
from lsp.contracts import Capability
from lsp.dataset import (
    ObservationBundle,
    export_jsonl,
    extract_repair_samples,
    load_jsonl,
    to_sft_messages,
)
from lsp.iteration import Attempt, Evaluation, Iteration
from lsp.memory import LatentDelta, apply_delta, extract_delta
from lsp.offload import ensure_vae_onloaded
from lsp.quality import assess_media
from lsp.refine import RefineStage, refine_stages
from lsp.runtime import Result, _sdk_digest, weights
from lsp.scene import Sample
from lsp.specs import get_registration

STAGES = ("baseline", "holes", "attention", "refine")
MIN_ACCEPTANCE_STEPS = 20
DEFAULT_PROMPT = (
    "A bright red sports car driving forward away from the camera down a sunlit "
    "coastal highway beside a sparkling blue ocean, steady rear tracking camera, "
    "crisp daylight, cinematic 24fps film"
)
DEFAULT_NEGATIVE_PROMPT = "blurry dark"
MIN_HOLE_CONTRAST_RATIO = 0.50
MAX_BOUNDARY_SEAM_MAE = 25.0


def _save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def _parse_size(raw: str) -> tuple[int, int]:
    match = re.fullmatch(r"([1-9]\d*)x([1-9]\d*)", raw.strip())
    if not match:
        raise ValueError(f"--size must be WxH of positive integers, got {raw!r}")
    size = (int(match.group(1)), int(match.group(2)))
    if size not in WAN22_TI2V_CODEC.supported_resolutions:
        allowed = ", ".join(
            f"{w}x{h}" for w, h in WAN22_TI2V_CODEC.supported_resolutions
        )
        raise ValueError(f"unsupported --size {raw!r}; expected one of: {allowed}")
    return size


def _pipe_device(pipe: Any) -> torch.device:
    dev = getattr(pipe, "_execution_device", None)
    if dev is not None:
        return torch.device(dev)
    transformer = getattr(pipe, "transformer", None)
    first = (
        next(transformer.parameters(), None)
        if isinstance(transformer, torch.nn.Module)
        else None
    )
    return first.device if first is not None else torch.device("cpu")


def _peak_vram_mib() -> float:
    return (
        round(torch.cuda.max_memory_allocated() / (1024**2), 2)
        if torch.cuda.is_available()
        else 0.0
    )


def _select_layers(pipe: Any) -> tuple[int, ...]:
    n = len(pipe.transformer.blocks)
    return tuple(sorted({n // 3, n // 2, (2 * n) // 3})) if n >= 3 else tuple(range(n))


def _select_hole_span(t_lat: int) -> tuple[int, int]:
    if t_lat < 3:
        raise ValueError(f"expected at least 3 latent frames for holes, got {t_lat}")
    anchor = max(1, min(3, (t_lat - 1) // 4))
    return (anchor, t_lat - anchor)


def _select_phrase(prompt: str) -> str:
    lower = prompt.lower()
    for preferred in ("red sports car", "sports car", "red lantern"):
        if lower.count(preferred) == 1:
            pos = lower.index(preferred)
            return prompt[pos : pos + len(preferred)]
    words = prompt.split()
    for span in (2, 1):
        for i in range(len(words) - span + 1):
            cand = " ".join(words[i : i + span])
            if prompt.count(cand) == 1:
                return cand
    raise ValueError("could not identify a unique phrase in --prompt for boost_text_kv")


def _assess_hole_contrast(
    frames: Sequence[Any], hole: tuple[int, int]
) -> dict[str, Any]:
    """Verify hole frames preserve contrast (>= 0.50x anchor luma std) without a >25 seam cliff."""
    windows = WAN22_TI2V_CODEC.latent_windows(len(frames))
    hole_start_f = windows[hole[0]].start
    hole_stop_f = windows[hole[1] - 1].stop
    lumas = []
    for frame in frames:
        arr = np.asarray(frame.convert("RGB"), dtype=np.float32)
        lumas.append(0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2])
    anchor_stds = [
        float(lumas[i].std())
        for i in range(len(lumas))
        if i < hole_start_f or i >= hole_stop_f
    ]
    hole_stds = [float(lumas[i].std()) for i in range(hole_start_f, hole_stop_f)]
    if not anchor_stds or not hole_stds:
        raise ValueError("hole span must leave both anchor and hole pixel frames")
    anchor_std = float(np.median(anchor_stds))
    hole_std = float(np.median(hole_stds))
    contrast_ratio = hole_std / max(anchor_std, 1e-6)
    seams: list[float] = []
    if hole_start_f > 0:
        seams.append(
            float(np.abs(lumas[hole_start_f] - lumas[hole_start_f - 1]).mean())
        )
    if hole_stop_f < len(lumas):
        seams.append(float(np.abs(lumas[hole_stop_f] - lumas[hole_stop_f - 1]).mean()))
    boundary_seam_mae = max(seams, default=0.0)
    passed = (
        contrast_ratio >= MIN_HOLE_CONTRAST_RATIO
        and boundary_seam_mae <= MAX_BOUNDARY_SEAM_MAE
    )
    return {
        "passed": passed,
        "hole_pixel_span": [hole_start_f, hole_stop_f],
        "anchor_luma_std": round(anchor_std, 3),
        "hole_luma_std": round(hole_std, 3),
        "contrast_ratio": round(contrast_ratio, 4),
        "min_contrast_ratio": MIN_HOLE_CONTRAST_RATIO,
        "boundary_seam_mae_max": round(boundary_seam_mae, 3),
        "max_boundary_seam_mae": MAX_BOUNDARY_SEAM_MAE,
    }


def _make_comparison(baseline_mp4: Path, edited_mp4: Path, out_mp4: Path) -> Path:
    src, edt = _local(baseline_mp4), _local(edited_mp4)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    in_flags = ["-protocol_whitelist", "file", "-f", "mov", "-enable_drefs", "0"]
    cmd = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-y",
        "-v",
        "error",
        "-nostdin",
        "-xerror",
        *in_flags,
        "-i",
        str(src),
        *in_flags,
        "-i",
        str(edt),
        "-filter_complex",
        "[0:v]setpts=PTS-STARTPTS[v0];[1:v]setpts=PTS-STARTPTS[v1];[v0][v1]hstack=inputs=2:shortest=1[v]",
        "-map",
        "[v]",
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "18",
        "-movflags",
        "+faststart",
        str(out_mp4.resolve()),
    ]
    subprocess.run(cmd, check=True, timeout=180)
    return out_mp4


def _run_pipe(
    pipe: Any,
    *,
    prompt: str,
    size: tuple[int, int],
    frames: int,
    steps: int,
    seed: int,
    output_type: str,
):
    width, height = size
    return pipe(
        prompt=prompt,
        negative_prompt=DEFAULT_NEGATIVE_PROMPT,
        height=height,
        width=width,
        num_frames=frames,
        num_inference_steps=steps,
        guidance_scale=5.0,
        output_type=output_type,
        generator=torch.Generator(device=_pipe_device(pipe)).manual_seed(seed),
    ).frames


def _finalize_media_stage(
    pipe: Any,
    folder: Path,
    *,
    stage: str,
    model: Any,
    frames: Sequence[Any],
    sample: Sample,
    size: tuple[int, int],
    expected_frames: int,
    weights_before: str,
    compare: bool = False,
    baseline_mp4: Path | None = None,
    extra_artifacts: dict[str, Any] | None = None,
) -> tuple[Path, dict[str, Any], dict[str, Any], bool]:
    metrics = {
        "fps": WAN22_TI2V_CODEC.fps,
        "generator": get_registration(WAN22_KEY).generator_name,
        "stage": stage,
        "model": model.model_dump(mode="json"),
    }
    render_mp4 = Result(list(frames), metrics, model.revision, sample=sample).save(
        folder / "render"
    )
    review_dir = folder / "review"
    review_dir.mkdir(parents=True, exist_ok=True)
    n = len(frames)
    review_frames: list[str] = []
    for idx in dict.fromkeys((0, n // 2, n - 1)):
        out = review_dir / f"frame_{idx:03d}.png"
        frames[idx].convert("RGB").save(out)
        review_frames.append(f"review/{out.name}")
    artifacts: dict[str, Any] = {
        "video": render_mp4.relative_to(folder).as_posix(),
        "sample": "render/sample.safetensors",
        "review_frames": review_frames,
        **(extra_artifacts or {}),
    }
    if compare and baseline_mp4 is not None and baseline_mp4.is_file():
        cmp_mp4 = _make_comparison(baseline_mp4, render_mp4, review_dir / "compare.mp4")
        artifacts["comparison"] = cmp_mp4.relative_to(folder).as_posix()
    quality = assess_media(
        render_mp4,
        expected_frames=expected_frames,
        expected_size=size,
        expect_audio=False,
        fps=WAN22_TI2V_CODEC.fps,
    )
    return render_mp4, artifacts, quality, weights(pipe) == weights_before


def _run_holes(
    pipe: Any,
    folder: Path,
    *,
    model: Any,
    baseline_sample: Sample,
    baseline_mp4: Path | None,
    prompt: str,
    size: tuple[int, int],
    frames: int,
    steps: int,
    seed: int,
    compare: bool,
    weights_before: str,
) -> dict[str, Any]:
    hole = _select_hole_span(baseline_sample.grid.shape[2])
    plan = wan_complete_holes(baseline_sample, hole, seed=seed + 1, align_drift=False)
    sched_info: dict[str, Any] = {}
    with wan_scheduled_context(pipe, plan, start=0, info=sched_info):
        latents = _run_pipe(
            pipe,
            prompt=prompt,
            size=size,
            frames=frames,
            steps=steps,
            seed=seed + 1,
            output_type="latent",
        )
    step_records = sched_info.get("steps") or ()
    if not step_records:
        raise RuntimeError("wan_scheduled_context recorded zero denoising steps")
    step_locked = max(float(s["locked_cell_diff"]) for s in step_records)
    diff = (latents.detach().cpu().float() - baseline_sample.grid.float()).abs()
    locked_mask = (plan.cell_schedule == 0.0)[None, None].expand_as(diff)
    hole_mask = (plan.cell_schedule > 0.0)[None, None].expand_as(diff)
    locked_cell_diff = max(step_locked, float(diff.masked_select(locked_mask).max()))
    hole_changed = float(diff.masked_select(hole_mask).max())
    expand_used = bool(sched_info.get("expand_timesteps", False))

    pil_frames = decode_wan(pipe.vae, latents, output_type="pil")
    hole_contrast = _assess_hole_contrast(pil_frames, hole)
    _, artifacts, quality, weights_frozen = _finalize_media_stage(
        pipe,
        folder,
        stage="holes",
        model=model,
        frames=pil_frames,
        sample=Sample(model, latents.detach().cpu()),
        size=size,
        expected_frames=frames,
        weights_before=weights_before,
        compare=compare,
        baseline_mp4=baseline_mp4,
    )
    return {
        "stage": "holes",
        "checks_met": bool(
            quality["passed"]
            and hole_contrast["passed"]
            and weights_frozen
            and expand_used
            and locked_cell_diff == 0.0
            and hole_changed > 0.0
        ),
        "weights_frozen": weights_frozen,
        "hole_span": list(hole),
        "expand_timesteps": expand_used,
        "locked_cell_diff": locked_cell_diff,
        "hole_changed_max": round(hole_changed, 6),
        "hole_contrast": hole_contrast,
        "quality": quality,
        "artifacts": artifacts,
    }


def _run_attention(
    pipe: Any,
    folder: Path,
    *,
    model: Any,
    baseline_mp4: Path | None,
    prompt: str,
    size: tuple[int, int],
    frames: int,
    steps: int,
    seed: int,
    compare: bool,
    weights_before: str,
) -> dict[str, Any]:
    layers = _select_layers(pipe)
    attn_start, attn_stop = 0, max(1, min(steps, max(2, steps // 2)))
    _, _, t_lat, h_lat, w_lat = model.grid_shape(size)
    p_h, p_w = h_lat // 2, w_lat // 2
    phrase = _select_phrase(prompt)
    kv_mask = torch.zeros((t_lat, p_h, p_w), dtype=torch.bool)
    kv_mask[
        :,
        p_h // 4 : max(p_h // 4 + 1, (3 * p_h) // 4),
        p_w // 4 : max(p_w // 4 + 1, (3 * p_w) // 4),
    ] = True
    orig_procs = {
        (i, attr): getattr(block, attr).processor
        for i, block in enumerate(pipe.transformer.blocks)
        for attr in ("attn1", "attn2")
    }
    with (
        trajectory_attention(
            pipe,
            layers=layers,
            start=attn_start,
            stop=attn_stop,
            keys=[(0, p_h // 2, p_w // 2)],
            path=[(0.25, 0.5), (0.75, 0.5)],
            sigma_patch=max(1.5, min(p_h, p_w) / 6.0),
            strength=1.8,
            history=1,
        ) as traj_events,
        boost_text_kv(
            pipe,
            prompt=prompt,
            phrase=phrase,
            layers=layers,
            start=attn_start,
            stop=attn_stop,
            mask=kv_mask,
            copies=2.0,
        ) as kv_events,
    ):
        latents = _run_pipe(
            pipe,
            prompt=prompt,
            size=size,
            frames=frames,
            steps=steps,
            seed=seed,
            output_type="latent",
        )
    processors_restored = (
        all(
            getattr(pipe.transformer.blocks[i], attr).processor is proc
            for (i, attr), proc in orig_procs.items()
        )
        and not hasattr(pipe, "_lsp_attention_slots")
        and not hasattr(pipe, "_lsp_attention_events")
    )
    pil_frames = decode_wan(pipe.vae, latents, output_type="pil")
    _, artifacts, quality, weights_frozen = _finalize_media_stage(
        pipe,
        folder,
        stage="attention",
        model=model,
        frames=pil_frames,
        sample=Sample(model, latents.detach().cpu()),
        size=size,
        expected_frames=frames,
        weights_before=weights_before,
        compare=compare,
        baseline_mp4=baseline_mp4,
    )
    expected_kv = (attn_stop - attn_start) * len(layers)
    return {
        "stage": "attention",
        "checks_met": bool(
            quality["passed"]
            and weights_frozen
            and processors_restored
            and len(traj_events) > 0
            and len(kv_events) == expected_kv
        ),
        "weights_frozen": weights_frozen,
        "layers": list(layers),
        "step_window": [attn_start, attn_stop],
        "phrase": phrase,
        "trajectory_events": len(traj_events),
        "text_kv_events": len(kv_events),
        "processors_restored": processors_restored,
        "quality": quality,
        "artifacts": artifacts,
    }


def _run_refine(
    pipe: Any,
    folder: Path,
    *,
    model: Any,
    baseline_frames: Sequence[Any],
    baseline_sample: Sample,
    baseline_mp4: Path | None,
    size: tuple[int, int],
    frames: int,
    steps: int,
    seed: int,
    compare: bool,
    weights_before: str,
) -> dict[str, Any]:
    vae = pipe.vae
    _, channels, t_lat, h_lat, w_lat = baseline_sample.grid.shape

    editable = torch.zeros((t_lat, h_lat, w_lat), dtype=torch.bool)
    t0, t1 = (1, t_lat - 1) if t_lat > 2 else (0, t_lat)
    editable[
        t0:t1,
        h_lat // 4 : max(h_lat // 4 + 1, (3 * h_lat) // 4),
        w_lat // 4 : max(w_lat // 4 + 1, (3 * w_lat) // 4),
    ] = True
    protect = ~editable

    noise = torch.randn(
        baseline_sample.grid.shape,
        dtype=torch.float32,
        generator=torch.Generator().manual_seed(seed + 7),
    )
    perturbed_grid = baseline_sample.grid.float().clone()
    perturbed_grid[:, :, editable] += 0.30 * noise[:, :, editable]
    perturbed = Sample(model, perturbed_grid.to(baseline_sample.grid.dtype))

    ensure_vae_onloaded(vae, backward=True)
    prev_tiling = bool(getattr(vae, "use_tiling", False))
    if hasattr(vae, "enable_tiling") and not prev_tiling:
        vae.enable_tiling()
    try:
        leaf = (
            baseline_sample.grid[:, :, :1]
            .detach()
            .to(torch.float32, copy=True)
            .requires_grad_(True)
        )
        probe_rgb = decode_wan(vae, leaf, output_type="tensor", enable_grad=True)
        probe_rgb.mean().backward()
        direct_grad_ok = bool(
            leaf.grad is not None
            and torch.isfinite(leaf.grad).all()
            and float(leaf.grad.abs().max()) > 0.0
        )
        del probe_rgb, leaf
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        refined, refine_info = refine_stages(
            vae,
            perturbed,
            list(baseline_frames),
            [
                RefineStage(
                    name="wan22-detail",
                    steps=4,
                    lr=0.08,
                    max_delta=0.45,
                    editable=editable,
                    weights={"detail": 1.0},
                )
            ],
            protect=protect,
        )
    finally:
        if hasattr(vae, "disable_tiling") and not prev_tiling:
            vae.disable_tiling()

    stage0 = refine_info["stages"][0]
    before_loss, after_loss = float(stage0["before_loss"]), float(stage0["after_loss"])
    delta = extract_delta(
        perturbed,
        refined,
        mask=editable,
        frames=(0, t_lat),
        note="wan22-ti2v-5b-refine",
    )
    delta_path = folder / "delta.safetensors"
    delta_sha = delta.save(delta_path)
    applied, apply_info = apply_delta(
        perturbed,
        LatentDelta.load(delta_path, expected_digest=delta_sha),
        protect=protect,
    )

    pil_frames = decode_wan(vae, applied, output_type="pil")
    weights_frozen = weights(pipe) == weights_before
    fix_cap = Capability(
        schema_id="lsp.capability/v1",
        id="wan22-refine-delta",
        version="0.1.0",
        sdk="0.1.0",
        model=model,
        steps=steps,
        program={"op": "renoise", "start": 0, "stop": steps, "strength": 0.4},
    )
    iteration = Iteration(
        best=None,
        trace=(
            Attempt(
                evaluation=Evaluation(
                    score=float(1.0 / (1.0 + max(0.0, before_loss))),
                    feedback=f"perturbed detail loss {before_loss:.6f}",
                ),
                frozen_weights_verified=weights_frozen,
                latent_only_verified=True,
            ),
            Attempt(
                capability=fix_cap,
                code="refined, info = refine_stages(pipe.vae, perturbed, reference, stages, protect=protect)",
                rationale="Optimize 48ch Wan 2.2 latents through frozen AutoencoderKLWan and apply sparse LatentDelta",
                evaluation=Evaluation(
                    score=float(1.0 / (1.0 + max(0.0, after_loss))),
                    feedback=f"refined detail loss {after_loss:.6f}",
                    stop=True,
                ),
                frozen_weights_verified=weights_frozen,
                latent_only_verified=True,
            ),
        ),
    )
    pairs = extract_repair_samples(
        iteration,
        goal="Reduce masked reconstruction loss via frozen AutoencoderKLWan autograd and sparse LatentDelta",
        model_id=WAN22_REPO,
        model_revision=WAN22_REVISION,
        weights_source={"repo": WAN22_REPO, "revision": WAN22_REVISION},
        sdk_source_sha256=_sdk_digest(),
        observation_before=ObservationBundle(
            frames=frames,
            fps=float(WAN22_TI2V_CODEC.fps),
            size=size,
            artifact_files=("baseline/render/video.mp4",),
        ),
        observation_after=ObservationBundle(
            frames=frames,
            fps=float(WAN22_TI2V_CODEC.fps),
            size=size,
            artifact_files=("refine/render/video.mp4",),
        ),
        require_verified=True,
    )
    dataset_dir = folder / "dataset"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    pairs_path = dataset_dir / "repair_pairs.jsonl"
    pairs_sha = export_jsonl(pairs, pairs_path)
    reloaded = load_jsonl(pairs_path, expected_digest=pairs_sha)
    sft_records = [to_sft_messages(p, require_verified=True) for p in reloaded]
    sft_path = dataset_dir / "sft.jsonl"
    sft_sha = write_private_exclusive(
        sft_path,
        (
            "\n".join(
                json.dumps(r, allow_nan=False, separators=(",", ":"))
                for r in sft_records
            )
            + "\n"
        ).encode("utf-8"),
    )
    _, artifacts, quality, weights_frozen = _finalize_media_stage(
        pipe,
        folder,
        stage="refine",
        model=model,
        frames=pil_frames,
        sample=applied,
        size=size,
        expected_frames=frames,
        weights_before=weights_before,
        compare=compare,
        baseline_mp4=baseline_mp4,
        extra_artifacts={
            "delta": delta_path.relative_to(folder).as_posix(),
            "repair_pairs_jsonl": pairs_path.relative_to(folder).as_posix(),
            "sft_jsonl": sft_path.relative_to(folder).as_posix(),
        },
    )
    return {
        "stage": "refine",
        "checks_met": bool(
            quality["passed"]
            and weights_frozen
            and direct_grad_ok
            and refine_info["applied"]
            and after_loss < before_loss
            and channels == 48
            and apply_info["applied"]
            and apply_info["outside_changed_cells"] == 0
            and len(reloaded) == 1
            and len(sft_records) == 1
        ),
        "weights_frozen": weights_frozen,
        "direct_autograd_ok": direct_grad_ok,
        "before_loss": before_loss,
        "after_loss": after_loss,
        "latent_channels": channels,
        "delta_sha256": delta_sha,
        "delta_apply": apply_info,
        "repair_pairs": len(reloaded),
        "repair_pairs_sha256": pairs_sha,
        "sft_sha256": sft_sha,
        "quality": quality,
        "artifacts": artifacts,
    }


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Multi-model real-GPU verification runner for Wan 2.2 TI2V-5B"
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--steps", type=int, default=MIN_ACCEPTANCE_STEPS)
    p.add_argument("--allow-smoke", action="store_true")
    p.add_argument("--frames", type=int, default=WAN22_TI2V_CODEC.default_frames)
    p.add_argument("--size", type=str, default="1280x704")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--prompt", type=str, default=DEFAULT_PROMPT)
    p.add_argument("--compare", action="store_true")
    p.add_argument("--only", nargs="+", choices=STAGES, default=list(STAGES))
    return p


def main(argv: Sequence[str] | None = None, *, pipe: Any = None) -> dict[str, Any]:
    args = _build_parser().parse_args(argv)
    if type(args.steps) is not int or not 1 <= args.steps <= 50:
        raise ValueError(f"--steps must be an integer in [1, 50], got {args.steps!r}")
    if args.steps < MIN_ACCEPTANCE_STEPS and not args.allow_smoke:
        raise ValueError(
            f"--steps {args.steps} is below the {MIN_ACCEPTANCE_STEPS}-step acceptance minimum "
            "(pass --allow-smoke for smoke verification)"
        )
    if not WAN22_TI2V_CODEC.is_valid_frames(args.frames):
        raise ValueError(
            f"--frames {args.frames} is not a valid Wan 2.2 4k+1 count in "
            f"[{WAN22_TI2V_CODEC.min_frames}, {WAN22_TI2V_CODEC.max_frames}]"
        )
    size = _parse_size(args.size)
    if not 0 <= args.seed < 2**63:
        raise ValueError("--seed must be a non-negative 63-bit integer")
    if not args.prompt.strip():
        raise ValueError("--prompt must be non-empty")

    model = wan22_model(frames=args.frames, exact=True)
    args.output.mkdir(parents=True, exist_ok=True)
    if pipe is None:
        if not torch.cuda.is_available():
            raise RuntimeError(
                "Wan 2.2 multi-model verification requires a CUDA GPU (or inject pipe=)"
            )
        pipe = load_wan_pipeline(model, offload=True, device="cuda")
    elif getattr(pipe, "_lsp_model", None) is None:
        pipe._lsp_model = model

    weights_before = weights(pipe)
    base_frames: list[Any] | None = None
    base_sample: Sample | None = None
    base_mp4: Path | None = None
    stage_summaries: dict[str, Any] = {}
    overall_peak = 0.0

    def _ensure_baseline() -> tuple[list[Any], Sample]:
        nonlocal base_frames, base_sample
        if base_frames is None or base_sample is None:
            base_frames = list(
                _run_pipe(
                    pipe,
                    prompt=args.prompt,
                    size=size,
                    frames=args.frames,
                    steps=args.steps,
                    seed=args.seed,
                    output_type="pil",
                )[0]
            )
            base_sample = Sample(
                model, encode_wan(pipe.vae, base_frames).detach().cpu()
            )
        return base_frames, base_sample

    for stage in dict.fromkeys(args.only):
        folder = args.output / stage
        folder.mkdir(parents=True, exist_ok=False)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        try:
            if stage == "baseline":
                bf, bs = _ensure_baseline()
                base_mp4, artifacts, quality, wf = _finalize_media_stage(
                    pipe,
                    folder,
                    stage="baseline",
                    model=model,
                    frames=bf,
                    sample=bs,
                    size=size,
                    expected_frames=args.frames,
                    weights_before=weights_before,
                )
                report: dict[str, Any] = {
                    "stage": "baseline",
                    "checks_met": bool(
                        quality["passed"]
                        and wf
                        and len(bf) == args.frames
                        and tuple(bs.grid.shape) == model.grid_shape(size)
                    ),
                    "weights_frozen": wf,
                    "latent_shape": list(bs.grid.shape),
                    "quality": quality,
                    "artifacts": artifacts,
                }
            elif stage == "holes":
                _, bs = _ensure_baseline()
                report = _run_holes(
                    pipe,
                    folder,
                    model=model,
                    baseline_sample=bs,
                    baseline_mp4=base_mp4,
                    prompt=args.prompt,
                    size=size,
                    frames=args.frames,
                    steps=args.steps,
                    seed=args.seed,
                    compare=args.compare,
                    weights_before=weights_before,
                )
            elif stage == "attention":
                report = _run_attention(
                    pipe,
                    folder,
                    model=model,
                    baseline_mp4=base_mp4,
                    prompt=args.prompt,
                    size=size,
                    frames=args.frames,
                    steps=args.steps,
                    seed=args.seed,
                    compare=args.compare,
                    weights_before=weights_before,
                )
            else:
                bf, bs = _ensure_baseline()
                report = _run_refine(
                    pipe,
                    folder,
                    model=model,
                    baseline_frames=bf,
                    baseline_sample=bs,
                    baseline_mp4=base_mp4,
                    size=size,
                    frames=args.frames,
                    steps=args.steps,
                    seed=args.seed,
                    compare=args.compare,
                    weights_before=weights_before,
                )
            peak = _peak_vram_mib()
            overall_peak = max(overall_peak, peak)
            report["peak_vram_mib"] = peak
            report["status"] = "passed" if report["checks_met"] else "failed"
        except Exception as exc:  # noqa: BLE001 - isolate stage failures in check.json.
            peak = _peak_vram_mib()
            overall_peak = max(overall_peak, peak)
            report = {
                "stage": stage,
                "status": "failed",
                "checks_met": False,
                "weights_frozen": weights(pipe) == weights_before,
                "peak_vram_mib": peak,
                "error": type(exc).__name__,
                "detail": str(exc)[:800],
            }
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        _save_json(folder / "check.json", report)
        stage_summaries[stage] = {
            "status": report["status"],
            "checks_met": bool(report["checks_met"]),
            "weights_frozen": bool(report["weights_frozen"]),
            "peak_vram_mib": report["peak_vram_mib"],
            "check_json": f"{stage}/check.json",
        }
        print(
            json.dumps(
                {
                    "stage": stage,
                    "status": report["status"],
                    "peak_vram_mib": report["peak_vram_mib"],
                    "detail": report.get("detail"),
                }
            ),
            flush=True,
        )

    weights_after = weights(pipe)
    summary = {
        "model": {
            "key": WAN22_KEY,
            "id": model.id,
            "revision": model.revision,
            "frames": args.frames,
            "size": list(size),
            "fps": WAN22_TI2V_CODEC.fps,
        },
        "steps": args.steps,
        "seed": args.seed,
        "prompt": args.prompt,
        "quality_tier": (
            "acceptance"
            if args.steps >= MIN_ACCEPTANCE_STEPS
            and size == WAN22_TI2V_CODEC.native_resolution
            else "smoke"
        ),
        "weights_before": weights_before,
        "weights_after": weights_after,
        "weights_frozen": weights_after == weights_before,
        "peak_vram_mib": overall_peak,
        "stages": stage_summaries,
        "all_passed": bool(
            weights_after == weights_before
            and all(s["checks_met"] for s in stage_summaries.values())
        ),
    }
    _save_json(args.output / "summary.json", summary)
    return summary


if __name__ == "__main__":
    raise SystemExit(0 if main()["all_passed"] else 1)
