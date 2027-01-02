"""Measure a saved motion edit from its encoded pixels, independently of its plan."""

import hashlib
import json
from pathlib import Path

import numpy as np

from . import vision
from .analysis import Track
from .contracts import H3_MAX_FRAMES, is_valid_h3_frames
from .goals import MotionGoal
from .shot import _boxes, _sha256, read_clip


def _window(run, motion):
    if not isinstance(motion, dict):
        raise TypeError("expected a motion export")
    capability = run.get("request", {}).get("capability", {})
    model_frames = capability.get("model", {}).get("frames")
    if model_frames is not None and not is_valid_h3_frames(model_frames):
        raise ValueError("inconsistent motion window or frame count")
    max_frames = H3_MAX_FRAMES if model_frames is None else model_frames
    bounds = motion.get("frames")
    if (
        run.get("media") != "video.mp4"
        or run.get("fps") != 24
        or not isinstance(bounds, list)
        or len(bounds) != 2
        or not all(type(v) is int for v in bounds)
        or not 0 <= bounds[0] < bounds[1] <= max_frames
        or bounds[1] - bounds[0] < 2
    ):
        raise ValueError("invalid motion export or frame window")
    declared = capability.get("program", {}).get("motion_frames")
    if declared is not None and declared != bounds:
        raise ValueError("inconsistent motion window or frame count")
    count = bounds[1] - bounds[0]
    for name in ("source", "target"):
        path = np.asarray(motion.get(name))
        if (
            path.shape != (count, 3)
            or path.dtype.kind not in "iuf"
            or any(type(v) is bool for p in motion[name] for v in p)
            or not np.isfinite(path).all()
            or (np.abs(path[:, 1:]) > 1e4).any()
            or (
                (name == "source" or motion.get("framing") != "clip")
                and not ((path[:, 1:] >= 0) & (path[:, 1:] <= 1)).all()
            )
            or not (np.abs(path[:, 0] - np.linspace(0, 1, count)) < 1e-6).all()
        ):
            raise ValueError(f"invalid motion {name} path")
    return bounds


def observe_motion(
    source,
    directory,
    *,
    subject=None,
    box=None,
    masks=None,
    tracker=None,
    device="cuda",
    save=False,
):
    """Track video.mp4 within run.motion.frames and optionally write measurements.json.

    Supply a normalized xyxy seed on the first output frame of the motion window,
    or aligned THW masks for the window. The default seed is the original selection.
    A trusted local tracker follows vision.track_group's calling convention.
    """
    if type(save) is not bool or (tracker is not None and not callable(tracker)):
        raise ValueError("expected boolean save and an optional callable tracker")
    if masks is not None and (box is not None or tracker is not None):
        raise ValueError("supply masks or a tracking seed, not both")
    directory = Path(directory)
    video = directory / "video.mp4"
    run = json.loads((directory / "run.json").read_text())
    if not isinstance(run, dict):
        raise TypeError("expected a run report")
    origin = run.get("shot_sequence", {}).get("origin", run)
    files = [(video, "sha256")]
    if isinstance(source, np.ndarray):
        pixels = np.ascontiguousarray(vision._checked_frames(source))
        if hashlib.sha256(pixels).hexdigest() != run.get("source_rgb_sha256"):
            raise ValueError("mismatched source_rgb_sha256")
    else:
        source = Path(source)
        if source.is_dir():
            source = source / "video.mp4"
        files.append((source, "source_sha256"))
    for path, key in files:
        expected = (origin if key == "source_sha256" else run).get(key)
        if not path.is_file() or path.is_symlink() or _sha256(path) != expected:
            raise ValueError(f"mismatched {key}")
    motion = (
        run.get("motion") if subject is None else run.get("objects", {}).get(subject)
    )
    start, stop = _window(run, motion)
    _, clip, decoded = read_clip(video)
    if decoded["sha256"] != run["sha256"]:
        raise ValueError("result changed before decoding")
    clip_frames = len(clip)
    declared_frames = (
        run.get("request", {}).get("capability", {}).get("model", {}).get("frames")
    )
    if (
        not is_valid_h3_frames(clip_frames)
        or (declared_frames is not None and clip_frames != declared_frames)
        or stop > clip_frames
    ):
        raise ValueError("inconsistent motion window or frame count")
    frames = np.asarray(clip[start:stop])
    del clip
    if masks is None:
        if box is None:
            if "output_seed" in motion or motion.get("mode") == "copy":
                box = motion.get("output_seed")
                if box is None:
                    raise ValueError(
                        "no visible output seed, supply a box or independent masks"
                    )
            else:
                box = motion.get("target_region") or run.get("request", {}).get(
                    "inputs", {}
                ).get("target_region")
        box = vision._checked_boxes(box, (1, 1))
        boxes = _boxes([(0, *box)], (frames.shape[2], frames.shape[1]))
        method = "sam2" if tracker is None else "callback"
        track = vision.track_group if tracker is None else tracker
        masks = track(frames, boxes, device=device)
    else:
        method = "masks"
    masks = np.asarray(masks)
    if masks.dtype == np.bool_:
        masks = masks.astype(np.float32)
    if (
        masks.shape != frames.shape[:3]
        or masks.dtype != np.float32
        or not (masks.min() >= 0 and masks.max() <= 1)
    ):
        raise ValueError("expected aligned float32 or boolean THW observations")
    observed = [None] * len(frames)
    if (masks >= 0.5).any():
        track = Track("subject", masks, frames, False, device)
        observed = [list(p) if p is not None else None for p in track.centers]
    report = {
        "source_sha256": origin.get("source_sha256"),
        "sha256": run["sha256"],
        "frames": clip_frames,
        "fps": 24,
        "motion_frames": [start, stop],
        "method": method,
        "observed": observed,
        "complete": None not in observed,
    }
    if subject is not None:
        report["subject"] = subject
    if "shot_sequence" in run:
        report["last_step_source_sha256"] = run["source_sha256"]
    if isinstance(source, np.ndarray):
        report["source_rgb_sha256"] = run["source_rgb_sha256"]
    goal = motion.get("goal")
    if goal is not None:
        goal = MotionGoal.model_validate_json(json.dumps(goal))
        size = frames.shape[2:0:-1]
        report["plan"] = goal.require_path(
            motion["target"],
            frames=stop - start,
            size=size,
            fps=24,
            start=start,
            occluded=motion.get("occluded"),
        )
        report["evaluation"] = goal.check(
            observed,
            size=size,
            fps=24,
            start=start,
            hidden_frames=report["plan"]["hidden_frames"],
        )
        report["missing_in_view"] = report["evaluation"]["missing_in_view"]
        for target, hit in zip(
            goal.targets, report["evaluation"]["targets"], strict=True
        ):
            index = hit["frame"] - start
            point = observed[index] if 0 <= index < len(observed) else None
            hit["offset_px"] = (
                [
                    float((p - q) * extent)
                    for p, q, extent in zip(point, target.xy, size)
                ]
                if point is not None
                else None
            )
    if save:
        if not report["complete"]:
            raise ValueError("cannot export missing observations for motion review")
        if (
            isinstance(source, np.ndarray)
            or "shot_sequence" in run
            or subject is not None
            or any(not (0 <= x <= 1 and 0 <= y <= 1) for _, x, y in motion["target"])
        ):
            raise ValueError("OpenFilm export needs one complete in-frame motion")
        with (directory / "measurements.json").open("x") as f:
            json.dump(report, f, indent=2, allow_nan=False)
    return report
