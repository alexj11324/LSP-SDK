"""Measure a saved motion edit from its encoded pixels, independently of its plan."""

import json
from pathlib import Path

import numpy as np

from . import vision
from .analysis import Track
from .shot import _boxes, _sha256, read_clip


def _window(run):
    motion = run.get("motion")
    if not isinstance(motion, dict):
        raise TypeError("expected a motion export")
    bounds = motion.get("frames")
    if (
        run.get("media") != "video.mp4"
        or run.get("fps") != 24
        or not isinstance(bounds, list)
        or len(bounds) != 2
        or not all(type(v) is int for v in bounds)
        or not 0 <= bounds[0] < bounds[1] <= 124
        or bounds[1] - bounds[0] < 2
    ):
        raise ValueError("invalid motion export or frame window")
    capability = run.get("request", {}).get("capability", {})
    declared = capability.get("program", {}).get("motion_frames")
    if (declared is not None and declared != bounds) or capability.get("model", {}).get(
        "frames", 124
    ) != 124:
        raise ValueError("inconsistent motion window or frame count")
    count = bounds[1] - bounds[0]
    for name in ("source", "target"):
        path = np.asarray(motion.get(name))
        if (
            path.shape != (count, 3)
            or path.dtype.kind not in "iuf"
            or any(type(v) is bool for p in motion[name] for v in p)
            or not ((path >= 0) & (path <= 1)).all()
            or not (np.abs(path[:, 0] - np.linspace(0, 1, count)) < 1e-6).all()
        ):
            raise ValueError(f"invalid motion {name} path")
    return bounds


def observe_motion(
    source, directory, *, box=None, masks=None, tracker=None, device="cuda", save=False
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
    for path, key in ((Path(source), "source_sha256"), (video, "sha256")):
        if not path.is_file() or path.is_symlink() or _sha256(path) != run.get(key):
            raise ValueError(f"mismatched {key}")
    start, stop = _window(run)
    _, clip, decoded = read_clip(video)
    if decoded["sha256"] != run["sha256"]:
        raise ValueError("result changed before decoding")
    frames = np.asarray(clip[start:stop])
    del clip
    if masks is None:
        if box is None:
            box = run.get("request", {}).get("inputs", {}).get("target_region")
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
    subject = Track("subject", masks, frames, False, device)
    observed = [list(p) if p is not None else None for p in subject.centers]
    report = {
        "source_sha256": run["source_sha256"],
        "sha256": run["sha256"],
        "frames": 124,
        "fps": 24,
        "motion_frames": [start, stop],
        "method": method,
        "observed": observed,
        "complete": None not in observed,
    }
    if save:
        if not report["complete"]:
            raise ValueError("cannot export missing observations for motion review")
        with (directory / "measurements.json").open("x") as f:
            json.dump(report, f, indent=2, allow_nan=False)
    return report
