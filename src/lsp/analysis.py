"""Shot-local subject tracking and camera measurements on RGB frame arrays."""

import math
import warnings
from collections.abc import Mapping
from contextlib import closing, nullcontext
from functools import cached_property
from itertools import combinations, pairwise
from numbers import Real

import numpy as np
import torch
from PIL import Image

from . import vision
from .motion import track_centroids

OWL = "google/owlv2-base-patch16-ensemble"
OWL_REVISION = "cfd3195ba4ea9592eec887ded089f4c08eff231d"


def _readonly_pixels(frames):
    # Native consumers can ignore NumPy write protection. Isolate their storage too.
    return np.asarray(memoryview(frames.copy()).toreadonly())


def _field(value, shape):
    a = np.asarray(value)
    if a.shape != shape or a.dtype != np.float32 or not (a.min() >= 0 and a.max() <= 1):
        raise ValueError(f"expected float32 values in [0, 1] with shape {shape}")
    return a


def _parts(frames, spec):
    if getattr(spec, "ndim", None) == 3:
        return _field(spec, frames.shape[:3])
    parts = tuple(spec)
    if not parts:
        raise ValueError("expected at least one tracking box")
    if np.isscalar(parts[0]):
        parts = (parts,)
    timed = [(0, *box) if len(box) == 4 else box for box in parts]
    return [(i, *box) for i, box in vision._checked_tracks(frames, timed)]


def _cuts(frames):
    """Find hard cuts by changes in RGB distributions and pixel appearance."""
    previous = last = None
    for i, frame in enumerate(frames):
        rgb = np.asarray(Image.fromarray(frame).resize((64, 64)), dtype=np.int16)
        hist = np.stack(
            [np.bincount(c.ravel() // 16, minlength=16) for c in rgb.transpose(2, 0, 1)]
        )
        if (
            i
            and np.abs(hist - previous).sum() > 1.1 * rgb.size
            and np.abs(rgb - last).mean() > 45
        ):
            yield i
        previous, last = hist, rgb


def _camera(frames, tracks, cuts):
    """Estimate cumulative background translation using normalized phase correlation."""
    _, h, w, _ = frames.shape
    scale = max(1, max(w, h) / 384)
    size = max(2, round(w / scale)), max(2, round(h / scale))
    previous = None
    result = np.zeros((len(frames), 2), dtype=np.float32)
    for i, image in enumerate(frames):
        gray = np.asarray(
            Image.fromarray(image).convert("L").resize(size), dtype=np.float32
        )
        if tracks:
            hidden = np.zeros(gray.shape, dtype=bool)
            for track in tracks:
                hidden |= (
                    np.asarray(Image.fromarray(track.matte[i]).resize(size)) >= 0.5
                )
            gray[hidden] = gray[~hidden].mean() if not hidden.all() else 0
        spectrum = np.fft.rfft2(gray - gray.mean())
        if i and i not in cuts:
            cross = spectrum * previous.conj()
            correlation = np.fft.irfft2(
                cross / np.maximum(abs(cross), 1e-8), s=gray.shape, axes=(-2, -1)
            )
            peak = np.unravel_index(correlation.argmax(), gray.shape)
            shift = np.array(peak[::-1]) / size
            result[i] = result[i - 1] + np.where(shift > 0.5, shift - 1, shift)
        previous = spectrum
    return result


def _detector(device):
    from transformers import Owlv2ForObjectDetection, Owlv2Processor

    processor = Owlv2Processor.from_pretrained(OWL, revision=OWL_REVISION)
    model = (
        Owlv2ForObjectDetection.from_pretrained(
            OWL, revision=OWL_REVISION, use_safetensors=True
        )
        .to(device)
        .eval()
    )

    @torch.inference_mode()
    def detect(frame, name):
        batch = processor(
            text=[[name]], images=Image.fromarray(frame), return_tensors="pt"
        )
        found = processor.post_process_grounded_object_detection(
            model(**batch.to(device)), target_sizes=[frame.shape[:2]], threshold=0.15
        )[0]
        bounds = frame.shape[1], frame.shape[0]
        for i in found["scores"].argsort(descending=True):
            box = np.clip(found["boxes"][i].cpu().numpy(), 0, bounds * 2)
            if (box[:2] < box[2:]).all():
                return {"box": box, "confidence": float(found["scores"][i])}
        return None

    def close():
        nonlocal model, processor
        m = model
        model = None
        processor = None
        vision._release_model(m)
        del m

    detect.close = close
    return detect


@torch.inference_mode()
def _skeleton(frames, matte, device):
    from torchvision.models.detection import (
        KeypointRCNN_ResNet50_FPN_Weights,
        keypointrcnn_resnet50_fpn,
    )
    from torchvision.ops import box_iou

    model = None
    try:
        model = (
            keypointrcnn_resnet50_fpn(
                weights=KeypointRCNN_ResNet50_FPN_Weights.COCO_V1, progress=False
            )
            .to(device)
            .eval()
        )
        result = np.zeros((len(frames), 17, 3), dtype=np.float32)
        for i, frame in enumerate(frames):
            y, x = np.nonzero(matte[i] >= 0.5)
            if not len(x):
                continue
            box = [[x.min(), y.min(), x.max() + 1, y.max() + 1]]
            image = (
                torch.as_tensor(frame.copy(), device=device).permute(2, 0, 1).float()
                / 255
            )
            people = model([image])[0]
            boxes = people["boxes"]
            if not len(boxes):
                continue
            iou = box_iou(boxes, boxes.new_tensor(box)).flatten()
            best = (iou * people["scores"]).argmax()
            if iou[best] >= 0.3 and people["scores"][best] >= 0.5:
                xy = people["keypoints"][best, :, :2].cpu().numpy()
                result[i, :, :2] = np.clip(xy / frame.shape[1::-1], 0, 1)
                result[i, :, 2] = (
                    people["keypoints_scores"][best].sigmoid().cpu().numpy()
                )
        return result
    finally:
        m = model
        model = None
        vision._release_model(m)
        del m


def _intervals(visible):
    edges = np.flatnonzero(np.diff(np.r_[False, visible, False])).tolist()
    return tuple(zip(edges[::2], edges[1::2]))


def detect_mask_leaks(
    matte,
    centers,
    *,
    bindings=(),
    alpha=0.25,
    max_ratio=2.4,
    jump_ratio=1.8,
    jump_dist=0.03,
    min_baseline_pixels=64,
):
    """Detect sudden SAM2 / tracker mask area explosions per shot.

    Uses a trusted-only running area baseline plus a gently decaying high-water
    mark anchored at each shot's prompt frame (or first visible frame) so smooth
    rapid perspective approach and brief occlusions are preserved while abrupt
    occlusion-triggered mask leakage is flagged.
    """
    total = len(matte)
    areas = (matte >= 0.5).sum(axis=(1, 2))
    leaked = np.zeros(total, dtype=bool)
    raw_spans = [
        (int(b["start"]), int(b["stop"]), b.get("frame"), b.get("shot"))
        for b in bindings
        if "start" in b and "stop" in b
    ]
    if not raw_spans:
        raw_spans = [(0, total, None, None)]
    max_seen_ratio = 1.0
    baseline_area = None

    def _walk(indices, start_area, start_center):
        nonlocal max_seen_ratio
        trusted_area = float(start_area)
        high_water_area = float(start_area)
        prev_trusted_area = trusted_area
        trusted_center = start_center
        had_gap = False
        for idx in indices:
            center = centers[idx]
            area = int(areas[idx])
            if center is None or area <= 0:
                had_gap = True
                continue
            ref_area = max(trusted_area, high_water_area)
            if ref_area < min_baseline_pixels:
                extreme = max(min_baseline_pixels * 2.5, ref_area * 4.0)
                if area >= extreme:
                    ratio = float(area) / max(ref_area, 1.0)
                    max_seen_ratio = max(max_seen_ratio, ratio)
                    leaked[idx] = True
                    continue
                trusted_area = float(area)
                high_water_area = max(high_water_area * 0.985, trusted_area)
                prev_trusted_area = float(area)
                trusted_center = center
                had_gap = False
                continue
            ratio = float(area) / ref_area
            step_ratio = float(area) / max(prev_trusted_area, 1.0)
            dist = math.hypot(
                center[0] - trusted_center[0], center[1] - trusted_center[1]
            )
            max_seen_ratio = max(max_seen_ratio, ratio)
            if had_gap:
                is_leak = ratio >= max_ratio
            else:
                is_leak = (
                    ratio >= max_ratio
                    or (ratio >= jump_ratio and dist >= jump_dist)
                    or (step_ratio >= 1.9 and ratio >= jump_ratio)
                )
            if is_leak:
                leaked[idx] = True
            else:
                clamped = min(float(area), trusted_area * 1.25)
                trusted_area = (1.0 - alpha) * trusted_area + alpha * clamped
                high_water_area = max(high_water_area * 0.985, trusted_area)
                prev_trusted_area = float(area)
                trusted_center = center
                had_gap = False

    for start, stop, anchor, _ in raw_spans:
        lo = max(0, start)
        hi = min(total, stop)
        if lo >= hi:
            continue
        seed = None
        if (
            type(anchor) is int
            and lo <= anchor < hi
            and centers[anchor] is not None
            and int(areas[anchor]) > 0
        ):
            seed = anchor
        else:
            for idx in range(lo, hi):
                if centers[idx] is not None and int(areas[idx]) > 0:
                    seed = idx
                    break
        if seed is None:
            continue
        seed_area = float(areas[seed])
        if baseline_area is None:
            baseline_area = seed_area
        _walk(range(seed + 1, hi), seed_area, centers[seed])
        _walk(range(seed - 1, lo - 1, -1), seed_area, centers[seed])

    present = np.array([c is not None for c in centers], dtype=bool)
    visible_areas = areas[present]
    trusted = present & ~leaked

    # Split trusted intervals at shot boundaries so no interval straddles a hard cut.
    sorted_spans = sorted(
        ((max(0, s), min(total, e), shot) for s, e, _, shot in raw_spans if s < e),
        key=lambda item: (item[0], item[1]),
    )
    if sorted_spans and all(type(shot) is int for _, _, shot in sorted_spans):
        merged_shots: list[tuple[int, int, int]] = []
        for lo, hi, shot in sorted_spans:
            if (
                merged_shots
                and merged_shots[-1][2] == shot
                and lo <= merged_shots[-1][1]
            ):
                prev_lo, prev_hi, prev_shot = merged_shots[-1]
                merged_shots[-1] = (prev_lo, max(prev_hi, hi), prev_shot)
            else:
                merged_shots.append((lo, hi, shot))
        cuts = sorted(
            {pt for lo, hi, _ in merged_shots for pt in (lo, hi) if 0 < pt < total}
        )
    else:
        cuts = sorted(
            {pt for lo, hi, _ in sorted_spans for pt in (lo, hi) if 0 < pt < total}
        )

    trusted_intervals: list[tuple[int, int]] = []
    for seg_lo, seg_hi in pairwise((0, *cuts, total)):
        for a, b in _intervals(trusted[seg_lo:seg_hi]):
            trusted_intervals.append((seg_lo + a, seg_lo + b))

    return {
        "leaked_mask": leaked,
        "leaked_frames": np.flatnonzero(leaked).tolist(),
        "leaked_intervals": _intervals(leaked),
        "trusted_intervals": tuple(trusted_intervals),
        "leak_detected": bool(leaked.any()),
        "baseline_area": baseline_area,
        "area_min": int(visible_areas.min()) if visible_areas.size else 0,
        "area_max": int(visible_areas.max()) if visible_areas.size else 0,
        "max_area_ratio": round(float(max_seen_ratio), 4),
    }


class Track:
    """A named subject. Missing frames have no center, even between detections."""

    def __init__(self, name, matte, frames, pose, device, *, bindings=()):
        self.name = name
        self.bindings = tuple(bindings)
        self.matte = _field(matte, frames.shape[:3])
        self._frames, self._pose, self._device = frames, pose, device
        self.centers = tuple(
            track_centroids([plane >= 0.5])[0] if plane.max() >= 0.5 else None
            for plane in self.matte
        )
        present = np.array([c is not None for c in self.centers])
        if not present.any():
            raise ValueError(f"no visible frames for {name}")
        self.visible, self.lost = _intervals(present), _intervals(~present)
        diag = detect_mask_leaks(self.matte, self.centers, bindings=self.bindings)
        self._leaked_mask = diag.pop("leaked_mask")
        self.leaked = diag["leaked_intervals"]
        self.trusted = diag["trusted_intervals"]
        self.diagnostics = diag

    @staticmethod
    def _is_tracker_binding(binding):
        return (
            binding.get("source") in ("box", "text")
            or binding.get("tracker") is not None
        )

    @property
    def tracker_sourced(self):
        return any(self._is_tracker_binding(b) for b in self.bindings)

    def tracker_sourced_in(self, start=0, stop=None):
        """Return True iff any binding overlapping [start, stop) is tracker-sourced."""
        total = len(self._leaked_mask)
        lo = max(0, start)
        hi = total if stop is None else min(total, max(0, stop))
        if lo >= hi:
            return False
        for binding in self.bindings:
            if not self._is_tracker_binding(binding):
                continue
            b_start = int(binding["start"]) if "start" in binding else 0
            b_stop = int(binding["stop"]) if "stop" in binding else total
            if b_start < hi and b_stop > lo:
                return True
        return False

    def leaked_in(self, start=0, stop=None):
        """Return leaked frame intervals clipped to [start, stop)."""
        total = len(self._leaked_mask)
        lo = max(0, start)
        hi = total if stop is None else min(total, max(0, stop))
        if lo >= hi:
            return ()
        clipped = np.zeros(total, dtype=bool)
        clipped[lo:hi] = self._leaked_mask[lo:hi]
        return _intervals(clipped)

    def describe(self):
        """Detection scores are not cross-shot identity evidence."""
        return {
            "name": self.name,
            "cross_shot_verified": False,
            "bindings": self.bindings,
            "leaked": self.leaked,
            "trusted": self.trusted,
            "leak_detected": bool(self.leaked),
            "max_area_ratio": self.diagnostics["max_area_ratio"],
        }

    @cached_property
    def pose(self):
        if self._pose is False:
            return None
        points = (
            _skeleton(self._frames, self.matte, self._device)
            if self._pose is True
            else self._pose(_readonly_pixels(self._frames), self.matte)
        )
        return _field(points, (len(self.matte), 17, 3))


class Analysis:
    """Shared frame data and independently tracked subjects keyed by name."""

    def __init__(self, frames, fps, device, tracker, detector, pose):
        self.frames, self.fps = frames, fps
        self.tracks = {}
        self.cuts = tuple(_cuts(frames))
        self._shots = tuple(pairwise((0, *self.cuts, len(frames))))
        self._device, self._tracker, self._detector, self._pose = (
            device,
            tracker,
            detector,
            pose,
        )
        self.depth = None

    def _bind(self, name, shot, start, stop, spec, detection=None):
        frames = self.frames[start:stop]
        record = {
            "shot": shot,
            "start": start,
            "stop": stop,
            "description": name,
            "frame": None,
            "source": None,
            "confidence": None,
            "tracker": None,
            "prompts": [],
            "identity": "unobserved",
        }
        if isinstance(spec, np.ndarray):
            local = spec
            visible = np.flatnonzero(local.max(axis=(1, 2)) >= 0.5)
            record.update(
                source="mask", frame=start + int(visible[0]) if visible.size else None
            )
        elif spec:
            # SAM2 converts the input with torch.from_numpy, which needs writable storage.
            pixels = (
                frames.copy()
                if self._tracker is vision.track_group
                else _readonly_pixels(frames)
            )
            local = _field(
                self._tracker(pixels, spec, device=self._device), frames.shape[:3]
            )
            for i, x, y, r, b in spec:
                region = local[i, int(y) : int(np.ceil(b)), int(x) : int(np.ceil(r))]
                if region.max() < 0.5:
                    raise ValueError(f"missing {name} part at frame {start + i}")
                record["prompts"].append(
                    [start + int(i), float(x), float(y), float(r), float(b)]
                )
            record.update(
                source="box",
                frame=start + int(min(p[0] for p in spec)),
                tracker="sam2" if self._tracker is vision.track_group else "external",
            )
        else:
            local = np.zeros(frames.shape[:3], dtype=np.float32)
        if record["frame"] is not None:
            record["identity"] = "caller"
        if detection is not None:
            record.update(
                source="text" if self._detector is None else "external_detector",
                confidence=detection.get(shot),
            )
            if spec:
                record["identity"] = "unverified"
        return local, record

    def _store(self, name, matte, bindings):
        track = Track(
            name, matte, self.frames, self._pose, self._device, bindings=bindings
        )
        self.tracks[name] = track
        self.__dict__.pop("camera_offsets", None)
        return track

    def _add(self, name, parts, detection=None):
        supplied = isinstance(parts, np.ndarray)
        matte = parts if supplied else np.zeros(self.frames.shape[:3], dtype=np.float32)
        bindings = []
        scope = (
            vision._sam2_video_scope(self._device)
            if not supplied and self._tracker is vision.track_group
            else nullcontext()
        )
        with scope:
            for shot, (start, stop) in enumerate(self._shots):
                spec = (
                    parts[start:stop]
                    if supplied
                    else [(i - start, *box) for i, *box in parts if start <= i < stop]
                )
                local, record = self._bind(name, shot, start, stop, spec, detection)
                if not supplied:
                    matte[start:stop] = local
                bindings.append(record)
        return self._store(name, matte, bindings)

    def rebind(self, name, subject, *, shot=None, span=None, description=None):
        """Replace an existing track in one shot or a half-open subrange of it."""
        original = self.tracks[name]
        if description is not None and (
            not isinstance(description, str) or not description.strip()
        ):
            raise ValueError("expected a nonempty description")
        if span is None and type(shot) is int and 0 <= shot < len(self._shots):
            start, stop = self._shots[shot]
        elif shot is None and span is not None:
            start, stop = span
            if type(start) is not int or type(stop) is not int or start >= stop:
                raise ValueError("expected a nonempty frame interval")
            shot = next(
                (i for i, (a, b) in enumerate(self._shots) if a <= start and stop <= b),
                None,
            )
            if shot is None:
                raise ValueError("frame interval must lie within one shot")
        else:
            raise ValueError("supply either a valid shot index or a frame interval")
        spec = _parts(self.frames[start:stop], subject)
        local, record = self._bind(name, shot, start, stop, spec)
        if record["frame"] is None:
            raise ValueError("replacement has no visible frames")
        record.update(description=description or name, identity="manual")
        bindings = [record]
        for old in original.bindings:
            if old["stop"] <= start or old["start"] >= stop:
                bindings.append(old)
            else:
                if old["start"] < start:
                    bindings.append(dict(old, stop=start))
                if old["stop"] > stop:
                    bindings.append(dict(old, start=stop))
        matte = original.matte.copy()
        matte[start:stop] = local
        return self._store(name, matte, sorted(bindings, key=lambda b: b["start"]))

    def find(self, name):
        """Return an existing track or detect and independently seed each shot."""
        if not isinstance(name, str) or not name.strip():
            raise ValueError("expected a nonempty subject name")
        if name in self.tracks:
            return self.tracks[name]
        owned_detector = self._detector is None
        raw_detect = _detector(self._device) if owned_detector else self._detector
        detect_ctx = (
            closing(raw_detect)
            if owned_detector and hasattr(raw_detect, "close")
            else nullcontext(raw_detect)
        )
        parts = []
        scores = {}
        with detect_ctx as detect:
            for shot, (start, stop) in enumerate(self._shots):
                for i in range(start, stop):
                    box = detect(_readonly_pixels(self.frames[i]), name)
                    if box is not None:
                        if isinstance(box, Mapping):
                            if "box" not in box:
                                raise ValueError("expected a detection box")
                            score = box.get("confidence")
                            if score is not None:
                                if (
                                    isinstance(score, bool)
                                    or not isinstance(score, Real)
                                    or not 0 <= score <= 1
                                ):
                                    raise ValueError(
                                        "expected a detection confidence in [0, 1]"
                                    )
                                scores[shot] = float(score)
                            box = box["box"]
                        parts.append(
                            (i, *vision._checked_boxes(box, self.frames.shape[2:0:-1]))
                        )
                        break
        del raw_detect
        if not parts:
            raise LookupError(f"subject not detected: {name}")
        if len(parts) > 1:
            warnings.warn(
                f"{name!r} matched independently in multiple shots; identity is unverified. Inspect Track.bindings or rebind.",
                stacklevel=2,
            )
        return self._add(name, parts, scores)

    @cached_property
    def camera_offsets(self):
        return _camera(self.frames, self.tracks.values(), self.cuts)

    @property
    def occlusions(self):
        """Per-frame (front, back) name pairs with overlapping masks and depth evidence."""
        if self.depth is None:
            return None
        order = []
        for i, depth in enumerate(self.depth):
            pairs = []
            for a, b in combinations(self.tracks.values(), 2):
                left, right = a.matte[i] >= 0.5, b.matte[i] >= 0.5
                if not (left & right).any():
                    continue
                u, v = depth[left & ~right], depth[right & ~left]
                if u.size and v.size:
                    d = np.median(u) - np.median(v)
                    if d:
                        pairs.append((a.name, b.name) if d > 0 else (b.name, a.name))
            order.append(tuple(pairs))
        return tuple(order)


def analyze(
    frames,
    *,
    subjects=None,
    queries=(),
    device="cuda",
    fps=24,
    depth=False,
    detector=None,
    tracker=None,
    pose=False,
):
    """Analyze a clip without loading weights until inference is requested.

    External callbacks receive read-only RGB snapshots. Use a private copy
    before passing them to libraries requiring writable arrays, including torch.from_numpy.
    """
    frames = vision._checked_frames(frames)
    if (
        isinstance(fps, bool)
        or not isinstance(fps, (int, float))
        or not np.isfinite(fps)
        or fps <= 0
    ):
        raise ValueError("expected a finite positive frame rate")
    if not isinstance(pose, bool) and not callable(pose):
        raise TypeError("expected a boolean or a pose estimator")
    if (tracker is not None and not callable(tracker)) or (
        detector is not None and not callable(detector)
    ):
        raise TypeError("expected callable inference providers")
    if isinstance(queries, str):
        queries = (queries,)
    queries = tuple(queries)
    subjects = {} if subjects is None else subjects
    if any(
        not isinstance(name, str) or not name.strip() for name in (*subjects, *queries)
    ):
        raise ValueError("expected nonempty subject names")
    specs = {name: _parts(frames, spec) for name, spec in subjects.items()}
    scene = Analysis(
        frames,
        fps,
        device,
        vision.track_group if tracker is None else tracker,
        detector,
        pose,
    )
    if depth is True:
        with torch.inference_mode():
            raw = vision._disparity(frames, device)
        for start, stop in scene._shots:
            segment = raw[start:stop]
            segment[:] = vision._relative_disparity(
                segment, np.broadcast_to(0, segment.shape)
            )
        scene.depth = raw
    elif depth is not False:
        scene.depth = _field(
            depth(_readonly_pixels(frames)) if callable(depth) else depth,
            frames.shape[:3],
        )
    if specs:
        scope = vision._sam2_video_scope(device) if tracker is None else nullcontext()
        with scope:
            for name, spec in specs.items():
                scene._add(name, spec)
    for name in queries:
        scene.find(name)
    return scene
