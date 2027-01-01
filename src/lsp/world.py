"""Back-project measured subject surfaces into a shared calibrated coordinate frame."""

from collections import Counter
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .analysis import Analysis
from .spatial import Camera


@dataclass
class WorldTrack:
    """World-space observations indexed by video frame. Missing vectors are NaN."""

    name: str
    positions: np.ndarray
    valid: np.ndarray
    bounds: np.ndarray
    directions: np.ndarray
    camera_z: np.ndarray
    status: tuple[str, ...]


def _measure(camera, depth, support):
    y, x = np.nonzero(support & (depth > 0))
    if not len(x):
        return None
    z = depth[y, x].astype(np.float64)
    # Reject isolated depth spikes and disconnected mask specks before measuring extent.
    if len(z) >= 5:
        keep = np.ones(len(z), dtype=bool)
        for values, floor in ((z, 0.02 * np.median(z)), (x, 1), (y, 1)):
            error = abs(values - np.median(values))
            keep &= error <= max(4.5 * np.median(error), floor)
        x, y, z = x[keep], y[keep], z[keep]
    if not len(z):
        return None
    uv = (np.column_stack((x, y)) + 0.5) / camera.size
    points = camera.unproject(uv, z)
    if not np.isfinite(points).all():
        raise ValueError("non-finite world coordinates")
    position, axial = np.median(points, axis=0), np.median(z)
    if not np.isfinite(position).all() or not np.isfinite(axial):
        raise ValueError("world measurements exceed numeric range")
    return position, (points.min(0), points.max(0)), axial


class WorldScene:
    """Observe existing Analysis tracks using positive optical-axis depth and camera poses."""

    def __init__(self, analysis, cameras, depth, *, units):
        if not isinstance(analysis, Analysis):
            raise TypeError("expected an Analysis")
        if not isinstance(units, str) or not units.strip():
            raise ValueError("supply the shared units of depth and camera translations")
        count, height, width, _ = analysis.frames.shape
        self.cameras = tuple(cameras)
        if len(self.cameras) != count or any(
            not isinstance(c, Camera) or tuple(c.size) != (width, height)
            for c in self.cameras
        ):
            raise ValueError("expected one matching calibrated camera per frame")
        depth = np.asarray(depth)
        if analysis.depth is not None and np.shares_memory(depth, analysis.depth):
            raise ValueError(
                "relative inverse depth cannot supply optical-axis distances"
            )
        if (
            depth.shape != (count, height, width)
            or depth.dtype.kind not in "iuf"
            or np.isinf(depth).any()
            or (depth < 0).any()
        ):
            raise ValueError(
                "expected positive THW optical-axis depth, 0 or NaN for missing"
            )
        self.units, self.fps, self.cuts = (
            units.strip(),
            float(analysis.fps),
            analysis.cuts,
        )
        self.tracks = {}
        self.overlaps = []
        names = tuple(analysis.tracks)
        observations = {name: [] for name in names}
        for i, camera in enumerate(self.cameras):
            masks = {
                name: track.matte[i] >= 0.5 for name, track in analysis.tracks.items()
            }
            # A shared pixel has only one depth sample and cannot describe two surfaces.
            unique = sum(masks.values()) == 1
            self.overlaps.append(
                tuple(
                    (a, b)
                    for a, b in combinations(names, 2)
                    if (masks[a] & masks[b]).any()
                )
            )
            for name, mask in masks.items():
                visible = mask & unique
                if not mask.any():
                    item = "not_visible"
                elif not visible.any():
                    item = "ambiguous_overlap"
                else:
                    item = _measure(camera, depth[i], visible) or "missing_depth"
                observations[name].append(item)

        for name, items in observations.items():
            positions = np.full((count, 3), np.nan)
            bounds = np.full((count, 2, 3), np.nan)
            directions = np.full_like(positions, np.nan)
            z = np.full(count, np.nan)
            status = []
            for i, item in enumerate(items):
                if isinstance(item, str):
                    status.append(item)
                    continue
                positions[i], bounds[i], z[i] = item
                status.append("observed")
                if i and i not in self.cuts and np.isfinite(z[i - 1]):
                    step = positions[i] - positions[i - 1]
                    length = np.linalg.norm(step)
                    if not np.isfinite(length):
                        raise ValueError("world displacement exceeds numeric range")
                    directions[i] = step / length if length > 1e-12 else 0
            self.tracks[name] = WorldTrack(
                name, positions, np.isfinite(z), bounds, directions, z, tuple(status)
            )

    def find(self, name):
        """Look up a measured track without initiating detection."""
        return self.tracks[name]

    @property
    def occlusions(self):
        """Estimated (near, far) pairs where masks overlap and optical depths differ."""
        result = []
        for i, pairs in enumerate(self.overlaps):
            ordered = []
            for a, b in pairs:
                za, zb = self.tracks[a].camera_z[i], self.tracks[b].camera_z[i]
                if np.isfinite(za) and np.isfinite(zb) and not np.isclose(za, zb):
                    ordered.append((a, b) if za < zb else (b, a))
            result.append(tuple(ordered))
        return tuple(result)

    def describe(self, *, max_frames=8, max_tracks=16):
        """Return a bounded JSON-compatible sample and whole-clip observation counts."""
        if any(type(n) is not int or n < 1 for n in (max_frames, max_tracks)):
            raise ValueError("summary limits must be positive integers")
        count = len(self.cameras)
        names = tuple(self.tracks)[:max_tracks]
        origins = np.stack([camera.camera_to_world[:3, 3] for camera in self.cameras])
        summary = {
            "units": self.units,
            "fps": self.fps,
            "frame_count": count,
            "size_wh": list(self.cameras[0].size),
            "coordinates": "World XYZ from camera_to_world. Camera +X right, +Y down, +Z forward. Depth is camera Z. Pixel centers (x+0.5, y+0.5).",
            "evidence": "Visible surfaces only. Object interiors, hidden surfaces and unobserved times are not reconstructed.",
            "camera_translation_observed": not np.allclose(
                origins, origins[0], rtol=0, atol=1e-9
            ),
            "cuts": list(self.cuts[:max_frames]),
            "omitted_cuts": max(0, len(self.cuts) - max_frames),
            "omitted_tracks": len(self.tracks) - len(names),
            "tracks": {},
            "samples": [],
        }
        for name in names:
            track = self.tracks[name]
            seen = track.bounds[track.valid]
            summary["tracks"][name] = {
                "frames_by_status": dict(Counter(track.status)),
                "observed_bounds": [
                    seen[:, 0].min(0).tolist(),
                    seen[:, 1].max(0).tolist(),
                ]
                if len(seen)
                else None,
            }
        occlusions = self.occlusions
        for i in np.linspace(0, count - 1, min(count, max_frames), dtype=int).tolist():
            camera = self.cameras[i]
            sample = {
                "frame": i,
                "camera_to_world": camera.camera_to_world.tolist(),
                "intrinsics": camera.intrinsics.tolist(),
                "near_to_far": [],
                "objects": {},
                "overlaps": [
                    [a, b] for a, b in self.overlaps[i] if a in names and b in names
                ],
                "estimated_front_back": [
                    [a, b] for a, b in occlusions[i] if a in names and b in names
                ],
            }
            for name in names:
                track = self.tracks[name]
                sample["objects"][name] = {
                    "status": track.status[i],
                    "position": track.positions[i].tolist() if track.valid[i] else None,
                    "camera_z": float(track.camera_z[i]) if track.valid[i] else None,
                    "direction": track.directions[i].tolist()
                    if np.isfinite(track.directions[i]).all()
                    else None,
                }
            groups = sample["near_to_far"]
            for name in sorted(
                (n for n in names if self.tracks[n].valid[i]),
                key=lambda n: self.tracks[n].camera_z[i],
            ):
                if groups and np.isclose(
                    self.tracks[groups[-1][0]].camera_z[i],
                    self.tracks[name].camera_z[i],
                ):
                    groups[-1].append(name)
                else:
                    groups.append([name])
            summary["samples"].append(sample)
        return summary
