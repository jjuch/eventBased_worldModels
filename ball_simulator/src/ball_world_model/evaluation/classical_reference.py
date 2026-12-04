"""A classical reference for the body-point observer: corners detected in the rendered frames,
followed across frames, split into static scene and object by rigidity, and fitted by the
trajectory-and-structure solver of ``structure_fit``. It measures what hand-built image
processing reaches on these renders; it sets pass limits and is not part of any observer.

Per window (20 context frames):

    look      a crop around the body's true projection (image radius + margin)
    detect    corners of ``classical_features.detect_corners`` (sub-pixel)
    follow    tracks linked frame to frame in crop-centred coordinates: constant-velocity
              prediction, a gate around it, normalised cross-correlation of colour patches,
              one-to-one by best correlation
    split     each track triangulated as a static point with the true cameras: a small
              reprojection error means the static scene, the rest are object candidates
    fit       joint fit over all frames, body points and inertia unknown, Cauchy weights so
              that tracks that do not move with the body lose their weight
    score     position and spin as in the geometry test; orientation after aligning the kept
              points to the true vertices without labels (not for the sphere)

Image coordinates: detections in array coordinates (pixel centres at integers) are shifted by
half a pixel into the projection's convention. Run as ``ball_world_model classical-reference``.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from ball_world_model.evaluation.classical_features import (
    CROP_MARGIN_PX,
    _frame_paths,
    body_mask,
    detect_corners,
    frame_truth,
    load_frame,
)
from ball_world_model.evaluation.structure_fit import (
    joint_fit,
    labelled_alignment,
    run_resumable,
    structure_errors,
)
from ball_world_model.evaluation.trajectory_fit import FitSpec, Window

PATCH_RADIUS_PX = 3  # 7 x 7 colour patches
CORRELATION_MINIMUM = 0.7
GATE_PX = 4.0  # around the constant-velocity prediction
FIRST_GATE_PX = 15.0  # a track's second point, without a velocity yet
MINIMUM_TRACK_FRAMES = 3
STATIC_PX = 1.5  # reprojection RMS of a static point
ROBUST_PX = 2.0
KEPT_WEIGHT = 0.5
CORNER_PX = 3.0
ALIGNMENT_CANDIDATES = 2000
ALIGNMENT_KEPT_SHARE = 0.7  # trimmed nearest-vertex matching
LENGTH_BINS = ((3, 4), (5, 9), (10, 20))
LOG = logging.getLogger(__name__)


# --------------------------------------------------------------------------------------
# Tracks
# --------------------------------------------------------------------------------------


@dataclass
class Track:
    frames: list[int] = field(default_factory=list)
    points: list[np.ndarray] = field(default_factory=list)  # projection convention, px
    centred: list[np.ndarray] = field(default_factory=list)  # relative to the crop centre
    patch: np.ndarray | None = None


def _patch(image: np.ndarray, point: np.ndarray) -> np.ndarray | None:
    """Zero-mean, unit-norm colour patch around an array-coordinate point, or None at the
    image border."""
    column, row = np.round(point).astype(int)
    r = PATCH_RADIUS_PX
    if row - r < 0 or column - r < 0 or row + r >= image.shape[0] or column + r >= image.shape[1]:
        return None
    patch = image[row - r:row + r + 1, column - r:column + r + 1].ravel()
    patch = patch - patch.mean()
    norm = np.linalg.norm(patch)
    return patch / norm if norm > 1e-9 else None


def detect_frame(image: np.ndarray, window: Window, frame: int
                 ) -> tuple[np.ndarray, np.ndarray, list]:
    """Corners in the crop around the body's true projection: points [N, 2] (projection
    convention), the crop centre [2] (same convention) and their patches."""
    truth = frame_truth(window, frame)
    height, width = image.shape[:2]
    half = int(np.ceil(truth.radius + CROP_MARGIN_PX))
    x0, y0 = (max(int(np.floor(v)) - half, 0) for v in truth.centre)
    x1 = min(int(np.ceil(truth.centre[0])) + half + 1, width)
    y1 = min(int(np.ceil(truth.centre[1])) + half + 1, height)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return np.zeros((0, 2)), truth.centre + 0.5, []
    corners = detect_corners(image[y0:y1, x0:x1]) + np.array([x0, y0], dtype=float)
    patches = [_patch(image, corner) for corner in corners]
    keep = [index for index, patch in enumerate(patches) if patch is not None]
    return corners[keep] + 0.5, truth.centre + 0.5, [patches[index] for index in keep]


def link(detections: list[tuple[np.ndarray, np.ndarray, list]]) -> list[Track]:
    """Tracks over the frames' detections [(points, crop centre, patches)]."""
    finished: list[Track] = []
    active: list[Track] = []
    for frame, (points, centre, patches) in enumerate(detections):
        centred = points - centre
        pairs = []
        for number, track in enumerate(active):
            if len(track.centred) >= 2:
                predicted = 2 * track.centred[-1] - track.centred[-2]
                gate = GATE_PX
            else:
                predicted, gate = track.centred[-1], FIRST_GATE_PX
            for index in np.flatnonzero(np.linalg.norm(centred - predicted, axis=-1) <= gate):
                correlation = float(track.patch @ patches[index])
                if correlation >= CORRELATION_MINIMUM:
                    pairs.append((correlation, number, int(index)))
        used_tracks, used_points = set(), set()
        for _, number, index in sorted(pairs, reverse=True):
            if number in used_tracks or index in used_points:
                continue
            used_tracks.add(number)
            used_points.add(index)
            track = active[number]
            track.frames.append(frame)
            track.points.append(points[index])
            track.centred.append(centred[index])
            track.patch = patches[index]
        still = [track for number, track in enumerate(active) if number in used_tracks]
        finished += [track for number, track in enumerate(active) if number not in used_tracks]
        for index in range(len(points)):
            if index not in used_points:
                still.append(Track([frame], [points[index]], [centred[index]], patches[index]))
        active = still
    return [track for track in finished + active if len(track.frames) >= MINIMUM_TRACK_FRAMES]


def static_residual(track: Track, window: Window) -> float:
    """RMS reprojection error (px) of the track explained as one static point of the scene,
    triangulated with the true cameras (least squares over the viewing rays)."""
    directions, origins = [], []
    for frame, point in zip(track.frames, track.points, strict=True):
        ray = np.array([*(point - window.image_size / 2.0) / window.focal_length_px, 1.0])
        directions.append(window.camera_rotation[frame] @ ray / np.linalg.norm(ray))
        origins.append(window.camera_position[frame])
    normal = np.zeros((3, 3))
    right = np.zeros(3)
    for direction, origin in zip(directions, origins, strict=True):
        projector = np.eye(3) - np.outer(direction, direction)
        normal += projector
        right += projector @ origin
    if np.linalg.cond(normal) > 1e8:
        # No baseline (a camera that does not translate): any point on the first ray; a static
        # point then simply does not move in the image.
        static = origins[0] + directions[0]
    else:
        static = np.linalg.solve(normal, right)
    errors = []
    for frame, point in zip(track.frames, track.points, strict=True):
        in_camera = window.camera_rotation[frame].T @ (static - window.camera_position[frame])
        if in_camera[2] <= 0:
            return float("inf")
        errors.append(np.linalg.norm(window.project(in_camera) - point))
    return float(np.sqrt(np.mean(np.square(errors))))


# --------------------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------------------


def unlabelled_alignment(points: np.ndarray, vertices: np.ndarray, seed: int = 0
                         ) -> np.ndarray:
    """Rotation A [3, 3] that best places the estimated points [N, 3] on the true vertices
    [K, 3] (both about the centre of mass, metres) without correspondences: the best of random
    rotations by trimmed nearest-vertex distance, refined by trimmed iterative closest points
    (Kabsch on the matches)."""
    tree = cKDTree(vertices)
    keep = max(3, int(np.ceil(ALIGNMENT_KEPT_SHARE * len(points))))

    def cost(rotation: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        distance, nearest = tree.query(points @ rotation)  # points in the true body frame
        order = np.argsort(distance)[:keep]
        return float(np.mean(distance[order] ** 2)), order, nearest[order]

    candidates = Rotation.random(ALIGNMENT_CANDIDATES, random_state=seed).as_matrix()
    scores = [cost(rotation)[0] for rotation in candidates]
    best_rotation, best_cost = None, np.inf
    for rotation in candidates[np.argsort(scores)[:10]]:
        for _ in range(20):
            _, order, nearest = cost(rotation)
            # points ~ A vertices, so the rotation into the true body frame is A^T
            rotation = labelled_alignment(points[order], vertices[nearest])
        value = cost(rotation)[0]
        if value < best_cost:
            best_rotation, best_cost = rotation, value
    return best_rotation


# --------------------------------------------------------------------------------------
# One window
# --------------------------------------------------------------------------------------


def run_window(window: Window, index: int, datasets: Path) -> dict:
    last = len(window.time) - 1
    paths, fps = _frame_paths(datasets, window.trajectory_id)
    detections, masks = [], []
    for frame, moment in enumerate(window.time):
        image = load_frame(paths[int(round(moment * fps))])
        detections.append(detect_frame(image, window, frame))
        masks.append(frame_truth(window, frame))
    tracks = link(detections)
    record: dict = {"index": index, "shape": window.shape,
                    "trajectory_id": window.trajectory_id, "tracks": len(tracks)}

    # Truth per track: on the body (majority of its points inside the silhouette), on a corner.
    on_body, on_corner, static = [], [], []
    for track in tracks:
        inside, near = [], []
        for frame, point in zip(track.frames, track.points, strict=True):
            truth = masks[frame]
            array = point - 0.5
            inside.append(bool(body_mask(truth, array[None, 0], array[None, 1])[0]))
            if len(truth.corners) and truth.corner_visible.any():
                distance = np.linalg.norm(truth.corners[truth.corner_visible] - array, axis=-1)
                near.append(distance.min() <= CORNER_PX)
            else:
                near.append(False)
        on_body.append(np.mean(inside) > 0.5)
        on_corner.append(np.mean(near) >= 0.5)
        static.append(static_residual(track, window) <= STATIC_PX)
    on_body, on_corner, static = (np.asarray(values, dtype=bool)
                                  for values in (on_body, on_corner, static))
    lengths = np.array([len(track.frames) for track in tracks])
    record["split"] = [{
        "frames": [low, high],
        "tracks": int(((lengths >= low) & (lengths <= high)).sum()),
        "object_and_on_body": int(((lengths >= low) & (lengths <= high) & ~static
                                   & on_body).sum()),
        "object_not_on_body": int(((lengths >= low) & (lengths <= high) & ~static
                                   & ~on_body).sum()),
        "static_and_on_body": int(((lengths >= low) & (lengths <= high) & static
                                   & on_body).sum()),
    } for low, high in LENGTH_BINS]

    candidates = [track for track, is_static in zip(tracks, static, strict=True)
                  if not is_static]
    if not candidates:
        return record | {"fit": None}
    measured = np.zeros((last + 1, len(candidates), 2))
    detected = np.zeros((last + 1, len(candidates)), bool)
    for column, track in enumerate(candidates):
        measured[track.frames, column] = track.points
        detected[track.frames, column] = True
    result = joint_fit(window, FitSpec(0, last), measured, detected, 1.0,
                       window.first_guess(last), True, None, robust_px=ROBUST_PX)
    if result is None:
        return record | {"fit": None}
    weights = np.where(detected, result.weights, np.nan)
    kept = np.nanmean(weights, axis=0) >= KEPT_WEIGHT
    candidate_truth = [(body, corner) for track, body, corner, is_static in zip(
        tracks, on_body, on_corner, static, strict=True) if not is_static]
    record["kept"] = {"tracks": int(kept.sum()),
                      "on_body": int(sum(c[0] for c, k in zip(candidate_truth, kept,
                                                              strict=True) if k)),
                      "on_corner": int(sum(c[1] for c, k in zip(candidate_truth, kept,
                                                                strict=True) if k))}
    metric = np.exp(result.belief.state.log_scale) * result.belief.points[kept]
    # Orientation needs at least 3 kept points at finite distances (a diverged fit has none);
    # the sphere's true pattern points are not modelled.
    with np.errstate(over="ignore", invalid="ignore"):
        finite = bool(np.isfinite(np.square(metric).sum()))
    orientation_scored = window.shape != "sphere" and kept.sum() >= 3 and finite
    alignment = (unlabelled_alignment(metric, window.points) if orientation_scored
                 else np.eye(3))
    scored = structure_errors(result, window, last, alignment=alignment)
    scored.pop("scale_percent")  # the size unit is the start's guess, not the true size
    if not orientation_scored:
        scored["orientation_deg"] = None
    record["fit"] = scored
    return record


def _run_indexed(item: tuple[int, tuple[Window, Path]]) -> dict:
    index, (window, datasets) = item
    try:
        return run_window(window, index, datasets)
    except Exception as error:  # one failing window must not stop the experiment
        return {"index": index, "shape": window.shape, "trajectory_id": window.trajectory_id,
                "error": repr(error)}


def summarise(results: list[dict]) -> dict:
    """Medians per shape group of the fit's errors; the rigidity split by track length; the
    share of kept tracks on the body and on a true corner."""
    valid = [r for r in results if "error" not in r]
    groups = {"training_shapes": [r for r in valid if r["shape"] != "box"],
              "box": [r for r in valid if r["shape"] == "box"]}
    for shape in sorted({r["shape"] for r in valid}):
        groups[shape] = [r for r in valid if r["shape"] == shape]
    summary: dict = {"failed_windows": [r for r in results if "error" in r], "groups": {}}
    for group, rows in groups.items():
        fits = [r["fit"] for r in rows if r.get("fit")]
        entry: dict = {"windows": len(rows), "fits": len(fits),
                       "tracks_per_window": float(np.mean([r["tracks"] for r in rows]))
                       if rows else None}
        for key in ("position_mm", "along_ray_mm", "orientation_deg", "spin_radps",
                    "velocity_mps"):
            values = [abs(f[key]) for f in fits if f.get(key) is not None]
            if values:
                entry[key] = {"median": float(np.median(values)),
                              "p75": float(np.percentile(values, 75))}
        split = []
        for number, (low, high) in enumerate(LENGTH_BINS):
            totals = {key: sum(r["split"][number][key] for r in rows) for key in
                      ("tracks", "object_and_on_body", "object_not_on_body",
                       "static_and_on_body")}
            on_body = totals["object_and_on_body"] + totals["static_and_on_body"]
            objects = totals["object_and_on_body"] + totals["object_not_on_body"]
            split.append({"frames": [low, high], "tracks": totals["tracks"],
                          "object_precision": totals["object_and_on_body"] / objects
                          if objects else None,
                          "object_recall": totals["object_and_on_body"] / on_body
                          if on_body else None})
        entry["rigidity_split"] = split
        kept = [r["kept"] for r in rows if r.get("kept")]
        tracks = sum(k["tracks"] for k in kept)
        entry["kept_tracks_per_window"] = tracks / len(kept) if kept else None
        entry["kept_on_body"] = sum(k["on_body"] for k in kept) / tracks if tracks else None
        entry["kept_on_corner"] = sum(k["on_corner"] for k in kept) / tracks if tracks else None
        summary["groups"][group] = entry
    return summary


def run_reference(windows_path: Path, datasets: Path, output: Path, workers: int = 16) -> dict:
    """The classical reference on every window of ``windows.npz``; resumable; writes
    results.jsonl and summary.json."""
    output.mkdir(parents=True, exist_ok=True)
    with np.load(windows_path, allow_pickle=True) as stored:
        windows = list(stored["windows"])
    results = run_resumable([(window, datasets) for window in windows], _run_indexed,
                            output / "results.jsonl", workers)
    summary = summarise(results)
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
