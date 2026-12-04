"""Classical corner and edge detection in rendered frames, scored against the body's true corners
and edges projected with the simulator's poses.

    corners   colour structure tensor (derivative-of-Gaussian gradients summed over RGB, smoothed
              by a Gaussian window); score: its smaller eigenvalue (Shi-Tomasi); non-maximum
              suppression; sub-pixel location by gradient orthogonality (Foerstner): the corner x
              minimises sum_p (g_p . (x - p))^2 over the gradients g_p around it
    edges     largest eigenvalue of the unsmoothed colour tensor as edge strength, its eigenvector
              as the edge normal; non-maximum suppression across the edge, hysteresis thresholds,
              sub-pixel by a parabola across the edge (Canny's scheme on a colour image)

Image coordinates: x right, y down, in pixels, pixel centres at integers (array indices). The
geometry comes from the windows collected for the trajectory-fit ceiling (``windows.npz``); the
frames from the rendered datasets. Run as ``ball_world_model classical-feature-baseline``.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial import Delaunay

from ball_world_model.evaluation.plots import polyhedron_edges
from ball_world_model.evaluation.trajectory_fit import Window, _facing

GRADIENT_SIGMA_PX = 1.0
WINDOW_SIGMA_PX = 1.5  # structure-tensor window for the corner score
CORNER_SUPPRESSION_PX = 5  # non-maximum suppression window (side)
CORNER_RELATIVE_THRESHOLD = 0.05  # of the crop's largest corner score
REFINE_RADIUS_PX = 3  # half side of the window of the sub-pixel corner estimate
EDGE_THRESHOLDS = (0.1, 0.2)  # hysteresis, of the crop's largest edge strength
CROP_MARGIN_PX = 6
CORNER_MATCH_PX = 3.0
EDGE_MATCH_PX = 2.0
EDGE_ANGLE_DEG = 20.0
EDGE_END_PX = 2.0  # samples this close to an edge's end points are left out (corners)
LOG = logging.getLogger(__name__)


# --------------------------------------------------------------------------------------
# Detectors
# --------------------------------------------------------------------------------------


def colour_gradients(image: np.ndarray, sigma: float = GRADIENT_SIGMA_PX
                     ) -> tuple[np.ndarray, np.ndarray]:
    """Derivative-of-Gaussian gradients of an RGB image [H, W, 3] (values 0-1): d/dx and d/dy,
    each [H, W, 3]."""
    gradient_x = np.stack([ndimage.gaussian_filter(image[..., c], sigma, order=(0, 1))
                           for c in range(image.shape[-1])], axis=-1)
    gradient_y = np.stack([ndimage.gaussian_filter(image[..., c], sigma, order=(1, 0))
                           for c in range(image.shape[-1])], axis=-1)
    return gradient_x, gradient_y


def _tensor(gradient_x: np.ndarray, gradient_y: np.ndarray, window_sigma: float | None
            ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Entries (xx, xy, yy) [H, W] of the colour structure tensor, smoothed if window_sigma."""
    entries = [(gradient_x * gradient_x).sum(-1), (gradient_x * gradient_y).sum(-1),
               (gradient_y * gradient_y).sum(-1)]
    if window_sigma:
        entries = [ndimage.gaussian_filter(entry, window_sigma) for entry in entries]
    return tuple(entries)


def _eigenvalues(xx: np.ndarray, xy: np.ndarray, yy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    root = np.sqrt((xx - yy) ** 2 + 4.0 * xy**2)
    return 0.5 * (xx + yy - root), 0.5 * (xx + yy + root)


def detect_corners(image: np.ndarray) -> np.ndarray:
    """Sub-pixel corners [N, 2] (x, y) of an RGB image [H, W, 3]."""
    gradient_x, gradient_y = colour_gradients(image)
    smaller, _ = _eigenvalues(*_tensor(gradient_x, gradient_y, WINDOW_SIGMA_PX))
    peak = ndimage.maximum_filter(smaller, size=CORNER_SUPPRESSION_PX)
    keep = (smaller == peak) & (smaller >= CORNER_RELATIVE_THRESHOLD * smaller.max()) & (
        smaller > 0)
    rows, columns = np.nonzero(keep)
    xx, xy, yy = _tensor(gradient_x, gradient_y, None)
    height, width = smaller.shape
    corners = []
    for row, column in zip(rows, columns, strict=True):
        estimate = np.array([column, row], dtype=float)
        for _ in range(3):
            centre = np.round(estimate).astype(int)
            low = np.maximum(centre - REFINE_RADIUS_PX, 0)
            high = np.minimum(centre + REFINE_RADIUS_PX + 1, [width, height])
            if np.any(high - low < 3):
                break
            ys, xs = np.mgrid[low[1]:high[1], low[0]:high[0]]
            a, b, c = (entry[low[1]:high[1], low[0]:high[0]] for entry in (xx, xy, yy))
            matrix = np.array([[a.sum(), b.sum()], [b.sum(), c.sum()]])
            vector = np.array([(a * xs + b * ys).sum(), (b * xs + c * ys).sum()])
            if np.linalg.cond(matrix) > 1e6:
                break
            estimate = np.linalg.solve(matrix, vector)
        if np.linalg.norm(estimate - [column, row]) <= REFINE_RADIUS_PX:
            corners.append(estimate)
    return np.asarray(corners, dtype=float).reshape(-1, 2)


def detect_edges(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sub-pixel edge points [M, 2] (x, y) and unit edge normals [M, 2] of an RGB image."""
    gradient_x, gradient_y = colour_gradients(image)
    xx, xy, yy = _tensor(gradient_x, gradient_y, None)
    _, larger = _eigenvalues(xx, xy, yy)
    strength = np.sqrt(np.maximum(larger, 0.0))
    angle = 0.5 * np.arctan2(2.0 * xy, xx - yy)  # direction of the largest change
    normal_x, normal_y = np.cos(angle), np.sin(angle)
    height, width = strength.shape
    ys, xs = np.mgrid[0:height, 0:width].astype(float)

    def along(offset: float) -> np.ndarray:
        return ndimage.map_coordinates(strength, [ys + offset * normal_y, xs + offset * normal_x],
                                       order=1, mode="nearest")

    before, after = along(-1.0), along(1.0)
    ridge = (strength >= before) & (strength > after)
    low, high = (threshold * strength.max() for threshold in EDGE_THRESHOLDS)
    weak = ridge & (strength >= low)
    labels, count = ndimage.label(weak, structure=np.ones((3, 3)))
    strong_labels = np.unique(labels[weak & (strength >= high)])
    kept = np.isin(labels, strong_labels[strong_labels > 0])
    rows, columns = np.nonzero(kept)
    curvature = before[rows, columns] - 2.0 * strength[rows, columns] + after[rows, columns]
    offset = np.where(np.abs(curvature) > 1e-12,
                      0.5 * (before[rows, columns] - after[rows, columns]) / np.where(
                          np.abs(curvature) > 1e-12, curvature, 1.0), 0.0)
    offset = np.clip(offset, -0.5, 0.5)
    normals = np.stack((normal_x[rows, columns], normal_y[rows, columns]), axis=-1)
    points = np.stack((columns, rows), axis=-1).astype(float) + offset[:, None] * normals
    return points, normals


# --------------------------------------------------------------------------------------
# Truth in the image
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class FrameTruth:
    """The body in one frame, image coordinates (pixel centres at integers)."""

    corners: np.ndarray  # [K, 2] every vertex (polyhedra) or empty (sphere)
    corner_visible: np.ndarray  # [K]
    edges: list[tuple[np.ndarray, np.ndarray]]  # visible edges as (start, end) [2] each
    centre: np.ndarray  # [2]
    radius: float  # px, largest distance of the outline from the centre
    sphere: bool


def frame_truth(window: Window, frame: int) -> FrameTruth:
    """Project the body of ``window`` in ``frame`` with the true poses."""
    rotation, position = window.true_rotation[frame], window.true_position[frame]
    to_camera = window.camera_rotation[frame].T
    centre_camera = to_camera @ (position - window.camera_position[frame])
    centre = window.project(centre_camera) - 0.5
    sphere = window.shape == "sphere"
    if sphere:
        radius_m = float(np.linalg.norm(window.points[0]))
        return FrameTruth(np.zeros((0, 2)), np.zeros(0, bool), [], centre,
                          window.focal_length_px * radius_m / centre_camera[2], True)
    vertices = window.points
    world = vertices @ rotation.T + position
    in_camera = (world - window.camera_position[frame]) @ to_camera.T
    corners = window.project(in_camera) - 0.5
    normals_camera = [(to_camera @ rotation @ normal.T).T[None] for normal in window.normals]
    visible = _facing(normals_camera, in_camera[None])[0]
    edges = []
    for first, second, normal_a, normal_b in polyhedron_edges(vertices):
        middle = 0.5 * (in_camera[first] + in_camera[second])
        faces = np.stack((to_camera @ rotation @ normal_a, to_camera @ rotation @ normal_b))
        if np.any(faces @ middle < 0):
            edges.append((corners[first], corners[second]))
    radius = float(np.linalg.norm(corners - centre, axis=-1).max())
    return FrameTruth(corners, visible, edges, centre, radius, False)


def body_mask(truth: FrameTruth, xs: np.ndarray, ys: np.ndarray, grow_px: float = 1.0
              ) -> np.ndarray:
    """Pixels of the projected body (grown by ``grow_px``): its outline is the hull of the
    projected vertices, or a circle for the sphere."""
    points = np.stack((xs, ys), axis=-1)
    if truth.sphere:
        return np.linalg.norm(points - truth.centre, axis=-1) <= truth.radius + grow_px
    hull_points = truth.corners + grow_px * (truth.corners - truth.centre) / np.maximum(
        np.linalg.norm(truth.corners - truth.centre, axis=-1, keepdims=True), 1e-9)
    return Delaunay(hull_points).find_simplex(points) >= 0


# --------------------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------------------


@dataclass
class ShapeTally:
    """Accumulated detections and errors of one shape."""

    visible_corners: int = 0
    matched_corners: int = 0
    corner_errors: list[float] = field(default_factory=list)
    corner_offsets: list[np.ndarray] = field(default_factory=list)
    detections_on_corner: int = 0
    detections_on_body: int = 0
    detections_on_background: int = 0
    edge_samples: int = 0
    matched_edge_samples: int = 0
    edge_distances: list[float] = field(default_factory=list)
    edge_points: int = 0
    edge_points_on_true_edge: int = 0
    frames: int = 0

    def summary(self) -> dict:
        detections = (self.detections_on_corner + self.detections_on_body
                      + self.detections_on_background)

        def share(part: int, whole: int) -> float | None:
            return part / whole if whole else None

        errors = np.asarray(self.corner_errors)
        result = {
            "frames": self.frames,
            "corner_detections_per_frame": detections / max(self.frames, 1),
            "corner_detections_on_true_corner": share(self.detections_on_corner, detections),
            "corner_detections_elsewhere_on_body": share(self.detections_on_body, detections),
            "corner_detections_on_background": share(self.detections_on_background, detections),
        }
        if self.visible_corners:
            result |= {
                "corner_recall": share(self.matched_corners, self.visible_corners),
                "corner_error_px": {"median": float(np.median(errors)),
                                    "p75": float(np.percentile(errors, 75))} if len(errors) else
                None,
                "corner_mean_offset_px": np.mean(self.corner_offsets, axis=0).tolist()
                if self.corner_offsets else None,
            }
        if self.edge_samples:
            distances = np.asarray(self.edge_distances)
            result |= {
                "edge_recall": share(self.matched_edge_samples, self.edge_samples),
                "edge_distance_px": {"median": float(np.median(distances)),
                                     "p75": float(np.percentile(distances, 75))}
                if len(distances) else None,
                "edge_points_on_true_edge": share(self.edge_points_on_true_edge,
                                                  self.edge_points),
            }
        return result


def _segment_distances(points: np.ndarray, start: np.ndarray, end: np.ndarray
                       ) -> tuple[np.ndarray, np.ndarray]:
    """Distance of points [N, 2] across the segment's line, and whether their foot lies on it."""
    direction = end - start
    length = float(np.linalg.norm(direction))
    tangent = direction / max(length, 1e-9)
    normal = np.array([-tangent[1], tangent[0]])
    relative = points - start
    along = relative @ tangent
    return np.abs(relative @ normal), (along >= 0) & (along <= length)


def score_frame(image: np.ndarray, truth: FrameTruth, tally: ShapeTally) -> dict:
    """Detect in the crop around the projected body and add the comparison to ``tally``.
    Returns the crop's detections (image coordinates) for figures."""
    height, width = image.shape[:2]
    half = int(np.ceil(truth.radius + CROP_MARGIN_PX))
    x0, y0 = (max(int(np.floor(v)) - half, 0) for v in truth.centre)
    x1, y1 = min(int(np.ceil(truth.centre[0])) + half + 1, width), min(
        int(np.ceil(truth.centre[1])) + half + 1, height)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return {}
    crop = image[y0:y1, x0:x1]
    offset = np.array([x0, y0], dtype=float)
    corners = detect_corners(crop) + offset
    edge_points, edge_normals = detect_edges(crop)
    edge_points = edge_points + offset
    tally.frames += 1

    on_body = body_mask(truth, corners[:, 0], corners[:, 1]) if len(corners) else np.zeros(0, bool)
    matched_detection = np.zeros(len(corners), bool)
    if not truth.sphere:
        inside = ((truth.corners[:, 0] >= x0) & (truth.corners[:, 0] < x1)
                  & (truth.corners[:, 1] >= y0) & (truth.corners[:, 1] < y1))
        targets = np.flatnonzero(truth.corner_visible & inside)
        tally.visible_corners += len(targets)
        if len(corners) and len(targets):
            distance = np.linalg.norm(corners[:, None] - truth.corners[targets][None], axis=-1)
            pairs = sorted((distance[i, j], i, j) for i in range(len(corners))
                           for j in range(len(targets)) if distance[i, j] <= CORNER_MATCH_PX)
            used_detection, used_target = set(), set()
            for value, i, j in pairs:
                if i in used_detection or j in used_target:
                    continue
                used_detection.add(i)
                used_target.add(j)
                matched_detection[i] = True
                tally.corner_errors.append(float(value))
                tally.corner_offsets.append(corners[i] - truth.corners[targets[j]])
            tally.matched_corners += len(used_target)
    tally.detections_on_corner += int(matched_detection.sum())
    tally.detections_on_body += int((on_body & ~matched_detection).sum())
    tally.detections_on_background += int((~on_body & ~matched_detection).sum())

    if truth.edges:
        cosine = np.cos(np.radians(EDGE_ANGLE_DEG))
        on_true_edge = np.zeros(len(edge_points), bool)
        for start, end in truth.edges:
            length = float(np.linalg.norm(end - start))
            if length <= 2 * EDGE_END_PX:
                continue
            tangent = (end - start) / length
            normal = np.array([-tangent[1], tangent[0]])
            aligned = np.abs(edge_normals @ normal) >= cosine
            across, within = _segment_distances(edge_points, start, end)
            on_true_edge |= aligned & within & (across <= EDGE_MATCH_PX)
            for step in np.arange(EDGE_END_PX, length - EDGE_END_PX + 1e-9, 1.0):
                sample = start + step * tangent
                if not (x0 <= sample[0] < x1 and y0 <= sample[1] < y1):
                    continue
                tally.edge_samples += 1
                relative = edge_points - sample
                candidates = aligned & (np.abs(relative @ tangent) <= 0.5) & (
                    np.abs(relative @ normal) <= EDGE_MATCH_PX)
                if candidates.any():
                    tally.matched_edge_samples += 1
                    tally.edge_distances.append(float(np.abs(relative[candidates] @ normal).min()))
        tally.edge_points += len(edge_points)
        tally.edge_points_on_true_edge += int(on_true_edge.sum())
    return {"corners": corners, "edge_points": edge_points, "crop": (x0, y0, x1, y1)}


# --------------------------------------------------------------------------------------
# The measurement
# --------------------------------------------------------------------------------------


def _frame_paths(datasets: Path, trajectory_id: str) -> tuple[list[Path], float]:
    import pandas as pd

    from ball_world_model.data.discovery import animation_frame_paths

    name, number = trajectory_id.split("/")
    manifest = pd.read_parquet(datasets / name / "manifest.parquet")
    row = manifest[manifest["trajectory_id"].astype(str).str.zfill(8) == number].iloc[0]
    return animation_frame_paths(row["rgb_directory"]), float(row["fps"])


def load_frame(path: Path) -> np.ndarray:
    from PIL import Image

    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=float) / 255.0


def run_baseline(windows_path: Path, datasets: Path, output: Path) -> dict:
    """Score the detectors on every context frame of the collected windows; write summary.json
    and a figure with one example crop per shape."""
    output.mkdir(parents=True, exist_ok=True)
    with np.load(windows_path, allow_pickle=True) as stored:
        windows = list(stored["windows"])
    tallies: dict[str, ShapeTally] = {}
    examples: dict[str, tuple] = {}
    for number, window in enumerate(windows):
        paths, fps = _frame_paths(datasets, window.trajectory_id)
        tally = tallies.setdefault(window.shape, ShapeTally())
        for frame, moment in enumerate(window.time):
            image = load_frame(paths[int(round(moment * fps))])
            truth = frame_truth(window, frame)
            found = score_frame(image, truth, tally)
            if found and window.shape not in examples and frame == len(window.time) - 1:
                examples[window.shape] = (image, truth, found)
        if (number + 1) % 25 == 0:
            LOG.info("%d/%d windows", number + 1, len(windows))
    summary = {shape: tally.summary() for shape, tally in sorted(tallies.items())}
    polyhedra = ShapeTally()
    for shape, tally in tallies.items():
        if shape not in ("sphere", "box"):
            for name in vars(polyhedra):
                value = getattr(tally, name)
                setattr(polyhedra, name, getattr(polyhedra, name) + value)
    summary["training_polyhedra"] = polyhedra.summary()
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    example_figure(examples, output / "examples.png")
    return summary


def example_figure(examples: dict[str, tuple], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    shapes = sorted(examples)
    figure, axes = plt.subplots(1, len(shapes), figsize=(3.2 * len(shapes), 3.6))
    for axis, shape in zip(np.atleast_1d(axes), shapes, strict=True):
        image, truth, found = examples[shape]
        x0, y0, x1, y1 = found["crop"]
        axis.imshow(image[y0:y1, x0:x1], extent=(x0 - 0.5, x1 - 0.5, y1 - 0.5, y0 - 0.5))
        for start, end in truth.edges:
            axis.plot([start[0], end[0]], [start[1], end[1]], color="lime", linewidth=0.8)
        if len(truth.corners):
            seen = truth.corners[truth.corner_visible]
            axis.scatter(seen[:, 0], seen[:, 1], s=40, facecolors="none", edgecolors="lime")
        points = found["edge_points"]
        axis.scatter(points[:, 0], points[:, 1], s=1, color="tab:blue")
        corners = found["corners"]
        axis.scatter(corners[:, 0], corners[:, 1], s=30, marker="+", color="red")
        axis.set_title(shape)
        axis.set_axis_off()
    figure.suptitle("true edges and visible corners (green), detected edges (blue), "
                    "detected corners (red)", fontsize=9)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
