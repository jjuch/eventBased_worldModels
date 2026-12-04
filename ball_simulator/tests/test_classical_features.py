"""Classical corner and edge detectors on an anti-aliased square with known corners."""

from __future__ import annotations

import numpy as np

from ball_world_model.evaluation.classical_features import detect_corners, detect_edges

SIZE, SUPERSAMPLING = 64, 8


def _square(angle_deg: float = 17.0, half: float = 13.0, centre=(31.3, 30.6)) -> tuple[
        np.ndarray, np.ndarray]:
    """An orange square on a blue background, area-sampled; pixel centres at integers.
    Returns the image [H, W, 3] and its corners [4, 2] (x, y)."""
    angle = np.radians(angle_deg)
    axes = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
    fine = (np.arange(SIZE * SUPERSAMPLING) + 0.5) / SUPERSAMPLING - 0.5
    xs, ys = np.meshgrid(fine, fine)
    local = np.stack((xs - centre[0], ys - centre[1]), axis=-1) @ axes.T
    inside = (np.abs(local) <= half).all(axis=-1).astype(float)
    coverage = inside.reshape(SIZE, SUPERSAMPLING, SIZE, SUPERSAMPLING).mean(axis=(1, 3))
    foreground, background = np.array([0.9, 0.5, 0.1]), np.array([0.1, 0.2, 0.6])
    image = coverage[..., None] * foreground + (1.0 - coverage[..., None]) * background
    signs = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], dtype=float)
    corners = np.asarray(centre) + (half * signs) @ axes
    return image, corners


def test_corners_are_found_to_sub_pixel_accuracy():
    image, truth = _square()
    found = detect_corners(image)
    distance = np.linalg.norm(found[:, None] - truth[None], axis=-1)
    assert np.all(distance.min(axis=0) < 0.5)  # every true corner found
    assert len(found) == 4  # nothing else on a clean image


def test_edges_lie_on_the_square_and_their_normals_cross_it():
    image, truth = _square()
    points, normals = detect_edges(image)
    distances = []
    for start, end in zip(truth, np.roll(truth, -1, axis=0), strict=True):
        tangent = (end - start) / np.linalg.norm(end - start)
        normal = np.array([-tangent[1], tangent[0]])
        relative = points - start
        along = relative @ tangent
        middle = (along > 3) & (along < np.linalg.norm(end - start) - 3)
        across = np.abs(relative @ normal)
        on_edge = middle & (across < 2)
        assert on_edge.sum() > 15
        assert np.all(np.abs(normals[on_edge] @ normal) > np.cos(np.radians(10)))
        distances.append(across[on_edge])
    assert np.median(np.concatenate(distances)) < 0.2
