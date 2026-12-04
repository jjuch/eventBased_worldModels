"""Classical reference: tracks linked across frames, and the rigidity split between the static
scene and a moving body."""

from __future__ import annotations

import numpy as np
from test_trajectory_fit import _window

from ball_world_model.evaluation.classical_reference import Track, link, static_residual


def _patches(count: int, seed: int) -> list[np.ndarray]:
    patches = np.random.default_rng(seed).normal(size=(count, 147))
    patches -= patches.mean(axis=1, keepdims=True)
    return list(patches / np.linalg.norm(patches, axis=1, keepdims=True))


def test_link_follows_points_and_keeps_them_apart():
    """Two points moving on circles (as corners of a spinning body do) stay two tracks."""
    centre = np.array([100.0, 100.0])
    patches = _patches(2, 0)
    detections = []
    for frame in range(8):
        angle = 0.25 * frame
        points = centre + 20.0 * np.array([[np.cos(angle), np.sin(angle)],
                                           [-np.cos(angle), -np.sin(angle)]])
        detections.append((points, centre, patches))
    tracks = link(detections)
    assert len(tracks) == 2
    for track in tracks:
        assert track.frames == list(range(8))
        radii = np.linalg.norm(np.asarray(track.points) - centre, axis=-1)
        np.testing.assert_allclose(radii, 20.0)


def test_rigidity_split_tells_a_static_point_from_a_body_point():
    window = _window()  # static camera at the origin; the body moves
    static_point = np.array([0.2, -0.1, 2.0])
    body_point = window.true_position + np.einsum(
        "tij,j->ti", window.true_rotation, window.points[0])
    static_track, body_track = Track(), Track()
    for frame in range(len(window.time)):
        static_track.frames.append(frame)
        static_track.points.append(window.project(static_point))
        body_track.frames.append(frame)
        body_track.points.append(window.project(body_point[frame]))
    assert static_residual(static_track, window) < 1e-6
    assert static_residual(body_track, window) > 5.0
