"""Object labels from geometry: analytic areas of a sphere and of a cube seen face-on and at 45
degrees, face identity over frames, and the quaternion conversion."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from ball_simulator.rendering.object_masks import (
    frame_labels,
    rotation_from_quaternion_xyzw,
    trajectory_labels,
)
from ball_simulator.trajectories.config import ShapeConfig
from ball_simulator.trajectories.shapes import build_shape

FOCAL, SIZE = 341.3333, (384, 384)
CUBE = build_shape(ShapeConfig(kind="cube", dimensions=[0.1, 0.1, 0.1]), 0.05)
CUBE_BODY = {"sphere_radius": None, "bounding_radius": CUBE.bounding_radius,
             "vertices": CUBE.vertices.tolist(), "faces": [list(face) for face in CUBE.faces]}
SPHERE_BODY = {"sphere_radius": 0.05, "bounding_radius": 0.05, "vertices": [], "faces": []}


def test_quaternion_conversion_matches_scipy():
    quaternions = Rotation.random(20, random_state=0).as_quat()
    np.testing.assert_allclose(rotation_from_quaternion_xyzw(quaternions),
                               Rotation.from_quat(quaternions).as_matrix(), atol=1e-12)


def test_sphere_covers_the_projected_disc_around_its_centre():
    position = np.array([0.1, -0.05, 1.0])
    labels = frame_labels(SPHERE_BODY, np.eye(3), position, FOCAL, SIZE)
    assert set(np.unique(labels)) == {0, 1}
    expected = np.pi * (FOCAL * 0.05 / position[2]) ** 2
    assert abs(labels.sum() - expected) / expected < 0.03
    rows, columns = np.nonzero(labels)
    np.testing.assert_allclose(
        [columns.mean() + 0.5, rows.mean() + 0.5],
        np.array([192.0, 192.0]) + FOCAL * position[:2] / position[2], atol=0.5)


def test_cube_face_on_shows_one_face_and_at_45_degrees_two_equal_faces():
    position = np.array([0.0, 0.0, 1.0])
    face_on = frame_labels(CUBE_BODY, np.eye(3), position, FOCAL, SIZE)
    faces = [label for label in np.unique(face_on) if label > 0]
    assert len(faces) == 1
    area = (face_on > 0).sum()
    near_face_depth = 1.0 - 0.05  # the cube's centre is at 1 m, its near face 5 cm closer
    assert abs(area - (FOCAL * 0.1 / near_face_depth) ** 2) / area < 0.01
    turned = frame_labels(
        CUBE_BODY, Rotation.from_euler("y", 45, degrees=True).as_matrix(), position, FOCAL, SIZE)
    labels, counts = np.unique(turned[turned > 0], return_counts=True)
    assert len(labels) == 2 and abs(counts[0] - counts[1]) / counts.max() < 0.1


def test_nothing_is_labelled_behind_the_camera_or_off_screen():
    assert frame_labels(CUBE_BODY, np.eye(3), np.array([0.0, 0.0, -1.0]), FOCAL, SIZE).sum() == 0
    assert frame_labels(CUBE_BODY, np.eye(3), np.array([5.0, 0.0, 1.0]), FOCAL, SIZE).sum() == 0


def test_a_face_keeps_its_label_while_the_body_translates():
    steps = 4
    states = {
        "position": np.array([[0.0, 0.0, 1.0 + 0.1 * k] for k in range(steps)]),
        "quaternion_xyzw": np.tile([0.0, 0.0, 0.0, 1.0], (steps, 1)),
        "camera_position": np.zeros((steps, 3)),
        "camera_quaternion_xyzw": np.tile([0.0, 0.0, 0.0, 1.0], (steps, 1)),
    }
    labels = trajectory_labels(CUBE_BODY, states, FOCAL, SIZE)
    assert labels.shape == (steps, *SIZE) and labels.dtype == np.uint8
    shown = [set(np.unique(frame[frame > 0])) for frame in labels]
    assert all(len(face) == 1 for face in shown) and len({tuple(f) for f in shown}) == 1
    assert [int((frame > 0).sum()) for frame in labels] == sorted(
        [int((frame > 0).sum()) for frame in labels], reverse=True)
