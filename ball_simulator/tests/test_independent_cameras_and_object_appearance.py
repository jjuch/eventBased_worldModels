"""Cameras independent of the object (drawn distance, direction, roll) and per-trajectory object
surfaces without markers."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError
from scipy.spatial.transform import Rotation

from ball_simulator.rendering.camera_axes import world_to_camera
from ball_simulator.rendering.camera_paths import generate_camera_path
from ball_simulator.rendering.config import BallRenderConfig, ObjectAppearanceConfig, RenderConfig
from ball_simulator.rendering.object_appearance import draw_object_appearance


def _config(mode: str, roll: tuple[float, float]) -> RenderConfig:
    return RenderConfig.model_validate(
        {
            "width": 384,
            "height": 384,
            "camera": {"location": [0.0, -0.8, 0.8], "target": [0.0, 0.0, 0.6],
                       "focal_length_mm": 32.0, "sensor_width_mm": 36.0},
            "environment": {"enclosure": True},
            "camera_motion": {
                "fractions": {mode: 1.0},
                "seed": 3,
                "base": "per_trajectory",
                "follow_target": "centre",
                "follow_distance": [0.5, 1.5],
                "follow_azimuth_deg": [220.0, 320.0],
                "follow_elevation_deg": [0.0, 40.0],
                "roll_deg": roll,
                "maximum_offset": 2.0,
                "minimum_distance": 0.4,
            },
        }
    )


def _thrown_object(steps: int = 51, dt: float = 0.01):
    time = np.arange(steps) * dt
    position = (
        np.array([0.0, 0.0, 0.6])
        + np.outer(time, [0.5, -0.3, 2.0])
        + 0.5 * np.outer(time**2, [0.0, 0.0, -9.81])
    )
    return time, position


def test_static_cameras_vary_in_distance_and_stay_near_the_room_centre():
    config = _config("static", (0.0, 0.0))
    time, position = _thrown_object()
    centre = 0.5 * (position.min(axis=0) + position.max(axis=0))
    distances = []
    for index in range(30):
        path = generate_camera_path(time, position, 0.05, config, trajectory_index=index)
        if path is None:
            continue
        distances.append(np.linalg.norm(path.position[0] - centre))
        offset = np.linalg.norm(path.position - np.asarray(config.camera.location), axis=1)
        assert offset.max() <= 2.0
    assert len(distances) >= 20
    assert min(distances) >= 0.5 - 1e-9 and max(distances) <= 1.5 + 1e-9
    assert max(distances) - min(distances) > 0.5


def test_roll_turns_the_image_about_the_optical_axis_and_keeps_the_object_in_view():
    time, position = _thrown_object()
    plain = generate_camera_path(time, position, 0.05, _config("tracking", (0.0, 0.0)), 4)
    rolled = generate_camera_path(time, position, 0.05, _config("tracking", (20.0, 20.0)), 4)
    assert plain is not None and rolled is not None
    np.testing.assert_allclose(rolled.position, plain.position)
    relative = (
        Rotation.from_quat(plain.quaternion_xyzw).inv() * Rotation.from_quat(rolled.quaternion_xyzw)
    ).as_rotvec(degrees=True)
    np.testing.assert_allclose(relative, np.tile([0.0, 0.0, 20.0], (len(time), 1)), atol=1e-6)
    # A constant roll does not change the camera's angular velocity relative to the scene.
    np.testing.assert_allclose(rolled.angular_velocity, plain.angular_velocity, atol=1e-9)
    in_camera = world_to_camera(
        position, rolled.position, Rotation.from_quat(rolled.quaternion_xyzw).as_matrix()
    )
    assert np.all(in_camera[:, 2] > 0.4)


def test_scalar_settings_draw_nothing_from_the_camera_stream():
    """Datasets without ranges keep their camera paths."""
    time, position = _thrown_object()
    config = _config("drift", (0.0, 0.0)).model_copy(deep=True)
    motion = config.camera_motion
    fixed = motion.model_copy(update={"follow_distance": 1.0, "follow_azimuth_deg": 270.0,
                                      "follow_elevation_deg": 20.0})
    first = generate_camera_path(
        time, position, 0.05, config.model_copy(update={"camera_motion": fixed}), 2
    )
    degenerate = fixed.model_copy(update={"follow_distance": (1.0, 1.0)})
    second = generate_camera_path(
        time, position, 0.05, config.model_copy(update={"camera_motion": degenerate}), 2
    )
    assert first is not None and second is not None
    np.testing.assert_array_equal(first.position, second.position)


def test_object_appearance_is_reproducible_and_the_sphere_pattern_is_fixed():
    config = ObjectAppearanceConfig(seed=5, plain_probability=0.5)
    first = draw_object_appearance(config, "00000007", is_sphere=False)
    assert first == draw_object_appearance(config, 7, is_sphere=False)
    polyhedra = [draw_object_appearance(config, index, is_sphere=False) for index in range(40)]
    assert any(item["contrast"] == 0.0 for item in polyhedra)
    assert len({tuple(item["pattern_offset"]) for item in polyhedra}) == 40
    spheres = [draw_object_appearance(config, index, is_sphere=True) for index in range(10)]
    assert all(item["sharp"] and item["contrast"] == config.sphere_contrast for item in spheres)
    assert len({tuple(item["pattern_offset"]) for item in spheres}) == 1
    assert len({item["pattern_scale"] for item in spheres}) == 1


def test_appearance_replaces_markers():
    with pytest.raises(ValidationError, match="markers"):
        BallRenderConfig(appearance=ObjectAppearanceConfig())
    BallRenderConfig(markers_enabled=False, appearance=ObjectAppearanceConfig())


def test_object_colour_keeps_its_distance_from_the_walls():
    config = ObjectAppearanceConfig(seed=2, minimum_colour_distance=0.3)
    walls = [[0.5, 0.5, 0.5, 1.0], [0.2, 0.6, 0.2, 1.0], [0.8, 0.8, 0.9, 1.0]]
    for index in range(50):
        colour = draw_object_appearance(config, index, False, walls)["colour"]
        distance = min(np.linalg.norm(np.subtract(colour[:3], wall[:3])) for wall in walls)
        assert distance >= 0.3
