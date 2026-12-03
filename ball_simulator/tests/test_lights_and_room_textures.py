"""Per-trajectory lights (key, fill on the camera's side, extras, all inside the room) and room
textures (drawn from their own stream, so rooms without textures are unchanged)."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from ball_simulator.rendering.config import (
    LightRandomisationConfig,
    RenderConfig,
    RoomRandomisationConfig,
)
from ball_simulator.rendering.lights import draw_lights, room_bounds
from ball_simulator.rendering.room_appearance import draw_room_appearance

CENTRE = np.array([0.0, 0.0, 0.6])
CAMERA = np.array([0.2, -1.2, 0.9])
LOWER, UPPER = np.array([-2.6, -3.3, -1.8]), np.array([2.5, 2.6, 3.3])


def _azimuth_from_camera(location: np.ndarray) -> float:
    towards_camera = (CAMERA - CENTRE)[:2]
    towards_light = (np.asarray(location) - CENTRE)[:2]
    cross = towards_camera[0] * towards_light[1] - towards_camera[1] * towards_light[0]
    return float(np.degrees(np.arctan2(cross, towards_camera @ towards_light)))


def test_lights_have_a_key_a_camera_side_fill_and_stay_inside_the_room():
    config = LightRandomisationConfig(seed=4, wall_margin=0.3)
    for trajectory in range(40):
        lights = draw_lights(config, trajectory, CENTRE, CAMERA, LOWER, UPPER)
        roles = [light["role"] for light in lights]
        assert roles[:2] == ["key", "fill"] and set(roles[2:]) <= {"extra"}
        assert 2 <= len(lights) <= 4
        for light in lights:
            location = np.asarray(light["location"])
            assert (location >= LOWER + 0.3 - 1e-9).all() and (location <= UPPER - 0.3 + 1e-9).all()
            assert light["energy"] > 0.0
        key, fill = lights[0], lights[1]
        # key and fill on opposite sides of the camera's direction, the fill within 100 deg of it
        key_azimuth, fill_azimuth = (
            _azimuth_from_camera(light["location"]) for light in (key, fill)
        )
        assert np.sign(key_azimuth) == -np.sign(fill_azimuth)
        assert abs(fill_azimuth) <= 100.0 + 1e-6
        # irradiance at the object (energy / distance^2): the key is the strongest
        irradiance = [light["energy"] / np.sum((np.asarray(light["location"]) - CENTRE) ** 2)
                      for light in lights]
        assert irradiance[0] == max(irradiance)
        assert 2.0 - 1e-9 <= irradiance[0] / irradiance[1] <= 6.0 + 1e-9


def test_lights_are_reproducible_per_trajectory():
    config = LightRandomisationConfig(seed=4)
    first = draw_lights(config, "00000007", CENTRE, CAMERA, LOWER, UPPER)
    assert first == draw_lights(config, 7, CENTRE, CAMERA, LOWER, UPPER)
    assert first != draw_lights(config, 8, CENTRE, CAMERA, LOWER, UPPER)


def test_room_bounds_follow_the_camera_reach_and_the_surfaces():
    config = RenderConfig.model_validate({
        "camera": {"location": [0.0, -0.8, 0.8], "target": [0.0, 0.0, 0.6]},
        "camera_motion": {"maximum_offset": 2.0},
        "environment": {"enclosure": True},
    })
    surfaces = [(np.array([-2.6, 0.0, 0.0]), np.array([1.0, 0.0, 0.0])),
                (np.array([0.0, 2.6, 0.0]), np.array([0.0, -1.0, 0.0])),
                (np.array([0.0, 0.0, -1.8]), np.array([0.0, 0.0, 1.0]))]
    lower, upper = room_bounds(config, surfaces)
    np.testing.assert_allclose(lower, [-2.6, -3.3, -1.8])
    np.testing.assert_allclose(upper, [2.5, 2.6, 3.3])
    with pytest.raises(ValueError, match="camera reach"):
        room_bounds(config, [(np.array([-1.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0]))])


def test_textures_leave_rooms_without_textures_unchanged():
    plain = RoomRandomisationConfig(seed=3)
    textured = plain.model_copy(update={"textures": {"noise": 0.4, "grain": 0.3, "checker": 0.3}})
    for trajectory in range(10):
        before = draw_room_appearance(plain, trajectory)
        after = draw_room_appearance(textured, trajectory)
        for name, wall in after["walls"].items():
            texture = wall.pop("texture")
            assert texture["kind"] in {"noise", "grain", "checker"}
            assert texture["size"] > 0.0 and 0.0 <= texture["contrast"] <= 1.0
            assert wall == before["walls"][name]
        assert {k: v for k, v in after.items() if k != "walls"} == {
            k: v for k, v in before.items() if k != "walls"}


def test_texture_settings_are_checked():
    with pytest.raises(ValidationError, match="sum to 1"):
        RoomRandomisationConfig(textures={"noise": 0.5, "grain": 0.2})
    with pytest.raises(ValidationError):
        RoomRandomisationConfig(textures={"marble": 1.0})


def test_room_light_hangs_under_the_ceiling_and_aims_at_the_floor():
    config = LightRandomisationConfig(seed=4, room_energy=(4000.0, 8000.0), room_size=(3.0, 4.0))
    for trajectory in range(20):
        lights = draw_lights(config, trajectory, CENTRE, CAMERA, LOWER, UPPER)
        room = lights[-1]
        assert room["role"] == "room" and [light["role"] for light in lights[:2]] == ["key", "fill"]
        assert 4000.0 <= room["energy"] <= 8000.0 and 3.0 <= room["size"] <= 4.0
        np.testing.assert_allclose(room["location"], [CENTRE[0], CENTRE[1], UPPER[2] - 0.3])
        np.testing.assert_allclose(room["target"], [CENTRE[0], CENTRE[1], LOWER[2] + 0.3])
    plain = draw_lights(LightRandomisationConfig(seed=4), 0, CENTRE, CAMERA, LOWER, UPPER)
    assert all(light["role"] != "room" for light in plain)


def test_floor_colour_keeps_its_distance_from_every_wall():
    from ball_simulator.rendering.room_appearance import FLOOR

    separated = RoomRandomisationConfig(seed=3, floor_distance=0.20)
    unchanged = RoomRandomisationConfig(seed=3)
    moved = 0
    for trajectory in range(60):
        walls = draw_room_appearance(separated, trajectory)["walls"]
        floor = np.array(walls[FLOOR]["colour"][:3])
        assert all(np.linalg.norm(floor - np.array(wall["colour"][:3])) >= 0.20
                   for name, wall in walls.items() if name != FLOOR)
        plain = draw_room_appearance(unchanged, trajectory)["walls"]
        moved += walls[FLOOR]["colour"] != plain[FLOOR]["colour"]
        assert all(walls[name]["colour"] == plain[name]["colour"]
                   for name in walls if name != FLOOR)
    assert moved > 0
