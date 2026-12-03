"""Per-trajectory lights of an enclosed room, drawn outside Blender from a seed and the trajectory
id (the Blender script only applies them, render_trajectory.apply_lights).

Two fixed lights on the far side of the object left faces turned towards the camera unlit, and
gave every trajectory the same shading. Here each trajectory gets:

    key    the strongest light, in front of the object and high, beside the camera's direction
    fill   on the camera's side, low or lateral, on the other side of the camera from the key,
           weaker by the key-to-fill ratio: no face the camera sees is unlit, and neighbouring
           faces keep different shades
    extra  0-2 further lights behind or beside the object (rim and back light)
    room   optional: a large soft light under the ceiling aimed at the floor, so walls and floor
           stay readable (the others are aimed at the object and leave the walls dim)

Directions are taken around the centre of the object's path, azimuth from the horizontal
direction towards the base camera. Every light stays inside the room.
"""

from __future__ import annotations

import numpy as np

from .config import LightRandomisationConfig, RenderConfig

# Gap between the room walls and the farthest camera position, in m (as in the Blender script).
ROOM_CLEARANCE = 0.5


def room_bounds(
    config: RenderConfig, surfaces: list[tuple[np.ndarray, np.ndarray]]
) -> tuple[np.ndarray, np.ndarray]:
    """Lower and upper corners [3] m of the room around the cameras' reach: each scene surface
    (point, unit normal into the scene) is the wall on its side, the other walls lie
    ROOM_CLEARANCE beyond camera.location +- camera_motion.maximum_offset."""
    reach = config.camera_motion.maximum_offset + ROOM_CLEARANCE
    camera = np.asarray(config.camera.location, dtype=float)
    lower, upper = camera - reach, camera + reach
    for point, normal in surfaces:
        axis = int(np.argmax(np.abs(normal)))
        if normal[axis] > 0.0:
            lower[axis] = float(point[axis])
        else:
            upper[axis] = float(point[axis])
    if np.any(camera - reach < lower) or np.any(camera + reach > upper):
        raise ValueError("The camera reach crosses a scene surface; no room can enclose it.")
    return lower, upper


def _direction(towards_camera: np.ndarray, azimuth_deg: float, elevation_deg: float) -> np.ndarray:
    """Unit vector at an azimuth (about the vertical, from the direction towards the camera) and
    an elevation above the horizontal."""
    azimuth, elevation = np.deg2rad(azimuth_deg), np.deg2rad(elevation_deg)
    cos_a, sin_a = np.cos(azimuth), np.sin(azimuth)
    x, y = towards_camera[:2]
    horizontal = np.array([cos_a * x - sin_a * y, sin_a * x + cos_a * y, 0.0])
    return np.cos(elevation) * horizontal + np.array([0.0, 0.0, np.sin(elevation)])


def draw_lights(
    config: LightRandomisationConfig,
    trajectory_id: str | int,
    object_centre: np.ndarray,
    camera_position: np.ndarray,
    room_lower: np.ndarray,
    room_upper: np.ndarray,
) -> list[dict]:
    """The trajectory's lights, JSON-compatible: [{"name", "role" (key, fill, extra),
    "location" [3] m, "energy" W, "size" m, "target" [3] m}], world frame. A "room" light, if
    configured, comes last.

    object_centre: centre of the box around the object's path; camera_position: the base camera.
    Energy = irradiance at the object times the squared distance, after the light is moved inside
    the room (wall_margin from every wall).
    """
    rng = np.random.default_rng(np.random.SeedSequence([config.seed, int(trajectory_id)]))
    towards_camera = np.asarray(camera_position, dtype=float) - object_centre
    towards_camera[2] = 0.0
    towards_camera /= max(np.linalg.norm(towards_camera), 1.0e-9)
    margin = config.wall_margin
    lower, upper = np.asarray(room_lower) + margin, np.asarray(room_upper) - margin

    def uniform(bounds: tuple[float, float]) -> float:
        return float(rng.uniform(*bounds))

    key_side = 1.0 if rng.random() < 0.5 else -1.0
    key_irradiance = uniform(config.key_irradiance)
    plans = [
        ("key", key_side * uniform(config.key_azimuth_deg), uniform(config.key_elevation_deg),
         key_irradiance),
        ("fill", -key_side * uniform(config.fill_azimuth_deg),
         uniform(config.fill_elevation_deg), key_irradiance / uniform(config.key_to_fill)),
    ]
    for _ in range(int(rng.integers(config.extra_lights[0], config.extra_lights[1] + 1))):
        side = 1.0 if rng.random() < 0.5 else -1.0
        plans.append(("extra", side * uniform(config.extra_azimuth_deg),
                      uniform(config.extra_elevation_deg),
                      key_irradiance * uniform(config.extra_fraction)))
    lights = []
    for index, (role, azimuth, elevation, irradiance) in enumerate(plans):
        location = object_centre + uniform(config.distance) * _direction(
            towards_camera, azimuth, elevation
        )
        location = np.clip(location, lower, upper)
        distance = float(np.linalg.norm(location - object_centre))
        lights.append({
            "name": f"TrajectoryLight_{index}",
            "role": role,
            "location": location.tolist(),
            "energy": irradiance * distance**2,
            "size": uniform(config.size),
            "target": np.asarray(object_centre, dtype=float).tolist(),
        })
    if config.room_energy[1] > 0.0:
        ceiling = np.array([object_centre[0], object_centre[1], upper[2]])
        lights.append({
            "name": f"TrajectoryLight_{len(lights)}",
            "role": "room",
            "location": ceiling.tolist(),
            "energy": uniform(config.room_energy),
            "size": uniform(config.room_size),
            "target": [float(object_centre[0]), float(object_centre[1]), float(lower[2])],
        })
    return lights
