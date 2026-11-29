"""Per-trajectory appearance of the room enclosure: wall colours and checkers, open walls, lights.

Drawn outside Blender from a seed and the trajectory id, so a dataset renders the same whatever
the worker scheduling, and stored in each trajectory's metadata.json. The Blender script only
applies it (render_trajectory.apply_room_appearance).

The purpose is background variety: the object's appearance stays fixed, so a network that reads
the object pose from the background sees a different background in every trajectory. An open
wall shows the dark world background, like the free-flight scene without enclosure.
"""

from __future__ import annotations

import colorsys

import numpy as np

from .config import RoomRandomisationConfig

# Room walls as named by render_trajectory.build_room: room_{axis}_{side}.
ROOM_WALLS = tuple(f"room_{axis}_{side}" for axis in "xyz" for side in ("lower", "upper"))
# The floor never opens: a room without a floor is not a scene the observer has to handle.
FLOOR = "room_z_lower"


def _uniform(rng: np.random.Generator, bounds: tuple[float, float]) -> float:
    return float(rng.uniform(*bounds))


def draw_room_appearance(config: RoomRandomisationConfig, trajectory_id: str | int) -> dict:
    """Appearance of one trajectory's room, a JSON-compatible mapping:

    walls           {wall name: {"colour": [r, g, b, 1], "checker_size": m,
                                 "checker_contrast": c, "open": bool}}
    key_energy_scale, fill_energy_scale   factors on the configured light energies
    world_strength  strength of the world background (seen through open walls)
    """
    rng = np.random.default_rng(np.random.SeedSequence([config.seed, int(trajectory_id)]))
    walls = {}
    for wall in ROOM_WALLS:
        red, green, blue = colorsys.hsv_to_rgb(
            _uniform(rng, (0.0, 1.0)),
            _uniform(rng, config.saturation),
            _uniform(rng, config.value),
        )
        walls[wall] = {
            "colour": [red, green, blue, 1.0],
            "checker_size": _uniform(rng, config.checker_size),
            "checker_contrast": _uniform(rng, config.checker_contrast),
            "open": wall != FLOOR and bool(rng.random() < config.open_wall_probability),
        }
    return {
        "walls": walls,
        "key_energy_scale": _uniform(rng, config.key_energy_scale),
        "fill_energy_scale": _uniform(rng, config.fill_energy_scale),
        "world_strength": _uniform(rng, config.world_strength),
    }
