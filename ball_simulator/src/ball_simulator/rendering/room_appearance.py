"""Per-trajectory appearance of the room enclosure: wall colours and checkers, open walls, lights.

Drawn outside Blender from a seed and the trajectory id, so a dataset renders the same whatever
the worker scheduling, and stored in each trajectory's metadata.json. The Blender script only
applies it (render_trajectory.apply_room_appearance).

The purpose is background variety: the object's appearance stays fixed, so a network that reads
the object pose from the background sees a different background in every trajectory. Optional
textures (smooth blotches, fine grain, bands, low-contrast checkers) give the static scene the
texture the camera's motion estimate needs, without the object-sized corners of a checker. An open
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


def _draw_texture(config: RoomRandomisationConfig, rng: np.random.Generator) -> dict:
    """One wall's texture: kind, feature size (m) and contrast."""
    kinds = sorted(config.textures)
    kind = str(rng.choice(kinds, p=[config.textures[name] for name in kinds]))
    if kind == "checker":
        return {"kind": kind, "size": _uniform(rng, config.checker_size),
                "contrast": _uniform(rng, config.checker_contrast)}
    size = {"noise": config.blotch_size, "grain": config.grain_size,
            "fibre": config.fibre_spacing}[kind]
    return {"kind": kind, "size": _uniform(rng, size),
            "contrast": _uniform(rng, config.texture_contrast)}


def draw_room_appearance(config: RoomRandomisationConfig, trajectory_id: str | int) -> dict:
    """Appearance of one trajectory's room, a JSON-compatible mapping:

    walls           {wall name: {"colour": [r, g, b, 1], "checker_size": m,
                                 "checker_contrast": c, "open": bool}}
                    with ``textures``, each wall also holds "texture": {"kind": checker | noise
                    | grain | fibre, "size": m (cell, blotch, grain or band spacing),
                    "contrast": c}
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
    if config.textures is not None:
        # A separate stream: rooms of configs without textures stay exactly as they were.
        texture_rng = np.random.default_rng(
            np.random.SeedSequence([config.seed, int(trajectory_id), 1])
        )
        for wall in walls.values():
            wall["texture"] = _draw_texture(config, texture_rng)
    return {
        "walls": walls,
        "key_energy_scale": _uniform(rng, config.key_energy_scale),
        "fill_energy_scale": _uniform(rng, config.fill_energy_scale),
        "world_strength": _uniform(rng, config.world_strength),
    }
