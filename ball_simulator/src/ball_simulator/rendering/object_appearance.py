"""Per-trajectory surface of the rendered object: colour, noise pattern, contrast, roughness.

Drawn outside Blender from a seed and the trajectory id, so a dataset renders the same whatever
the worker scheduling, and stored in each render job. The Blender script only applies it
(render_trajectory.apply_object_appearance).

The object's colour keeps a minimum distance from the room's wall colours, so the object (and its
silhouette, corners and edges) stands out from the background.

The purpose is to make the object's own geometry carry its orientation: a polyhedron's texture
changes in every trajectory (or is absent), so only its corners and edges are common to all
renders. A sphere has no corners and is symmetric under every rotation, so it always shows the
same pattern; without one its spin would be invisible.
"""

from __future__ import annotations

import colorsys

import numpy as np

from .config import ObjectAppearanceConfig


def _uniform(rng: np.random.Generator, bounds: tuple[float, float]) -> float:
    return float(rng.uniform(*bounds))


# Colour redraws before the most distinct of the drawn colours is kept.
COLOUR_ATTEMPTS = 100


def _distinct_colour(
    rng: np.random.Generator, config: ObjectAppearanceConfig, avoid: list[list[float]]
) -> list[float]:
    """A base colour [r, g, b] at least ``minimum_colour_distance`` (RGB distance) from every
    colour in ``avoid``, or the most distant of COLOUR_ATTEMPTS draws."""
    best, best_distance = None, -1.0
    for _ in range(COLOUR_ATTEMPTS):
        colour = colorsys.hsv_to_rgb(
            _uniform(rng, (0.0, 1.0)), _uniform(rng, config.saturation),
            _uniform(rng, config.value),
        )
        distance = min(
            (float(np.linalg.norm(np.subtract(colour, other[:3]))) for other in avoid),
            default=np.inf,
        )
        if distance > best_distance:
            best, best_distance = list(colour), distance
        if distance >= config.minimum_colour_distance:
            break
    return best


def draw_object_appearance(
    config: ObjectAppearanceConfig,
    trajectory_id: str | int,
    is_sphere: bool,
    avoid_colours: list[list[float]] = (),
) -> dict:
    """Appearance of one trajectory's object, a JSON-compatible mapping (avoid_colours: the
    room's wall colours, from which the object's colour keeps its distance):

    colour         base colour [r, g, b, 1]
    contrast       darkening of the pattern's dark parts (0: plain)
    pattern_scale  noise frequency in 1/m, body coordinates
    pattern_offset [3] shift of the noise field (body coordinates); fixed for the sphere
    sharp          True: a two-tone pattern with a hard edge (the sphere); False: smooth blotches
    roughness      surface roughness
    """
    rng = np.random.default_rng(np.random.SeedSequence([config.seed, int(trajectory_id)]))
    red, green, blue = _distinct_colour(rng, config, list(avoid_colours))
    roughness = _uniform(rng, config.roughness)
    if is_sphere:
        return {
            "colour": [red, green, blue, 1.0],
            "contrast": config.sphere_contrast,
            "pattern_scale": config.sphere_pattern_scale,
            "pattern_offset": [0.0, 0.0, 0.0],
            "sharp": True,
            "roughness": roughness,
        }
    plain = bool(rng.random() < config.plain_probability)
    return {
        "colour": [red, green, blue, 1.0],
        "contrast": 0.0 if plain else _uniform(rng, config.contrast),
        "pattern_scale": _uniform(rng, config.pattern_scale),
        "pattern_offset": rng.uniform(-100.0, 100.0, size=3).tolist(),
        "sharp": False,
        "roughness": roughness,
    }
