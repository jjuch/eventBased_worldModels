"""Per-trajectory surface of the rendered object: colour, noise pattern, contrast, roughness.

Drawn outside Blender from a seed and the trajectory id, so a dataset renders the same whatever
the worker scheduling, and stored in each render job. The Blender script only applies it
(render_trajectory.apply_object_appearance).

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


def draw_object_appearance(
    config: ObjectAppearanceConfig, trajectory_id: str | int, is_sphere: bool
) -> dict:
    """Appearance of one trajectory's object, a JSON-compatible mapping:

    colour         base colour [r, g, b, 1]
    contrast       darkening of the pattern's dark parts (0: plain)
    pattern_scale  noise frequency in 1/m, body coordinates
    pattern_offset [3] shift of the noise field (body coordinates); fixed for the sphere
    sharp          True: a two-tone pattern with a hard edge (the sphere); False: smooth blotches
    roughness      surface roughness
    """
    rng = np.random.default_rng(np.random.SeedSequence([config.seed, int(trajectory_id)]))
    red, green, blue = colorsys.hsv_to_rgb(
        _uniform(rng, (0.0, 1.0)), _uniform(rng, config.saturation), _uniform(rng, config.value)
    )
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
