from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator

class CameraConfig(BaseModel):
    location: tuple[float, float, float] = (3.8, -4.5, 2.8)
    target: tuple[float, float, float] = (1.0, 0.0, 0.7)
    focal_length_mm: float = Field(default=42.0, gt=1.0)
    sensor_width_mm: float = Field(default=36.0, gt=1.0)


class LightRandomisationConfig(BaseModel):
    """Per-trajectory lights (see lights.py), replacing the two fixed ones; needs an enclosed room.

    Directions are measured around the centre of the object's path, azimuth from the direction
    towards the base camera (0: straight from the camera), elevation above the horizontal.
    Energies follow from a target irradiance at the object (W per m^2 times distance^2).

    seed                      seed of the light stream, independent of rooms and cameras
    key_irradiance            range of the key light's irradiance at the object
    key_to_fill               range of the key-to-fill irradiance ratio (faces keep different shades)
    distance                  m, range of each light's distance from the object
    size                      m, range of each light's diameter
    key_azimuth_deg, key_elevation_deg      the key: in front of the object, high, beside the camera
    fill_azimuth_deg, fill_elevation_deg    the fill: on the camera's side, low or lateral
    extra_lights              (low, high) number of further lights (rim or back lights)
    extra_azimuth_deg, extra_elevation_deg  their directions: behind or beside the object
    extra_fraction            range of their irradiance as a fraction of the key's
    room_energy               W, range of a large soft light under the ceiling, above the object's
                              path and aimed at the floor, that lights the walls and floor so the
                              room stays readable around an object-centred key and fill; the
                              range (0, 0) adds none
    room_size                 m, range of its diameter
    wall_margin               m, smallest distance of a light from the room's walls

    Each azimuth range is mirrored at random to the camera's left or right.
    """

    seed: int = 0
    key_irradiance: tuple[float, float] = (10.0, 20.0)
    key_to_fill: tuple[float, float] = (2.0, 6.0)
    distance: tuple[float, float] = (1.0, 2.5)
    size: tuple[float, float] = (1.0, 2.5)
    key_azimuth_deg: tuple[float, float] = (30.0, 70.0)
    key_elevation_deg: tuple[float, float] = (40.0, 70.0)
    fill_azimuth_deg: tuple[float, float] = (50.0, 100.0)
    fill_elevation_deg: tuple[float, float] = (-10.0, 20.0)
    extra_lights: tuple[int, int] = (0, 2)
    extra_azimuth_deg: tuple[float, float] = (100.0, 180.0)
    extra_elevation_deg: tuple[float, float] = (20.0, 60.0)
    extra_fraction: tuple[float, float] = (0.2, 0.6)
    room_energy: tuple[float, float] = (0.0, 0.0)
    room_size: tuple[float, float] = (3.0, 4.0)
    wall_margin: float = Field(default=0.3, ge=0.0)

    @model_validator(mode="after")
    def valid_ranges(self) -> LightRandomisationConfig:
        for name in (
            "key_irradiance", "key_to_fill", "distance", "size", "key_azimuth_deg",
            "key_elevation_deg", "fill_azimuth_deg", "fill_elevation_deg", "extra_lights",
            "extra_azimuth_deg", "extra_elevation_deg", "extra_fraction", "room_energy",
            "room_size",
        ):
            _ordered(getattr(self, name), name)
        if self.key_irradiance[0] <= 0.0 or self.key_to_fill[0] < 1.0 or self.distance[0] <= 0.0:
            raise ValueError("lights need positive irradiance and distance, and key >= fill.")
        return self


class LightingConfig(BaseModel):
    """World light and two area lights (energies in W, sizes in m).

    key_location, fill_location  world positions (m) of the area lights; None: positions for the
        open free-flight scene. A scene with walls needs lights inside them, or walls cast the
        interior into shadow.
    light_target  world point (m) the lights face; None: the camera target
    randomisation lights drawn per trajectory instead of the key and fill above (None: fixed)
    """

    world_strength: float = Field(default=0.18, ge=0.0)
    key_energy: float = Field(default=850.0, ge=0.0)
    key_size: float = Field(default=4.0, gt=0.0)
    fill_energy: float = Field(default=300.0, ge=0.0)
    fill_size: float = Field(default=3.0, gt=0.0)
    key_location: tuple[float, float, float] | None = None
    fill_location: tuple[float, float, float] | None = None
    light_target: tuple[float, float, float] | None = None
    randomisation: LightRandomisationConfig | None = None


class OutputConfig(BaseModel):
    """object_labels: write ``labels.npz`` (uint8 [T, H, W]: 0 background, a sphere 1, else the
    visible face index + 1) computed from geometry (object_masks.py). ``segmentation`` needs an
    object-index pass, which EEVEE does not have: leave it off."""

    rgb: bool = True
    depth: bool = True
    segmentation: bool = True
    object_labels: bool = False
    preview_mp4: bool = True
    keep_exr: bool = False


def _ordered(bounds: tuple[float, float], name: str) -> None:
    if bounds[0] > bounds[1]:
        raise ValueError(f"{name}: lower bound exceeds upper bound.")


class RoomRandomisationConfig(BaseModel):
    """Per-trajectory room appearance (see room_appearance.py); needs ``enclosure: true``.

    seed                 seed of the appearance stream, independent of trajectories and cameras
    saturation, value    HSV ranges of each wall's base colour; the hue is uniform
    checker_size         m, range of each wall's checker cell size
    checker_contrast     range of each wall's checker contrast
    open_wall_probability  chance that a wall (never the floor) is left out, showing the dark
                         world background
    key_energy_scale, fill_energy_scale  ranges of factors on the configured light energies
    world_strength       range of the world background strength
    floor_distance       smallest RGB distance between the floor's colour and every wall's, so
                         floor and walls can be told apart (0: independent draws, as before)
    textures             {kind: probability} of each wall's texture (None: checkers only, as
                         before): "checker" (checker_size, checker_contrast), "noise" (smooth
                         blotches of blotch_size), "grain" (fine grain of grain_size), "fibre"
                         (wood- or fabric-like bands, fibre_spacing apart); noise, grain and
                         fibre take their contrast from texture_contrast
    """

    seed: int = 0
    saturation: tuple[float, float] = (0.05, 0.6)
    value: tuple[float, float] = (0.12, 0.6)
    checker_size: tuple[float, float] = (0.1, 0.5)
    checker_contrast: tuple[float, float] = (0.05, 0.4)
    open_wall_probability: float = Field(default=0.15, ge=0.0, le=1.0)
    key_energy_scale: tuple[float, float] = (0.6, 1.5)
    fill_energy_scale: tuple[float, float] = (0.5, 2.0)
    world_strength: tuple[float, float] = (0.0, 0.25)
    floor_distance: float = Field(default=0.0, ge=0.0)
    textures: dict[Literal["checker", "noise", "grain", "fibre"], float] | None = None
    texture_contrast: tuple[float, float] = (0.05, 0.25)
    blotch_size: tuple[float, float] = (0.3, 1.0)
    grain_size: tuple[float, float] = (0.01, 0.03)
    fibre_spacing: tuple[float, float] = (0.01, 0.04)

    @model_validator(mode="after")
    def valid_ranges(self) -> "RoomRandomisationConfig":
        for name in (
            "saturation", "value", "checker_size", "checker_contrast",
            "key_energy_scale", "fill_energy_scale", "world_strength",
        ):
            bounds = getattr(self, name)
            _ordered(bounds, name)
            if bounds[0] < 0.0:
                raise ValueError(f"{name} must be non-negative.")
        if self.saturation[1] > 1.0 or self.value[1] > 1.0:
            raise ValueError("saturation and value lie in [0, 1].")
        if self.checker_size[0] <= 0.0:
            raise ValueError("checker_size must be positive.")
        for name in ("texture_contrast", "blotch_size", "grain_size", "fibre_spacing"):
            _ordered(getattr(self, name), name)
        if self.textures is not None:
            if any(value < 0.0 for value in self.textures.values()):
                raise ValueError("textures: probabilities must be non-negative.")
            if abs(sum(self.textures.values()) - 1.0) > 1.0e-9:
                raise ValueError("textures: probabilities must sum to 1.")
        return self


class EnvironmentRenderConfig(BaseModel):
    representation: Literal[
        "opaque",
        "transparent_near_wall",
        "cutaway",
        "boundaries_only",
    ] = "cutaway"

    near_wall_alpha: float = Field(default=0.12, ge=0.0, le=1.0)
    show_near_wall_frame: bool = True
    frame_thickness: float = Field(default=0.025, gt=0.0)
    show_near_wall_grid: bool = True
    grid_spacing: float = Field(default=0.50, gt=0.0)
    grid_thickness: float = Field(default=0.008, gt=0.0)
    checkerboard_enabled: bool = True
    checker_size: float = Field(default=0.25, gt=0.0)
    checker_contrast: float = Field(default=0.20, ge=0.0, le=1.0)
    floor_margin: float = Field(default=0.08, ge=0.0, description=(
        "Static visual extension of the floor beyong "
        "each vertical channel wall, in meters."
    ),)
    # Close the free-flight scene into a textured room around the base camera, so a moving camera
    # always sees static texture. Needed for camera motion; off for fixed-camera datasets.
    enclosure: bool = False
    # Randomise the room per trajectory (background variety); None keeps the fixed room colours.
    randomisation: RoomRandomisationConfig | None = None

    @model_validator(mode="after")
    def randomisation_needs_room(self) -> "EnvironmentRenderConfig":
        if self.randomisation is not None and not self.enclosure:
            raise ValueError("environment.randomisation acts on the room: set enclosure: true.")
        return self

CameraMotionMode = Literal["static", "drift", "tracking", "co_moving", "following"]


class CameraMotionConfig(BaseModel):
    """Camera motion per trajectory around the base camera in ``camera`` (see camera_paths.py).

    fractions        share of trajectories per mode; the mode is drawn per trajectory
    seed             seed of the camera stream, independent of the object trajectories
    maximum_offset   m, largest distance of the camera from the base camera position (all modes)
    maximum_speed, maximum_angular_speed
                     m/s and rad/s, largest drift speeds
    drift_frequency_hz, tracking_lag_s, co_moving_gain
                     ranges sampled per trajectory
    minimum_distance m, closest camera-to-object distance
    margin_px        smallest gap between the object's image disc and the image border
    maximum_attempts camera paths drawn per trajectory before the trajectory is skipped
    base             "dataset": every path starts from ``camera``; "per_trajectory": from a
                     camera follow_distance m from the base target, in the direction
                     (follow_azimuth_deg, follow_elevation_deg), looking at the base target.
                     Each of the three is a value or a (low, high) range drawn per trajectory.
    follow_target    base target of "per_trajectory": the object's first position, or the
                     centre of the box around its whole trajectory
    roll_deg         (low, high) range of a constant roll about the optical axis, drawn per
                     trajectory and applied in every mode
    follow_axis_gain per-axis share of the object's displacement that co-moving and following
                     cameras copy (on top of co_moving_gain), e.g. less across a narrow channel

    With ``environment.enclosure`` the room is built around ``camera.location``, so every camera
    position must stay within maximum_offset of ``camera.location``.
    """

    fractions: dict[CameraMotionMode, float] = {"static": 1.0}
    seed: int = 0
    maximum_offset: float = Field(default=0.4, gt=0.0)
    maximum_speed: float = Field(default=0.5, gt=0.0)
    maximum_angular_speed: float = Field(default=0.5, gt=0.0)
    drift_frequency_hz: tuple[float, float] = (0.5, 3.0)
    tracking_lag_s: tuple[float, float] = (0.05, 0.10)
    co_moving_gain: tuple[float, float] = (0.7, 1.0)
    minimum_distance: float = Field(default=1.0, gt=0.0)
    margin_px: float = Field(default=8.0, ge=0.0)
    maximum_attempts: int = Field(default=50, ge=1)
    base: Literal["dataset", "per_trajectory"] = "dataset"
    follow_distance: float | tuple[float, float] = 0.8
    follow_azimuth_deg: float | tuple[float, float] = 270.0
    follow_elevation_deg: float | tuple[float, float] = 25.0
    follow_target: Literal["first", "centre"] = "first"
    roll_deg: tuple[float, float] = (0.0, 0.0)
    follow_axis_gain: tuple[float, float, float] = (1.0, 1.0, 1.0)

    @model_validator(mode="after")
    def valid_fractions(self) -> "CameraMotionConfig":
        if any(value < 0.0 for value in self.fractions.values()):
            raise ValueError("camera_motion.fractions must be non-negative.")
        if abs(sum(self.fractions.values()) - 1.0) > 1.0e-9:
            raise ValueError("camera_motion.fractions must sum to 1.")
        for name in ("follow_distance", "follow_azimuth_deg", "follow_elevation_deg", "roll_deg"):
            value = getattr(self, name)
            if isinstance(value, tuple):
                _ordered(value, name)
        distance = self.follow_distance
        if min(distance if isinstance(distance, tuple) else (distance,)) <= 0.0:
            raise ValueError("follow_distance must be positive.")
        return self


class ObjectAppearanceConfig(BaseModel):
    """Per-trajectory surface of the object (see object_appearance.py); replaces markers.

    A noise pattern in body coordinates, so it moves with the body, blended between a base colour
    and a darker shade. Polyhedra draw colour, pattern and contrast per trajectory, and are plain
    with ``plain_probability``: their corners and edges must carry the orientation, not one
    texture. A sphere has no corners, so it always shows one fixed pattern, sharp and high in
    contrast, which breaks its symmetry (as a seam does on a real ball); only its colour varies.

    seed                 seed of the appearance stream, independent of trajectories and cameras
    saturation, value    HSV ranges of the base colour; the hue is uniform
    roughness            range of the surface roughness
    pattern_scale        range of the noise frequency in 1/m (body coordinates)
    contrast             range of the pattern contrast of polyhedra (0: plain)
    plain_probability    chance that a polyhedron is plain
    sphere_pattern_scale, sphere_contrast  the sphere's fixed pattern
    minimum_colour_distance  RGB distance of the base colour from every wall colour of the
                         trajectory's room (with room randomisation)
    """

    seed: int = 0
    saturation: tuple[float, float] = (0.0, 0.7)
    value: tuple[float, float] = (0.35, 0.9)
    roughness: tuple[float, float] = (0.3, 0.8)
    pattern_scale: tuple[float, float] = (8.0, 40.0)
    contrast: tuple[float, float] = (0.1, 0.6)
    plain_probability: float = Field(default=0.3, ge=0.0, le=1.0)
    sphere_pattern_scale: float = Field(default=12.0, gt=0.0)
    sphere_contrast: float = Field(default=0.75, gt=0.0, le=1.0)
    minimum_colour_distance: float = Field(default=0.3, ge=0.0)

    @model_validator(mode="after")
    def valid_ranges(self) -> ObjectAppearanceConfig:
        for name in ("saturation", "value", "roughness", "pattern_scale", "contrast"):
            bounds = getattr(self, name)
            _ordered(bounds, name)
            if bounds[0] < 0.0:
                raise ValueError(f"{name} must be non-negative.")
        for name in ("saturation", "value", "roughness", "contrast"):
            if getattr(self, name)[1] > 1.0:
                raise ValueError(f"{name} lies in [0, 1].")
        return self


class BallRenderConfig(BaseModel):
    base_color: tuple[float, float, float, float] = (0.78, 0.80, 0.84, 1.0)
    roughness: float = Field(default=0.42, ge=0.0, le=1.0)
    markers_enabled: bool = True
    marker_angular_radius_degree: float = Field(default=13.0, gt=1.0, lt=45.0)
    marker_surface_offset: float = Field(default=0.003, ge=0.0)
    # tetrahedral: the original ball's four directions (alternate corners of a cube).
    # vertices: every corner of a polyhedron. marker_count keeps the first N markers.
    marker_placement: Literal["tetrahedral", "vertices"] = "tetrahedral"
    marker_count: int | None = Field(default=None, ge=1)
    # Per-trajectory surface pattern instead of the fixed base colour; needs markers off.
    appearance: ObjectAppearanceConfig | None = None

    @model_validator(mode="after")
    def appearance_replaces_markers(self) -> BallRenderConfig:
        if self.appearance is not None and self.markers_enabled:
            raise ValueError("ball.appearance replaces markers: set markers_enabled: false.")
        return self


class RenderConfig(BaseModel):
    width: int = Field(default=128, ge=32)
    height: int = Field(default=128, ge=32)
    fps: int = Field(default=100, ge=1)
    engine: Literal["BLENDER_EEVEE_NEXT", "BLENDER_EEVEE", "CYCLES"] = "BLENDER_EEVEE_NEXT"
    samples: int = Field(default=16, ge=1)
    transparent_background: bool = False
    source: Literal["observations", "high_rate"] = "high_rate"
    frame_dt: float | None = Field(default=0.01, gt=0.0)
    fixed_visual_y_extent: float = Field(default=4.0, gt=0.0)
    wall_thickness: float = Field(default=0.08, gt=0.0)
    camera: CameraConfig = CameraConfig()
    camera_motion: CameraMotionConfig = CameraMotionConfig()
    environment: EnvironmentRenderConfig = EnvironmentRenderConfig()
    ball: BallRenderConfig = BallRenderConfig()
    lighting: LightingConfig = LightingConfig()
    outputs: OutputConfig = OutputConfig()

    @model_validator(mode="after")
    def validate_outputs(self) -> "RenderConfig":
        if not self.outputs.rgb and not self.outputs.depth and not self.outputs.segmentation:
            raise ValueError("At least one render output must be enabled.")
        return self

    @classmethod
    def from_yaml(cls, path: str | Path) -> "RenderConfig":
        with Path(path).open("r", encoding="utf-8") as handle:
            return cls.model_validate(yaml.safe_load(handle))


