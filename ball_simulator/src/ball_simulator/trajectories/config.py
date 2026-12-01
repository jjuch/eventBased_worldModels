from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
import numpy as np
from pydantic import BaseModel, Field, model_validator


class Range(BaseModel):
    low: float
    high: float
    scale: Literal["linear", "log"] = "linear"

    @model_validator(mode="after")
    def valid_range(self) -> "Range":
        if self.high < self.low:
            raise ValueError("high must be at least low")
        if self.scale == "log" and self.low <= 0:
            raise ValueError("log ranges require low > 0")
        return self


class ShapeConfig(BaseModel):
    """Rigid-body geometry, built by trajectories/shapes.py.

    ``dimensions`` are bounding-box extents in m along body x, y, z:
    sphere       ignored; the radius is physics.radius
    cube         three equal extents
    box          any extents
    pyramid      rectangular base dimensions[0] x dimensions[1], apex at height dimensions[2]
    tetrahedron  regular, on alternate corners of a cube with three equal extents
    """

    kind: Literal["sphere", "cube", "box", "pyramid", "tetrahedron"] = "sphere"
    dimensions: tuple[float, float, float] = (0.16, 0.16, 0.16)

    @model_validator(mode="after")
    def valid_dimensions(self) -> "ShapeConfig":
        if min(self.dimensions) <= 0.0:
            raise ValueError("Shape dimensions must be positive.")
        
        if self.kind in ("cube", "tetrahedron") and len(set(self.dimensions)) != 1:
            raise ValueError(f"A {self.kind} needs three equal dimensions.")
        
        return self


class MujocoConfig(BaseModel):
    """MuJoCo integration and soft-contact settings (see MuJoCo docs: solref, solimp, condim)."""

    integrator: Literal["Euler", "implicitfast", "RK4"] = "RK4"
    contact_time_constant: float = Field(default=0.005, gt=0.0)  # s, solref[0]
    contact_damping_ratio: float = Field(default=1.0, gt=0.0)  # solref[1]; below 1 is bouncier
    solimp: tuple[float, float, float, float, float] = (0.9, 0.95, 0.001, 0.5, 2.0)
    contact_dimension: Literal[1, 3, 4, 6] = 3
    torsional_friction: float = Field(default=0.005, ge=0.0)
    rolling_friction: float = Field(default=0.0001, ge=0.0)


class DrakeConfig(BaseModel):
    """Drake hydroelastic contact settings (see the Drake documentation on hydroelastic contact).

    The plant's time step is simulation.internal_dt; contact results converge to within 1-3 % at
    5e-5 s (0.1 ms: 3-6 % lower restitution). Per trajectory, the body's hydroelastic modulus
    comes from physics.hydroelastic_modulus, its Hunt-Crossley dissipation from
    physics.normal_damping and its friction from physics.friction.
    resolution_hint  m, edge length of the compliant mesh of curved shapes (spheres)
    """

    resolution_hint: float = Field(default=0.01, gt=0.0)



class PhysicsRanges(BaseModel):
    mass: Range = Range(low=0.1, high=0.5)
    radius: Range = Range(low=0.04, high=0.08)
    normal_stiffness: Range = Range(low=5e4, high=5e5, scale="log")
    normal_damping: Range = Range(low=0.05, high=0.8)
    tangential_stiffness_ratio: Range = Range(low=0.15, high=0.5)
    tangential_damping_ratio: Range = Range(low=0.05, high=0.5)
    friction: Range = Range(low=0.1, high=1.0)
    drag_coefficient: Range = Range(low=0.0, high=0.0)
    air_density: float = Field(default=1.225, ge=0)
    magnus_coefficient: Range = Range(low=0.0, high=0.0)
    rotational_drag: Range = Range(low=0.0, high=0.0)
    # Pa, stiffness of the body's compliant hydroelastic layer; used by the Drake backend only.
    hydroelastic_modulus: Range = Range(low=0.0, high=0.0)


class InitialStateRanges(BaseModel):
    """Initial state ranges for a single-wall environment."""
    wall_gap: Range = Range(low=0.15, high=1.0)
    wall_normal_speed: Range = Range(low=1.0, high=8.0)
    tangential_speed: Range = Range(low=-4.0, high=4.0)
    vertical_position: Range = Range(low=0.5, high=2.0)
    lateral_position: Range = Range(low=-0.5, high=0.5)
    spin: Range = Range(low=-150.0, high=150.0)


class UBoxInitialStateRanges(BaseModel):
    """Initial state ranges for a U-box environment."""
    x_fraction: Range = Range(low=0.25, high=0.75)
    x_speed: Range = Range(low=1.0, high=5.0)
    y_speed: Range = Range(low=-1.5, high=1.5)
    z_speed: Range = Range(low=-1.0, high=2.0)
    height: Range = Range(low=0.30, high=1.50)
    lateral_position: Range = Range(low=-0.50, high=0.50)
    spin: Range = Range(low=-60.0, high=60.0)
    initial_horizontal_direction: Literal[
        "left",
        "right",
        "random",
    ] = "random"


class SimulationConfig(BaseModel):
    duration: float = Field(default=1.0, gt=0)
    internal_dt: float = Field(default=2e-5, gt=0)
    observation_dt: float = Field(default=5e-3, gt=0)
    high_rate_dt: float | None = Field(default=None, gt=0)
    gravity: tuple[float, float, float] = (0.0, 0.0, -9.81)
    penetration_tolerance: float = Field(default=1e-12, ge=0)
    backend: Literal["native", "mujoco", "drake"] = "mujoco"
    mujoco: MujocoConfig = MujocoConfig()
    drake: DrakeConfig = DrakeConfig()

    @model_validator(mode="after")
    def compatible_steps(self) -> "SimulationConfig":
        ratio = self.observation_dt / self.internal_dt
        if abs(ratio - round(ratio)) > 1e-9:
            raise ValueError("observation_dt must be an integer multiple of internal_dt")
        
        if self.high_rate_dt is not None:
            ratio = self.high_rate_dt / self.internal_dt
            if abs(ratio - round(ratio)) > 1e-9:
                raise ValueError("high_rate_dt must be an integer multiple of internal_dt")

        if self.backend == "mujoco" and self.mujoco.contact_time_constant < 2.0 * self.internal_dt:
            raise ValueError(
                "mujoco.contact_time_constant must be at least 2 times internal_dt. "
                "MuJoCo would otherwise silently soften the contact."
            )
        
        return self


class DatasetConfig(BaseModel):
    trajectories: int = Field(default=100, gt=0)
    seed: int = 42
    output: str = "trajectories.h5"
    compression: Literal["gzip", "lzf", "none"] = "gzip"
    compression_level: int = Field(default=4, ge=0, le=9)
    store_high_rate: bool = False



class PlaneConfig(BaseModel):
    surface_id: str = Field(min_length=1)
    point: tuple[float, float, float]
    normal: tuple[float, float, float]

    @model_validator(mode="after")
    def validate_normal(self) -> "PlaneConfig":
        normal = np.asarray(self.normal, dtype=float)

        if not np.all(np.isfinite(normal)):
            raise ValueError("Plane normal must be finite.")

        if np.linalg.norm(normal) <= 0.0:
            raise ValueError("Plane normal must be nonzero.")

        return self

    def normalized_normal(self) -> np.ndarray:
        normal = np.asarray(self.normal, dtype=float)
        return normal / np.linalg.norm(normal)


class SingleWallEnvironmentConfig(BaseModel):
    wall: PlaneConfig = PlaneConfig(
        surface_id="wall",
        point=(0.0, 0.0, 0.0),
        normal=(1.0, 0.0, 0.0),
    )


class UBoxEnvironmentConfig(BaseModel):
    channel_width: float = Field(default=2.0, gt=0.0)

    left_wall: PlaneConfig = PlaneConfig(
        surface_id="left_wall",
        point=(0.0, 0.0, 0.0),
        normal=(1.0, 0.0, 0.0),
    )

    right_wall: PlaneConfig = PlaneConfig(
        surface_id="right_wall",
        point=(2.0, 0.0, 0.0),
        normal=(-1.0, 0.0, 0.0),
    )

    floor: PlaneConfig = PlaneConfig(
        surface_id="floor",
        point=(0.0, 0.0, 0.0),
        normal=(0.0, 0.0, 1.0),
    )

    @model_validator(mode="after")
    def validate_geometry(self) -> "UBoxEnvironmentConfig":
        left_x = self.left_wall.point[0]
        right_x = self.right_wall.point[0]
        geometric_width = right_x - left_x

        if geometric_width <= 0.0:
            raise ValueError(
                "The right wall must lie to the right of the left wall."
            )

        if not np.isclose(
            geometric_width,
            self.channel_width,
            rtol=1.0e-9,
            atol=1.0e-12,
        ):
            raise ValueError(
                "channel_width must equal "
                "right_wall.point[0] - left_wall.point[0]."
            )

        surface_ids = {
            self.left_wall.surface_id,
            self.right_wall.surface_id,
            self.floor.surface_id,
        }

        if len(surface_ids) != 3:
            raise ValueError(
                "Every U-box surface must have a unique surface_id."
            )

        return self


class FreeFlightInitialStateRanges(BaseModel):
    """Controlled collision-free kinematic experiments."""
    mode: Literal["translation", "rotation", "combined"] = "translation"
    x_position: Range = Range(low=-0.75, high=0.75)
    y_position: Range = Range(low=-0.75, high=0.75)
    z_position: Range = Range(low=0.20, high=1.50)
    x_speed: Range = Range(low=-1.50, high=1.50)
    y_speed: Range = Range(low=-1.50, high=1.50)
    z_speed: Range = Range(low=-1.00, high=1.00)
    spin: Range = Range(low=-30.0, high=30.0)
    fixed_position: tuple[float, float, float] = (0.0, 0.0, 0.80)
    safety_margin: float = Field(default=0.20, ge=0.0)
    maximum_sampling_attempts: int = Field(default=1_000, ge=1)


class FreeFlightEnvironmentConfig(BaseModel):
    """
    Three distant checkerboard reference planes.

    The planes are physical surfaces for metadata compatibility, but the initial-state sampler analytically guarantees that the sphere remains separated from every plane.
    """

    side_plane: PlaneConfig = PlaneConfig(
        surface_id="side_reference",
        point=(-3.0, 0.0, 0.0),
        normal=(1.0, 0.0, 0.0),
    )
    rear_plane: PlaneConfig = PlaneConfig(
        surface_id="rear_reference",
        point=(0.0, 3.0, 0.0),
        normal=(0.0, -1.0, 0.0),
    )
    floor: PlaneConfig = PlaneConfig(
        surface_id="floor_reference",
        point=(0.0, 0.0, -2.0),
        normal=(0.0, 0.0, 1.0),
    )

    @model_validator(mode="after")
    def unique_surface_ids(self) -> "FreeFlightEnvironmentConfig":
        ids = {
            self.side_plane.surface_id,
            self.rear_plane.surface_id,
            self.floor.surface_id,
        }
        if len(ids) != 3:
            raise ValueError("Every free-flight reference plane needs a unique surface_id.")
        return self


class EnvironmentsConfig(BaseModel):
    single_wall: SingleWallEnvironmentConfig = (
        SingleWallEnvironmentConfig()
    )
    u_box: UBoxEnvironmentConfig = UBoxEnvironmentConfig()
    free_flight: FreeFlightEnvironmentConfig = FreeFlightEnvironmentConfig()


class ExperimentConfig(BaseModel):
    default_environment: Literal[
        "single-wall",
        "u-box",
        "free-flight",
    ] = "single-wall"

    environments: EnvironmentsConfig = EnvironmentsConfig()

    physics: PhysicsRanges = PhysicsRanges()
    initial_state: InitialStateRanges = InitialStateRanges()
    u_box_initial_state: UBoxInitialStateRanges = (
        UBoxInitialStateRanges()
    )
    free_flight_initial_state: FreeFlightInitialStateRanges = (
        FreeFlightInitialStateRanges()
    )
    simulation: SimulationConfig = SimulationConfig()
    dataset: DatasetConfig = DatasetConfig()
    shape: ShapeConfig = ShapeConfig()

    @model_validator(mode="after")
    def shape_supported(self) -> "ExperimentConfig":
        modulus = self.physics.hydroelastic_modulus
        if self.simulation.backend == "drake" and modulus.low <= 0.0:
            raise ValueError("simulation.backend: drake needs physics.hydroelastic_modulus > 0.")
        if self.simulation.backend != "drake" and (modulus.low, modulus.high) != (0.0, 0.0):
            raise ValueError("physics.hydroelastic_modulus is used only by the drake backend.")

        if self.shape.kind == "sphere":
            return self

        if self.simulation.backend == "native":
            raise ValueError(
                "Non-spherical shapes need simulation.backend: mujoco or drake. "
                "The native simulator models spheres only."
            )

        # Magnus (F = c ω × v) and rotational drag (τ = -c ω) are phenomenological terms that
        # do not depend on the shape, so they are allowed. Air drag uses the sphere's
        # cross-section π r², which has no meaning for other shapes.
        drag = self.physics.drag_coefficient
        if drag.low != 0.0 or drag.high != 0.0:
            raise ValueError(
                "Air drag uses the sphere's cross-section; set drag_coefficient to zero "
                "for non-spherical shapes."
            )

        return self

    

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ExperimentConfig":
        with Path(path).open("r", encoding="utf-8") as handle:
            return cls.model_validate(yaml.safe_load(handle))

    def to_yaml(self, path: str | Path) -> None:
        with Path(path).open("w", encoding="utf-8") as handle:
            yaml.safe_dump(self.model_dump(mode="json"), handle, sort_keys=False)
