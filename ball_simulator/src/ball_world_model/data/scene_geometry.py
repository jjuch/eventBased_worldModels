"""True object shape and scene surfaces of a simulated dataset, for training targets.

The observer never receives these as inputs. They define what its shape latent and surface
outputs are trained to recover:

    support h(u)   distance (m) from the centre of mass to the body's extreme point in the
                   body-frame unit direction u (the body's extent in that direction)
    inertia        inertia tensor per unit mass (m^2), body frame
    surfaces       planes n . x = n . point (world frame), n pointing into the free space
    gap            signed distance (m) from a surface to the body's closest point:
                   n . (p - point) - h(R^T (-n))

Also the contact-free test: in free flight without aerodynamic forces the centre of mass changes
its velocity between two frames by exactly g dt, whatever the shape; any other change is a
contact impulse.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import h5py
import numpy as np

from ball_simulator.trajectories.dataset_geometry import (
    load_environment_geometry,
    load_root_metadata,
)
from ball_simulator.trajectories.shapes import (
    APPEARANCE_FILE,
    RigidShape,
    build_shape,
    shape_config_from_dataset,
)

SUPPORT_DIRECTION_COUNT = 64


def fibonacci_directions(count: int) -> np.ndarray:
    """Nearly uniform unit vectors [count, 3] on the sphere (deterministic)."""
    index = np.arange(count) + 0.5
    polar = np.arccos(1.0 - 2.0 * index / count)
    azimuth = np.pi * (1.0 + 5.0**0.5) * index
    return np.column_stack((np.cos(azimuth) * np.sin(polar), np.sin(azimuth) * np.sin(polar),
                            np.cos(polar)))


# Body-frame directions at which the support function is supervised and reported.
SUPPORT_DIRECTIONS = fibonacci_directions(SUPPORT_DIRECTION_COUNT)


@dataclass(frozen=True)
class SceneGeometry:
    """One dataset's body shape and surfaces.

    shape_kind       "sphere", "cube", "box", "pyramid", "tetrahedron"
    vertices         [V, 3] m, body frame (empty for a sphere)
    sphere_radius    m, or None
    inertia_per_mass [3, 3] m^2, body frame
    surface_points, surface_normals  [S, 3], world frame
    """

    shape_kind: str
    vertices: np.ndarray
    sphere_radius: float | None
    inertia_per_mass: np.ndarray
    surface_points: np.ndarray
    surface_normals: np.ndarray

    def support(self, directions: np.ndarray) -> np.ndarray:
        """Extent (m) along unit body-frame directions [..., 3] -> [...]."""
        if self.sphere_radius is not None:
            return np.full(directions.shape[:-1], self.sphere_radius)
        return (directions @ self.vertices.T).max(axis=-1)

    def gaps(self, position: np.ndarray, rotation: np.ndarray) -> np.ndarray:
        """Signed gap (m) to every surface for poses position [T, 3], rotation [T, 3, 3] (body to
        world) -> [T, S]; negative when the rigid shape overlaps the surface."""
        centre = position[:, None, :] - self.surface_points[None]
        centre_distance = np.einsum("tsi,si->ts", centre, self.surface_normals)
        towards_surface = -np.einsum("tji,sj->tsi", rotation, self.surface_normals)
        return centre_distance - self.support(towards_surface)


@lru_cache(maxsize=16)
def load_body_shape(trajectories_path: str) -> RigidShape:
    """The simulated body of a trajectories.h5 written by ``ball_simulator generate``. The sphere
    radius is read from the trajectories (one radius per dataset)."""
    shape_config = shape_config_from_dataset(trajectories_path)
    with h5py.File(trajectories_path, "r") as handle:
        radii = {float(group["parameters"].attrs["radius"])
                 for group in handle["trajectories"].values()}
    if shape_config.kind == "sphere" and len(radii) > 1:
        raise ValueError(f"{trajectories_path}: sphere radius varies between trajectories.")
    return build_shape(shape_config, min(radii))


@lru_cache(maxsize=16)
def load_scene_geometry(trajectories_path: str) -> SceneGeometry:
    """Shape and surfaces from a trajectories.h5 written by ``ball_simulator generate``."""
    shape = load_body_shape(trajectories_path)
    environment = load_environment_geometry(trajectories_path)
    metadata = load_root_metadata(trajectories_path)
    if any(metadata.get("physics", {}).get(name, {}).get("high", 0.0) != 0.0
           for name in ("drag_coefficient", "magnus_coefficient", "rotational_drag")):
        raise ValueError(f"{trajectories_path}: aerodynamic forces break the contact-free test.")
    return SceneGeometry(
        shape_kind=shape.kind,
        vertices=np.asarray(shape.vertices, dtype=float),
        sphere_radius=shape.sphere_radius,
        inertia_per_mass=np.asarray(shape.inertia_per_mass, dtype=float),
        surface_points=np.stack([surface.point for surface in environment.surfaces]),
        surface_normals=np.stack([surface.normal for surface in environment.surfaces]),
    )


# Rotation slots of the symmetry group handed to the losses: the cube's 24 is the largest group of
# the shapes here. Smaller groups are padded with the identity, which a minimum over the group
# ignores.
SYMMETRY_SLOTS = 24


@lru_cache(maxsize=16)
def load_symmetry_rotations(trajectories_path: str) -> np.ndarray | None:
    """Body-frame rotations S [SYMMETRY_SLOTS, 3, 3] under which the dataset's rendered body looks
    identical (R and R S cannot be told apart in the images), including the identity, padded with
    the identity. Read from the ``appearance.json`` of the dataset's rendered folder, written by
    the renderer; None if there is none. A body without discrete symmetries (the sphere, whose
    fixed pattern makes its orientation observable) gets the identity only."""
    path = Path(trajectories_path).parent / "rendered" / APPEARANCE_FILE
    if not path.is_file():
        return None
    rotations = json.loads(path.read_text(encoding="utf-8"))["symmetry_rotations"]
    group = np.eye(3)[None] if rotations is None else np.asarray(rotations, dtype=float)
    if len(group) > SYMMETRY_SLOTS:
        raise ValueError(f"{path}: {len(group)} symmetry rotations exceed {SYMMETRY_SLOTS}.")
    padded = np.repeat(np.eye(3)[None], SYMMETRY_SLOTS, axis=0)
    padded[: len(group)] = group
    return padded


def contact_free_starts(
    time: np.ndarray,
    linear_velocity: np.ndarray,
    gravity: np.ndarray,
    window_frames: int,
    tolerance_mps: float,
) -> np.ndarray:
    """First frames of every window of ``window_frames`` frames without a contact impulse.

    time [F] s, linear_velocity [F, 3] m/s (world frame), gravity [3] m/s^2.
    """
    dt = np.diff(time)
    residual = np.linalg.norm(np.diff(linear_velocity, axis=0) - dt[:, None] * gravity, axis=1)
    contact = (residual > tolerance_mps).astype(int)  # per interval
    intervals = window_frames - 1
    if len(contact) < intervals:
        return np.zeros(0, dtype=int)
    in_window = np.convolve(contact, np.ones(intervals, dtype=int), mode="valid")
    return np.flatnonzero(in_window == 0)
