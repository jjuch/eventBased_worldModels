"""Simulator states as training data of the rollout models (experiment A, no images).

States are in the simulator's world frame: position p [m], rotation R (body to world), linear
velocity [m/s] and angular velocity [rad/s], both in world coordinates, 100 frames per second.
A window is CONTEXT frames of noisy poses followed by ``horizon`` noise-free future poses.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, fields
from pathlib import Path

import h5py
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from torch import Tensor

from ball_world_model.config import SplitConfig
from ball_world_model.data.splits import assign_split
from ball_world_model.geometry.se3 import so3_exp


@dataclass(frozen=True)
class StateTrajectories:
    """All trajectories of a state dataset, float64. N trajectories of F frames.

    position, linear_velocity, angular_velocity  [N, F, 3]
    rotation                                     [N, F, 3, 3]
    magnus_coefficient, rotational_drag, mass, radius  [N] (true simulator parameters; only the
        oracle references may read them)
    gravity  [3] m/s^2;  frame_dt, simulation_dt  s
    """
    trajectory_id: tuple[str, ...]
    position: Tensor
    rotation: Tensor
    linear_velocity: Tensor
    angular_velocity: Tensor
    magnus_coefficient: Tensor
    rotational_drag: Tensor
    mass: Tensor
    radius: Tensor
    gravity: Tensor
    frame_dt: float
    simulation_dt: float

    def __len__(self) -> int:
        return len(self.trajectory_id)

    @property
    def frames(self) -> int:
        return self.position.shape[1]

    def subset(self, indices: list[int]) -> StateTrajectories:
        index = torch.as_tensor(indices, dtype=torch.long, device=self.position.device)
        values = {}
        for field in fields(self):
            value = getattr(self, field.name)
            if field.name == "trajectory_id":
                value = tuple(value[i] for i in indices)
            elif field.name not in ("gravity", "frame_dt", "simulation_dt"):
                value = value[index]
            values[field.name] = value
        return StateTrajectories(**values)

    def to(self, device: torch.device | str) -> StateTrajectories:
        return StateTrajectories(**{
            field.name: value.to(device) if torch.is_tensor(value) else value
            for field in fields(self)
            for value in (getattr(self, field.name),)
        })


def load_states(path: str | Path) -> StateTrajectories:
    """Read a trajectories.h5 written by ``ball_simulator generate``. Free flight only."""
    import json

    arrays: dict[str, list[np.ndarray]] = {name: [] for name in (
        "position", "quaternion_xyzw", "linear_velocity", "angular_velocity")}
    parameters: dict[str, list[float]] = {name: [] for name in (
        "magnus_coefficient", "rotational_drag", "mass", "radius")}
    with h5py.File(path, "r") as handle:
        metadata = json.loads(handle.attrs["metadata_json"])
        names = sorted(handle["trajectories"])
        for name in names:
            group = handle["trajectories"][name]
            if group["observations"]["contact_active"][:].any():
                raise ValueError(f"Trajectory {name} has a contact; free flight is required.")
            if float(group["parameters"].attrs["drag_coefficient"]) != 0.0:
                raise ValueError("Air drag is not part of experiment A (oracle replay).")
            for key, values in arrays.items():
                values.append(group["observations"][key][:])
            for key, values in parameters.items():
                values.append(float(group["parameters"].attrs[key]))
    quaternion = np.stack(arrays.pop("quaternion_xyzw"))
    rotation = Rotation.from_quat(quaternion.reshape(-1, 4)).as_matrix()
    simulation = metadata["simulation"]
    return StateTrajectories(
        trajectory_id=tuple(names),
        rotation=torch.from_numpy(rotation.reshape(*quaternion.shape[:2], 3, 3)),
        **{key: torch.from_numpy(np.stack(values)) for key, values in arrays.items()},
        **{key: torch.tensor(values, dtype=torch.float64) for key, values in parameters.items()},
        gravity=torch.tensor(simulation["gravity"], dtype=torch.float64),
        frame_dt=float(simulation["observation_dt"]),
        simulation_dt=float(simulation["internal_dt"]),
    )


def split_states(states: StateTrajectories, config: SplitConfig, split: str) -> StateTrajectories:
    """The trajectories of one split, by the project's seeded hash of the trajectory id."""
    return states.subset(
        [i for i, name in enumerate(states.trajectory_id) if assign_split(name, config) == split]
    )


@dataclass(frozen=True)
class ObservationNoise:
    """Standard deviations per axis of the simulated perception error."""
    position_std_m: float = 0.003
    rotation_std_deg: float = 0.6

    @property
    def rotation_std_rad(self) -> float:
        return math.radians(self.rotation_std_deg)


@dataclass(frozen=True)
class RolloutWindows:
    """A batch of windows, float32.

    context_position [B, C, 3], context_rotation [B, C, 3, 3]  noisy observed poses
    future_position  [B, H, 3], future_rotation  [B, H, 3, 3]  noise-free targets
    index, start     [B]  trajectory index in the dataset and first context frame
    """
    context_position: Tensor
    context_rotation: Tensor
    future_position: Tensor
    future_rotation: Tensor
    index: Tensor
    start: Tensor


def make_windows(
    states: StateTrajectories,
    index: Tensor,
    start: Tensor,
    context_frames: int,
    horizon: int,
    noise: ObservationNoise,
    generator: torch.Generator,
) -> RolloutWindows:
    """Windows of trajectories ``index`` [B] starting at frames ``start`` [B], with fresh noise
    drawn from ``generator`` (same device as the states)."""
    if int(start.max()) + context_frames + horizon > states.frames:
        raise ValueError("A window runs past the end of its trajectory.")
    frames = start[:, None] + torch.arange(context_frames + horizon, device=start.device)
    position = states.position[index[:, None], frames]
    rotation = states.rotation[index[:, None], frames]
    shape = (len(index), context_frames, 3)
    draw = lambda: torch.randn(  # noqa: E731
        shape, generator=generator, device=position.device, dtype=position.dtype)
    context_position = position[:, :context_frames] + noise.position_std_m * draw()
    context_rotation = so3_exp(noise.rotation_std_rad * draw()) @ rotation[:, :context_frames]
    return RolloutWindows(
        context_position=context_position.float(),
        context_rotation=context_rotation.float(),
        future_position=position[:, context_frames:].float(),
        future_rotation=rotation[:, context_frames:].float(),
        index=index,
        start=start,
    )


def random_window_starts(
    count: int, frames: int, window: int, generator: torch.Generator
) -> Tensor:
    """Uniform first frames [count] of windows of ``window`` frames, on the generator's device."""
    return torch.randint(
        frames - window + 1, (count,), generator=generator, device=generator.device)


def fixed_windows(
    states: StateTrajectories,
    context_frames: int,
    horizon: int,
    windows_per_trajectory: int,
    noise: ObservationNoise,
    seed: int,
) -> RolloutWindows:
    """Reproducible evaluation windows: the same starts and noise for every model."""
    generator = torch.Generator(states.position.device).manual_seed(seed)
    index = torch.arange(len(states), device=states.position.device).repeat_interleave(
        windows_per_trajectory)
    start = random_window_starts(len(index), states.frames, context_frames + horizon, generator)
    return make_windows(states, index, start, context_frames, horizon, noise, generator)
