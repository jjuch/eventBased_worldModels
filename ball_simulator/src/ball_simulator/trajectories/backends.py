"""Select the dynamics backend configured in ``simulation.backend``."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .config import ExperimentConfig
from .environments import SimulationEnvironment
from .simulator import BallSimulator

if TYPE_CHECKING:
    from .drake_backend import DrakeSimulator
    from .mujoco_backend import MujocoSimulator


def create_simulator(
    config: ExperimentConfig, environment: SimulationEnvironment
) -> BallSimulator | MujocoSimulator | DrakeSimulator:
    """Native sphere simulator, MuJoCo or Drake; all return the same Trajectory format."""
    if config.simulation.backend == "mujoco":
        from .mujoco_backend import MujocoSimulator

        return MujocoSimulator(config, environment)
    if config.simulation.backend == "drake":
        from .drake_backend import DrakeSimulator

        return DrakeSimulator(config, environment)
    return BallSimulator(config.simulation, environment)
