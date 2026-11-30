"""Pose forecasting from simulator states: the state loader, the simulator replay used by the
reference predictors, and the SE(3) dynamics model."""
from __future__ import annotations

import math

import pytest
import torch

from ball_simulator.trajectories.config import ExperimentConfig
from ball_simulator.trajectories.generator import DatasetGenerator
from ball_world_model.config import SplitConfig
from ball_world_model.data.states import (
    ObservationNoise,
    fixed_windows,
    load_states,
    split_states,
)
from ball_world_model.geometry.se3 import rotation_angle, so3_exp
from ball_world_model.models.rollout import references
from ball_world_model.models.rollout.context import (
    StateEncoder,
    StateEstimate,
    line_fit,
    unwrapped_rotation_vectors,
)
from ball_world_model.models.rollout.se3_dynamics import SE3Dynamics
from ball_world_model.training.rollout import compute_scales, rollout_loss


@pytest.fixture(scope="module")
def states(tmp_path_factory):
    """Twelve free-flight trajectories with strong spin forces, from the real simulator."""
    config = ExperimentConfig.model_validate({
        "default_environment": "free-flight",
        "environments": {"free_flight": {
            "side_plane": {"surface_id": "side_reference", "point": [-50, 0, 0],
                           "normal": [1, 0, 0]},
            "rear_plane": {"surface_id": "rear_reference", "point": [0, 50, 0],
                           "normal": [0, -1, 0]},
            "floor": {"surface_id": "floor_reference", "point": [0, 0, -20],
                      "normal": [0, 0, 1]},
        }},
        "physics": {"mass": {"low": 0.2, "high": 0.2}, "radius": {"low": 0.1, "high": 0.1},
                    "drag_coefficient": {"low": 0.0, "high": 0.0},
                    "magnus_coefficient": {"low": 0.03, "high": 0.05},
                    "rotational_drag": {"low": 0.003, "high": 0.005}},
        "free_flight_initial_state": {"mode": "combined",
                                      "spin": {"low": -30.0, "high": 30.0}},
        "simulation": {"backend": "native", "duration": 0.7, "internal_dt": 0.001,
                       "observation_dt": 0.01, "gravity": [0.0, 0.0, -9.81]},
        "dataset": {"trajectories": 12, "seed": 3},
    })
    path = tmp_path_factory.mktemp("states") / "states.h5"
    DatasetGenerator(config).generate(path)
    return load_states(path)


def _windows(states, horizon=50, noise=None):
    noise = noise or ObservationNoise()
    return fixed_windows(states, 10, horizon, 2, noise, seed=5)


def test_split_is_reproducible_and_disjoint(states):
    config = SplitConfig()
    parts = [split_states(states, config, name).trajectory_id
             for name in ("train", "validation", "test")]
    assert sorted(sum(parts, ())) == sorted(states.trajectory_id)
    assert parts[0] == split_states(states, config, "train").trajectory_id


def test_windows_are_reproducible_with_noise_of_the_stated_size(states):
    first, second = _windows(states), _windows(states)
    assert torch.equal(first.context_position, second.context_position)
    frames = first.start[:, None] + torch.arange(10)
    clean = states.position[first.index[:, None], frames]
    error = first.context_position.double() - clean
    assert float(error.std()) == pytest.approx(0.003, rel=0.15)


def test_oracle_clean_replays_the_simulator(states):
    windows = _windows(states)
    positions, rotations = references.oracle_clean(states, windows, 50)
    assert torch.linalg.norm(positions - windows.future_position, dim=-1).max() < 1.0e-5
    angle = rotation_angle(rotations.double(), windows.future_rotation.double())
    assert angle.max() < 2.0e-3  # float32 rotations


def test_noisy_oracle_is_near_exact_without_noise_and_beats_gravity_only(states):
    tiny = ObservationNoise(1.0e-9, 1.0e-7)
    windows = _windows(states, noise=tiny)
    positions, _ = references.oracle_noisy(states, windows, 50, ObservationNoise())
    assert torch.linalg.norm(positions - windows.future_position, dim=-1).max() < 1.0e-4
    noisy = _windows(states)
    fitted, _ = references.oracle_noisy(states, noisy, 50, ObservationNoise())
    ballistic, _ = references.gravity_only(noisy, 50, states.frame_dt, states.gravity)
    error = lambda p: torch.linalg.norm(p - noisy.future_position, dim=-1)[:, -1].median()  # noqa
    assert error(fitted) < 0.5 * error(ballistic)


def test_unwrapped_rotation_does_not_wrap_for_fast_spin():
    times = torch.arange(10, dtype=torch.float64) * 0.01
    angles = 90.0 * (times - times[-1])  # about 8 rad over the context
    zero, one = torch.zeros_like(angles), torch.ones_like(angles)
    rotation = torch.stack((angles.cos(), -angles.sin(), zero, angles.sin(), angles.cos(), zero,
                            zero, zero, one), dim=-1).reshape(1, 10, 3, 3)
    phi = unwrapped_rotation_vectors(rotation)
    torch.testing.assert_close(phi[0, :, 2], angles, atol=1.0e-6, rtol=0.0)
    fit = line_fit(torch.zeros(1, 10, 3, dtype=torch.float64), rotation, 0.01)
    assert float(fit.estimate.angular_velocity[0, 2]) == pytest.approx(90.0, abs=1.0e-4)


def _model(states, hold=False):
    scales = compute_scales(states, 10, 50)
    encoder = StateEncoder(scales, 10, 0.01, 0.003, math.radians(0.6), 32, 4)
    return SE3Dynamics(encoder, scales, 32, 4, hold_acceleration=hold).double()


def test_se3_integrator_with_true_interval_accelerations_follows_the_simulator(states):
    """With the true mean acceleration of every interval, twists are exact. Poses then differ
    from the simulator only by its first-order integration offset: semi-implicit Euler with
    step h leads the exact integral by h/2 times the change of the twist (about 3 mm per 6 m/s
    and 0.3 deg per 10 rad/s; rotational drag keeps the spin axis fixed)."""
    horizon, first = 60, 9
    model = _model(states)
    steps = iter(range(horizon))

    def true_acceleration(linear, angular, latent):
        k = first + next(steps)
        return ((states.linear_velocity[:, k + 1] - states.linear_velocity[:, k]) / 0.01,
                (states.angular_velocity[:, k + 1] - states.angular_velocity[:, k]) / 0.01)

    model.acceleration = true_acceleration
    state = StateEstimate(
        origin=torch.zeros_like(states.position[:, first]),
        position=states.position[:, first], rotation=states.rotation[:, first],
        linear_velocity=states.linear_velocity[:, first],
        angular_velocity=states.angular_velocity[:, first])
    positions, rotations = model.rollout(state, torch.zeros(len(states), 4), horizon)
    future = slice(first + 1, first + 1 + horizon)
    velocity_change = states.linear_velocity[:, future] - states.linear_velocity[:, first:first + 1]
    residual = states.position[:, future] - positions - 0.5 * 0.001 * velocity_change
    assert torch.linalg.norm(residual, dim=-1).max() < 3.0e-4
    spin_change = (states.angular_velocity[:, future]
                   - states.angular_velocity[:, first:first + 1])
    corrected = so3_exp(0.5 * 0.001 * spin_change) @ rotations
    assert rotation_angle(corrected, states.rotation[:, future]).max() < math.radians(0.1)


@pytest.mark.parametrize("hold", [False, True])
def test_model_shapes_gradients_and_translation_invariance(states, hold):
    model = _model(states, hold).float()
    windows = _windows(states)
    positions, rotations = model(windows.context_position, windows.context_rotation, 50)
    assert positions.shape == (24, 50, 3) and rotations.shape == (24, 50, 3, 3)
    position, rotation = rollout_loss(positions, rotations, windows, 0.5, math.radians(15))
    (position + rotation).backward()
    gradients = [p.grad for p in model.parameters()]
    assert all(g is not None and torch.isfinite(g).all() for g in gradients)
    shift = torch.tensor([1.0, -2.0, 0.5])
    moved, _ = model(windows.context_position + shift, windows.context_rotation, 50)
    torch.testing.assert_close(moved - shift, positions, atol=1.0e-4, rtol=0.0)
