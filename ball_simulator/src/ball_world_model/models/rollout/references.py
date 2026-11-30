"""Reference predictors for pose forecasting, without learned parameters.

constant_twist   velocity and angular velocity at the last context frame are held. The velocity
                 comes from a quadratic fit of the noisy positions (no force law).
gravity_only     known gravity, no spin forces; the state from a fit with that gravity.
oracle_clean     the simulator's equations, true parameters, noise-free state at the last context
                 frame. Its error should be near zero: it checks the replay of the simulator.
oracle_noisy     the simulator's equations and true parameters, with the initial state fitted to
                 the same noisy context the models see. The practical lower bound.

The first two see only noisy poses. The oracles also read the true physical parameters.
"""
from __future__ import annotations

import torch
from torch import Tensor

from ball_world_model.data.states import ObservationNoise, RolloutWindows, StateTrajectories
from ball_world_model.geometry.se3 import so3_exp, so3_log

from .context import context_times, line_fit, polynomial_fit, unwrapped_rotation_vectors


def _fitted_state(
    windows: RolloutWindows, frame_dt: float, acceleration: Tensor | None
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """(p, R, v, omega) at the last context frame from the noisy poses. ``acceleration`` [3]:
    known constant acceleration; None: estimated by a quadratic fit."""
    position = windows.context_position.double()
    rotation = windows.context_rotation.double()
    times = context_times(position.shape[1], frame_dt, position)
    origin = position[:, -1]
    relative = position - origin[:, None]
    if acceleration is None:
        coefficients = polynomial_fit(relative, times, 2)
    else:
        coefficients = polynomial_fit(
            relative - 0.5 * times[None, :, None] ** 2 * acceleration, times, 1)
    line = polynomial_fit(unwrapped_rotation_vectors(rotation), times, 1)
    return (coefficients[:, 0] + origin, so3_exp(line[:, 0]) @ rotation[:, -1],
            coefficients[:, 1], line[:, 1])


def _constant_acceleration_rollout(
    state: tuple[Tensor, Tensor, Tensor, Tensor], acceleration: Tensor, horizon: int,
    frame_dt: float,
) -> tuple[Tensor, Tensor]:
    position, rotation, linear, angular = state
    times = frame_dt * torch.arange(1, horizon + 1, device=position.device,
                                    dtype=position.dtype)[None, :, None]
    positions = position[:, None] + times * linear[:, None] + 0.5 * times**2 * acceleration
    rotations = so3_exp(times * angular[:, None]) @ rotation[:, None]
    return positions.float(), rotations.float()


def constant_twist(windows: RolloutWindows, horizon: int, frame_dt: float):
    state = _fitted_state(windows, frame_dt, None)
    return _constant_acceleration_rollout(
        state, torch.zeros_like(state[0][:1]), horizon, frame_dt)


def gravity_only(windows: RolloutWindows, horizon: int, frame_dt: float, gravity: Tensor):
    state = _fitted_state(windows, frame_dt, gravity)
    return _constant_acceleration_rollout(state, gravity, horizon, frame_dt)


def simulate_free_flight(
    position: Tensor,
    rotation: Tensor,
    linear: Tensor,
    angular: Tensor,
    magnus_coefficient: Tensor,
    rotational_drag: Tensor,
    mass: Tensor,
    radius: Tensor,
    gravity: Tensor,
    frames: int,
    frame_dt: float,
    simulation_dt: float,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """The native simulator's free flight (semi-implicit Euler at ``simulation_dt``), batched.

    State [B, 3] / [B, 3, 3], parameters [B]. Returns position, rotation, velocity and angular
    velocity [B, frames, ...] of the frames after the state, ``frame_dt`` apart.
    """
    substeps = round(frame_dt / simulation_dt)
    magnus = (magnus_coefficient / mass)[:, None]
    spin_decay = (rotational_drag / (0.4 * mass * radius**2))[:, None]
    history: list[tuple[Tensor, ...]] = []
    for _ in range(frames):
        for _ in range(substeps):
            acceleration = gravity + magnus * torch.linalg.cross(angular, linear, dim=-1)
            angular_acceleration = -spin_decay * angular
            linear = linear + simulation_dt * acceleration
            angular = angular + simulation_dt * angular_acceleration
            position = position + simulation_dt * linear
            rotation = so3_exp(simulation_dt * angular) @ rotation
        history.append((position, rotation, linear, angular))
    return tuple(torch.stack(values, dim=1) for values in zip(*history, strict=True))


def _parameters(states: StateTrajectories, index: Tensor) -> tuple[Tensor, ...]:
    return (states.magnus_coefficient[index], states.rotational_drag[index],
            states.mass[index], states.radius[index])


def oracle_clean(states: StateTrajectories, windows: RolloutWindows, horizon: int):
    last = windows.start + windows.context_position.shape[1] - 1
    index = windows.index
    position, rotation, _, _ = simulate_free_flight(
        states.position[index, last], states.rotation[index, last],
        states.linear_velocity[index, last], states.angular_velocity[index, last],
        *_parameters(states, index), states.gravity, horizon,
        states.frame_dt, states.simulation_dt)
    return position.float(), rotation.float()


def fit_initial_state(
    states: StateTrajectories,
    windows: RolloutWindows,
    noise: ObservationNoise,
    iterations: int = 6,
    step: float = 1.0e-6,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Maximum-likelihood state at the FIRST context frame under the true physics: Levenberg-
    Marquardt over (position, rotation, velocity, angular velocity), residuals divided by the
    noise standard deviations, Jacobian by finite differences."""
    observed_position = windows.context_position.double()
    observed_rotation = windows.context_rotation.double()
    batch, context = observed_position.shape[:2]
    frame_dt = states.frame_dt
    fit = line_fit(observed_position, observed_rotation, frame_dt).estimate
    # Start: the straight-line fit moved back to the first frame.
    back = (context - 1) * frame_dt
    base_position = fit.origin + fit.position - back * fit.linear_velocity
    base_rotation = so3_exp(-back * fit.angular_velocity) @ fit.rotation
    parameters = torch.cat((torch.zeros_like(base_position).repeat(1, 2),
                            fit.linear_velocity, fit.angular_velocity), dim=-1)  # [B, 12]
    physics = _parameters(states, windows.index)

    def residuals(values: Tensor, repeats: int) -> Tensor:
        """values [B * repeats, 12] -> [B * repeats, 6 * context]."""
        expand = lambda x: x.repeat_interleave(repeats, dim=0)  # noqa: E731
        position = expand(base_position) + values[:, :3]
        rotation = so3_exp(values[:, 3:6]) @ expand(base_rotation)
        positions, rotations, _, _ = simulate_free_flight(
            position, rotation, values[:, 6:9], values[:, 9:12],
            *(expand(value) for value in physics), states.gravity, context - 1,
            frame_dt, states.simulation_dt)
        positions = torch.cat((position[:, None], positions), dim=1)
        rotations = torch.cat((rotation[:, None], rotations), dim=1)
        position_part = (expand(observed_position) - positions) / noise.position_std_m
        rotation_part = so3_log(
            expand(observed_rotation) @ rotations.transpose(-1, -2)) / noise.rotation_std_rad
        return torch.cat((position_part.flatten(1), rotation_part.flatten(1)), dim=-1)

    damping = torch.full((batch,), 1.0e-3, dtype=torch.float64, device=parameters.device)
    offsets = torch.cat((torch.zeros(1, 12), step * torch.eye(12))).to(parameters)  # [13, 12]
    for _ in range(iterations):
        values = (parameters[:, None] + offsets[None]).reshape(-1, 12)
        output = residuals(values, 13).reshape(batch, 13, -1)
        current = output[:, 0]
        jacobian = ((output[:, 1:] - current[:, None]) / step).transpose(1, 2)  # [B, M, 12]
        normal = jacobian.transpose(1, 2) @ jacobian
        gradient = jacobian.transpose(1, 2) @ current[..., None]
        scaled = damping[:, None, None] * torch.diag_embed(normal.diagonal(dim1=1, dim2=2))
        candidate = parameters - torch.linalg.solve(normal + scaled, gradient)[..., 0]
        better = residuals(candidate, 1).square().sum(-1) < current.square().sum(-1)
        parameters = torch.where(better[:, None], candidate, parameters)
        damping = torch.where(better, damping / 10.0, damping * 10.0)
    return (base_position + parameters[:, :3], so3_exp(parameters[:, 3:6]) @ base_rotation,
            parameters[:, 6:9], parameters[:, 9:12])


def oracle_noisy(
    states: StateTrajectories, windows: RolloutWindows, horizon: int, noise: ObservationNoise
):
    context = windows.context_position.shape[1]
    initial = fit_initial_state(states, windows, noise)
    position, rotation, _, _ = simulate_free_flight(
        *initial, *_parameters(states, windows.index), states.gravity, context - 1 + horizon,
        states.frame_dt, states.simulation_dt)
    return position[:, context - 1:].float(), rotation[:, context - 1:].float()
