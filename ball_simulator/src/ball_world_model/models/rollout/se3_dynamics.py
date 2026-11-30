"""SE(3) dynamics model: learned accelerations, advanced with the exact SE(3) step.

    state encoder -> (p, R, v, omega) at the last context frame, physical latent c
    for every frame interval:
        (a, alpha) = f(v, omega, c)          means over the interval, world frame
        (p, R, v, omega) <- propagate_world(..., a, alpha)

No force law is written in. The dynamics do not read position or orientation: in free flight
neither changes the motion of a sphere.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn

from ball_world_model.geometry.se3 import propagate_world

from .context import RolloutScales, StateEncoder, StateEstimate, mlp


class SE3Dynamics(nn.Module):
    """hold_acceleration: evaluate f once, at the first state, and keep it (the ablation that
    shows whether a state-dependent acceleration is what helps)."""

    def __init__(
        self,
        encoder: StateEncoder,
        scales: RolloutScales,
        hidden: int,
        latent_dim: int,
        hold_acceleration: bool = False,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.hold_acceleration = hold_acceleration
        for name in ("velocity_std", "angular_velocity_std", "acceleration_mean",
                     "acceleration_std", "angular_acceleration_std"):
            self.register_buffer(name, torch.tensor(getattr(scales, name)))
        self.acceleration_network = mlp(6 + latent_dim, hidden, 6)

    def acceleration(
        self, linear_velocity: Tensor, angular_velocity: Tensor, latent: Tensor
    ) -> tuple[Tensor, Tensor]:
        """(a [m/s^2], alpha [rad/s^2]), each [B, 3]."""
        raw = self.acceleration_network(torch.cat((
            linear_velocity / self.velocity_std,
            angular_velocity / self.angular_velocity_std,
            latent,
        ), dim=-1))
        return (self.acceleration_mean + self.acceleration_std * raw[:, :3],
                self.angular_acceleration_std * raw[:, 3:])

    def rollout(
        self, state: StateEstimate, latent: Tensor, horizon: int
    ) -> tuple[Tensor, Tensor]:
        """Positions [B, horizon, 3] (m, world) and rotations [B, horizon, 3, 3] of the frames
        after the state."""
        dt = torch.full_like(state.position[:, 0], self.encoder.frame_dt)
        position, rotation = state.position, state.rotation
        linear, angular = state.linear_velocity, state.angular_velocity
        positions, rotations = [], []
        acceleration = None
        for _ in range(horizon):
            if acceleration is None or not self.hold_acceleration:
                acceleration = self.acceleration(linear, angular, latent)
            position, rotation, linear, angular = propagate_world(
                position, rotation, linear, angular, dt, *acceleration)
            positions.append(position)
            rotations.append(rotation)
        return (torch.stack(positions, dim=1) + state.origin[:, None],
                torch.stack(rotations, dim=1))

    def forward(
        self, context_position: Tensor, context_rotation: Tensor, horizon: int
    ) -> tuple[Tensor, Tensor]:
        state, latent = self.encoder(context_position, context_rotation)
        return self.rollout(state, latent, horizon)
