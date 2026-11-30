"""What every learned forecasting model sees of the context, and the state encoder for models
that predict from an explicit state (pose and twist).

No model sees absolute position or orientation: positions are taken relative to the last context
frame and rotations through frame-to-frame increments. A straight-line fit over the context
(no force law) gives a first state estimate; the network reads the residuals from that line,
which carry the curvature (gravity, Magnus) and the noise.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from ball_world_model.geometry.se3 import so3_exp, so3_log


def rotation_increments(rotation: Tensor) -> Tensor:
    """[B, T, 3, 3] -> world-frame rotation vectors [B, T-1, 3] with R[k+1] = exp(d[k]) R[k]."""
    return so3_log(rotation[:, 1:] @ rotation[:, :-1].transpose(-1, -2))


def unwrapped_rotation_vectors(rotation: Tensor) -> Tensor:
    """Rotation of every frame relative to the last one, phi [B, T, 3] (rad), accumulated from
    the increments so that it does not wrap at pi. Exact for a fixed rotation axis."""
    increments = rotation_increments(rotation)
    backwards = -increments.flip(1).cumsum(1).flip(1)
    return torch.cat((backwards, torch.zeros_like(increments[:, :1])), dim=1)


def polynomial_fit(values: Tensor, times: Tensor, degree: int) -> Tensor:
    """Least-squares coefficients [B, degree + 1, 3] of values [B, T, 3] over times [T] (s)."""
    design = torch.stack([times**power for power in range(degree + 1)], dim=-1)
    return torch.einsum("pt,btc->bpc", torch.linalg.pinv(design.double()).to(values), values)


@dataclass(frozen=True)
class StateEstimate:
    """State at the last context frame, [B, 3] each (rotation [B, 3, 3]), world frame.

    ``position`` is relative to the last observed position (``origin`` [B, 3])."""
    origin: Tensor
    position: Tensor
    rotation: Tensor
    linear_velocity: Tensor
    angular_velocity: Tensor


@dataclass(frozen=True)
class LineFit:
    estimate: StateEstimate
    position_residual: Tensor  # [B, T, 3] m
    rotation_residual: Tensor  # [B, T, 3] rad


def context_times(context_frames: int, frame_dt: float, like: Tensor) -> Tensor:
    """Times [T] (s) of the context frames; the last one is 0."""
    return (torch.arange(context_frames, dtype=like.dtype, device=like.device)
            - (context_frames - 1)) * frame_dt


def line_fit(position: Tensor, rotation: Tensor, frame_dt: float) -> LineFit:
    """Straight-line fit of noisy context poses: position [B, T, 3], rotation [B, T, 3, 3]."""
    times = context_times(position.shape[1], frame_dt, position)
    origin = position[:, -1]
    relative = position - origin[:, None]
    phi = unwrapped_rotation_vectors(rotation)
    line_position = polynomial_fit(relative, times, 1)
    line_rotation = polynomial_fit(phi, times, 1)
    at = lambda line: line[:, :1] + times[None, :, None] * line[:, 1:]  # noqa: E731
    return LineFit(
        estimate=StateEstimate(
            origin=origin,
            position=line_position[:, 0],
            rotation=so3_exp(line_rotation[:, 0]) @ rotation[:, -1],
            linear_velocity=line_position[:, 1],
            angular_velocity=line_rotation[:, 1],
        ),
        position_residual=relative - at(line_position),
        rotation_residual=phi - at(line_rotation),
    )


@dataclass(frozen=True)
class RolloutScales:
    """Training-set statistics that make network inputs, outputs and losses dimensionless.

    velocity_std, angular_velocity_std                [3] m/s, rad/s
    acceleration_mean, acceleration_std               [3] m/s^2, means over one frame interval
    angular_acceleration_std                          [3] rad/s^2
    displacement_std                                  scalar m: position change from the last
                                                      context frame over the training horizon
    """
    velocity_std: tuple[float, float, float]
    angular_velocity_std: tuple[float, float, float]
    acceleration_mean: tuple[float, float, float]
    acceleration_std: tuple[float, float, float]
    angular_acceleration_std: tuple[float, float, float]
    displacement_std: float


def mlp(inputs: int, hidden: int, outputs: int, layers: int = 3) -> nn.Sequential:
    """``layers`` hidden SiLU layers; the output layer starts near zero."""
    modules: list[nn.Module] = []
    width = inputs
    for _ in range(layers):
        modules += [nn.Linear(width, hidden), nn.SiLU()]
        width = hidden
    output = nn.Linear(width, outputs)
    nn.init.normal_(output.weight, std=1.0e-3)
    nn.init.zeros_(output.bias)
    return nn.Sequential(*modules, output)


# Sizes of the encoder's corrections to the line fit per unit network output.
POSITION_CORRECTION_M = 0.01
ROTATION_CORRECTION_RAD = math.radians(1.0)
VELOCITY_CORRECTION_MPS = 1.0
ANGULAR_VELOCITY_CORRECTION_RADPS = 3.0


class StateEncoder(nn.Module):
    """Noisy context -> state at the last context frame and a physical latent c [B, latent_dim].

    The network corrects the straight-line fit. Dynamics models that share this encoder differ
    only in how they advance the state.
    """

    def __init__(
        self,
        scales: RolloutScales,
        context_frames: int,
        frame_dt: float,
        position_noise_m: float,
        rotation_noise_rad: float,
        hidden: int,
        latent_dim: int,
    ) -> None:
        super().__init__()
        self.frame_dt = frame_dt
        self.position_noise_m = position_noise_m
        self.rotation_noise_rad = rotation_noise_rad
        self.register_buffer("velocity_std", torch.tensor(scales.velocity_std))
        self.register_buffer("angular_velocity_std", torch.tensor(scales.angular_velocity_std))
        self.network = mlp(6 * context_frames + 6, hidden, 12 + latent_dim)

    def forward(self, position: Tensor, rotation: Tensor) -> tuple[StateEstimate, Tensor]:
        fit = line_fit(position, rotation, self.frame_dt)
        features = torch.cat((
            (fit.position_residual / self.position_noise_m).flatten(1),
            (fit.rotation_residual / self.rotation_noise_rad).flatten(1),
            fit.estimate.linear_velocity / self.velocity_std,
            fit.estimate.angular_velocity / self.angular_velocity_std,
        ), dim=-1)
        output = self.network(features)
        d_position, d_rotation, d_velocity, d_angular = output[:, :12].split(3, dim=-1)
        base = fit.estimate
        state = StateEstimate(
            origin=base.origin,
            position=base.position + POSITION_CORRECTION_M * d_position,
            rotation=so3_exp(ROTATION_CORRECTION_RAD * d_rotation) @ base.rotation,
            linear_velocity=base.linear_velocity + VELOCITY_CORRECTION_MPS * d_velocity,
            angular_velocity=base.angular_velocity
            + ANGULAR_VELOCITY_CORRECTION_RADPS * d_angular,
        )
        return state, output[:, 12:]
