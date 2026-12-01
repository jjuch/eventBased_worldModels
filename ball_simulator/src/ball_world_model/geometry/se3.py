"""Small, explicit SE(3) geometry layer.

Conventions
-----------
* ``R`` maps body vectors to world vectors.
* ``p`` is the world position of the body-frame origin.
* ``v = p_dot`` and ``omega`` are expressed in the world frame.
* ``a = v_dot`` and ``alpha = omega_dot`` are expressed in the world frame.

The affine carrier is X_k = p + R b_k. Its derivatives couple translation and rotation; they are kept as geometry utilities for the contact stage.
"""
from __future__ import annotations

from dataclasses import dataclass
import torch
from torch import Tensor

_EPS = 1.0e-7

def skew(vector: Tensor) -> Tensor:
    """Return the cross-product matrix for vectors shaped ``[..., 3]``."""
    x, y, z = vector.unbind(-1)
    zero = torch.zeros_like(x)
    return torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), dim=-1).reshape(
        *vector.shape[:-1], 3, 3
    )


def so3_exp(rotation_vector: Tensor) -> Tensor:
    """Stable exponential map from axis-angle vectors to rotation matrices."""
    theta2 = (rotation_vector * rotation_vector).sum(-1, keepdim=True)
    theta = torch.sqrt(theta2.clamp_min(_EPS * _EPS))
    K = skew(rotation_vector)

    eye = torch.eye(3, dtype=rotation_vector.dtype, device=rotation_vector.device)
    eye = eye.expand(*rotation_vector.shape[:-1], 3, 3)

    small = theta2 < 1.0e-8
    sinc = torch.where(small, 1.0 - theta2 / 6.0 + theta2 * theta2 / 120., torch.sin(theta) / theta)
    one_minus_cos = torch.where(
        small,
        0.5 - theta2 / 24.0 + theta2 * theta2 / 720.0,
        (1.0 - torch.cos(theta)) / theta2.clamp_min(_EPS * _EPS),
    )
    return eye + sinc.unsqueeze(-1) * K + one_minus_cos.unsqueeze(-1) * (K @ K)


def so3_log(rotation:Tensor) -> Tensor:
    """Logarithm map for ordinary training/evaluation errors."""
    trace = rotation.diagonal(dim1=-2, dim2=-1).sum(-1)
    cosine = ((trace - 1.0) * 0.5).clamp(-1.0 + 1.0e-7, 1.0 - 1.0e-7)
    theta = torch.acos(cosine)
    vee = torch.stack(
        (rotation[..., 2, 1] - rotation[..., 1, 2],
         rotation[..., 0, 2] - rotation[..., 2, 0],
         rotation[..., 1, 0] - rotation[..., 0, 1]), dim=-1,
    )
    scale = theta / (2.0 * torch.sin(theta).clamp_min(_EPS))
    small = theta.abs() < 1.0e-4
    return torch.where(small.unsqueeze(-1), 0.5 * vee, scale.unsqueeze(-1) * vee)


def rotation_6d_to_matrix(value: Tensor) -> Tensor:
    """Continuous 6D rotation representation of Zhou et al."""
    first, second = value[..., :3], value[..., 3:]
    b1 = torch.nn.functional.normalize(first, dim=-1, eps=1.0e-6)
    b2 = torch.nn.functional.normalize(second - (b1 * second).sum(-1, keepdim=True) * b1, dim=-1, eps=1.0e-6)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack((b1, b2, b3), dim=-1)


def matrix_to_rotation_6d(rotation: Tensor) -> Tensor:
    return torch.cat((rotation[..., :, 0], rotation[..., :, 1]), dim=-1)


def compose(p1: Tensor, r1: Tensor, p2: Tensor, r2: Tensor) -> tuple[Tensor, Tensor]:
    """Compose ``(p1, r1) * (p2, r2)``."""
    return p1 + torch.einsum("...ij,...j->...i", r1, p2), r1 @ r2


def inverse(position: Tensor, rotation: Tensor) -> tuple[Tensor, Tensor]:
    r_inv = rotation.transpose(-1, -2)
    return -torch.einsum("...ij,...j->...i", r_inv, position), r_inv


def transform_points(position: Tensor, rotation: Tensor, points: Tensor) -> Tensor:
    return position.unsqueeze(-2) + torch.einsum("...ij,kj->...ki", rotation, points)


def carrier_state(position: Tensor, rotation: Tensor, templates: Tensor) -> Tensor:
    return transform_points(position, rotation, templates)


def carrier_velocity(rotation: Tensor, linear: Tensor, angular: Tensor, templates: Tensor) -> Tensor:
    offsets = torch.einsum("...ij,kj->...ki", rotation, templates)
    omega = angular.unsqueeze(-2).expand_as(offsets)
    return linear.unsqueeze(-2) + torch.cross(omega, offsets, dim=-1)


def carrier_acceleration(
    rotation: Tensor,
    angular: Tensor,
    linear_acceleration: Tensor,
    angular_acceleration: Tensor,
    templates: Tensor,
) -> Tensor:
    offsets = torch.einsum("...ij,kj->...ki", rotation, templates)
    omega = angular.unsqueeze(-2).expand_as(offsets)
    alpha = angular_acceleration.unsqueeze(-2).expand_as(offsets)
    tangential = torch.cross(alpha, offsets, dim=-1)
    centripetal = torch.cross(omega, torch.cross(omega, offsets, dim=-1), dim=-1)
    return linear_acceleration.unsqueeze(-2) + tangential + centripetal

def propagate_world(
    position: Tensor,
    rotation: Tensor,
    linear: Tensor,
    angular: Tensor,
    dt: Tensor,
    linear_acceleration: Tensor | None = None,
    angular_acceleration: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Second-order world-frame propagation.

    The angular update assumes constant world angular acceleration over one short interval. For sufficiently fast sampling frequencies this is a transparent and stable approximation.
    """
    while dt.ndim < position.ndim:
        dt = dt.unsqueeze(-1)
    a = torch.zeros_like(linear) if linear_acceleration is None else linear_acceleration
    alpha = torch.zeros_like(angular) if angular_acceleration is None else angular_acceleration
    next_position = position + dt * linear + 0.5 * dt.square() * a
    next_linear = linear + dt * a
    rotation_increment = so3_exp(dt * angular + 0.5 * dt.square() * alpha)
    next_rotation = rotation_increment @ rotation
    next_angular = angular + dt * alpha
    return next_position, next_rotation, next_linear, next_angular


def rollout_world(
    position: Tensor,
    rotation: Tensor,
    linear: Tensor,
    angular: Tensor,
    linear_acceleration: Tensor,
    angular_acceleration: Tensor,
    horizons: Tensor,
) -> tuple[Tensor, Tensor]:
    """
    Propagate a state [B, ...] to every horizon [B, F] (s after the state's time).
    
    Steps between consecutive horizons with ``propagate_world``, keeping the acceleration constant. Returns positions [B, F, 3] and rotations [B, F, 3, 3].
    """
    positions, rotations = [], []
    elapsed = torch.zeros_like(horizons[:, 0])
    for step in range(horizons.shape[1]):
        dt = horizons[:, step] - elapsed
        position, rotation, linear, angular = propagate_world(
            position, rotation, linear, angular, dt, linear_acceleration, angular_acceleration,
        )
        positions.append(position)
        rotations.append(rotation)
        elapsed = horizons[:, step]
    return torch.stack(positions, dim=1), torch.stack(rotations, dim=1)


def torque_free_angular_acceleration(
    rotation: Tensor, angular: Tensor, inertia_body: Tensor
) -> Tensor:
    """Euler's equations without torque, world frame: I_w omega_dot = -omega x (I_w omega), with
    I_w = R I_body R^T. rotation [B, 3, 3], angular [B, 3] rad/s, inertia_body [B, 3, 3] (any
    scale: the mass cancels) -> [B, 3] rad/s^2. Zero for isotropic inertia."""
    world = rotation @ inertia_body @ rotation.transpose(-1, -2)
    momentum = torch.einsum("bij,bj->bi", world, angular)
    return torch.linalg.solve(world, -torch.linalg.cross(angular, momentum, dim=-1))


def rollout_torque_free(
    position: Tensor,
    rotation: Tensor,
    linear: Tensor,
    angular: Tensor,
    linear_acceleration: Tensor,
    inertia_body: Tensor,
    horizons: Tensor,
    substeps: int = 10,
) -> tuple[Tensor, Tensor]:
    """Free flight of a rigid body to every horizon [B, F] (s after the state's time).

    Translation: constant linear acceleration (gravity, in closed form). Rotation: torque-free
    Euler equations with the body's inertia, integrated with the explicit midpoint rule in
    ``substeps`` steps per horizon interval, so a body that is not inertially symmetric
    precesses. Returns positions [B, F, 3] and rotations [B, F, 3, 3].
    """
    rotations = []
    elapsed = torch.zeros_like(horizons[:, 0])
    for step in range(horizons.shape[1]):
        dt = ((horizons[:, step] - elapsed) / substeps)[:, None]
        for _ in range(substeps):
            half = 0.5 * dt * angular
            middle_rotation = so3_exp(half) @ rotation
            middle_angular = angular + 0.5 * dt * torque_free_angular_acceleration(
                rotation, angular, inertia_body)
            rotation_vector_step = dt * middle_angular
            rotation = so3_exp(rotation_vector_step) @ rotation
            angular = angular + dt * torque_free_angular_acceleration(
                middle_rotation, middle_angular, inertia_body)
        rotations.append(rotation)
        elapsed = horizons[:, step]
    time = horizons[..., None]
    positions = (position[:, None] + time * linear[:, None]
                 + 0.5 * time.square() * linear_acceleration[:, None])
    return positions, torch.stack(rotations, dim=1)


def rotation_angle(first: Tensor, second: Tensor) -> Tensor:
    """Geodesic angle in rad between two rotation matrices (for metrics)."""
    return torch.linalg.vector_norm(so3_log(first.transpose(-1, -2) @ second), dim=-1)


def chordal_angle_squared(first: Tensor, second: Tensor) -> Tensor:
    """Smooth squared-angle surrogate ||R1 - R2||_F^2 / 2 = 4 sin^2(theta/2) ~ theta^2.

    Used in losses instead of the geodesic angle because acos has an unbounded gradient at zero error.
    """
    return 0.5 * (first - second).square().sum(dim=(-2, -1))