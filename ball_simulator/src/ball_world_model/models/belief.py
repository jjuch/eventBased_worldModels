"""Gaussian belief over a rigid body's second-order SE(3) state, and its Bayesian updates.

The state of one body, in the anchor frame and relative to the static scene:

    rotation R [3, 3], position p [3], angular velocity w [3], linear velocity v [3],
    angular acceleration alpha [3], linear acceleration a [3].

Its uncertainty is a Gaussian over an 18-dimensional error in the tangent space, ordered

    [d_theta, d_p, d_w, d_v, d_alpha, d_a],   with R = exp(d_theta) R_hat (error on the left,
                                              in the anchor frame, like w),

and covariance P [18, 18]. The estimate is a Kalman filter on this manifold (an error-state
Kalman filter): prediction moves the mean with the exact constant-acceleration SE(3) step and the
covariance with its linearisation; an update corrects the mean by the gain times the residual
and injects the correction through exp on the rotation.

Nothing here is learned. The networks of the recursive observer provide the measurements, their
noise and the process noise; this module combines them by Bayes' rule. Time steps may be
negative: the same filter then runs backwards in time, with the forward-time twist convention.

All computations are float64: covariances span many orders of magnitude.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from ball_world_model.geometry.se3 import skew, so3_exp

STATE_DIM = 18
ROTATION, POSITION, ANGULAR, LINEAR, ANGULAR_ACCELERATION, LINEAR_ACCELERATION = (
    slice(0, 3), slice(3, 6), slice(6, 9), slice(9, 12), slice(12, 15), slice(15, 18)
)


@dataclass(frozen=True)
class Belief:
    """Mean and covariance of one body's state; leading dimension B (batch)."""

    rotation: Tensor
    position: Tensor
    angular: Tensor
    linear: Tensor
    angular_acceleration: Tensor
    linear_acceleration: Tensor
    covariance: Tensor

    def interval_twist(self, dt: Tensor) -> tuple[Tensor, Tensor]:
        """Mean (angular, linear) velocity over the next interval dt [B] (constant acceleration),
        the quantity two frames reveal."""
        half = 0.5 * dt[:, None]
        return (
            self.angular + half * self.angular_acceleration,
            self.linear + half * self.linear_acceleration,
        )


def rotation_log(rotation: Tensor) -> Tensor:
    """Rotation vector of R [..., 3, 3] with finite gradients at zero angle (atan2 form)."""
    vee = torch.stack(
        (
            rotation[..., 2, 1] - rotation[..., 1, 2],
            rotation[..., 0, 2] - rotation[..., 2, 0],
            rotation[..., 1, 0] - rotation[..., 0, 1],
        ),
        dim=-1,
    )
    cosine = 0.5 * (rotation.diagonal(dim1=-2, dim2=-1).sum(-1) - 1.0)
    sine = 0.5 * torch.sqrt(vee.square().sum(-1) + 1.0e-30)
    angle = torch.atan2(sine, cosine)
    return (angle / (2.0 * sine))[..., None] * vee


def left_jacobian(rotation_vector: Tensor) -> Tensor:
    """Left Jacobian of SO(3) [..., 3, 3]: exp(phi + d) = exp(J_l(phi) d) exp(phi) to first
    order."""
    angle2 = rotation_vector.square().sum(-1)[..., None, None]
    angle = torch.sqrt(angle2 + 1.0e-30)
    small = angle2 < 1.0e-8
    first = torch.where(
        small, 0.5 - angle2 / 24.0, (1.0 - torch.cos(angle)) / angle2.clamp_min(1e-30)
    )
    second = torch.where(
        small,
        1.0 / 6.0 - angle2 / 120.0,
        (angle - torch.sin(angle)) / (angle2 * angle).clamp_min(1e-30),
    )
    cross = skew(rotation_vector)
    eye = torch.eye(3, dtype=rotation_vector.dtype, device=rotation_vector.device)
    return eye + first * cross + second * (cross @ cross)


def initial_belief(
    rotation: Tensor,
    position: Tensor,
    pose_covariance: Tensor,
    twist_mean: tuple[Tensor, Tensor],
    twist_variance: tuple[Tensor, Tensor],
    acceleration_mean: tuple[Tensor, Tensor],
    acceleration_variance: tuple[Tensor, Tensor],
) -> Belief:
    """Belief from one pose measurement (covariance [B, 6, 6], rotation then position) and a
    prior on the motion: (angular, linear) means [3] and variances [3] each, e.g. training-set
    statistics."""
    batch = len(position)
    covariance = position.new_zeros(batch, STATE_DIM, STATE_DIM)
    covariance[:, :6, :6] = pose_covariance
    for block, variance in zip(
        (ANGULAR, LINEAR, ANGULAR_ACCELERATION, LINEAR_ACCELERATION),
        (*twist_variance, *acceleration_variance),
        strict=True,
    ):
        covariance[:, block, block] = torch.diag_embed(variance.expand(batch, 3))
    return Belief(
        rotation=rotation,
        position=position,
        angular=twist_mean[0].expand(batch, 3).clone(),
        linear=twist_mean[1].expand(batch, 3).clone(),
        angular_acceleration=acceleration_mean[0].expand(batch, 3).clone(),
        linear_acceleration=acceleration_mean[1].expand(batch, 3).clone(),
        covariance=covariance,
    )


def predict(belief: Belief, dt: Tensor, process_noise: Tensor) -> Belief:
    """Move the belief by dt [B] s (negative: backwards in time).

    Mean: R' = exp(dt w_bar) R with w_bar = w + dt alpha / 2, p' = p + dt v + dt^2 a / 2,
    w' = w + dt alpha, v' = v + dt a; accelerations unchanged. Covariance: F P F^T + Q, where the
    accelerations perform a random walk: Q adds |dt| * process_noise [B, 6] (angular, linear
    acceleration variances per second) to their blocks.
    """
    step = dt[:, None]
    rotation_step = step * (belief.angular + 0.5 * step * belief.angular_acceleration)
    exponential = so3_exp(rotation_step)
    jacobian = left_jacobian(rotation_step)
    batch = len(dt)
    eye3 = torch.eye(3, dtype=dt.dtype, device=dt.device).expand(batch, 3, 3)
    transition = torch.eye(STATE_DIM, dtype=dt.dtype, device=dt.device).repeat(batch, 1, 1)
    transition[:, ROTATION, ROTATION] = exponential
    transition[:, ROTATION, ANGULAR] = step[..., None] * jacobian
    transition[:, ROTATION, ANGULAR_ACCELERATION] = 0.5 * step[..., None] ** 2 * jacobian
    transition[:, POSITION, LINEAR] = step[..., None] * eye3
    transition[:, POSITION, LINEAR_ACCELERATION] = 0.5 * step[..., None] ** 2 * eye3
    transition[:, ANGULAR, ANGULAR_ACCELERATION] = step[..., None] * eye3
    transition[:, LINEAR, LINEAR_ACCELERATION] = step[..., None] * eye3
    covariance = transition @ belief.covariance @ transition.transpose(-1, -2)
    noise = torch.diag_embed(dt.abs()[:, None] * process_noise)
    covariance = covariance.clone()
    covariance[:, 12:, 12:] = covariance[:, 12:, 12:] + noise
    return Belief(
        rotation=exponential @ belief.rotation,
        position=(
            belief.position + step * belief.linear + 0.5 * step**2 * belief.linear_acceleration
        ),
        angular=belief.angular + step * belief.angular_acceleration,
        linear=belief.linear + step * belief.linear_acceleration,
        angular_acceleration=belief.angular_acceleration,
        linear_acceleration=belief.linear_acceleration,
        covariance=symmetric(covariance),
    )


def symmetric(matrix: Tensor) -> Tensor:
    return 0.5 * (matrix + matrix.transpose(-1, -2))


def _correct(belief: Belief, residual: Tensor, observation: Tensor, noise: Tensor) -> Belief:
    """Kalman update with residual [B, m], observation matrix H [B, m, 18], noise [B, m, m];
    Joseph form for the covariance, correction injected on the manifold."""
    covariance = belief.covariance
    innovation = observation @ covariance @ observation.transpose(-1, -2) + noise
    gain = torch.linalg.solve(innovation, observation @ covariance).transpose(-1, -2)
    correction = (gain @ residual[..., None]).squeeze(-1)
    eye = torch.eye(STATE_DIM, dtype=covariance.dtype, device=covariance.device)
    keep = eye - gain @ observation
    covariance = keep @ covariance @ keep.transpose(-1, -2) + gain @ noise @ gain.transpose(-1, -2)
    return retract(belief, correction, symmetric(covariance))


def retract(belief: Belief, correction: Tensor, covariance: Tensor) -> Belief:
    """Mean moved by a tangent correction [B, 18]."""
    return Belief(
        rotation=so3_exp(correction[:, ROTATION]) @ belief.rotation,
        position=belief.position + correction[:, POSITION],
        angular=belief.angular + correction[:, ANGULAR],
        linear=belief.linear + correction[:, LINEAR],
        angular_acceleration=belief.angular_acceleration + correction[:, ANGULAR_ACCELERATION],
        linear_acceleration=belief.linear_acceleration + correction[:, LINEAR_ACCELERATION],
        covariance=covariance,
    )


def update_pose(belief: Belief, rotation: Tensor, position: Tensor, noise: Tensor) -> Belief:
    """Correct with a measured pose (rotation [B, 3, 3], position [B, 3]) whose error has
    covariance noise [B, 6, 6] (rotation then position, anchor frame)."""
    residual = torch.cat(
        (rotation_log(rotation @ belief.rotation.transpose(-1, -2)), position - belief.position),
        dim=-1,
    )
    observation = belief.covariance.new_zeros(len(position), 6, STATE_DIM)
    observation[:, :, :6] = torch.eye(6, dtype=position.dtype, device=position.device)
    return _correct(belief, residual, observation, noise)


def update_interval_twist(
    belief: Belief, angular: Tensor, linear: Tensor, dt: Tensor, noise: Tensor
) -> Belief:
    """Correct with the measured mean twist over the next interval dt [B] (negative: the
    previous one, backwards in time); angular, linear [B, 3], noise [B, 6, 6]."""
    predicted_angular, predicted_linear = belief.interval_twist(dt)
    residual = torch.cat((angular - predicted_angular, linear - predicted_linear), dim=-1)
    batch = len(dt)
    eye3 = torch.eye(3, dtype=dt.dtype, device=dt.device).expand(batch, 3, 3)
    half = 0.5 * dt[:, None, None]
    observation = belief.covariance.new_zeros(batch, 6, STATE_DIM)
    observation[:, :3, ANGULAR] = eye3
    observation[:, :3, ANGULAR_ACCELERATION] = half * eye3
    observation[:, 3:, LINEAR] = eye3
    observation[:, 3:, LINEAR_ACCELERATION] = half * eye3
    return _correct(belief, residual, observation, noise)


def difference(first: Belief, second: Belief) -> Tensor:
    """Tangent difference second - first [B, 18] (rotation on the left, anchor frame)."""
    return torch.cat(
        (
            rotation_log(second.rotation @ first.rotation.transpose(-1, -2)),
            second.position - first.position,
            second.angular - first.angular,
            second.linear - first.linear,
            second.angular_acceleration - first.angular_acceleration,
            second.linear_acceleration - first.linear_acceleration,
        ),
        dim=-1,
    )


def fuse(forward: Belief, backward: Belief) -> tuple[Belief, Tensor]:
    """Combine two independent beliefs about the same instant (a forward filter that has seen
    the past and a backward prediction that has seen the future): the smoothed belief and the
    squared Mahalanobis distance between them [B], chi-squared with 18 degrees of freedom when
    both are consistent. A large value means a model failure (e.g. a contact) or a belief that is
    too confident."""
    gap = difference(forward, backward)
    total = forward.covariance + backward.covariance
    distance = (gap[:, None, :] @ torch.linalg.solve(total, gap[..., None])).reshape(-1)
    # P = P_f (P_f + P_b)^-1 P_b; mean = forward + P_f (P_f + P_b)^-1 gap.
    weight = torch.linalg.solve(total, forward.covariance).transpose(-1, -2)
    covariance = symmetric(weight @ backward.covariance)
    correction = (weight @ gap[..., None]).squeeze(-1)
    return retract(forward, correction, covariance), distance
