"""Gaussian belief over the SE(3) state: prediction, updates, time reversal and fusion."""

from __future__ import annotations

import pytest
import torch

from ball_world_model.geometry.se3 import rollout_world, so3_exp
from ball_world_model.models.belief import (
    STATE_DIM,
    Belief,
    difference,
    fuse,
    initial_belief,
    left_jacobian,
    predict,
    retract,
    rotation_log,
    update_interval_twist,
    update_pose,
)


@pytest.fixture(autouse=True)
def float64():
    """The filter runs in float64; restore the default dtype for the other tests."""
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(previous)


def _belief(batch: int = 2, variance: float = 1.0e-2) -> Belief:
    generator = torch.Generator().manual_seed(0)

    def draw(*shape):
        return torch.randn(*shape, generator=generator)

    return Belief(
        rotation=so3_exp(draw(batch, 3)),
        position=draw(batch, 3),
        angular=10.0 * draw(batch, 3),
        linear=draw(batch, 3),
        angular_acceleration=5.0 * draw(batch, 3),
        linear_acceleration=draw(batch, 3),
        covariance=variance * torch.eye(STATE_DIM).repeat(batch, 1, 1),
    )


def test_prediction_moves_the_mean_like_the_constant_acceleration_rollout():
    belief = _belief()
    dt = torch.full((2,), 0.01)
    moved = predict(belief, dt, torch.zeros(2, 6))
    position, rotation = rollout_world(
        belief.position, belief.rotation, belief.linear, belief.angular,
        belief.linear_acceleration, belief.angular_acceleration, dt[:, None],
    )
    torch.testing.assert_close(moved.position, position[:, 0])
    torch.testing.assert_close(moved.rotation, rotation[:, 0])


def test_backward_prediction_undoes_the_forward_prediction():
    belief = _belief()
    dt = torch.full((2,), 0.01)
    back = predict(predict(belief, dt, torch.zeros(2, 6)), -dt, torch.zeros(2, 6))
    torch.testing.assert_close(
        difference(belief, back), torch.zeros(2, STATE_DIM), atol=1e-6, rtol=0
    )
    torch.testing.assert_close(back.covariance, belief.covariance, atol=1e-6, rtol=0)


def test_linearisation_matches_finite_differences():
    belief = _belief(batch=1)
    dt = torch.full((1,), 0.02)
    moved = predict(belief, dt, torch.zeros(1, 6))
    epsilon = 1.0e-6
    columns = []
    for index in range(STATE_DIM):
        delta = torch.zeros(1, STATE_DIM)
        delta[0, index] = epsilon
        nudged = predict(retract(belief, delta, belief.covariance), dt, torch.zeros(1, 6))
        columns.append(difference(moved, nudged)[0] / epsilon)
    numeric = torch.stack(columns, dim=-1)
    # Covariance of a unit perturbation in one direction propagates as F e e^T F^T.
    unit = Belief(**{**belief.__dict__, "covariance": torch.eye(STATE_DIM)[None]})
    analytic = predict(unit, dt, torch.zeros(1, 6)).covariance[0]
    torch.testing.assert_close(numeric @ numeric.T, analytic, atol=1e-4, rtol=1e-4)


def test_left_jacobian_matches_the_exponential():
    phi = torch.tensor([[0.3, -0.2, 0.5]])
    delta = torch.tensor([[1e-6, -2e-6, 0.5e-6]])
    lhs = rotation_log(so3_exp(phi + delta) @ so3_exp(phi).transpose(-1, -2))
    torch.testing.assert_close(lhs, (left_jacobian(phi) @ delta[..., None]).squeeze(-1),
                               atol=1e-12, rtol=1e-6)


def test_filter_recovers_a_free_flight_from_noiseless_measurements():
    """Pose and interval-twist measurements of a free flight; the belief converges to the truth
    and its covariance shrinks."""
    truth = _belief(batch=1, variance=0.0)
    dt = torch.full((1,), 0.01)
    states = [truth]
    for _ in range(20):
        states.append(predict(states[-1], dt, torch.zeros(1, 6)))
    noise = 1.0e-6 * torch.eye(6)[None]
    estimate = initial_belief(
        states[0].rotation, states[0].position, noise,
        (torch.zeros(3), torch.zeros(3)), (torch.full((3,), 400.0), torch.full((3,), 4.0)),
        (torch.zeros(3), torch.zeros(3)), (torch.full((3,), 1e4), torch.full((3,), 100.0)),
    )
    start = estimate.covariance.diagonal(dim1=-2, dim2=-1).clone()
    for index in range(1, 21):
        angular, linear = states[index - 1].interval_twist(dt)
        estimate = update_interval_twist(estimate, angular, linear, dt, noise)
        estimate = predict(estimate, dt, torch.full((1, 6), 1e-6))
        estimate = update_pose(estimate, states[index].rotation, states[index].position, noise)
    error = difference(states[-1], estimate)[0]
    assert error[:12].abs().max() < 1e-3
    assert error[12:].abs().max() < 1.0
    assert (estimate.covariance.diagonal(dim1=-2, dim2=-1) < start).all()


def test_fusing_two_equal_beliefs_halves_the_covariance_and_takes_the_midpoint():
    first = _belief(batch=1)
    shift = torch.zeros(1, STATE_DIM)
    shift[0, 3] = 0.2
    second = retract(first, shift, first.covariance)
    fused, distance = fuse(first, second)
    torch.testing.assert_close(fused.position, first.position + torch.tensor([[0.1, 0.0, 0.0]]))
    torch.testing.assert_close(fused.covariance, 0.5 * first.covariance)
    torch.testing.assert_close(distance, torch.tensor([0.2**2 / 0.02]))


def test_gradients_are_finite_at_zero_residual():
    belief = _belief(batch=1)
    position = belief.position.clone().requires_grad_(True)
    updated = update_pose(belief, belief.rotation.clone(), position, 1e-4 * torch.eye(6)[None])
    updated.position.sum().backward()
    assert torch.isfinite(position.grad).all()
    rotation = belief.rotation.clone().requires_grad_(True)
    rotation_log(rotation @ belief.rotation.transpose(-1, -2)).sum().backward()
    assert torch.isfinite(rotation.grad).all()
