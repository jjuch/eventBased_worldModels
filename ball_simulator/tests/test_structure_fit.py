"""Fitting a rigid-body trajectory together with the body's unknown points and inertia: the
analytic point Jacobian, recovery without noise (joint, and recursive with a prior on the
points), and the inertia parametrisation."""

from __future__ import annotations

import numpy as np
from test_trajectory_fit import _window

from ball_world_model.evaluation.structure_fit import (
    STATE,
    SUB_WINDOW,
    BodyBelief,
    Gauge,
    _Problem,
    _vector,
    back_project,
    inertia_matrix,
    inertia_parameters,
    joint_fit,
    labelled_alignment,
    recursive_structure_fit,
    structure_errors,
    view_prior,
)
from ball_world_model.evaluation.trajectory_fit import FitSpec


def _unit(window):
    return lambda which: float(np.sqrt(np.mean(np.sum(window.points[which] ** 2, axis=-1))))


def test_inertia_parameters_round_trip_and_ignore_scale():
    inertia = np.array([[2.0, 0.1, -0.2], [0.1, 3.0, 0.05], [-0.2, 0.05, 4.0]])
    recovered = inertia_matrix(inertia_parameters(5.0 * inertia))
    np.testing.assert_allclose(recovered, 3.0 * inertia / np.trace(inertia), atol=1e-12)


def test_point_jacobian_matches_finite_differences():
    window = _window()
    last = len(window.time) - 1
    spec = FitSpec(0, last)
    measured, detected = window.measure(1.0, 0)
    start = window.first_guess(last)
    points = back_project(window, spec, measured, detected, start, window.inertia,
                          detected.any(axis=0))
    inertia = np.array([0.1, -0.05, 0.02, 0.01, -0.03])
    x = _vector(start, start, points, inertia)
    information = np.diag(np.linspace(0.5, 2.0, len(x)))
    problem = _Problem(window, spec, start, measured, detected, 1.0, len(points), True,
                       BodyBelief(start, points + 0.01, inertia, information, -0.03),
                       Gauge(detected.any(axis=0), 0.05), np.ones(detected.shape))
    _, jacobian = problem.evaluate(x)
    columns = slice(STATE, STATE + 3 * len(points))
    numeric = np.zeros((jacobian.shape[0], 3 * len(points)))
    for column in range(3 * len(points)):
        step = np.zeros(len(x))
        step[STATE + column] = 1e-6
        numeric[:, column] = (problem.residuals((x + step)[None])[0]
                              - problem.residuals((x - step)[None])[0]) / 2e-6
    np.testing.assert_allclose(jacobian[:, columns], numeric, atol=1e-4 * np.abs(numeric).max())


def test_joint_fit_recovers_state_shape_and_inertia_without_noise():
    window = _window()
    last = len(window.time) - 1
    measured, detected = window.measure(0.0, 0)
    result = joint_fit(window, FitSpec(0, last), measured, detected, 1e-3,
                       window.first_guess(last), True, _unit(window))
    scored = structure_errors(result, window, last, result.belief.seen)
    assert scored["orientation_deg"] < 0.05
    assert scored["spin_radps"] < 0.05
    assert scored["position_mm"] < 1.0
    assert scored["shape_mm"] < 0.5
    # The fit's body frame is a convention (the start's); turn the true inertia into it.
    seen = result.belief.seen
    alignment = labelled_alignment(result.belief.points[seen], window.points[seen])
    expected = alignment @ window.inertia @ alignment.T
    np.testing.assert_allclose(inertia_matrix(result.belief.inertia),
                               3.0 * expected / np.trace(expected), atol=0.01)


def test_recursion_with_a_view_prior_recovers_the_body_without_noise():
    window = _window()
    last = len(window.time) - 1
    measured, detected = window.measure(0.0, 0)
    ends = list(range(SUB_WINDOW - 1, last + 1, SUB_WINDOW))
    start = window.first_guess(ends[0])
    prior = view_prior(window, start, ends[0], detected[ends[0]], 1e-3, 0)
    result = recursive_structure_fit(window, ends, measured, detected, 1e-3, start, True,
                                     _unit(window), point_prior=prior)
    scored = structure_errors(result, window, ends[-1], result.belief.seen)
    assert scored["orientation_deg"] < 0.5
    assert scored["spin_radps"] < 0.5


def test_a_long_first_update_fits_all_its_frames():
    # The last SUB_WINDOW frames alone hold no detections: only a first update that really fits
    # its first_frames frames has data to fit.
    window = _window()
    measured, detected = window.measure(0.0, 0)
    first_frames = 3 * SUB_WINDOW
    end = first_frames - 1
    detected[end + 1 - SUB_WINDOW:end + 1] = False
    result = recursive_structure_fit(window, [end], measured, detected, 1e-3,
                                     window.first_guess(end), True, _unit(window),
                                     first_frames=first_frames)
    assert result is not None
    scored = structure_errors(result, window, end, result.belief.seen)
    assert scored["orientation_deg"] < 0.5
