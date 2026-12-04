"""One rigid-body trajectory fitted together with the body's own points and, optionally, its
inertia: the trajectory fit of ``trajectory_fit`` for a body whose shape is not known.

Unknowns, in this order (the tangent of a ``BodyBelief``):

    state     13   rotation (left perturbation), scale-free position and velocity, angular
                   velocity, log scale, as in ``trajectory_fit.State``
    points    3 K  body-frame points, scale-free: their metric positions are scale * points
    inertia   5    optional: the inertia normalised to trace 3, J = I + S, S symmetric and
                   traceless (the Euler equations do not depend on the inertia's scale)

Two directions are not observable from images and are fixed by convention (a gauge), entered
as strong Gaussian residuals in the first fit: the body frame's orientation (the rotation at the
fitted frame equals the start's) and the points' size (their RMS distance from the origin equals
a given unit, so the scale says how large the body is in that unit). The body frame's origin is
not a gauge: in free flight only the centre of mass moves on a parabola.

The point columns of the Jacobian are analytic; the others are forward differences. Later
updates use an earlier belief as prior, evaluated at its own time (as in ``trajectory_fit``),
and points seen for the first time are started by back-projection at the body's predicted
depth. Units: m, s, rad, px. Run as ``ball_world_model structure-fit-ceiling``.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from ball_world_model.evaluation.trajectory_fit import (
    INITIAL_LOG_SCALE_STD,
    MODEL_CHECK_PX,
    SIGMAS,
    SUB_WINDOW,
    FitSpec,
    State,
    Window,
    errors,
    fit,
    mirror_in_depth,
    model_check,
    propagate,
    rotation_track,
    smallest_symmetry_angle,
    so3_exp,
    so3_log,
    summarise,
)

STATE = 13
INERTIA = 5
GAUGE_STD = 1e-4  # rad, and relative size: the convention is held to this
STEPS = np.array([1e-6] * 6 + [1e-5] * 3 + [1e-6] * 4)  # forward-difference steps of the state
INERTIA_STEP = 1e-5
# Weak prior on the trace-normalised inertia: the triangle inequality of every rigid body bounds
# the eigenvalues of S to [-1, 0.5]; without it a short window lets J become indefinite.
INERTIA_PRIOR_STD = 0.5
LOG = logging.getLogger(__name__)


# --------------------------------------------------------------------------------------
# Body, belief and the model
# --------------------------------------------------------------------------------------


def inertia_matrix(parameters: np.ndarray) -> np.ndarray:
    """[..., 5] -> [..., 3, 3]: I + S with S = [[a, d, e], [d, b, f], [e, f, -a-b]]."""
    a, b, d, e, f = np.moveaxis(parameters, -1, 0)
    traceless = np.stack((np.stack((a, d, e), -1), np.stack((d, b, f), -1),
                          np.stack((e, f, -a - b), -1)), -2)
    return np.eye(3) + traceless


def inertia_parameters(inertia: np.ndarray) -> np.ndarray:
    """[3, 3] (any scale) -> [5], the inverse of ``inertia_matrix``."""
    traceless = 3.0 * inertia / np.trace(inertia) - np.eye(3)
    return traceless[[0, 1, 0, 0, 1], [0, 1, 1, 2, 2]]


@dataclass(frozen=True)
class BodyBelief:
    """Gaussian belief over state, points and inertia at ``offset`` s from the fitted frame.
    ``information`` [D, D] in the tangent order of the module docstring; inertia None when the
    true inertia is used."""

    state: State
    points: np.ndarray  # [K, 3] scale-free, body frame
    inertia: np.ndarray | None  # [5]
    information: np.ndarray
    offset: float = 0.0

    @property
    def seen(self) -> np.ndarray:
        """[K]: points the belief holds any information on."""
        diagonal = np.diag(self.information)[STATE:STATE + 3 * len(self.points)]
        return diagonal.reshape(-1, 3).sum(-1) > 0


@dataclass(frozen=True)
class StructureFit:
    belief: BodyBelief  # the fitted state, points and inertia with their information
    covariance: np.ndarray  # [D, D]
    rms_px: float
    mirror_won: bool
    iterations: int
    weights: np.ndarray  # [T, K] of the fitted frames (1 without a robust loss)


@dataclass(frozen=True)
class PointPrior:
    """What is believed about the body's points before any motion is seen, for the first
    update: a mean [K, 3] (scale-free, in the start's body frame) and a std per point [K]
    (inf: nothing known). ``view``: a 3D estimate of the points seen in one view (as a learned
    lift from an image would give); it starts the points and, holding their depth order,
    decides the mirror ambiguity, so no mirrored start is tried."""

    mean: np.ndarray
    std: np.ndarray
    view: bool


@dataclass(frozen=True)
class Gauge:
    """The convention of a first fit: rotation at the fitted frame held at the start's, RMS
    distance of the ``points`` (mask [K]) from the origin held at ``unit``."""

    points: np.ndarray
    unit: float


def _inertias(window: Window, rows: np.ndarray, unknown_inertia: bool) -> np.ndarray:
    return inertia_matrix(rows[:, -INERTIA:]) if unknown_inertia else window.inertia


def _layout(rows: np.ndarray, count: int) -> np.ndarray:
    return rows[:, STATE:STATE + 3 * count].reshape(len(rows), count, 3)


def _project(window: Window, spec: FitSpec, reference: State, rows: np.ndarray, count: int,
             unknown_inertia: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Image coordinates [P, T, K, 2], camera coordinates [P, T, K, 3] and the matrices
    d(camera coordinates)/d(points) [P, T, 3, 3] for parameter rows [P, D]."""
    frames = slice(spec.first, spec.last + 1)
    offsets = window.time[frames] - window.time[spec.last]
    rotation = so3_exp(rows[:, :3]) @ reference.rotation
    rotations, _ = rotation_track(rotation, rows[:, 6:9],
                                  _inertias(window, rows, unknown_inertia), offsets)
    scale = np.exp(rows[:, 12])
    positions = (scale[:, None, None] * (rows[:, None, 3:6] + rows[:, None, 9:12]
                                         * offsets[:, None])
                 + 0.5 * window.gravity * offsets[:, None] ** 2)
    camera_position, camera_rotation = ((window.camera_position, window.camera_rotation)
                                        if spec.camera == "true" else
                                        (window.estimated_camera_position,
                                         window.estimated_camera_rotation))
    to_camera = np.einsum("tji,ptjk->ptik", camera_rotation[frames], rotations)  # Rc^T R
    to_camera = scale[:, None, None, None] * to_camera
    centre = np.einsum("tji,ptj->pti", camera_rotation[frames],
                       positions - camera_position[frames][None])
    in_camera = np.einsum("ptij,pkj->ptki", to_camera, _layout(rows, count)) + centre[:, :, None]
    return window.project(in_camera), in_camera, to_camera


class _Problem:
    """Weighted residuals of one fit and their Jacobian."""

    def __init__(self, window: Window, spec: FitSpec, reference: State, target: np.ndarray,
                 mask: np.ndarray, sigma: float, count: int, unknown_inertia: bool,
                 prior: BodyBelief | None, gauge: Gauge | None, weights: np.ndarray):
        self.window, self.spec, self.reference = window, spec, reference
        self.target, self.mask, self.sigma, self.count = target, mask, sigma, count
        self.unknown_inertia, self.prior, self.gauge = unknown_inertia, prior, gauge
        self.root_weights = np.sqrt(weights[mask])[:, None]
        self.dimension = STATE + 3 * count + (INERTIA if unknown_inertia else 0)
        if prior is not None:
            values, vectors = np.linalg.eigh(prior.information)
            self.whitening = (vectors * np.sqrt(np.maximum(values, 0.0))).T

    def residuals(self, rows: np.ndarray) -> np.ndarray:
        """[P, M]: image residuals (px, weighted), gauge and prior residuals."""
        image, _, _ = _project(self.window, self.spec, self.reference, rows, self.count,
                               self.unknown_inertia)
        parts = [((image - self.target)[:, self.mask] * self.root_weights).reshape(len(rows), -1)]
        if self.gauge is not None:
            parts.append(self._gauge(rows))
        if self.prior is not None:
            parts.append(self.sigma * self._prior_difference(rows) @ self.whitening.T)
        return np.hstack(parts)

    def _gauge(self, rows: np.ndarray) -> np.ndarray:
        points = _layout(rows, self.count)[:, self.gauge.points]
        size = 0.5 * np.log(np.mean(np.sum(points**2, axis=-1), axis=-1)) - np.log(
            self.gauge.unit)
        return self.sigma / GAUGE_STD * np.hstack((rows[:, :3], size[:, None]))

    def _prior_difference(self, rows: np.ndarray) -> np.ndarray:
        """[P, D]: each row carried to the prior's time by free flight, minus the prior, in the
        prior's tangent."""
        prior = self.prior
        rotation = so3_exp(rows[:, :3]) @ self.reference.rotation
        log_scale = rows[:, 12]
        scale = np.exp(log_scale)[:, None]
        offset = prior.offset
        then_rotation, then_angular = rotation_track(
            rotation, rows[:, 6:9], _inertias(self.window, rows, self.unknown_inertia),
            np.array([offset]))
        velocity = scale * rows[:, 9:12]
        gravity = self.window.gravity
        then_position = scale * rows[:, 3:6] + velocity * offset + 0.5 * gravity * offset**2
        then_velocity = velocity + gravity * offset
        mean = prior.state
        parts = [so3_log(then_rotation[:, 0] @ mean.rotation.T),
                 then_position / scale - mean.scale_free_position,
                 then_angular[:, 0] - mean.angular_velocity,
                 then_velocity / scale - mean.scale_free_velocity,
                 log_scale[:, None] - mean.log_scale,
                 rows[:, STATE:STATE + 3 * self.count] - prior.points.reshape(-1)]
        if self.unknown_inertia:
            parts.append(rows[:, -INERTIA:] - prior.inertia)
        return np.hstack(parts)

    def evaluate(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Residuals [M] and Jacobian [M, D] at x: forward differences for the state and
        inertia columns, analytic for the points."""
        numeric = list(range(STATE)) + (list(range(self.dimension - INERTIA, self.dimension))
                                        if self.unknown_inertia else [])
        steps = np.concatenate((STEPS, [INERTIA_STEP] * (len(numeric) - STATE)))
        rows = np.repeat(x[None], len(numeric) + 1, axis=0)
        rows[np.arange(1, len(numeric) + 1), numeric] += steps
        values = self.residuals(rows)
        residual = values[0]
        jacobian = np.zeros((len(residual), self.dimension))
        jacobian[:, numeric] = ((values[1:] - residual) / steps[:, None]).T

        _, in_camera, to_camera = _project(self.window, self.spec, self.reference, x[None],
                                           self.count, self.unknown_inertia)
        frames, points = np.nonzero(self.mask)
        camera = in_camera[0, frames, points]  # [N, 3]
        depth = camera[:, 2]
        focal = self.window.focal_length_px
        projection = np.zeros((len(frames), 2, 3))
        projection[:, 0, 0] = projection[:, 1, 1] = focal / depth
        projection[:, :, 2] = -focal * camera[:, :2] / depth[:, None] ** 2
        block = self.root_weights[:, :, None] * np.einsum(
            "nij,njk->nik", projection, to_camera[0, frames])  # [N, 2, 3]
        for observation, point in enumerate(points):
            columns = slice(STATE + 3 * point, STATE + 3 * point + 3)
            jacobian[2 * observation:2 * observation + 2, columns] = block[observation]
        row = 2 * len(frames)
        if self.gauge is not None:
            chosen = np.flatnonzero(self.gauge.points)
            values = _layout(x[None], self.count)[0, chosen]
            mean_square = np.mean(np.sum(values**2, axis=-1))
            for index, point in enumerate(chosen):
                jacobian[row + 3, STATE + 3 * point:STATE + 3 * point + 3] = (
                    self.sigma / GAUGE_STD * values[index] / (len(chosen) * mean_square))
            row += 4
        if self.prior is not None:
            point_columns = slice(STATE, STATE + 3 * self.count)
            jacobian[row:, point_columns] = self.sigma * self.whitening[:, point_columns]
        return residual, jacobian


def _minimise(problem: _Problem, x: np.ndarray, active: np.ndarray, iterations: int = 100
              ) -> tuple[np.ndarray, float, int]:
    """Levenberg-Marquardt over the ``active`` columns [D] (bool)."""
    damping = 1e-3
    residual, jacobian = problem.evaluate(x)
    cost = float(residual @ residual)
    used = 0
    while used < iterations and np.isfinite(jacobian).all() and np.isfinite(cost):
        used += 1
        reduced = jacobian[:, active]
        normal, gradient = reduced.T @ reduced, reduced.T @ residual
        improved = False
        for _ in range(12):
            step = np.zeros_like(x)
            step[active] = np.linalg.solve(
                normal + damping * np.diag(np.diag(normal) + 1e-12), -gradient)
            trial = problem.residuals((x + step)[None])[0]
            if np.isfinite(trial).all() and float(trial @ trial) < cost:
                x, damping, improved = x + step, max(damping / 3.0, 1e-9), True
                break
            damping *= 4.0
        if not improved:
            break
        previous = cost
        residual, jacobian = problem.evaluate(x)
        cost = float(residual @ residual)
        if previous - cost < 1e-12 * max(previous, 1e-12):
            break
    return x, cost, used


def _vector(state: State, reference: State, points: np.ndarray, inertia: np.ndarray | None
            ) -> np.ndarray:
    values = [so3_log(state.rotation @ reference.rotation.T), state.scale_free_position,
              state.angular_velocity, state.scale_free_velocity, [state.log_scale],
              points.reshape(-1)]
    if inertia is not None:
        values.append(inertia)
    return np.concatenate(values)


# --------------------------------------------------------------------------------------
# Fits
# --------------------------------------------------------------------------------------


def back_project(window: Window, spec: FitSpec, measured: np.ndarray, detected: np.ndarray,
                 start: State, inertia: np.ndarray, which: np.ndarray) -> np.ndarray:
    """Start values [K, 3] (scale-free, body frame of ``start``) of the points ``which`` [K]:
    each point's first detection in the fitted frames, back-projected to the depth of the
    body's centre predicted by ``start`` in that frame. Other rows are zero."""
    frames = np.arange(spec.first, spec.last + 1)
    offsets = window.time[frames] - window.time[spec.last]
    rotations, _ = rotation_track(start.rotation[None], start.angular_velocity[None], inertia,
                                  offsets)
    positions = (start.position + start.linear_velocity * offsets[:, None]
                 + 0.5 * window.gravity * offsets[:, None] ** 2)
    camera_position, camera_rotation = ((window.camera_position, window.camera_rotation)
                                        if spec.camera == "true" else
                                        (window.estimated_camera_position,
                                         window.estimated_camera_rotation))
    points = np.zeros((detected.shape[1], 3))
    for point in np.flatnonzero(which):
        seen = np.flatnonzero(detected[frames, point])
        if not len(seen):
            continue
        index = seen[0]
        frame = frames[index]
        centre = camera_rotation[frame].T @ (positions[index] - camera_position[frame])
        pixel = measured[frame, point]
        ray = np.array([*(pixel - window.image_size / 2.0) / window.focal_length_px, 1.0])
        anchor = camera_position[frame] + camera_rotation[frame] @ (centre[2] * ray)
        points[point] = rotations[0, index].T @ (anchor - positions[index]) / np.exp(
            start.log_scale)
    return points


def fit_structure(window: Window, spec: FitSpec, measured: np.ndarray, detected: np.ndarray,
                  sigma: float, starts: list[tuple[State, np.ndarray, np.ndarray | None]],
                  prior: BodyBelief | None = None, gauge: Gauge | None = None,
                  robust_px: float | None = None) -> StructureFit | None:
    """Fit state, points and (if the starts carry one) inertia to the frames of ``spec`` from
    each start (state, points [K, 3], inertia [5] or None) and keep the lowest cost. ``prior``:
    the belief from earlier frames; ``gauge``: the convention of a first fit. ``robust_px``:
    Cauchy weights w = 1 / (1 + (r / robust_px)^2) per detection, re-estimated three times.
    None when the frames hold too few detections for the unknowns."""
    frames = slice(spec.first, spec.last + 1)
    mask, target = detected[frames], measured[frames]
    count = detected.shape[1]
    unknown_inertia = starts[0][2] is not None
    observed = mask.any(axis=0)
    known = prior.seen if prior is not None else np.zeros(count, bool)
    active_points = observed | known
    active = np.zeros(STATE + 3 * count + (INERTIA if unknown_inertia else 0), bool)
    active[:STATE] = True
    active[STATE:STATE + 3 * count] = np.repeat(active_points, 3)
    if unknown_inertia:
        active[-INERTIA:] = True
    constraints = 2 * int(mask.sum()) + (4 if gauge else 0) + (
        0 if prior is None else int(np.linalg.matrix_rank(prior.information[np.ix_(active,
                                                                                  active)])))
    if constraints < int(active.sum()) + 4:
        return None
    best = None
    for number, (start, points, inertia) in enumerate(starts):
        x = _vector(start, start, points, inertia)
        rounds = 4 if robust_px else 1
        start_weights = np.ones(mask.shape)
        for _ in range(rounds):
            problem = _Problem(window, spec, start, target, mask, sigma, count, unknown_inertia,
                               prior, gauge, start_weights)
            x, cost, used = _minimise(problem, x, active)
            if robust_px:
                image, _, _ = _project(window, spec, start, x[None], count, unknown_inertia)
                distance = np.linalg.norm(image[0] - target, axis=-1)
                start_weights = np.where(mask, 1.0 / (1.0 + (distance / robust_px) ** 2), 0.0)
        if best is None or cost < best[1]:
            best = (x, cost, start, number, used, start_weights)
    x, cost, start, number, used, weights = best

    # Information in the tangent at the fitted state: re-linearise with the fit as reference.
    log_scale = float(x[12])
    state = State(so3_exp(x[:3]) @ start.rotation, np.exp(log_scale) * x[3:6], x[6:9],
                  np.exp(log_scale) * x[9:12], log_scale)
    points = _layout(x[None], count)[0]
    inertia = x[-INERTIA:] if unknown_inertia else None
    at_fit = _Problem(window, spec, state, target, mask, sigma, count, unknown_inertia, prior,
                      gauge, weights)
    centre = _vector(state, state, points, inertia)
    residual, jacobian = at_fit.evaluate(centre)
    information = np.zeros((len(centre), len(centre)))
    reduced = jacobian[:, active]
    information[np.ix_(active, active)] = reduced.T @ reduced / sigma**2
    covariance = np.zeros_like(information)
    covariance[np.ix_(active, active)] = np.linalg.pinv(information[np.ix_(active, active)])
    image = residual[: 2 * int(mask.sum())]
    rms = float(np.sqrt(np.mean(image**2))) if len(image) else float("nan")
    return StructureFit(BodyBelief(state, points, inertia, information), covariance, rms,
                        mirror_won=number == 1, iterations=used, weights=weights)


def first_prior(dimension: int, unknown_inertia: bool, size: bool) -> np.ndarray:
    """Information [D, D] of what is known before any frame: optionally the weak size prior
    (the first guess's log scale) and, with unknown inertia, the weak inertia prior."""
    information = np.zeros((dimension, dimension))
    if size:
        information[12, 12] = INITIAL_LOG_SCALE_STD**-2
    if unknown_inertia:
        information[-INERTIA:, -INERTIA:] = INERTIA_PRIOR_STD**-2 * np.eye(INERTIA)
    return information


def joint_fit(window: Window, spec: FitSpec, measured: np.ndarray, detected: np.ndarray,
              sigma: float, start: State, unknown_inertia: bool, unit: Callable | None,
              start_points: np.ndarray | None = None, robust_px: float | None = None
              ) -> StructureFit | None:
    """One fit over the frames of ``spec`` from ``start`` and its mirror in depth, the points
    back-projected (or ``start_points``, given in the true body frame and metres: they are
    turned into each start's frame). ``unit(points mask) -> float`` sets the size convention;
    None: the back-projected start points' RMS distance (a body of unknown size)."""
    frames = slice(spec.first, spec.last + 1)
    observed = detected[frames].any(axis=0)
    inertia = np.zeros(INERTIA) if unknown_inertia else None
    candidates = []
    for state in (start, mirror_in_depth(start, window.camera_rotation[spec.last])):
        guess = window.inertia if inertia is None else inertia_matrix(inertia)
        if start_points is None:
            points = back_project(window, spec, measured, detected, state, guess, observed)
        else:
            truth = window.true_rotation[spec.last]
            points = start_points @ (state.rotation.T @ truth).T / np.exp(state.log_scale)
        candidates.append((state, points, inertia))
    prior = None
    if unknown_inertia:
        dimension = STATE + 3 * detected.shape[1] + INERTIA
        prior = BodyBelief(start, candidates[0][1], inertia,
                           first_prior(dimension, True, size=False))
    size = (unit(observed) if unit is not None else
            float(np.sqrt(np.mean(np.sum(candidates[0][1][observed] ** 2, axis=-1)))))
    return fit_structure(window, spec, measured, detected, sigma, candidates, prior=prior,
                         gauge=Gauge(observed, size), robust_px=robust_px)


def recursive_structure_fit(window: Window, ends: list[int], measured: np.ndarray,
                            detected: np.ndarray, sigma: float, start: State,
                            unknown_inertia: bool, unit: Callable, lag: int = SUB_WINDOW,
                            robust_px: float | None = None, first_frames: int = SUB_WINDOW,
                            point_prior: PointPrior | None = None) -> StructureFit | None:
    """Updates at ``ends`` (SUB_WINDOW frames apart), each re-fitting the measurements of the
    last ``lag`` frames (not before the first sub-window) with the belief of the update that
    ended just before them as prior, carried to its own time. ``lag`` = SUB_WINDOW: each frame
    is fitted once (the plain recursive form). A longer lag keeps the raw measurements of recent
    frames, so only older frames are summarised as a Gaussian (the fixed-lag smoother of
    sliding-window odometry); the delay is the same.

    The first update fits ``first_frames`` frames and starts from ``start`` and its mirror in
    depth; ``point_prior`` adds a prior on the points to it. An update with nothing before its
    frames has a weak size prior (the first guess's log scale) and the gauge; later updates
    start from the latest belief carried forward, newly seen points back-projected."""
    earliest = ends[0] + 1 - first_frames
    count = detected.shape[1]
    dimension = STATE + 3 * count + (INERTIA if unknown_inertia else 0)
    size_prior = first_prior(dimension, unknown_inertia, size=True)
    initial_inertia = np.zeros(INERTIA) if unknown_inertia else None
    results: dict[int, StructureFit] = {}
    latest_end = None
    for end in ends:
        spec = FitSpec(earliest if latest_end is None else max(end + 1 - lag, earliest), end)
        observed = detected[spec.first:spec.last + 1].any(axis=0)
        before = spec.first - 1
        if latest_end is None:
            guess = (window.inertia if initial_inertia is None
                     else inertia_matrix(initial_inertia))
            starts = [start]
            if point_prior is None or not point_prior.view:
                starts.append(mirror_in_depth(start, window.camera_rotation[end]))
            candidates = []
            for state in starts:
                points = back_project(window, spec, measured, detected, state, guess, observed)
                if point_prior is not None and point_prior.view:
                    known = np.isfinite(point_prior.std)
                    points[known] = point_prior.mean[known]
                candidates.append((state, points, initial_inertia))
            gauge = Gauge(observed, unit(observed))
        else:
            belief = results[latest_end].belief
            inertia = (window.inertia if belief.inertia is None
                       else inertia_matrix(belief.inertia))
            state = propagate(belief.state, float(window.time[end] - window.time[latest_end]),
                              inertia, window.gravity)
            new = observed & ~belief.seen
            points = belief.points.copy()
            points[new] = back_project(window, spec, measured, detected, state, inertia,
                                       new)[new]
            candidates = [(state, points, belief.inertia)]
            held = observed & belief.seen
            gauge = None if before in results else Gauge(held, float(np.sqrt(np.mean(np.sum(
                points[held] ** 2, axis=-1)))))
        if before in results:
            old = results[before].belief
            prior = BodyBelief(old.state, old.points, old.inertia, old.information,
                               float(window.time[before] - window.time[end]))
        else:
            information = size_prior.copy()
            mean = candidates[0][1].copy()
            if latest_end is None and point_prior is not None:
                for point in np.flatnonzero(np.isfinite(point_prior.std)):
                    block = slice(STATE + 3 * point, STATE + 3 * point + 3)
                    information[block, block] = point_prior.std[point] ** -2 * np.eye(3)
                    mean[point] = point_prior.mean[point]
            prior = BodyBelief(start, mean, candidates[0][2], information)
        result = fit_structure(window, spec, measured, detected, sigma, candidates,
                               prior=prior, gauge=gauge, robust_px=robust_px)
        if result is None:
            return None
        results[end], latest_end = result, end
    return results[latest_end]


# --------------------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------------------


def labelled_alignment(estimated: np.ndarray, true: np.ndarray) -> np.ndarray:
    """Rotation A [3, 3] minimising sum |estimated_k - A true_k|^2 (Kabsch), points [N, 3]."""
    u, _, vt = np.linalg.svd(estimated.T @ true)
    correction = np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))])
    return u @ correction @ vt


def structure_errors(result: StructureFit, window: Window, frame: int,
                     used: np.ndarray | None = None, alignment: np.ndarray | None = None
                     ) -> dict:
    """The errors of ``trajectory_fit.errors`` with the orientation expressed in the true body
    frame through ``alignment`` A (estimated points ~ A true points). Without A: the estimated
    points ``used`` [K] are labelled by the true ones, A is their Kabsch rotation, and the shape
    error is added (RMS distance of the aligned points at the true size, mm)."""
    belief = result.belief
    extra = {}
    if alignment is None:
        estimated, true = belief.points[used], window.points[used]
        alignment = labelled_alignment(estimated, true)
        extra["shape_mm"] = 1e3 * float(np.sqrt(np.mean(np.sum(
            (estimated - true @ alignment.T) ** 2, axis=-1))))
    state = State(belief.state.rotation @ alignment, belief.state.position,
                  belief.state.angular_velocity, belief.state.linear_velocity,
                  belief.state.log_scale)
    record = errors(state, result.covariance[:STATE, :STATE], window, frame) | extra
    return record | {"rms_px": result.rms_px, "mirror_won": result.mirror_won,
                     "iterations": result.iterations}


# --------------------------------------------------------------------------------------
# The experiment per window
# --------------------------------------------------------------------------------------

LAG = 2 * SUB_WINDOW  # frames re-fitted at each update of the fixed-lag form
DECISION = "points_inertia/frames_20/sigma_1.0"
RECURSIVE = "points_inertia/recursive_lag_{lag}/sub_windows_4/sigma_1.0"
RECURSION_FACTOR = 2.0  # the recursive form holds if within this factor of the joint fit


def _attempt(record: dict, window: Window, name: str, function: Callable, *arguments,
             **keywords) -> None:
    """Run one condition and store its errors at the last frame in ``record["fits"]``; a
    numerical failure costs only this condition (kept as missing, its error in
    ``condition_errors``)."""
    last = len(window.time) - 1
    try:
        result = function(*arguments, **keywords)
        if isinstance(result, StructureFit):
            result = structure_errors(result, window, last, result.belief.seen)
        elif result is not None:
            result = errors(result.state, result.covariance, window, last) | {
                "rms_px": result.rms_px, "mirror_won": result.mirror_won,
                "iterations": result.iterations}
        record["fits"][name] = result
    except (np.linalg.LinAlgError, ValueError, FloatingPointError) as error:
        record["fits"][name] = None
        record.setdefault("condition_errors", {})[name] = repr(error)


def _record(window: Window, index: int) -> dict:
    last = len(window.time) - 1
    record = {"index": index, "shape": window.shape, "trajectory_id": window.trajectory_id,
              "rotation_per_frame_rad": float(np.linalg.norm(
                  window.true_angular_velocity[last]) * np.diff(window.time).mean()),
              "half_symmetry_angle_rad": 0.5 * smallest_symmetry_angle(window.symmetries),
              "fits": {}}
    record["model_check_at_truth_px"], record["model_check_px"] = model_check(window)
    return record


def _true_unit(window: Window) -> Callable:
    def unit(which: np.ndarray) -> float:
        """Size convention: the true points' RMS distance from the centre of mass, so that
        scale 1 is the true size (a choice of unit; the scale itself is fitted)."""
        return float(np.sqrt(np.mean(np.sum(window.points[which] ** 2, axis=-1))))
    return unit


def run_window(window: Window, index: int) -> dict:
    """Every condition of the plan for one window (body points unknown)."""
    last = len(window.time) - 1
    started = time.time()
    record = _record(window, index)
    if record["model_check_px"] > MODEL_CHECK_PX:
        return record | {"seconds": time.time() - started}
    unit = _true_unit(window)
    attempt = partial(_attempt, record, window)
    start = window.first_guess(last)
    spec = FitSpec(0, last)
    ends = list(range(SUB_WINDOW - 1, last + 1, SUB_WINDOW))
    for sigma in SIGMAS:
        measured, detected = window.measure(sigma, index)
        data = (measured, detected, sigma)
        attempt(f"points_inertia/frames_20/sigma_{sigma}", joint_fit, window, spec, *data,
                start, True, unit)
        if sigma != 1.0:
            continue
        for frames in (5, 10, 15):
            attempt(f"points_inertia/frames_{frames}/sigma_1.0", joint_fit, window,
                    FitSpec(last + 1 - frames, last), *data, start, True, unit)
        attempt("points_from_truth/frames_20/sigma_1.0", joint_fit, window, spec, *data, start,
                True, unit, start_points=window.points)
        for lag in (SUB_WINDOW, LAG):
            attempt(f"points_inertia/recursive_lag_{lag}/sub_windows_{len(ends)}/sigma_1.0",
                    recursive_structure_fit, window, ends, *data, window.first_guess(ends[0]),
                    True, unit, lag)
        attempt("known/frames_20/sigma_1.0", fit, window, spec, *data,
                [start, mirror_in_depth(start, window.camera_rotation[last])])
    record["seconds"] = time.time() - started
    return record


def _run_indexed(item: tuple[int, Window]) -> dict:
    index, window = item
    try:
        return run_window(window, index)
    except Exception as error:  # one failing window must not stop the experiment
        return {"index": index, "shape": window.shape, "trajectory_id": window.trajectory_id,
                "error": repr(error)}


# --------------------------------------------------------------------------------------
# How good must a prior on the body's points be for the recursion to hold?
# --------------------------------------------------------------------------------------

VIEW_PRIOR_MM = (2.0, 5.0, 10.0, 20.0)
LONG_STARTS = (10, 15)  # frames of a first update fitted before recursing


def view_prior(window: Window, start: State, frame: int, seen: np.ndarray, std_m: float,
               seed: int) -> PointPrior:
    """The points ``seen`` [K] in ``frame`` with their true 3D layout as seen from the camera,
    placed in the start's body frame and perturbed by independent noise ``std_m`` (m, per
    coordinate): a stand-in for a learned single-view lift of that accuracy. The layout seen
    from the camera fixes the orientation relative to the camera, as a single view does."""
    alignment = start.rotation.T @ window.true_rotation[frame]
    noise = np.random.default_rng(seed).normal(0.0, std_m, window.points.shape)
    return PointPrior(window.points @ alignment.T + noise,
                      np.where(seen, std_m, np.inf), view=True)


def compact_prior(window: Window, seen: np.ndarray, unit: float) -> PointPrior:
    """A prior that holds for any body: its points lie within about its size of its centre.
    Mean the centre, std unit / sqrt(3) per coordinate, so the expected squared distance is
    unit^2: no information beyond the size convention itself."""
    return PointPrior(np.zeros(window.points.shape),
                      np.where(seen, unit / np.sqrt(3.0), np.inf), view=False)


PRIOR_REFERENCE = "points_inertia/frames_20/sigma_1.0"


def run_prior_window(window: Window, index: int) -> dict:
    """The recursion (four 5-frame updates) with priors on the points of the first update, and
    with longer first updates, against the joint fit over all frames (body unknown, σ = 1)."""
    last = len(window.time) - 1
    started = time.time()
    record = _record(window, index)
    if record["model_check_px"] > MODEL_CHECK_PX:
        return record | {"seconds": time.time() - started}
    unit = _true_unit(window)
    attempt = partial(_attempt, record, window)
    sigma = 1.0
    measured, detected = window.measure(sigma, index)
    data = (measured, detected, sigma)
    attempt(PRIOR_REFERENCE, joint_fit, window, FitSpec(0, last), *data,
            window.first_guess(last), True, unit)
    ends = list(range(SUB_WINDOW - 1, last + 1, SUB_WINDOW))
    start = window.first_guess(ends[0])
    seen = detected[ends[0]]
    for std_mm in VIEW_PRIOR_MM:
        prior = view_prior(window, start, ends[0], seen, 1e-3 * std_mm, index)
        attempt(f"view_prior_{std_mm:g}mm/recursive_lag_5/sub_windows_4/sigma_1.0",
                recursive_structure_fit, window, ends, *data, start, True, unit,
                point_prior=prior)
    first = detected[ends[0] + 1 - SUB_WINDOW:ends[0] + 1].any(axis=0)
    attempt("compact_prior/recursive_lag_5/sub_windows_4/sigma_1.0", recursive_structure_fit,
            window, ends, *data, start, True, unit,
            point_prior=compact_prior(window, first, unit(first)))
    for frames in LONG_STARTS:
        long_ends = [frames - 1, *range(frames - 1 + SUB_WINDOW, last + 1, SUB_WINDOW)]
        attempt(f"long_start_{frames}/recursive_lag_5/sigma_1.0", recursive_structure_fit,
                window, long_ends, *data, window.first_guess(long_ends[0]), True, unit,
                first_frames=frames)
    record["seconds"] = time.time() - started
    return record


def _run_prior_indexed(item: tuple[int, Window]) -> dict:
    index, window = item
    try:
        return run_prior_window(window, index)
    except Exception as error:  # one failing window must not stop the experiment
        return {"index": index, "shape": window.shape, "trajectory_id": window.trajectory_id,
                "error": repr(error)}


def run_prior_test(windows_path: Path, output: Path, workers: int = 16) -> dict:
    """The point-prior test on every window of ``windows.npz``; resumable; writes
    results.jsonl and summary.json, with whether each recursive condition stays within
    RECURSION_FACTOR of the joint fit (training shapes, medians)."""
    output.mkdir(parents=True, exist_ok=True)
    with np.load(windows_path, allow_pickle=True) as stored:
        windows = list(stored["windows"])
        baselines = stored["baselines"].item()
    results = run_resumable(windows, _run_prior_indexed, output / "results.jsonl", workers)
    summary = summarise(results, baselines, main=PRIOR_REFERENCE)
    joint = summary["conditions"].get(PRIOR_REFERENCE, {}).get("training_shapes", {})
    summary["recursion"] = {}
    for name, groups in summary["conditions"].items():
        recursive = groups.get("training_shapes", {})
        if name == PRIOR_REFERENCE or not all(
                key in recursive and key in joint for key in ("orientation_deg", "spin_radps")):
            continue
        ratios = {key: recursive[key]["median"] / joint[key]["median"]
                  for key in ("orientation_deg", "spin_radps")}
        summary["recursion"][name] = ratios | {
            "factor": RECURSION_FACTOR, "missing": recursive["missing"],
            "holds": all(value <= RECURSION_FACTOR for value in ratios.values())}
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_resumable(items: list, worker: Callable, results_path: Path, workers: int) -> list[dict]:
    """Run ``worker((index, item))`` for every item whose index is not yet in the JSON-lines
    file ``results_path``; append each record as it finishes; return all records."""
    done = set()
    if results_path.is_file():
        done = {json.loads(line)["index"] for line in results_path.read_text().splitlines()
                if line.strip()}
    todo = [(index, item) for index, item in enumerate(items) if index not in done]
    LOG.info("%d items, %d done, %d to run with %d workers", len(items), len(done), len(todo),
             workers)
    with Pool(workers) as pool, results_path.open("a", encoding="utf-8") as handle:
        for number, record in enumerate(pool.imap_unordered(worker, todo), start=1):
            handle.write(json.dumps(record) + "\n")
            handle.flush()
            LOG.info("item %d (%s) done, %d/%d%s", record["index"], record.get("shape"), number,
                     len(todo), f": ERROR {record['error']}" if "error" in record else "")
    return [json.loads(line) for line in results_path.read_text().splitlines() if line.strip()]


def run_structure_ceiling(windows_path: Path, output: Path, workers: int = 16) -> dict:
    """Fit every window of ``windows.npz`` (written by ``trajectory-fit-ceiling``) with the
    body points unknown; resumable; writes results.jsonl and summary.json."""
    output.mkdir(parents=True, exist_ok=True)
    with np.load(windows_path, allow_pickle=True) as stored:
        windows = list(stored["windows"])
        baselines = stored["baselines"].item()
    results = run_resumable(windows, _run_indexed, output / "results.jsonl", workers)
    summary = summarise(results, baselines, main=DECISION)
    joint = summary["conditions"].get(DECISION, {}).get("training_shapes", {})
    summary["recursion"] = {}
    for lag in (SUB_WINDOW, LAG):
        recursive = summary["conditions"].get(RECURSIVE.format(lag=lag), {}).get(
            "training_shapes", {})
        if all(key in recursive and key in joint for key in ("orientation_deg", "spin_radps")):
            ratios = {key: recursive[key]["median"] / joint[key]["median"]
                      for key in ("orientation_deg", "spin_radps")}
            summary["recursion"][f"lag_{lag}"] = ratios | {
                "factor": RECURSION_FACTOR,
                "holds": all(value <= RECURSION_FACTOR for value in ratios.values())}
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
