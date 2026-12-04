"""Ceiling of fitting one rigid-body trajectory to body-fixed points seen in the context frames.

Body-fixed points (corners) of a simulated window are projected with the true poses, made
partly invisible and noisy, and one trajectory is fitted to all of them by Levenberg-Marquardt:

    state at the last fitted frame   orientation R, position p, angular velocity w (anchor frame,
                                     relative to the static scene), linear velocity v, and
                                     optionally log scale
    translation                      ballistic: p + v tau + a tau^2 / 2, a = gravity of known
                                     magnitude along a given direction, or three free numbers
    rotation                         torque-free Euler equations with the body's inertia
    projection                       pinhole camera, per-frame camera poses (anchor frame)

The fitted state's errors against the simulator are the accuracy a learned point detector with
this solver could reach at that image noise. Short sub-windows can also be fitted in turn, each
with the belief left by the previous ones as prior (the recursive form of the same estimate), or
alone and then fused by their covariances (which fails when one sub-window cannot fix the scale).
Fits and beliefs use scale-free position and velocity (see ``State``).

Run as ``ball_world_model trajectory-fit-ceiling``; ``run_ceiling`` collects the windows with a
trained observer (its estimates are the first guess), fits them in parallel and summarises.
Units: m, s, rad, px. Rotations map body vectors to the anchor frame.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import time
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

GRAVITY = 9.81  # m/s^2, magnitude of free-fall acceleration (the same for every body)
SUBSTEPS = 8  # integration steps per frame interval for the Euler equations
SIGMAS = (0.5, 1.0, 2.0, 4.0)  # px
SUB_WINDOW = 5  # frames per sub-window
DROPOUT = 0.2  # share of visible points not detected
WRONG_MINIMUM_DEG = 15.0
MODEL_CHECK_PX = 0.05  # largest noise-free fit residual for a window's fits to count
INITIAL_LOG_SCALE_STD = 0.5  # weak size prior that starts the recursive fit (factor 1.65)
LOG = logging.getLogger(__name__)


# --------------------------------------------------------------------------------------
# Geometry and motion
# --------------------------------------------------------------------------------------


def so3_exp(rotation_vectors: np.ndarray) -> np.ndarray:
    """[..., 3] rad -> [..., 3, 3] (Rodrigues' formula, series near zero)."""
    angle = np.linalg.norm(rotation_vectors, axis=-1)[..., None, None]
    x, y, z = np.moveaxis(rotation_vectors, -1, 0)
    zero = np.zeros_like(x)
    skew = np.stack((np.stack((zero, -z, y), -1), np.stack((z, zero, -x), -1),
                     np.stack((-y, x, zero), -1)), -2)
    small = angle < 1e-6
    safe = np.where(small, 1.0, angle)
    first = np.where(small, 1.0 - angle**2 / 6.0, np.sin(safe) / safe)
    second = np.where(small, 0.5 - angle**2 / 24.0, (1.0 - np.cos(safe)) / safe**2)
    return np.eye(3) + first * skew + second * (skew @ skew)


def so3_log(rotations: np.ndarray) -> np.ndarray:
    """[..., 3, 3] -> [..., 3] rad."""
    flat = rotations.reshape(-1, 3, 3)
    return Rotation.from_matrix(flat).as_rotvec().reshape(*rotations.shape[:-2], 3)


def rotation_track(
    rotation: np.ndarray, angular_velocity: np.ndarray, inertia: np.ndarray, offsets: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Torque-free rotation from a state at offset 0 to every time offset (s, any sign).

    rotation [P, 3, 3], angular_velocity [P, 3] (anchor frame), inertia [3, 3] or one per row
    [P, 3, 3] (body frame, any scale), offsets [T]. Returns rotations [P, T, 3, 3] and angular
    velocities [P, T, 3] (anchor frame). Body-frame Euler equations J dw/dt = (J w) x w,
    integrated with RK4 on w and the rotation advanced with the half-step angular velocity.
    """
    rotations = np.empty((len(rotation), len(offsets), 3, 3))
    velocities = np.empty((len(rotation), len(offsets), 3))
    eigenvalues = np.linalg.eigvalsh(inertia)
    if np.all(eigenvalues.max(-1) - eigenvalues.min(-1) < 1e-9 * eigenvalues.max(-1)):
        # Isotropic inertia: the angular velocity is constant, the rotation an exponential.
        rotations[:] = so3_exp(offsets[None, :, None] * angular_velocity[:, None]) @ rotation[
            :, None]
        velocities[:] = angular_velocity[:, None]
        return rotations, velocities
    inertia = np.broadcast_to(inertia, (len(rotation), 3, 3))
    inverse = np.linalg.inv(inertia)

    def rate(body: np.ndarray) -> np.ndarray:
        momentum = (inertia @ body[..., None])[..., 0]
        return (inverse @ _cross(momentum, body)[..., None])[..., 0]

    order = np.argsort(np.abs(offsets), kind="stable")
    for sign in (1.0, -1.0):
        current_rotation = rotation.copy()
        body = np.einsum("pji,pj->pi", rotation, angular_velocity)
        reached = 0.0
        for index in order:
            offset = offsets[index]
            if offset * sign < 0 or (offset == 0 and sign < 0):
                continue
            span = offset - reached
            steps = max(1, int(np.ceil(abs(span) / 0.01 * SUBSTEPS)))
            h = span / steps
            for _ in range(steps):
                k1 = rate(body)
                k2 = rate(body + 0.5 * h * k1)
                half = body + 0.25 * h * (k1 + k2)  # angular velocity half a step on
                k3 = rate(body + 0.5 * h * k2)
                k4 = rate(body + h * k3)
                current_rotation = current_rotation @ so3_exp(h * half)
                body = body + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
            reached = offset
            rotations[:, index] = current_rotation
            velocities[:, index] = np.einsum("pij,pj->pi", current_rotation, body)
    return rotations, velocities


def _cross(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Cross product of [..., 3] arrays (faster than np.cross for small arrays)."""
    return np.stack((first[..., 1] * second[..., 2] - first[..., 2] * second[..., 1],
                     first[..., 2] * second[..., 0] - first[..., 0] * second[..., 2],
                     first[..., 0] * second[..., 1] - first[..., 1] * second[..., 0]), axis=-1)


@dataclass(frozen=True)
class State:
    """Rigid-body state at one time (anchor frame); scale multiplies the body's points.

    Fits, covariances and beliefs use scale-free coordinates: position and linear velocity
    divided by the scale. Images alone fix these, and only a ruler (gravity, a known size or the
    camera's own motion) fixes the scale. Along the size-depth ambiguity only the log scale then
    changes, so a Gaussian belief stays valid far from its linearisation point (the reason for
    inverse-depth coordinates in monocular SLAM).
    """

    rotation: np.ndarray  # [3, 3]
    position: np.ndarray  # [3] m
    angular_velocity: np.ndarray  # [3] rad/s
    linear_velocity: np.ndarray  # [3] m/s
    log_scale: float = 0.0

    @property
    def scale_free_position(self) -> np.ndarray:
        return self.position * np.exp(-self.log_scale)

    @property
    def scale_free_velocity(self) -> np.ndarray:
        return self.linear_velocity * np.exp(-self.log_scale)

    def tangent_difference(self, reference: State) -> np.ndarray:
        """[13]: rotation error (left, rad), scale-free position, angular velocity, scale-free
        linear velocity and log scale, each minus the reference's."""
        return np.concatenate((
            so3_log(self.rotation @ reference.rotation.T),
            self.scale_free_position - reference.scale_free_position,
            self.angular_velocity - reference.angular_velocity,
            self.scale_free_velocity - reference.scale_free_velocity,
            [self.log_scale - reference.log_scale],
        ))

    def plus(self, tangent: np.ndarray) -> State:
        log_scale = self.log_scale + float(tangent[12])
        scale = np.exp(log_scale)
        return State(
            so3_exp(tangent[:3]) @ self.rotation,
            scale * (self.scale_free_position + tangent[3:6]),
            self.angular_velocity + tangent[6:9],
            scale * (self.scale_free_velocity + tangent[9:12]), log_scale,
        )

    def position_covariance(self, covariance: np.ndarray) -> np.ndarray:
        """[3, 3] m^2: the position block of a tangent covariance [13, 13], in metres."""
        jacobian = np.zeros((3, 13))
        jacobian[:, 3:6] = np.exp(self.log_scale) * np.eye(3)
        jacobian[:, 12] = self.position
        return jacobian @ covariance @ jacobian.T


def propagate(state: State, offset: float, inertia: np.ndarray, gravity: np.ndarray) -> State:
    """The state ``offset`` seconds later (free flight under ``gravity`` [3])."""
    rotations, velocities = rotation_track(
        state.rotation[None], state.angular_velocity[None], inertia, np.array([offset]))
    return State(
        rotations[0, 0],
        state.position + state.linear_velocity * offset + 0.5 * gravity * offset**2,
        velocities[0, 0], state.linear_velocity + gravity * offset, state.log_scale,
    )


def mirror_in_depth(state: State, camera_rotation: np.ndarray) -> State:
    """Orientation and spin reflected in depth about the camera's image plane: the
    interpretation a near-orthographic image cannot tell from the original. With the reflection
    M (camera z negated, expressed in the anchor frame), R -> M R M and w -> -M w."""
    reflection = camera_rotation @ np.diag([1.0, 1.0, -1.0]) @ camera_rotation.T
    return State(reflection @ state.rotation @ reflection, state.position,
                 -reflection @ state.angular_velocity, state.linear_velocity, state.log_scale)


def point_faces(vertices: np.ndarray) -> list[np.ndarray]:
    """Outward normals [F_i, 3] of the hull faces each vertex lies on (convex polyhedron)."""
    hull = ConvexHull(vertices)
    distance = np.abs(vertices @ hull.equations[:, :3].T + hull.equations[:, 3])
    return [np.unique(hull.equations[row < 1e-9, :3].round(9), axis=0) for row in distance]


# --------------------------------------------------------------------------------------
# One window
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Window:
    """Truth, first guess and body of one window; per-frame arrays have T frames.

    points [K, 3] (body frame, true size), normals[k] [F_k, 3]: faces point k lies on.
    camera_*: true and estimated camera poses relative to the anchor. gravity_direction: the
    true one (anchor frame), estimated_gravity_direction: the batch observer's. first_*: the batch
    observer's per-frame poses and twists (interval twists at index k - 1 end at frame k).
    """

    shape: str
    trajectory_id: str
    time: np.ndarray
    true_position: np.ndarray
    true_rotation: np.ndarray
    true_angular_velocity: np.ndarray
    true_linear_velocity: np.ndarray
    camera_position: np.ndarray
    camera_rotation: np.ndarray
    estimated_camera_position: np.ndarray
    estimated_camera_rotation: np.ndarray
    gravity_direction: np.ndarray
    estimated_gravity_direction: np.ndarray
    first_position: np.ndarray
    first_rotation: np.ndarray
    first_angular_velocity: np.ndarray
    first_linear_velocity: np.ndarray
    first_log_scale: float
    points: np.ndarray
    normals: list[np.ndarray]
    inertia: np.ndarray
    symmetries: np.ndarray
    focal_length_px: float
    image_size: int

    @property
    def gravity(self) -> np.ndarray:
        return GRAVITY * self.gravity_direction

    def true_state(self, frame: int) -> State:
        return State(self.true_rotation[frame], self.true_position[frame],
                     self.true_angular_velocity[frame], self.true_linear_velocity[frame])

    def first_guess(self, frame: int) -> State:
        """The batch observer's state at a frame, its orientation turned to the symmetric pose
        nearest the truth (points are labelled to match, which orientation scoring modulo
        symmetry makes no advantage)."""
        candidates = self.first_rotation[frame] @ self.symmetries
        cosine = np.einsum("ij,gij->g", self.true_rotation[frame], candidates)
        return State(candidates[np.argmax(cosine)], self.first_position[frame],
                     self.first_angular_velocity[frame], self.first_linear_velocity[frame],
                     self.first_log_scale)

    def in_camera(self, positions: np.ndarray, camera: str = "true") -> np.ndarray:
        """Anchor-frame points [..., T, K, 3] -> camera axes of each frame."""
        position, rotation = ((self.camera_position, self.camera_rotation) if camera == "true"
                              else (self.estimated_camera_position,
                                    self.estimated_camera_rotation))
        return np.einsum("tji,...tkj->...tki", rotation, positions - position[:, None])

    def project(self, in_camera: np.ndarray) -> np.ndarray:
        return self.image_size / 2.0 + self.focal_length_px * in_camera[..., :2] / in_camera[
            ..., 2:3]

    def measure(self, sigma: float, index: int) -> tuple[np.ndarray, np.ndarray]:
        """Image coordinates [T, K, 2] of the true points with noise sigma (px), and which were
        detected [T, K]: facing the camera and not dropped. The dropout depends only on the
        window, the noise only on the window and sigma."""
        world = np.einsum("tij,kj->tki", self.true_rotation, self.points) + self.true_position[
            :, None]
        in_camera = self.in_camera(world)
        normals_camera = [np.einsum("tji,tjk,fk->tfi", self.camera_rotation,
                                    self.true_rotation, normal) for normal in self.normals]
        facing = _facing(normals_camera, in_camera)
        dropped = np.random.default_rng(index).random(facing.shape) < DROPOUT
        noise = np.random.default_rng((index, int(sigma * 1000))).normal(
            0.0, sigma, (*facing.shape, 2))
        return self.project(in_camera) + noise, facing & ~dropped


def _facing(normals_camera: list[np.ndarray], in_camera: np.ndarray) -> np.ndarray:
    """[T, K]: point k lies on at least one face whose outward normal points at the camera
    (normal . position < 0, camera at the origin). normals_camera[k] [T, F_k, 3]."""
    columns = []
    for point, normals in enumerate(normals_camera):
        dot = np.einsum("tfi,ti->tf", normals, in_camera[:, point])
        columns.append((dot < 0).any(axis=-1))
    return np.stack(columns, axis=1)


@dataclass(frozen=True)
class FitSpec:
    """Frames first..last (inclusive) fitted; the state is estimated at ``last``."""

    first: int
    last: int
    scale: bool = True  # fit log scale (else the true size)
    acceleration: str = "gravity"  # or "free"
    camera: str = "true"  # or "estimated"


@dataclass(frozen=True)
class Fit:
    state: State
    covariance: np.ndarray  # [13, 13] in State.tangent_difference order (unfitted: zero)
    information: np.ndarray  # [13, 13] inverse of the covariance (unfitted: zero)
    rms_px: float
    mirror_won: bool
    iterations: int


@dataclass(frozen=True)
class Belief:
    """A Gaussian belief over the state at ``offset`` seconds from the fitted frame (<= 0 for
    earlier frames): its mean and its information matrix [13, 13] in the mean's tangent."""

    state: State
    information: np.ndarray
    offset: float = 0.0


def _parameter_count(spec: FitSpec) -> int:
    return 12 + int(spec.scale) + (3 if spec.acceleration == "free" else 0)


def _model(window: Window, spec: FitSpec, reference: State, parameters: np.ndarray
           ) -> np.ndarray:
    """Image coordinates [P, T, K, 2] of the body points for parameter rows [P, D]
    (rotation perturbation on the left of the reference, then scale-free p, w, scale-free v,
    [log scale], [a]). The acceleration is in m/s^2: it is what breaks the scale ambiguity."""
    frames = slice(spec.first, spec.last + 1)
    offsets = window.time[frames] - window.time[spec.last]
    rotation = so3_exp(parameters[:, :3]) @ reference.rotation
    rotations, _ = rotation_track(rotation, parameters[:, 6:9], window.inertia, offsets)
    acceleration = (np.broadcast_to(window.gravity, (len(parameters), 3))
                    if spec.acceleration == "gravity" else parameters[:, -3:])
    scale = np.exp(parameters[:, 12]) if spec.scale else np.ones(len(parameters))
    positions = (scale[:, None, None] * (parameters[:, None, 3:6]
                                         + parameters[:, None, 9:12] * offsets[:, None])
                 + 0.5 * acceleration[:, None] * offsets[:, None] ** 2)
    world = (scale[:, None, None, None] * np.einsum("ptij,kj->ptki", rotations, window.points)
             + positions[:, :, None])
    position, rotation_c = ((window.camera_position, window.camera_rotation)
                            if spec.camera == "true" else
                            (window.estimated_camera_position, window.estimated_camera_rotation))
    in_camera = np.einsum("tji,ptkj->ptki", rotation_c[frames],
                          world - position[frames][None, :, None])
    return window.project(in_camera)


def _parameters(state: State, reference: State, spec: FitSpec, window: Window) -> np.ndarray:
    values = [so3_log(state.rotation @ reference.rotation.T), state.scale_free_position,
              state.angular_velocity, state.scale_free_velocity]
    if spec.scale:
        values.append([state.log_scale])
    if spec.acceleration == "free":
        values.append(window.gravity)
    return np.concatenate(values)


STEP = {"rotation": 1e-6, "position": 1e-6, "angular": 1e-5, "linear": 1e-6, "scale": 1e-6,
        "acceleration": 1e-5}


def _steps(spec: FitSpec) -> np.ndarray:
    steps = [STEP["rotation"]] * 3 + [STEP["position"]] * 3 + [STEP["angular"]] * 3 + [
        STEP["linear"]] * 3
    if spec.scale:
        steps.append(STEP["scale"])
    if spec.acceleration == "free":
        steps += [STEP["acceleration"]] * 3
    return np.asarray(steps)


def levenberg_marquardt(residuals, start: np.ndarray, steps: np.ndarray, iterations: int = 60
                        ) -> tuple[np.ndarray, float, np.ndarray, int]:
    """Minimise |r(x)|^2 for a batched residual function r([P, D]) -> [P, M] (forward-difference
    Jacobian). Returns x, the cost, the Jacobian [M, D] at x, and the iterations used."""
    x = start.copy()
    damping = 1e-3
    used = 0
    while used < iterations:
        used += 1
        rows = np.vstack((x, x + np.diag(steps)))
        values = residuals(rows)
        residual, jacobian = values[0], ((values[1:] - values[0]) / steps[:, None]).T
        cost = float(residual @ residual)
        normal, gradient = jacobian.T @ jacobian, jacobian.T @ residual
        improved = False
        for _ in range(12):
            step = np.linalg.solve(
                normal + damping * np.diag(np.diag(normal) + 1e-12), -gradient)
            trial = residuals((x + step)[None])[0]
            if float(trial @ trial) < cost:
                x, damping, improved = x + step, max(damping / 3.0, 1e-9), True
                new_cost = float(trial @ trial)
                break
            damping *= 4.0
        if not improved or cost - new_cost < 1e-12 * max(cost, 1e-12):
            break
    rows = np.vstack((x, x + np.diag(steps)))
    values = residuals(rows)
    jacobian = ((values[1:] - values[0]) / steps[:, None]).T
    return x, float(values[0] @ values[0]), jacobian, used


def _prior_residuals(rows: np.ndarray, reference: State, spec: FitSpec, prior: Belief,
                     sigma: float, window: Window) -> np.ndarray:
    """sigma * W (x(prior time) - prior) [P, 13], W^T W the prior's information, so that it adds
    to the image residuals (px, noise sigma) as a Gaussian prior. Each candidate state is carried
    to the prior's time by free flight at every iterate, so the dynamics stay exact and only the
    earlier belief is approximated as Gaussian (in its own tangent)."""
    if spec.acceleration != "gravity":
        raise ValueError("a prior needs the gravity motion model")
    rotations = so3_exp(rows[:, :3]) @ reference.rotation
    log_scale = rows[:, 12] if spec.scale else np.zeros(len(rows))
    scale = np.exp(log_scale)[:, None]
    offset = prior.offset
    then_rotations, then_angular = rotation_track(rotations, rows[:, 6:9], window.inertia,
                                                  np.array([offset]))
    velocity = scale * rows[:, 9:12]
    then_position = scale * rows[:, 3:6] + velocity * offset + 0.5 * window.gravity * offset**2
    then_velocity = velocity + window.gravity * offset
    mean = prior.state
    difference = np.concatenate((
        so3_log(then_rotations[:, 0] @ mean.rotation.T),
        then_position / scale - mean.scale_free_position,
        then_angular[:, 0] - mean.angular_velocity,
        then_velocity / scale - mean.scale_free_velocity,
        log_scale[:, None] - mean.log_scale,
    ), axis=1)
    values, vectors = np.linalg.eigh(prior.information)
    whitening = (vectors * np.sqrt(np.maximum(values, 0.0))).T  # W, rows: eigen-directions
    return sigma * difference @ whitening.T


def fit(window: Window, spec: FitSpec, measured: np.ndarray, detected: np.ndarray, sigma: float,
        starts: list[State], prior: Belief | None = None) -> Fit | None:
    """Fit the trajectory from each start and keep the lowest cost; None with too few points.
    ``prior``: a Gaussian belief from earlier frames; it enters as extra residuals, so the fit
    is the belief's update by these frames."""
    frames = slice(spec.first, spec.last + 1)
    mask, target = detected[frames], measured[frames]
    count = _parameter_count(spec)
    if prior is None and 2 * int(mask.sum()) < count + 4:
        return None
    best = None
    for number, start in enumerate(starts):
        def residuals(rows: np.ndarray, reference: State = start) -> np.ndarray:
            image = (_model(window, spec, reference, rows) - target)[:, mask].reshape(len(rows), -1)
            if prior is None:
                return image
            return np.hstack((image, _prior_residuals(rows, reference, spec, prior, sigma,
                                                      window)))

        x, cost, _, used = levenberg_marquardt(
            residuals, _parameters(start, start, spec, window), _steps(spec))
        if best is None or cost < best[1]:
            best = (x, cost, start, number, used)
    x, cost, start, number, used = best
    log_scale = float(x[12]) if spec.scale else 0.0
    state = State(so3_exp(x[:3]) @ start.rotation, np.exp(log_scale) * x[3:6], x[6:9],
                  np.exp(log_scale) * x[9:12], log_scale)

    # Covariance in the tangent at the fitted state: re-linearise with the fit as reference.
    def at_fit(rows: np.ndarray) -> np.ndarray:
        image = (_model(window, spec, state, rows) - target)[:, mask].reshape(len(rows), -1)
        if prior is None:
            return image
        return np.hstack((image, _prior_residuals(rows, state, spec, prior, sigma, window)))

    centre = _parameters(state, state, spec, window)
    if spec.acceleration == "free":
        centre[-3:] = x[-3:]
    rows = np.vstack((centre, centre + np.diag(_steps(spec))))
    values = at_fit(rows)
    jacobian = ((values[1:] - values[0]) / _steps(spec)[:, None]).T
    covariance_fitted = sigma**2 * np.linalg.pinv(jacobian.T @ jacobian)
    covariance = np.zeros((13, 13))
    kept = list(range(12)) + ([12] if spec.scale else [])
    covariance[np.ix_(kept, kept)] = covariance_fitted[: len(kept), : len(kept)]
    information = np.zeros((13, 13))
    information[np.ix_(kept, kept)] = np.linalg.pinv(covariance[np.ix_(kept, kept)])
    image_residuals = at_fit(centre[None])[0][: 2 * int(mask.sum())]
    rms = float(np.sqrt(np.mean(image_residuals**2)))
    return Fit(state, covariance, information, rms, mirror_won=number == 1, iterations=used)


def initial_belief(window: Window, frame: int) -> Belief:
    """The belief a recursive fit starts from: only a weak size prior, the observer's decoded
    size within a factor exp(INITIAL_LOG_SCALE_STD). Without it a few frames leave the scale
    unbounded: far and large fits the image as well as near and small when gravity's bend is
    within the noise."""
    information = np.zeros((13, 13))
    information[12, 12] = INITIAL_LOG_SCALE_STD**-2
    return Belief(window.first_guess(frame), information)


def sequential_fit(window: Window, ends: list[int], measured: np.ndarray, detected: np.ndarray,
                   sigma: float, starts) -> Fit | None:
    """Sub-windows of SUB_WINDOW frames ending at ``ends`` (increasing), each fitted with the
    previous one's belief as prior: the recursive form of one joint fit. ``starts(frame)`` gives
    the first guesses at a frame; the previous belief carried forward is added to them."""
    belief, result = initial_belief(window, ends[0]), None
    for previous, end in zip([ends[0], *ends[:-1]], ends, strict=True):
        offset = float(window.time[previous] - window.time[end])
        candidates = list(starts(end))
        if result is not None:
            candidates.append(propagate(belief.state, -offset, window.inertia, window.gravity))
        result = fit(window, FitSpec(end + 1 - SUB_WINDOW, end), measured, detected, sigma,
                     candidates, Belief(belief.state, belief.information, offset))
        if result is None:
            return None
        belief = Belief(result.state, result.information)
    return result


def propagate_belief(state: State, covariance: np.ndarray, offset: float, window: Window
                     ) -> tuple[State, np.ndarray]:
    """A Gaussian belief ``offset`` seconds later: the mean by free flight, the covariance by
    the propagation's Jacobian (no process noise: free flight is exact)."""
    nominal = propagate(state, offset, window.inertia, window.gravity)
    jacobian = np.zeros((13, 13))
    for column in range(13):
        delta = np.zeros(13)
        delta[column] = 1e-6
        moved = propagate(state.plus(delta), offset, window.inertia, window.gravity)
        jacobian[:, column] = moved.tangent_difference(nominal) / 1e-6
    return nominal, jacobian @ covariance @ jacobian.T


def fuse(fits: list[tuple[Fit, float]], window: Window, target_time: float) -> tuple[State,
                                                                                      np.ndarray]:
    """Fuse independent sub-window fits [(fit, time of its state)] at ``target_time``: each
    belief is propagated by free flight, then they are combined by information weighting in the
    tangent space of the latest one."""
    propagated = [propagate_belief(item.state, item.covariance, target_time - at, window)
                  for item, at in fits]
    reference = propagated[-1][0]
    information = np.zeros((13, 13))
    weighted = np.zeros(13)
    for state, covariance in propagated:
        active = np.diag(covariance) > 0
        inverse = np.zeros((13, 13))
        inverse[np.ix_(active, active)] = np.linalg.pinv(covariance[np.ix_(active, active)])
        information += inverse
        weighted += inverse @ state.tangent_difference(reference)
    covariance = np.linalg.pinv(information)
    return reference.plus(covariance @ weighted), covariance


# --------------------------------------------------------------------------------------
# Errors and the experiment per window
# --------------------------------------------------------------------------------------


def errors(state: State, covariance: np.ndarray | None, window: Window, frame: int) -> dict:
    truth = window.true_state(frame)
    candidates = truth.rotation @ window.symmetries
    cosine = (np.einsum("ij,gij->g", state.rotation, candidates) - 1.0) / 2.0
    orientation = float(np.degrees(np.arccos(np.clip(cosine.max(), -1.0, 1.0))))
    to_camera = window.camera_rotation[frame].T
    ray = to_camera @ (truth.position - window.camera_position[frame])
    error_camera = to_camera @ (state.position - truth.position)
    result = {
        "position_mm": 1e3 * float(np.linalg.norm(state.position - truth.position)),
        "along_ray_mm": 1e3 * float(error_camera @ ray / np.linalg.norm(ray)),
        "orientation_deg": orientation,
        "spin_radps": float(np.linalg.norm(state.angular_velocity - truth.angular_velocity)),
        "velocity_mps": float(np.linalg.norm(state.linear_velocity - truth.linear_velocity)),
        "scale_percent": 100.0 * (float(np.exp(state.log_scale)) - 1.0),
    }
    if covariance is not None:
        sigma = np.sqrt(np.maximum(np.diag(covariance), 1e-30))
        position_sigma = np.sqrt(np.maximum(np.diag(state.position_covariance(covariance)),
                                            1e-30))
        result["position_z"] = ((state.position - truth.position) / position_sigma).tolist()
        result["spin_z"] = ((state.angular_velocity - truth.angular_velocity) / sigma[6:9]
                            ).tolist()
    return result


def smallest_symmetry_angle(symmetries: np.ndarray) -> float:
    """Smallest non-zero rotation angle (rad) of the group; pi without symmetry."""
    angles = np.linalg.norm(so3_log(symmetries), axis=-1)
    angles = angles[angles > 1e-6]
    return float(angles.min()) if len(angles) else float(np.pi)


def model_check(window: Window) -> tuple[float, float]:
    """RMS (px) of the motion model against the noise-free true points of all frames: started
    at the simulator's state of the last frame, and after a noise-free fit from there.

    The first includes the simulator's own fixed-step integration: its stored velocities differ
    from the exact free flight through its stored positions by about g h / 2. The second must be
    near zero (below MODEL_CHECK_PX), or the motion model or a convention is wrong.
    """
    last = len(window.time) - 1
    spec = FitSpec(0, last, scale=True)
    truth = window.true_state(last)
    measured, detected = window.measure(0.0, 0)
    predicted = _model(window, spec, truth, _parameters(truth, truth, spec, window)[None])[0]
    at_truth = float(np.sqrt(np.mean(np.sum((predicted - measured) ** 2, axis=-1))))
    fitted = fit(window, spec, measured, detected, 1e-3, [truth])
    return at_truth, (np.inf if fitted is None else fitted.rms_px)


def run_window(window: Window, index: int) -> dict:
    """Every condition of the plan for one window (docs/experiments/trajectory_fit_ceiling_plan)."""
    last = len(window.time) - 1
    started = time.time()
    record = {"index": index, "shape": window.shape, "trajectory_id": window.trajectory_id,
              "rotation_per_frame_rad": float(np.linalg.norm(
                  window.true_angular_velocity[last]) * np.diff(window.time).mean()),
              "half_symmetry_angle_rad": 0.5 * smallest_symmetry_angle(window.symmetries),
              "fits": {}}
    record["model_check_at_truth_px"], record["model_check_px"] = model_check(window)
    if record["model_check_px"] > MODEL_CHECK_PX:
        return record | {"seconds": time.time() - started}

    def starts(frame: int, spec: FitSpec) -> list[State]:
        guess = window.first_guess(frame)
        if not spec.scale:
            guess = State(guess.rotation, guess.position, guess.angular_velocity,
                          guess.linear_velocity, 0.0)
        return [guess, mirror_in_depth(guess, window.camera_rotation[frame])]

    def run(name: str, spec: FitSpec, sigma: float, measured, detected) -> Fit | None:
        result = fit(window, spec, measured, detected, sigma, starts(spec.last, spec))
        if result is None:
            record["fits"][name] = None
        else:
            record["fits"][name] = errors(result.state, result.covariance, window, spec.last) | {
                "rms_px": result.rms_px, "mirror_won": result.mirror_won,
                "iterations": result.iterations}
        return result

    for sigma in SIGMAS:
        measured, detected = window.measure(sigma, index)
        sub_fits = {}
        for frames in (5, 10, 15, 20):
            result = run(f"main/frames_{frames}/sigma_{sigma}",
                         FitSpec(last + 1 - frames, last), sigma, measured, detected)
            if frames == SUB_WINDOW:
                sub_fits[last] = result
        for end in range(last - SUB_WINDOW, 0, -SUB_WINDOW):
            sub_fits[end] = run(f"sub_window_end_{end}/sigma_{sigma}",
                                FitSpec(end + 1 - SUB_WINDOW, end), sigma, measured, detected)
        ends = sorted(sub_fits)
        for count in (2, 3, 4):
            used = [(sub_fits[end], float(window.time[end])) for end in ends[-count:]
                    if sub_fits[end] is not None]
            name = f"fused/sub_windows_{count}/sigma_{sigma}"
            if len(used) < 2:
                record["fits"][name] = None
                continue
            state, covariance = fuse(used, window, float(window.time[last]))
            record["fits"][name] = errors(state, covariance, window, last)
        for count in (2, 3, 4):
            ends = list(range(last - SUB_WINDOW * (count - 1), last + 1, SUB_WINDOW))
            result = sequential_fit(window, ends, measured, detected, sigma,
                                    lambda frame: starts(frame, FitSpec(0, frame)))
            record["fits"][f"sequential/sub_windows_{count}/sigma_{sigma}"] = (
                None if result is None else errors(result.state, result.covariance, window, last))
        if sigma == 1.0:
            for frames in (5, 10, 20):
                run(f"size_known/frames_{frames}/sigma_1.0",
                    FitSpec(last + 1 - frames, last, scale=False), sigma, measured, detected)
                run(f"no_ruler/frames_{frames}/sigma_1.0",
                    FitSpec(last + 1 - frames, last, acceleration="free"), sigma, measured,
                    detected)
            run("estimated_camera/frames_20/sigma_1.0",
                FitSpec(0, last, camera="estimated"), sigma, measured, detected)
            observed_gravity = dataclasses.replace(
                window, gravity_direction=window.estimated_gravity_direction)
            result = fit(observed_gravity, FitSpec(0, last), measured, detected, sigma,
                         starts(last, FitSpec(0, last)))
            record["fits"]["estimated_gravity/frames_20/sigma_1.0"] = (
                None if result is None else errors(result.state, result.covariance, window, last))
    record["seconds"] = time.time() - started
    return record


# --------------------------------------------------------------------------------------
# Collection, parallel fits and summary
# --------------------------------------------------------------------------------------


def collect_windows(checkpoint: Path, configs: dict[str, tuple[Path, str]], per_shape: int,
                    seed: int) -> list[Window]:
    """Run the trained observer over the splits ``configs`` {name: (training config, split)}
    and build the Window of ``per_shape`` windows per shape (fixed seed)."""
    import torch
    import yaml

    from ball_world_model.config import DataConfig
    from ball_world_model.data.dataset import RenderedTrajectoryDataset, build_dataloader
    from ball_world_model.data.scene_geometry import (
        SUPPORT_DIRECTIONS,
        load_body_shape,
        load_scene_geometry,
        load_symmetry_rotations,
    )
    from ball_world_model.evaluation.evaluator import _collect, window_trajectories_path
    from ball_world_model.training.module import SE3ObserverModule

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    module = SE3ObserverModule.load_from_checkpoint(checkpoint, map_location="cpu").to(
        device).eval()
    windows: list[Window] = []
    for name, (config_path, split) in configs.items():
        configuration = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
        data = DataConfig.from_yaml(Path(configuration["data_config"]))
        manifest = data.manifest_path or data.root / "manifest.parquet"
        dataset = RenderedTrajectoryDataset(manifest, data, split=split)
        records, _ = _collect(module, build_dataloader(dataset, data, shuffle=False), device,
                              len(dataset))
        rng = np.random.default_rng(seed)
        kinds = records["shape_kind"]
        chosen = sorted(int(i) for kind in sorted(set(kinds)) for i in rng.choice(
            np.flatnonzero(kinds == kind), min(per_shape, int((kinds == kind).sum())),
            replace=False))
        LOG.info("%s: %d windows collected, %d chosen", name, len(kinds), len(chosen))
        for index in chosen:
            path = window_trajectories_path(dataset, index, manifest)
            shape = load_body_shape(path)
            if shape.sphere_radius is not None:
                directions = _icosahedron()
                points, normals = shape.sphere_radius * directions, [d[None] for d in directions]
                true_extent = shape.sphere_radius
            else:
                points = np.asarray(shape.vertices, dtype=float)
                normals = point_faces(points)
                true_extent = float((SUPPORT_DIRECTIONS @ points.T).max(axis=1).mean())
            symmetries = load_symmetry_rotations(path)
            symmetries = np.eye(3)[None] if symmetries is None else np.unique(
                symmetries.round(9), axis=0)
            gravity = records["true_gravity"][index].astype(float)
            estimated_gravity = records["pred_gravity"][index].astype(float)
            interval_angular = records["pred_interval_angular_velocity"][index].astype(float)
            interval_linear = records["pred_interval_linear_velocity"][index].astype(float)
            first_angular = np.vstack((interval_angular[:1], interval_angular))
            first_linear = np.vstack((interval_linear[:1], interval_linear))
            first_angular[-1] = records["pred_angular_velocity"][index]
            first_linear[-1] = records["pred_linear_velocity"][index]
            windows.append(Window(
                shape=str(kinds[index]), trajectory_id=str(records["trajectory_id"][index]),
                time=records["frame_time"][index].astype(float),
                true_position=records["true_frame_position"][index].astype(float),
                true_rotation=records["true_frame_rotation"][index].astype(float),
                true_angular_velocity=records["true_frame_angular_velocity"][index].astype(float),
                true_linear_velocity=records["true_frame_linear_velocity"][index].astype(float),
                camera_position=records["true_camera_frame_position"][index].astype(float),
                camera_rotation=records["true_camera_frame_rotation"][index].astype(float),
                estimated_camera_position=records["pred_camera_frame_position"][index].astype(
                    float),
                estimated_camera_rotation=records["pred_camera_frame_rotation"][index].astype(
                    float),
                gravity_direction=gravity / np.linalg.norm(gravity),
                estimated_gravity_direction=estimated_gravity / np.linalg.norm(
                    estimated_gravity),
                first_position=records["pred_frame_position"][index].astype(float),
                first_rotation=_orthonormal(records["pred_frame_rotation"][index]),
                first_angular_velocity=first_angular,
                first_linear_velocity=first_linear,
                first_log_scale=float(np.log(
                    records["pred_shape_support"][index].mean() / true_extent)),
                points=points, normals=normals,
                inertia=np.asarray(load_scene_geometry(path).inertia_per_mass, dtype=float),
                symmetries=symmetries,
                focal_length_px=float(data.focal_length_px),
                image_size=int(dataset[index]["context_rgb"].shape[-1]),
            ))
        baseline = {
            str(records["trajectory_id"][i]): {
                "position_mm": 1e3 * float(np.linalg.norm(
                    records["pred_position"][i] - records["true_position"][i])),
                "orientation_deg": float(records["symmetric_orientation_error_deg"][i]),
                "spin_radps": float(np.linalg.norm(
                    records["pred_angular_velocity"][i] - records["true_angular_velocity"][i])),
            } for i in chosen}
        _BASELINES.update(baseline)
    return windows


_BASELINES: dict[str, dict] = {}


def _orthonormal(rotations: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(rotations.astype(float))
    return u @ vt


def _icosahedron() -> np.ndarray:
    golden = (1 + 5**0.5) / 2
    points = np.array([[-1, golden, 0], [1, golden, 0], [-1, -golden, 0], [1, -golden, 0],
                       [0, -1, golden], [0, 1, golden], [0, -1, -golden], [0, 1, -golden],
                       [golden, 0, -1], [golden, 0, 1], [-golden, 0, -1], [-golden, 0, 1]],
                      dtype=float)
    return points / np.linalg.norm(points, axis=1, keepdims=True)


def _run_indexed(item: tuple[int, Window]) -> dict:
    index, window = item
    try:
        return run_window(window, index)
    except Exception as error:  # one failing window must not stop the experiment
        return {"index": index, "shape": window.shape, "trajectory_id": window.trajectory_id,
                "error": repr(error)}


DECISION_LIMITS = {"spin_radps": 1.0, "orientation_deg": 3.0, "position_mm": 10.0}


def summarise(results: list[dict], baselines: dict, main: str = "main/frames_20/sigma_1.0",
              limits: dict[str, float] = DECISION_LIMITS) -> dict:
    """Medians and 75th percentiles per condition and shape group, wrong-minimum and mirror
    shares, covariance calibration, the batch observer's errors, the condition ``main``'s
    errors against rotation per frame relative to the symmetry limit, and its decision against
    ``limits`` (medians on the training shapes)."""
    checked = [r for r in results if "error" not in r]
    valid = [r for r in checked if r["model_check_px"] <= MODEL_CHECK_PX]
    groups = {"training_shapes": [r for r in valid if r["shape"] != "box"],
              "box": [r for r in valid if r["shape"] == "box"]}
    for shape in sorted({r["shape"] for r in valid}):
        groups[shape] = [r for r in valid if r["shape"] == shape]
    names = sorted({name for r in valid for name in r["fits"]})
    metrics = ("position_mm", "along_ray_mm", "orientation_deg", "spin_radps", "velocity_mps",
               "scale_percent", "shape_mm")
    summary: dict = {"windows": {g: len(rs) for g, rs in groups.items()},
                     "failed_windows": [r for r in results if "error" in r],
                     "model_check_px": {
                         "median": float(np.median([r["model_check_px"] for r in checked])),
                         "max": float(np.max([r["model_check_px"] for r in checked])),
                         "failed": [r["index"] for r in checked
                                    if r["model_check_px"] > MODEL_CHECK_PX]},
                     "model_check_at_truth_px": {
                         "median": float(np.median([r["model_check_at_truth_px"]
                                                    for r in checked])),
                         "max": float(np.max([r["model_check_at_truth_px"] for r in checked]))},
                     "conditions": {}, "batch_observer": {}}
    for group, rows in groups.items():
        base = [baselines[r["trajectory_id"]] for r in rows if r["trajectory_id"] in baselines]
        summary["batch_observer"][group] = {
            key: float(np.median([b[key] for b in base])) for key in
            ("position_mm", "orientation_deg", "spin_radps")} if base else None
        for name in names:
            fits = [r["fits"][name] for r in rows if r["fits"].get(name) is not None]
            entry: dict = {"fits": len(fits), "missing": len(rows) - len(fits)}
            if fits:
                for key in (key for key in metrics if key in fits[0]):
                    values = np.abs([f[key] for f in fits])
                    entry[key] = {"median": float(np.median(values)),
                                  "p75": float(np.percentile(values, 75))}
                entry["wrong_minimum_share"] = float(np.mean(
                    [f["orientation_deg"] > WRONG_MINIMUM_DEG for f in fits]))
                if "mirror_won" in fits[0]:
                    entry["mirror_won_share"] = float(np.mean([f["mirror_won"] for f in fits]))
                if "position_z" in fits[0]:
                    for key in ("position_z", "spin_z"):
                        z = np.abs(np.concatenate([f[key] for f in fits]))
                        entry[key.replace("_z", "_within_1_sigma")] = float(np.mean(z <= 1))
                        entry[key.replace("_z", "_within_2_sigma")] = float(np.mean(z <= 2))
            summary["conditions"].setdefault(name, {})[group] = entry
    rows = groups["training_shapes"] + groups["box"]
    ratio = np.array([r["rotation_per_frame_rad"] / r["half_symmetry_angle_rad"] for r in rows])
    main_fits = [r["fits"].get(main) for r in rows]
    bins = [(0.0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.0), (1.0, np.inf)]
    summary["by_rotation_per_frame"] = []
    for low, high in bins:
        chosen = [f for f, x in zip(main_fits, ratio, strict=True) if f and low <= x < high]
        summary["by_rotation_per_frame"].append({
            "rotation_per_frame_over_half_symmetry_angle": [low, high], "fits": len(chosen),
            **({key: float(np.median([abs(f[key]) for f in chosen])) for key in
                ("orientation_deg", "spin_radps", "position_mm")} if chosen else {})})
    main_training = summary["conditions"].get(main, {}).get("training_shapes", {})
    if all(key in main_training for key in limits):
        values = {key: main_training[key]["median"] for key in limits}
        summary["decision"] = {"condition": main, **values, "limits": dict(limits),
                               "passed": all(values[key] <= limits[key] for key in limits)}
    return summary


def figures(summary: dict, output: Path) -> None:
    import matplotlib.pyplot as plt

    conditions = summary["conditions"]
    panels = (("position_mm", "position error (mm)"),
              ("orientation_deg", "orientation error mod. symmetry (deg)"),
              ("spin_radps", "angular velocity error (rad/s)"))
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.2), constrained_layout=True)
    for axis, (key, label) in zip(axes, panels, strict=True):
        for group, colour in (("training_shapes", "tab:blue"), ("box", "tab:red")):
            frames = [5, 10, 15, 20]
            values = [conditions.get(f"main/frames_{n}/sigma_1.0", {}).get(group, {}).get(
                key, {}).get("median", np.nan) for n in frames]
            axis.plot(frames, values, marker="o", color=colour, label=f"{group}: joint fit")
            for kind, marker, style, name in (("fused", "s", "--", "fused 5-frame fits"),
                                              ("sequential", "^", "-.", "recursive 5-frame fits")):
                curve = [conditions.get(f"{kind}/sub_windows_{n // 5}/sigma_1.0", {}).get(
                    group, {}).get(key, {}).get("median", np.nan) for n in frames[1:]]
                axis.plot(frames[1:], curve, marker=marker, linestyle=style, color=colour,
                          label=f"{group}: {name}")
            base = (summary["batch_observer"].get(group) or {}).get(key)
            if base is not None:
                axis.axhline(base, color=colour, linestyle=":", label=f"{group}: batch observer")
        axis.set_yscale("log")
        axis.set_xlabel("frames used (ending at the last context frame)")
        axis.set_ylabel(label)
        axis.grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    figure.suptitle("Trajectory fit to corners, image noise 1 px, scale unknown, gravity known")
    figure.savefig(output / "error_vs_frames.png", dpi=150)
    plt.close(figure)

    figure, axes = plt.subplots(1, 3, figsize=(15, 4.2), constrained_layout=True)
    for axis, (key, label) in zip(axes, panels, strict=True):
        for group, colour in (("training_shapes", "tab:blue"), ("box", "tab:red")):
            values = [conditions.get(f"main/frames_20/sigma_{s}", {}).get(group, {}).get(
                key, {}).get("median", np.nan) for s in SIGMAS]
            axis.plot(SIGMAS, values, marker="o", color=colour, label=group)
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_xlabel("image noise per point (px)")
        axis.set_ylabel(label)
        axis.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    figure.suptitle("Trajectory fit over 20 frames against image noise")
    figure.savefig(output / "error_vs_noise.png", dpi=150)
    plt.close(figure)


def run_ceiling(checkpoint: Path, configs: dict[str, tuple[Path, str]], output: Path,
                per_shape: int = 60, workers: int = 16, seed: int = 0) -> dict:
    """Collect (once), fit every window not yet in results.jsonl, summarise."""
    output.mkdir(parents=True, exist_ok=True)
    windows_path = output / "windows.npz"
    if windows_path.is_file():
        with np.load(windows_path, allow_pickle=True) as stored:
            windows = list(stored["windows"])
            _BASELINES.update(stored["baselines"].item())
    else:
        windows = collect_windows(checkpoint, configs, per_shape, seed)
        np.savez(windows_path, windows=np.array(windows, dtype=object),
                 baselines=np.array(dict(_BASELINES), dtype=object))
    results_path = output / "results.jsonl"
    done = set()
    if results_path.is_file():
        done = {json.loads(line)["index"] for line in results_path.read_text().splitlines()
                if line.strip()}
    todo = [(index, window) for index, window in enumerate(windows) if index not in done]
    LOG.info("%d windows, %d already fitted, %d to fit with %d workers", len(windows),
             len(done), len(todo), workers)
    with Pool(workers) as pool, results_path.open("a", encoding="utf-8") as handle:
        for count, record in enumerate(pool.imap_unordered(_run_indexed, todo), start=1):
            handle.write(json.dumps(record) + "\n")
            handle.flush()
            LOG.info("window %d (%s) done, %d/%d%s", record["index"], record["shape"], count,
                     len(todo), f": ERROR {record['error']}" if "error" in record else "")
    results = [json.loads(line) for line in results_path.read_text().splitlines() if line.strip()]
    summary = summarise(results, _BASELINES)
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    figures(summary, output)
    return summary
