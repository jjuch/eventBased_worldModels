"""Fitting one rigid-body trajectory to body points: the motion model against an independent
integrator, recovery from a perturbed first guess, the mirror start, and fusing sub-windows."""

from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp
from scipy.spatial.transform import Rotation

from ball_world_model.evaluation.trajectory_fit import (
    GRAVITY,
    FitSpec,
    State,
    Window,
    errors,
    fit,
    fuse,
    mirror_in_depth,
    model_check,
    point_faces,
    rotation_track,
    sequential_fit,
)

FRAMES, DT = 20, 0.01
HALF = np.array([0.07, 0.05, 0.03])  # box half extents, m


def _box() -> tuple[np.ndarray, np.ndarray]:
    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * HALF
    size = 2 * HALF
    inertia = np.diag([size[1] ** 2 + size[2] ** 2, size[0] ** 2 + size[2] ** 2,
                       size[0] ** 2 + size[1] ** 2]) / 12.0
    return corners, inertia


def _true_rotations(rotation: np.ndarray, angular: np.ndarray, inertia: np.ndarray,
                    times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Torque-free motion by a general-purpose ODE solver (rotation matrix and body rate)."""
    inverse = np.linalg.inv(inertia)

    def derivative(_, y):
        matrix, body = y[:9].reshape(3, 3), y[9:]
        skew = np.array([[0, -body[2], body[1]], [body[2], 0, -body[0]],
                         [-body[1], body[0], 0]])
        return np.concatenate(((matrix @ skew).ravel(),
                               inverse @ np.cross(inertia @ body, body)))

    start = np.concatenate((rotation.ravel(), rotation.T @ angular))
    solution = solve_ivp(derivative, (times[0], times[-1]), start, t_eval=times, rtol=1e-11,
                         atol=1e-12)
    matrices = solution.y[:9].T.reshape(-1, 3, 3)
    return matrices, np.einsum("tij,tj->ti", matrices, solution.y[9:].T)


def _window(spin: float = 40.0) -> Window:
    corners, inertia = _box()
    times = np.arange(FRAMES) * DT
    rotation0 = Rotation.from_rotvec([0.4, -0.3, 0.2]).as_matrix()
    angular0 = spin * np.array([0.3, 0.8, 0.52]) / np.linalg.norm([0.3, 0.8, 0.52])
    rotations, angular = _true_rotations(rotation0, angular0, inertia, times)
    gravity = np.array([0.0, GRAVITY, 0.0])  # OpenCV: y down
    velocity0 = np.array([0.3, -1.0, 0.2])
    positions = (np.array([0.0, 0.05, 1.0]) + velocity0 * times[:, None]
                 + 0.5 * gravity * times[:, None] ** 2)
    velocities = velocity0 + gravity * times[:, None]
    # first guess: the truth, perturbed
    perturb = Rotation.from_rotvec([0.15, -0.1, 0.12]).as_matrix()
    static_position, static_rotation = np.zeros((FRAMES, 3)), np.repeat(np.eye(3)[None], FRAMES, 0)
    return Window(
        shape="box", trajectory_id="synthetic", time=times, true_position=positions,
        true_rotation=rotations, true_angular_velocity=angular, true_linear_velocity=velocities,
        camera_position=static_position, camera_rotation=static_rotation,
        estimated_camera_position=static_position, estimated_camera_rotation=static_rotation,
        gravity_direction=gravity / GRAVITY, estimated_gravity_direction=gravity / GRAVITY,
        first_position=positions + np.array([0.02, -0.01, 0.04]),
        first_rotation=perturb @ rotations,
        first_angular_velocity=angular + np.array([3.0, -2.0, 4.0]),
        first_linear_velocity=velocities + np.array([0.2, 0.1, -0.2]),
        first_log_scale=np.log(0.93),
        points=corners, normals=point_faces(corners), inertia=inertia,
        symmetries=np.stack([np.eye(3)] + [Rotation.from_rotvec(np.pi * axis).as_matrix()
                                           for axis in np.eye(3)]),
        focal_length_px=341.33, image_size=384,
    )


def test_motion_model_matches_an_independent_integrator():
    window = _window()
    at_truth, after_fit = model_check(window)  # px over all frames and corners
    assert at_truth < 0.01 and after_fit < 0.01


def test_rotation_track_runs_backwards_and_forwards():
    _, inertia = _box()
    rotation = Rotation.from_rotvec([0.1, 0.2, 0.3]).as_matrix()[None]
    angular = np.array([[10.0, -20.0, 30.0]])
    rotations, velocities = rotation_track(rotation, angular, inertia, np.array([-0.05, 0.0]))
    back, back_velocity = rotation_track(rotations[:, 0], velocities[:, 0], inertia,
                                         np.array([0.05]))
    np.testing.assert_allclose(back[0, 0], rotation[0], atol=1e-6)
    np.testing.assert_allclose(back_velocity[0, 0], angular[0], atol=1e-4)


def test_fit_recovers_the_state_without_noise_from_a_perturbed_guess():
    window = _window()
    measured, detected = window.measure(0.0, 0)
    last = FRAMES - 1
    spec = FitSpec(0, last)
    result = fit(window, spec, measured, detected, 1e-3, [window.first_guess(last)])
    error = errors(result.state, None, window, last)
    assert error["position_mm"] < 0.1 and error["orientation_deg"] < 0.01
    assert error["spin_radps"] < 0.01 and abs(error["scale_percent"]) < 0.01


def test_noisy_fit_is_accurate_and_its_covariance_is_plausible():
    window = _window()
    measured, detected = window.measure(1.0, 3)
    last = FRAMES - 1
    result = fit(window, FitSpec(0, last), measured, detected, 1.0, [window.first_guess(last)])
    error = errors(result.state, result.covariance, window, last)
    assert error["orientation_deg"] < 2.0 and error["spin_radps"] < 2.0
    assert 0.5 < result.rms_px < 1.5
    assert np.all(np.abs(error["spin_z"]) < 5)


def test_mirror_start_is_a_rotation_and_an_involution():
    state = State(Rotation.from_rotvec([0.3, 0.4, -0.2]).as_matrix(), np.zeros(3),
                  np.array([1.0, 2.0, 3.0]), np.zeros(3))
    camera = Rotation.from_rotvec([0.0, 0.2, 0.0]).as_matrix()
    mirrored = mirror_in_depth(state, camera)
    assert abs(np.linalg.det(mirrored.rotation) - 1.0) < 1e-12
    twice = mirror_in_depth(mirrored, camera)
    np.testing.assert_allclose(twice.rotation, state.rotation, atol=1e-12)
    np.testing.assert_allclose(twice.angular_velocity, state.angular_velocity, atol=1e-12)


def test_fused_sub_windows_reach_the_joint_fit():
    window = _window()
    measured, detected = window.measure(1.0, 5)
    last = FRAMES - 1
    joint = fit(window, FitSpec(0, last), measured, detected, 1.0, [window.first_guess(last)])
    subs = []
    for end in (4, 9, 14, 19):
        sub = fit(window, FitSpec(end - 4, end), measured, detected, 1.0,
                  [window.first_guess(end)])
        subs.append((sub, float(window.time[end])))
    state, covariance = fuse(subs, window, float(window.time[last]))
    fused, joint_error = errors(state, covariance, window, last), errors(
        joint.state, joint.covariance, window, last)
    single = errors(subs[-1][0].state, None, window, last)
    assert fused["spin_radps"] < single["spin_radps"]
    assert fused["orientation_deg"] < 3 * joint_error["orientation_deg"] + 0.5


def test_sequential_sub_windows_approach_the_joint_fit():
    window = _window()
    last = FRAMES - 1
    for seed in (0, 5, 7):
        measured, detected = window.measure(1.0, seed)
        joint = fit(window, FitSpec(0, last), measured, detected, 1.0, [window.first_guess(last)])
        joint_error = errors(joint.state, None, window, last)
        result = sequential_fit(window, [4, 9, 14, 19], measured, detected, 1.0,
                                lambda frame: [window.first_guess(frame)])
        sequential = errors(result.state, result.covariance, window, last)
        assert sequential["position_mm"] < 2.0 * joint_error["position_mm"] + 5.0
        assert sequential["orientation_deg"] < 2.0 * joint_error["orientation_deg"] + 0.5
        assert sequential["spin_radps"] < 2.0 * joint_error["spin_radps"] + 0.5
        assert np.all(np.abs(sequential["position_z"]) < 4.0)
