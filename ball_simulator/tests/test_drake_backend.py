"""Drake backend: closed-form free flight, conservation laws, and the nonlinear contact behaviour
that motivates it (restitution falling with impact speed, spin turned into sideways velocity)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

pytest.importorskip("pydrake")

from ball_simulator.trajectories.backends import create_simulator  # noqa: E402
from ball_simulator.trajectories.config import ExperimentConfig  # noqa: E402
from ball_simulator.trajectories.environments import (  # noqa: E402
    EnvironmentFactory,
    EnvironmentKind,
)
from ball_simulator.trajectories.models import RigidBodyState, SphereParameters  # noqa: E402
from ball_simulator.trajectories.shapes import build_shape  # noqa: E402

FLOOR_HEIGHT = float(ExperimentConfig().environments.free_flight.floor.point[2])
WALL_X = float(ExperimentConfig().environments.free_flight.side_plane.point[0])


def _config(*, shape=None, gravity=(0.0, 0.0, -9.81), duration=0.3, dt=5.0e-5,
            observation_dt=0.01):
    return ExperimentConfig.model_validate({
        "default_environment": "free-flight",
        "shape": shape or {"kind": "sphere"},
        "physics": {"hydroelastic_modulus": {"low": 5.0e6, "high": 5.0e6}},
        "simulation": {"duration": duration, "internal_dt": dt, "observation_dt": observation_dt,
                       "gravity": list(gravity), "backend": "drake"},
    })


def _parameters(dissipation=0.5, friction=0.4, radius=0.05, mass=0.2):
    return SphereParameters(
        mass=mass, radius=radius, normal_stiffness=0.0, normal_damping=dissipation,
        tangential_stiffness=0.0, tangential_damping=0.0, friction=friction,
        hydroelastic_modulus=5.0e6)


def _state(position, velocity=(0, 0, 0), angular_velocity=(0, 0, 0), quaternion=(0, 0, 0, 1)):
    return RigidBodyState(*(np.asarray(x, dtype=float) for x in (
        position, quaternion, velocity, angular_velocity)))


def _simulate(config, state, params):
    environment = EnvironmentFactory.create(EnvironmentKind(config.default_environment), config)
    return create_simulator(config, environment).simulate(state, params).observations


def test_free_flight_matches_closed_form():
    gravity = np.array([0.0, 0.0, -9.81])
    position, velocity = np.array([0.1, -0.2, 0.5]), np.array([1.0, 0.5, 2.0])
    spin = np.array([12.0, -7.0, 20.0])
    rotation = Rotation.from_rotvec([0.3, -0.2, 0.1])
    observed = _simulate(_config(gravity=gravity), _state(position, velocity, spin,
                                                          rotation.as_quat()), _parameters())
    time = observed["time"][:, None]
    np.testing.assert_allclose(observed["position"],
                               position + velocity * time + 0.5 * gravity * time**2, atol=1e-4)
    np.testing.assert_allclose(observed["linear_velocity"], velocity + gravity * time, atol=1e-6)
    expected = Rotation.from_rotvec(time * spin) * rotation
    error = expected.inv() * Rotation.from_quat(observed["quaternion_xyzw"])
    assert np.max(error.magnitude()) < 1e-3


def test_torque_free_box_conserves_world_angular_momentum():
    """Checks the full inertia tensor and the world-frame angular velocity at the boundary."""
    config = _config(shape={"kind": "box", "dimensions": [0.12, 0.08, 0.05]}, gravity=(0, 0, 0),
                     duration=0.5)
    params = _parameters()
    inertia = build_shape(config.shape, params.radius).inertia(params.mass)
    tilted = Rotation.from_rotvec([0.4, 0.2, -0.3]).as_quat()
    observed = _simulate(config, _state([0, 0, 0], angular_velocity=[3.0, 1.0, 8.0],
                                        quaternion=tilted), params)
    rotations = Rotation.from_quat(observed["quaternion_xyzw"]).as_matrix()
    momentum = np.einsum("tij,jk,tlk,tl->ti", rotations, inertia, rotations,
                         observed["angular_velocity"])
    drift = np.linalg.norm(momentum - momentum[0], axis=-1).max() / np.linalg.norm(momentum[0])
    assert drift < 1e-3
    assert np.ptp(observed["angular_velocity"], axis=0).max() > 0.5  # it precesses


def _rebound_ratio(kind, speed, dissipation):
    config = _config(shape={"kind": kind, "dimensions": [0.1, 0.1, 0.1]}, gravity=(0, 0, 0),
                     duration=0.04, observation_dt=0.001)
    observed = _simulate(config, _state([0, 0, FLOOR_HEIGHT + 0.052], [0, 0, -speed]),
                         _parameters(dissipation=dissipation))
    return observed["linear_velocity"][-1, 2] / speed


def test_restitution_falls_with_impact_speed_and_dissipation():
    slow, fast = _rebound_ratio("sphere", 1.0, 0.5), _rebound_ratio("sphere", 4.0, 0.5)
    assert 0.6 < slow < 0.85 and fast < slow - 0.2
    assert _rebound_ratio("sphere", 1.0, 2.0) < slow - 0.2


def test_spin_against_a_wall_turns_into_sideways_velocity():
    def out(spin):
        config = _config(gravity=(0, 0, 0), duration=0.04, observation_dt=0.001)
        observed = _simulate(config, _state([WALL_X + 0.06, 0, 0], [-2.0, 0, 0], [0, 0, spin]),
                             _parameters())
        return observed["linear_velocity"][-1], observed["angular_velocity"][-1]

    (v0, w0), (v1, w1) = out(0.0), out(60.0)
    assert abs(v0[1]) < 1e-6 and abs(w0[2]) < 1e-6
    assert v1[1] > 0.5 and 0.0 < w1[2] < 30.0  # sideways kick, spin largely lost


def test_impacts_never_create_energy_and_contacts_are_recorded():
    rng = np.random.default_rng(0)
    config = _config(shape={"kind": "cube", "dimensions": [0.1, 0.1, 0.1]}, duration=0.6,
                     observation_dt=0.002)
    params = _parameters(dissipation=0.3)
    inertia = build_shape(config.shape, params.radius).inertia(params.mass)
    for _ in range(3):
        observed = _simulate(config, _state(
            [0, 0, FLOOR_HEIGHT + 0.3], [rng.uniform(-1, 1), 0, -1.0], rng.uniform(-30, 30, 3),
            Rotation.random(random_state=rng).as_quat()), params)
        rotations = Rotation.from_quat(observed["quaternion_xyzw"]).as_matrix()
        spin = observed["angular_velocity"]
        energy = (0.5 * params.mass * (observed["linear_velocity"] ** 2).sum(-1)
                  + 0.5 * np.einsum("ti,tij,tj->t", spin,
                                    rotations @ inertia @ rotations.transpose(0, 2, 1), spin)
                  + params.mass * 9.81 * (observed["position"][:, 2] - FLOOR_HEIGHT))
        assert (np.maximum.accumulate(energy) - energy[0]).max() < 1e-3 * energy[0]
        floor = list(config.environments.free_flight.model_dump()).index("floor")
        active = observed["contact_active"][:, floor].astype(bool)
        assert active.any()
        normal = observed["normal_force"][active, floor]
        assert (normal[:, 2] >= 0).all() and (np.abs(normal[:, :2]) < 1e-9).all()


def test_sliding_cube_decelerates_by_coulomb_friction():
    config = _config(shape={"kind": "cube", "dimensions": [0.1, 0.1, 0.1]}, duration=0.3)
    # Resting exactly on the floor: starting inside the compliant layer would launch it.
    observed = _simulate(config, _state([0, 0, FLOOR_HEIGHT + 0.05], [2.0, 0.0, 0.0]),
                         _parameters(friction=0.3, dissipation=2.0))
    velocity = observed["linear_velocity"][:28, 0]
    deceleration = -np.polyfit(observed["time"][:28], velocity, 1)[0]
    assert deceleration == pytest.approx(0.3 * 9.81, rel=0.05)


def test_hydroelastic_modulus_belongs_to_the_drake_backend():
    with pytest.raises(ValueError, match="hydroelastic_modulus"):
        ExperimentConfig.model_validate({
            "physics": {"hydroelastic_modulus": {"low": 1e6, "high": 1e6}},
            "simulation": {"backend": "mujoco", "internal_dt": 1.0e-3, "observation_dt": 0.01}})
    with pytest.raises(ValueError, match="hydroelastic_modulus"):
        ExperimentConfig.model_validate({
            "simulation": {"backend": "drake", "internal_dt": 1.0e-4, "observation_dt": 0.01}})
