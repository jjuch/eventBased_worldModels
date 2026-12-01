"""Scene and shape outputs of the observer: true geometry, contact-free windows, anchor-frame
surface targets, torque-free forecasting, and the derived gap."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from scipy.spatial.transform import Rotation

from ball_world_model.config import DataConfig
from ball_world_model.data.dataset import RenderedTrajectoryDataset
from ball_world_model.data.scene_geometry import (
    SUPPORT_DIRECTIONS,
    SceneGeometry,
    contact_free_starts,
)
from ball_world_model.geometry.se3 import rollout_torque_free, rollout_world, so3_exp
from ball_world_model.models.observer import SE3Observer, SE3ObserverConfig
from ball_world_model.training.losses import LossSettings, _scene_terms
from ball_world_model.training.targets import _surface_targets

EDGE = 0.1
CUBE = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * EDGE / 2
FLOOR = (np.zeros((1, 3)), np.array([[0.0, 0.0, 1.0]]))


def _cube_scene() -> SceneGeometry:
    return SceneGeometry("cube", CUBE, None, EDGE**2 / 6 * np.eye(3), *FLOOR)


def test_cube_support_and_gap_to_the_floor():
    scene = _cube_scene()
    assert scene.support(np.array([0.0, 0.0, 1.0])) == pytest.approx(EDGE / 2)
    diagonal = np.ones(3) / np.sqrt(3)
    assert scene.support(diagonal) == pytest.approx(EDGE * np.sqrt(3) / 2)
    flat, corner = np.eye(3), Rotation.from_euler(
        "xy", [45, np.degrees(np.arctan(1 / np.sqrt(2)))], degrees=True).as_matrix()
    height = np.array([[0.0, 0.0, 0.3]])
    assert scene.gaps(height, flat[None])[0, 0] == pytest.approx(0.3 - EDGE / 2)
    assert scene.gaps(height, corner[None])[0, 0] == pytest.approx(0.3 - EDGE * np.sqrt(3) / 2)


def test_contact_free_starts_skip_windows_with_an_impulse():
    time = np.arange(30) * 0.01
    gravity = np.array([0.0, 0.0, -9.81])
    velocity = np.array([1.0, 0.0, 2.0]) + time[:, None] * gravity
    velocity[12:] += np.array([0.0, 0.0, 1.5])  # impulse between frames 11 and 12
    starts = contact_free_starts(time, velocity, gravity, window_frames=5, tolerance_mps=5e-3)
    # A window of 5 frames spans 4 intervals: it avoids interval 11 when it starts <= 7 or >= 12.
    assert set(starts) == set(range(0, 8)) | set(range(12, 26))


def test_dataset_samples_only_contact_free_windows(tmp_path):
    gravity = np.array([0.0, 0.0, -9.81])
    rows = []
    for index, impulse in enumerate((8, None)):
        time = np.arange(25) * 0.01
        velocity = time[:, None] * gravity
        if impulse is not None:
            velocity[impulse:] += 1.0
        states = tmp_path / f"states_{index}.npz"
        np.savez(states, time=time, linear_velocity=velocity)
        rows.append({"trajectory_id": f"{index:08d}", "states_path": str(states),
                     "frame_count": 25, "split": "train"})
    config = DataConfig.model_validate({
        "root": str(tmp_path), "gravity_world": gravity.tolist(),
        "temporal": {"context_frames": 5, "prediction_frames": 3, "target_history_frames": 4},
        "sampling": {"windows_per_trajectory": 4, "random_start": True, "contact_free": True},
    })
    frame = pd.DataFrame(rows)
    dataset = RenderedTrajectoryDataset.__new__(RenderedTrajectoryDataset)
    dataset.frame, dataset.config, dataset.split = frame, config, "train"
    dataset.valid_starts = None
    dataset._keep_contact_free_trajectories()
    windows = dataset._build_window_index()
    for window in windows:
        start = dataset._start_frame(window, 25)
        if window.row_index == 0:  # impulse between frames 7 and 8: no window may span them
            assert start + 7 <= 7 or start >= 8


def test_surface_targets_are_planes_in_the_anchor_frame():
    rotation = torch.tensor(Rotation.from_euler("xyz", [-100, 10, 30], degrees=True)
                            .as_matrix(), dtype=torch.float64)
    world_to_anchor = (torch.tensor([[0.2, -0.1, 1.5]], dtype=torch.float64),
                       rotation.transpose(0, 1)[None])
    batch = {"surface_normal": torch.tensor([[[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]]),
             "surface_point": torch.tensor([[[0.0, 0.0, 0.0], [-0.5, 0.0, 0.0]]]),
             "context_gap": torch.zeros(1, 4, 2)}
    targets = _surface_targets(batch, world_to_anchor)
    for surface, world_point in ((0, [0.7, -0.3, 0.0]), (1, [-0.5, 0.4, 0.9])):
        anchor_point = world_to_anchor[1][0] @ torch.tensor(world_point, dtype=torch.float64) \
            + world_to_anchor[0][0]
        on_plane = float(targets.normal[0, surface].double() @ anchor_point)
        assert on_plane == pytest.approx(float(targets.offset[0, surface]), abs=1e-6)


def test_isotropic_body_spins_steadily_and_a_box_precesses():
    position, linear = torch.zeros(1, 3), torch.tensor([[1.0, 0.0, 2.0]])
    gravity, angular = torch.tensor([[0.0, 0.0, -9.81]]), torch.tensor([[3.0, 1.0, 8.0]])
    rotation = so3_exp(torch.tensor([[0.4, 0.2, -0.3]]))
    horizons = torch.arange(1, 41, dtype=torch.float32)[None] * 0.01
    steady = rollout_world(position, rotation, linear, angular, gravity, torch.zeros(1, 3),
                           horizons)
    isotropic = rollout_torque_free(position, rotation, linear, angular, gravity,
                                    torch.eye(3)[None], horizons)
    torch.testing.assert_close(isotropic[0], steady[0], atol=1e-5, rtol=0)
    torch.testing.assert_close(isotropic[1], steady[1], atol=1e-4, rtol=0)

    inertia = torch.diag(torch.tensor([1.0, 2.0, 3.5]))[None].double()
    _, rotations = rollout_torque_free(position.double(), rotation.double(), linear.double(),
                                       angular.double(), gravity.double(), inertia,
                                       horizons.double(), substeps=20)
    assert not torch.allclose(rotations, steady[1].double(), atol=1e-2)  # it precesses


def test_torque_free_rollout_conserves_angular_momentum():
    from ball_world_model.geometry.se3 import torque_free_angular_acceleration

    inertia = torch.diag(torch.tensor([1.0, 2.0, 3.5], dtype=torch.float64))[None]
    rotation = so3_exp(torch.tensor([[0.4, 0.2, -0.3]], dtype=torch.float64))
    angular = torch.tensor([[3.0, 1.0, 8.0]], dtype=torch.float64)
    world = lambda r: r @ inertia @ r.transpose(-1, -2)  # noqa: E731
    momentum = (world(rotation) @ angular[..., None])[..., 0]
    energy = 0.5 * (angular[..., None].transpose(-1, -2) @ world(rotation) @ angular[..., None])
    step = 1.0e-4
    for _ in range(3000):  # 0.3 s, explicit midpoint
        middle = angular + 0.5 * step * torque_free_angular_acceleration(rotation, angular, inertia)
        middle_rotation = so3_exp(0.5 * step * angular) @ rotation
        rotation = so3_exp(step * middle) @ rotation
        angular = angular + step * torque_free_angular_acceleration(middle_rotation, middle,
                                                                    inertia)
    after = (world(rotation) @ angular[..., None])[..., 0]
    after_energy = 0.5 * (angular[..., None].transpose(-1, -2) @ world(rotation)
                          @ angular[..., None])
    assert torch.linalg.vector_norm(after - momentum) < 1e-3 * torch.linalg.vector_norm(momentum)
    assert float(after_energy) == pytest.approx(float(energy), rel=1e-3)


def _scene_observer() -> SE3Observer:
    return SE3Observer(SE3ObserverConfig(
        feature_channels=32, descriptor_dim=64, motion_dim=32, scene_dim=32, keypoints=4,
        keypoint_dim=8, normalisation="channel", object_readout="glimpse", glimpse_px=24,
        surface_slots=3, shape_latent_dim=8,
        standardisation={"shape_support": {"mean": [0.06], "std": [0.01]},
                         "shape_inertia": {"mean": [1.2e-3], "std": [3e-4]},
                         "surface_offset": {"mean": [0.4], "std": [0.3]}}))


def test_scene_outputs_and_the_derived_gap():
    model = _scene_observer().eval()
    output = model(torch.randn(2, 5, 3, 64, 64))
    assert output.surface_normal.shape == (2, 3, 3) and output.surface_offset.shape == (2, 3)
    torch.testing.assert_close(torch.linalg.vector_norm(output.surface_normal, dim=-1),
                               torch.ones(2, 3))
    assert output.shape_support.shape == (2, len(SUPPORT_DIRECTIONS))
    assert (output.shape_support > 0).all()
    assert (torch.linalg.eigvalsh(output.shape_inertia) > 0).all()
    poses = output.object.frame_poses
    frame, surface = 3, 1
    normal = output.surface_normal[:, surface]
    towards = -torch.einsum("bji,bj->bi", poses.rotation[:, frame], normal)
    extent = model.shape_support(output.shape_latent, towards[:, None])[:, 0]
    expected = (poses.position[:, frame] * normal).sum(-1) - output.surface_offset[:, surface] \
        - extent
    torch.testing.assert_close(output.object_gap[:, frame, surface], expected)


def test_scene_losses_vanish_for_perfect_outputs_and_grow_with_errors():
    normal = torch.nn.functional.normalize(torch.randn(2, 3, 3), dim=-1)
    offset, support = torch.randn(2, 3), torch.rand(2, 64) + 0.05
    inertia = torch.eye(3).expand(2, 3, 3) * 1e-3
    targets = SimpleNamespace(surfaces=SimpleNamespace(normal=normal, offset=offset),
                              shape=SimpleNamespace(support=support, inertia=inertia))
    scales = {"surface_offset": torch.ones(1), "shape_support": torch.ones(1),
              "shape_inertia": torch.ones(1)}
    perfect = SimpleNamespace(surface_normal=normal, surface_offset=offset,
                              shape_support=support, shape_inertia=inertia)
    terms = _scene_terms(perfect, targets, scales, LossSettings(), torch.zeros(()))
    assert all(float(value) < 1e-10 for value in terms.values())
    tilted = torch.nn.functional.normalize(normal + 0.05 * torch.randn(2, 3, 3), dim=-1)
    worse = SimpleNamespace(**{**vars(perfect), "surface_normal": tilted})
    angle = math.radians(2.0)
    assert float(_scene_terms(worse, targets, scales, LossSettings(),
                              torch.zeros(()))["surface_normal"]) > 0.01 * angle
