"""Symmetry-aware orientation loss: a body that looks identical under some rotations is scored
against the closest of its indistinguishable poses."""

from __future__ import annotations

import itertools
import json

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation
from test_recursive_observer import _observer
from test_targets_and_losses import CONTEXT, FUTURE, _batch

from ball_world_model.data.scene_geometry import SYMMETRY_SLOTS, load_symmetry_rotations
from ball_world_model.evaluation.evaluator import _window_tensors
from ball_world_model.models.observer import SE3ObserverConfig
from ball_world_model.models.recursive_observer import build_observer
from ball_world_model.training.losses import LossSettings, _symmetries_for, orientation_loss
from ball_world_model.training.targets import anchor_window_targets

SCALE = float(np.deg2rad(15.0))


def _cube_group() -> torch.Tensor:
    """The 24 proper signed permutation matrices: the rotations of a cube onto itself."""
    rotations = []
    for permutation in itertools.permutations(range(3)):
        for signs in itertools.product((1.0, -1.0), repeat=3):
            matrix = np.zeros((3, 3))
            for row, (column, sign) in enumerate(zip(permutation, signs, strict=True)):
                matrix[row, column] = sign
            if np.linalg.det(matrix) > 0:
                rotations.append(matrix)
    return torch.tensor(np.array(rotations), dtype=torch.float32)


def _random_rotations(count: int, seed: int) -> torch.Tensor:
    return torch.tensor(Rotation.random(count, random_state=seed).as_matrix(), dtype=torch.float32)


def _padded(group: torch.Tensor, batch: int) -> torch.Tensor:
    padded = torch.eye(3).repeat(SYMMETRY_SLOTS, 1, 1)
    padded[: len(group)] = group
    return padded.expand(batch, -1, -1, -1)


def test_every_symmetric_pose_scores_zero_and_a_plain_loss_does_not():
    group = _cube_group()
    assert len(group) == 24
    truth = _random_rotations(4, 0)[:, None].expand(-1, 6, -1, -1)  # [B, T, 3, 3]
    for symmetry in group:
        equivalent = truth @ symmetry
        assert float(orientation_loss(equivalent, truth, SCALE, _padded(group, 4))) < 1e-10
    assert float(orientation_loss(truth @ group[5], truth, SCALE)) > 1.0


def test_closest_pose_sets_the_loss_and_the_identity_group_is_the_plain_loss():
    group = _cube_group()
    truth = _random_rotations(3, 1)[:, None]
    small = torch.tensor(
        Rotation.from_rotvec([0.02, -0.01, 0.015]).as_matrix(), dtype=torch.float32
    )
    prediction = truth @ group[7] @ small  # a small error away from one equivalent pose
    plain_to_that_pose = orientation_loss(prediction, truth @ group[7], SCALE)
    torch.testing.assert_close(
        orientation_loss(prediction, truth, SCALE, _padded(group, 3)), plain_to_that_pose
    )
    other = _random_rotations(3, 2)[:, None]
    torch.testing.assert_close(
        orientation_loss(other, truth, SCALE, _padded(torch.eye(3)[None], 3)),
        orientation_loss(other, truth, SCALE),
    )


def test_gradient_is_finite_and_pulls_towards_the_closest_equivalent_pose():
    group = _cube_group()
    truth = _random_rotations(2, 3)[:, None]
    prediction = (truth @ group[11] @ torch.tensor(
        Rotation.from_rotvec([0.1, 0.2, -0.1]).as_matrix(), dtype=torch.float32
    )).clone().requires_grad_(True)
    loss = orientation_loss(prediction, truth, SCALE, _padded(group, 2))
    loss.backward()
    assert torch.isfinite(prediction.grad).all() and prediction.grad.abs().sum() > 0
    stepped = prediction.detach() - 1e-2 * prediction.grad
    assert float(orientation_loss(stepped, truth, SCALE, _padded(group, 2))) < float(loss)


def test_loader_pads_the_group_and_treats_the_sphere_and_missing_files(tmp_path):
    cube = _cube_group()
    for name, symmetries in (("cube", cube.tolist()), ("sphere", None)):
        rendered = tmp_path / name / "rendered"
        rendered.mkdir(parents=True)
        (rendered / "appearance.json").write_text(json.dumps({"symmetry_rotations": symmetries}))
    padded = load_symmetry_rotations(str(tmp_path / "cube" / "trajectories.h5"))
    assert padded.shape == (SYMMETRY_SLOTS, 3, 3)
    np.testing.assert_allclose(padded, cube.numpy(), atol=1e-6)
    sphere = load_symmetry_rotations(str(tmp_path / "sphere" / "trajectories.h5"))
    np.testing.assert_allclose(sphere, np.repeat(np.eye(3)[None], SYMMETRY_SLOTS, axis=0))
    assert load_symmetry_rotations(str(tmp_path / "missing" / "trajectories.h5")) is None


def test_targets_carry_the_group_and_the_symmetric_loss_needs_it():
    batch = _batch()
    assert anchor_window_targets(batch, FUTURE).symmetries is None
    batch["symmetry_rotations"] = _padded(_cube_group(), 2).double()
    targets = anchor_window_targets(batch, FUTURE)
    assert targets.symmetries.shape == (2, SYMMETRY_SLOTS, 3, 3)
    assert _symmetries_for(targets, LossSettings(orientation="symmetric")) is targets.symmetries
    assert _symmetries_for(targets, LossSettings()) is None
    with pytest.raises(ValueError, match="symmetry rotations"):
        _symmetries_for(
            anchor_window_targets(_batch(), FUTURE), LossSettings(orientation="symmetric")
        )


def test_evaluator_scores_orientation_modulo_each_windows_own_group():
    model = _observer().eval()
    batch_observer = build_observer(
        SE3ObserverConfig(**{**model.config.__dict__, "object_estimator": "batch"})
    ).eval()
    batch = _batch()
    batch["focal_length_px"] = torch.full((2,), 60.0, dtype=torch.float64)
    batch["context_rgb"] = torch.randn(2, CONTEXT, 3, 64, 64)
    # window 0: a cube (24 poses); window 1: a body without symmetry (identity only)
    group = _padded(_cube_group(), 2).clone()
    group[1] = torch.eye(3).expand(SYMMETRY_SLOTS, -1, -1)
    batch["symmetry_rotations"] = group.double()
    with torch.no_grad():
        output = batch_observer(batch["context_rgb"], batch["context_time"].float(),
                                batch["focal_length_px"])
        records = _window_tensors(output, anchor_window_targets(batch, FUTURE), batch)
    symmetric, plain = records["symmetric_orientation_error_deg"], records["orientation_error_deg"]
    assert (symmetric <= plain + 1e-4).all()
    torch.testing.assert_close(symmetric[1], plain[1], atol=1e-4, rtol=1e-4)
