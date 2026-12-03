"""Rollout overlays drawn with the true body, and orientation errors modulo symmetry in the
evaluator's rollout records."""

from __future__ import annotations

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from test_recursive_observer import _observer
from test_symmetric_orientation import _cube_group, _padded
from test_targets_and_losses import CONTEXT, FUTURE, _batch

from ball_simulator.trajectories.config import ShapeConfig
from ball_simulator.trajectories.shapes import build_shape
from ball_world_model.data.scene_geometry import SUPPORT_DIRECTIONS, SYMMETRY_SLOTS
from ball_world_model.evaluation.evaluator import _window_tensors
from ball_world_model.evaluation.plots import (
    OverlayBody,
    polyhedron_edges,
    rollout_overlay_plots,
    support_polytope,
    symmetric_angle_deg,
)
from ball_world_model.models.observer import SE3ObserverConfig
from ball_world_model.models.recursive_observer import build_observer
from ball_world_model.training.targets import anchor_window_targets


def _cube_vertices() -> np.ndarray:
    return np.asarray(build_shape(ShapeConfig(kind="cube", dimensions=[0.1] * 3), 0.05).vertices)


def test_cube_has_twelve_edges_without_face_diagonals():
    edges = polyhedron_edges(_cube_vertices())
    assert len(edges) == 12
    for first, second, _, _ in edges:
        length = np.linalg.norm(_cube_vertices()[first] - _cube_vertices()[second])
        assert abs(length - 0.1) < 1e-9


def test_support_polytope_reproduces_the_extents_it_was_cut_from():
    vertices = _cube_vertices()
    support = (SUPPORT_DIRECTIONS @ vertices.T).max(axis=1)
    polytope = support_polytope(support, SUPPORT_DIRECTIONS)
    # Every plane touches the cube, so the polytope has the same extent in every direction.
    np.testing.assert_allclose((SUPPORT_DIRECTIONS @ polytope.T).max(axis=1), support, atol=1e-9)
    # The polytope contains the cube: no cube vertex lies outside any of its planes.
    assert ((SUPPORT_DIRECTIONS @ vertices.T) <= support[:, None] + 1e-9).all()


def test_symmetric_angle_ignores_symmetry_rotations():
    group = _cube_group().numpy()
    rotation = Rotation.from_rotvec([0.3, -0.2, 0.5]).as_matrix()
    for symmetry in group:
        assert symmetric_angle_deg(rotation, rotation @ symmetry, group) < 1e-4
    turned = Rotation.from_rotvec([0.0, 0.0, np.radians(10.0)]).as_matrix() @ rotation
    assert abs(symmetric_angle_deg(turned, rotation, group) - 10.0) < 1e-4


def _records(estimator: str) -> dict[str, np.ndarray]:
    model = _observer().eval()
    observer = build_observer(
        SE3ObserverConfig(**{**model.config.__dict__, "object_estimator": estimator})
    ).eval()
    batch = _batch()
    batch["focal_length_px"] = torch.full((2,), 60.0, dtype=torch.float64)
    batch["context_rgb"] = torch.randn(2, CONTEXT, 3, 64, 64)
    group = _padded(_cube_group(), 2).clone()
    group[1] = torch.eye(3).expand(SYMMETRY_SLOTS, -1, -1)  # window 1 has no symmetry
    batch["symmetry_rotations"] = group.double()
    with torch.no_grad():
        output = observer(batch["context_rgb"], batch["context_time"].float(),
                          batch["focal_length_px"])
        records = _window_tensors(output, anchor_window_targets(batch, FUTURE), batch)
    return {key: value.float().numpy() for key, value in records.items()}


def test_rollout_errors_modulo_symmetry_never_exceed_the_plain_ones():
    records = _records("batch")
    for prefix in ("rollout_current", "rollout_first"):
        for variant in ("", "no_acceleration_", "gravity_only_"):
            symmetric = records[f"{prefix}_{variant}symmetric_orientation_error_deg"]
            plain = records[f"{prefix}_{variant}orientation_error_deg"]
            assert symmetric.shape == plain.shape
            assert (symmetric <= plain + 1e-2).all()
            # identity group only: the plain error (to float32 precision of arccos near 180 deg)
            np.testing.assert_allclose(symmetric[1], plain[1], atol=1e-2)
    assert records["frame_symmetric_orientation_error_deg"].shape == (2, CONTEXT)


def test_overlays_draw_the_true_body_and_the_belief(tmp_path):
    records = _records("recursive")
    assert records["belief_crop_centre"].shape == (2, CONTEXT, 2)
    assert records["belief_position_covariance"].shape == (2, CONTEXT, 3, 3)
    records |= {"trajectory_id": np.array(["cube/1", "sphere/2"]),
                "camera_mode": np.array(["static", "drift"]),
                "pred_shape_support": np.full((2, len(SUPPORT_DIRECTIONS)), 0.06)}
    images = np.zeros((2, CONTEXT + FUTURE, 64, 64, 3), dtype=np.uint8)
    bodies = [
        OverlayBody(_cube_vertices(), None, _cube_group().numpy()),
        OverlayBody(np.zeros((0, 3)), 0.05, np.eye(3)[None]),
    ]
    rollout_overlay_plots(tmp_path, records, images, [0, 1], bodies, focal_length_px=60.0,
                          panels_per_row=3)
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "overlay_cube__1.png", "overlay_sphere__2.png"]
