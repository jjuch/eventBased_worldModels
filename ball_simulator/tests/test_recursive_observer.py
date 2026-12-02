"""Recursive observer: shapes, a valid belief, smoothing that never adds uncertainty, finite losses
and gradients through the frame-by-frame filter."""

from __future__ import annotations

import torch
from test_targets_and_losses import CONTEXT, FUTURE, _batch

from ball_world_model.models.observer import SE3ObserverConfig
from ball_world_model.models.recursive_observer import RecursiveSE3Observer, build_observer
from ball_world_model.training.losses import LossSettings, observer_losses
from ball_world_model.training.targets import anchor_window_targets


def _observer() -> RecursiveSE3Observer:
    torch.manual_seed(0)
    return build_observer(SE3ObserverConfig(
        feature_channels=32, descriptor_dim=64, motion_dim=32, scene_dim=32, keypoints=4,
        keypoint_dim=8, normalisation="channel", object_readout="glimpse", glimpse_px=24,
        object_estimator="recursive", recurrent_dim=32, locator_frames=2,
        standardisation={
            "object_in_camera_position": {"mean": [0.0, 0.0, 1.0], "std": [0.1, 0.1, 0.3]},
            "object_angular_velocity": {"mean": [0.0] * 3, "std": [20.0] * 3},
            "object_linear_velocity": {"mean": [0.0] * 3, "std": [1.0] * 3},
        },
    ))


def test_the_belief_is_valid_and_smoothing_never_adds_uncertainty():
    model = _observer().eval()
    frames = 7
    with torch.no_grad():
        output = model(
            torch.randn(2, frames, 3, 64, 64),
            torch.arange(frames, dtype=torch.float32).expand(2, -1) * 0.01,
            torch.full((2,), 60.0),
        )
    belief = output.object_belief
    assert isinstance(model, RecursiveSE3Observer)
    assert output.object.frame_poses.position.shape == (2, frames, 3)
    assert output.object.interval_twists.angular.shape == (2, frames - 1, 3)
    assert belief.smoothed_covariance.shape == (2, frames, 18, 18)
    assert belief.measured_in_camera.position.shape == (2, 2, frames, 3)
    assert belief.measured_twist.shape == (2, 2, frames - 1, 6)
    assert (torch.linalg.eigvalsh(belief.smoothed_covariance) > 0).all()
    assert (belief.consistency >= 0).all()
    smoothed = belief.smoothed_covariance.diagonal(dim1=-2, dim2=-1)
    forward = belief.forward_covariance.diagonal(dim1=-2, dim2=-1)
    assert (smoothed <= forward * (1 + 1e-9)).all()
    # The last frame has no future: the reported state is the forward filter's.
    torch.testing.assert_close(smoothed[:, -1], forward[:, -1])
    torch.testing.assert_close(
        output.object.current.pose.position, belief.forward_position[:, -1]
    )


def test_losses_and_gradients_are_finite():
    model = _observer().train()
    batch = _batch()
    batch["focal_length_px"] = torch.full((2,), 60.0, dtype=torch.float64)
    images = torch.randn(2, CONTEXT, 3, 64, 64)
    batch["context_rgb"] = images
    output = model(images, batch["context_time"].float(), batch["focal_length_px"])
    targets = anchor_window_targets(batch, FUTURE)
    total, components = observer_losses(
        output, targets, model.scales(), LossSettings(rollout_steps=FUTURE)
    )
    for name in ("measurement_pose", "measurement_twist", "measurement_pose_likelihood",
                 "measurement_twist_likelihood", "belief_smoothed", "belief_forward"):
        assert torch.isfinite(components[name]), name
        assert components[name] != 0, name
    total.backward()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    assert all(torch.isfinite(g).all() for g in gradients)
    assert model.process_noise_head.weight.grad.abs().sum() > 0
    assert model.recurrent.weight_hh.grad.abs().sum() > 0


def test_evaluator_reports_calibration_by_frame_and_consistency():
    from ball_world_model.evaluation.evaluator import _belief_summary, _window_tensors

    model = _observer().eval()
    batch = _batch()
    batch["focal_length_px"] = torch.full((2,), 60.0, dtype=torch.float64)
    batch["context_rgb"] = torch.randn(2, CONTEXT, 3, 64, 64)
    with torch.no_grad():
        output = model(batch["context_rgb"], batch["context_time"].float(),
                       batch["focal_length_px"])
        records = _window_tensors(output, anchor_window_targets(batch, FUTURE), batch)
    summary = _belief_summary({key: value.float().numpy() for key, value in records.items()})
    coverage = summary["coverage_last_frame"]
    assert set(coverage) == {"all", "orientation", "position", "angular_velocity",
                             "linear_velocity"}
    assert 0.0 <= coverage["all"]["within_1_sigma"] <= coverage["all"]["within_2_sigma"] <= 1.0
    assert len(summary["median_by_frame"]["position_error"]) == CONTEXT
    assert summary["consistency_per_dof"]["median"] >= 0.0
