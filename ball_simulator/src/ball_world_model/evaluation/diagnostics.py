"""Diagnostics of why an observer's estimates are as good or bad as they are.

For every observer:
    per-frame pose errors and their split into a per-window bias and a frame-to-frame scatter,
    along the viewing ray and sideways (averaging over frames can remove the scatter, never the
    bias); position error at the last frame by true distance.

For the recursive observer additionally:
    1. single-frame measurement against the forward filter and the reported (smoothed) estimate,
       frame by frame: what filtering adds;
    2. bias and scatter of the raw measurements, as above;
    3. how evidence is weighed: actual measurement errors against their predicted sigmas (ratio 1
       when calibrated), the process-noise level per interval and the pose update's gain
       (correction / innovation: near 1 follows the image, near 0 the dynamics);
    4. crop tracking: distance between the crop read and the object's true image centre;
    5. calibration by frame: normalised squared error of the forward belief per component group,
       e^T P^-1 e / 3; its median is 0.79 for a calibrated belief (chi-squared, 3 degrees of
       freedom), larger when the belief is overconfident.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import Tensor

from ball_world_model.geometry.se3 import rotation_angle
from ball_world_model.models.belief import rotation_log
from ball_world_model.models.recursive_observer import ROTATION_UNIT_RAD
from ball_world_model.models.state import ObserverPrediction
from ball_world_model.training.targets import AnchorWindowTargets

# Component groups of the belief's 12 pose and twist components (models/belief.py order).
GROUPS = {"orientation": slice(0, 3), "position": slice(3, 6),
          "angular_velocity": slice(6, 9), "linear_velocity": slice(9, 12)}
# Upper edges (m) of the true-distance bins for the last-frame position error.
DISTANCE_BINS = (0.7, 1.0, 1.3, np.inf)


@torch.no_grad()
def diagnostic_records(
    prediction: ObserverPrediction,
    targets: AnchorWindowTargets,
    scales: dict[str, Tensor],
    image_width: int,
) -> dict[str, Tensor]:
    """Per-window diagnostic records (leading dimension B)."""
    true_position = targets.object_in_camera.position
    true_rotation = targets.object_in_camera.rotation
    records = {
        "diag_frame_position_error": prediction.object_in_camera.position - true_position,
        "diag_frame_orientation_error_deg": torch.rad2deg(
            rotation_angle(prediction.object_in_camera.rotation, true_rotation)
        ),
    }
    belief = prediction.object_belief
    if belief is None:
        return records
    measured = belief.measured_in_camera
    records["diag_measured_position_error"] = measured.position[:, 0] - true_position
    records["diag_measured_orientation_error_deg"] = torch.rad2deg(
        rotation_angle(measured.rotation[:, 0], true_rotation)
    )
    # Standardised measurement errors and predicted sigmas (forward pass): pose then twist.
    pose_error = torch.cat(
        (
            rotation_log(true_rotation @ measured.rotation[:, 0].transpose(-1, -2))
            / ROTATION_UNIT_RAD,
            (true_position - measured.position[:, 0]) / scales["object_in_camera_position"],
        ),
        dim=-1,
    )
    records["diag_pose_measurement_error_std"] = pose_error
    records["diag_pose_measurement_sigma_std"] = torch.exp(
        0.5 * belief.measured_pose_log_variance[:, 0]
    )
    twist_units = torch.cat((scales["object_angular_velocity"], scales["object_linear_velocity"]))
    true_twist = torch.cat(
        (targets.object.interval_angular_velocity, targets.object.interval_linear_velocity), -1
    )
    records["diag_twist_measurement_error_std"] = (
        true_twist - belief.measured_twist[:, 0]
    ) / twist_units
    records["diag_twist_measurement_sigma_std"] = torch.exp(
        0.5 * belief.measured_twist_log_variance[:, 0]
    )
    records["diag_process_log_variance"] = belief.process_log_variance[:, 0]

    innovation, correction = belief.pose_innovation[:, 0], belief.pose_correction[:, 0]
    gains = []
    for part in (slice(0, 3), slice(3, 6)):
        size = torch.linalg.vector_norm(innovation[..., part], dim=-1)
        gains.append(torch.linalg.vector_norm(correction[..., part], dim=-1) / size.clamp_min(1e-9))
    gain = torch.stack(gains, dim=-1)
    gain[:, 0] = float("nan")  # the first frame starts the belief: no prediction to correct
    records["diag_pose_gain"] = gain

    if targets.object_image_centre is not None:
        pixels = (image_width - 1) / 2.0
        records["diag_crop_distance_px"] = pixels * torch.linalg.vector_norm(
            belief.crop_centres[:, 0] - targets.object_image_centre, dim=-1
        )

    true = targets.object
    state_error = torch.cat(
        (
            rotation_log(
                true.frame_rotation.double() @ belief.forward_rotation.double().transpose(-1, -2)
            ),
            true.frame_position.double() - belief.forward_position.double(),
            true.frame_angular_velocity.double() - belief.forward_angular.double(),
            true.frame_linear_velocity.double() - belief.forward_linear.double(),
        ),
        dim=-1,
    )
    normalised = []
    for part in GROUPS.values():
        block = belief.forward_covariance[..., part, part]
        error = state_error[..., part]
        normalised.append(
            (error[..., None, :] @ torch.linalg.solve(block, error[..., None])).reshape(
                error.shape[:-1]
            ) / 3.0
        )
    records["diag_normalised_squared_error"] = torch.stack(normalised, dim=-1)
    return records


def _bias_and_scatter(error: np.ndarray, true_position: np.ndarray) -> dict[str, Any]:
    """Per-window split of position errors [N, T, 3] (camera frame) into the mean over frames
    (bias) and the RMS deviation from it (scatter), along the viewing ray and sideways; medians
    over windows, in m."""
    ray = true_position / np.linalg.norm(true_position, axis=-1, keepdims=True)
    along = (error * ray).sum(-1)
    sideways = error - along[..., None] * ray
    along_bias = along.mean(1)
    sideways_bias = sideways.mean(1)
    return {
        "along_ray_bias_m": float(np.median(np.abs(along_bias))),
        "along_ray_scatter_m": float(np.median(
            np.sqrt(((along - along_bias[:, None]) ** 2).mean(1)))),
        "sideways_bias_m": float(np.median(np.linalg.norm(sideways_bias, axis=-1))),
        "sideways_scatter_m": float(np.median(np.sqrt(
            (np.linalg.norm(sideways - sideways_bias[:, None], axis=-1) ** 2).mean(1)))),
    }


def _median_by_frame(values: np.ndarray) -> list[float | None]:
    """Median over windows per frame; None (JSON null) where a frame has no value."""
    with np.errstate(all="ignore"):
        medians = [np.nanmedian(column) if np.isfinite(column).any() else np.nan
                   for column in np.moveaxis(values, 1, 0)]
    return [float(value) if np.isfinite(value) else None for value in medians]


def diagnostic_summary(records: dict[str, np.ndarray], glimpse_px: int) -> dict[str, Any]:
    """Summary of the diagnostic records; see the module docstring."""
    if "diag_frame_position_error" not in records:
        return {}
    true_position = records["true_object_in_camera_position"]
    frame_error = records["diag_frame_position_error"]
    distance = np.linalg.norm(true_position[:, -1], axis=-1)
    last_error = np.linalg.norm(frame_error[:, -1], axis=-1)
    bins, lower = {}, 0.0
    for upper in DISTANCE_BINS:
        inside = (distance >= lower) & (distance < upper)
        label = f"{lower:.1f}-{upper:.1f} m" if np.isfinite(upper) else f"from {lower:.1f} m"
        bins[label] = {"windows": int(inside.sum()),
                       "median_position_error_m": (float(np.median(last_error[inside]))
                                                   if inside.any() else None)}
        lower = upper
    summary: dict[str, Any] = {
        "frame_poses": {
            "median_position_error_by_frame_m": _median_by_frame(
                np.linalg.norm(frame_error, axis=-1)),
            "median_orientation_error_by_frame_deg": _median_by_frame(
                records["diag_frame_orientation_error_deg"]),
            "bias_and_scatter": _bias_and_scatter(frame_error, true_position),
        },
        "last_frame_position_error_by_distance": bins,
    }
    if "diag_measured_position_error" not in records:
        return summary

    measured = records["diag_measured_position_error"]
    summary["measurements"] = {
        "median_position_error_by_frame_m": _median_by_frame(np.linalg.norm(measured, axis=-1)),
        "median_orientation_error_by_frame_deg": _median_by_frame(
            records["diag_measured_orientation_error_deg"]),
        "bias_and_scatter": _bias_and_scatter(measured, true_position),
    }

    def calibration(error: np.ndarray, sigma: np.ndarray) -> float:
        return float(np.sqrt(np.mean(error**2)) / np.sqrt(np.mean(sigma**2)))

    pose_error = records["diag_pose_measurement_error_std"]
    pose_sigma = records["diag_pose_measurement_sigma_std"]
    twist_error = records["diag_twist_measurement_error_std"]
    twist_sigma = records["diag_twist_measurement_sigma_std"]
    gain = records["diag_pose_gain"]
    summary["evidence"] = {
        "measurement_error_over_sigma": {
            "orientation": calibration(pose_error[..., :3], pose_sigma[..., :3]),
            "position": calibration(pose_error[..., 3:], pose_sigma[..., 3:]),
            "angular_velocity": calibration(twist_error[..., :3], twist_sigma[..., :3]),
            "linear_velocity": calibration(twist_error[..., 3:], twist_sigma[..., 3:]),
        },
        "median_process_log_variance_by_interval": {
            "angular_acceleration": _median_by_frame(
                records["diag_process_log_variance"][..., :3].mean(-1)),
            "linear_acceleration": _median_by_frame(
                records["diag_process_log_variance"][..., 3:].mean(-1)),
        },
        "median_pose_gain_by_frame": {
            "orientation": _median_by_frame(gain[..., 0]),
            "position": _median_by_frame(gain[..., 1]),
        },
    }
    if "diag_crop_distance_px" in records:
        crop = records["diag_crop_distance_px"]
        summary["crop_tracking"] = {
            "median_distance_by_frame_px": _median_by_frame(crop),
            "p95_distance_by_frame_px": np.percentile(crop, 95, axis=0).tolist(),
            "share_beyond_quarter_glimpse": float(np.mean(crop > glimpse_px / 4)),
            "share_beyond_half_glimpse": float(np.mean(crop > glimpse_px / 2)),
        }
    normalised = records["diag_normalised_squared_error"]
    summary["calibration_by_frame"] = {
        name: _median_by_frame(normalised[..., index]) for index, name in enumerate(GROUPS)
    }
    return summary
