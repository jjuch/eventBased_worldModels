"""Observer losses for two bodies (camera and object) in the anchor frame.

Every term is dimensionless and O(1) when errors are of typical size:

    position, linear/angular velocity, linear/angular acceleration:
        squared error divided by the training-set std of that quantity and body
    orientation:
        squared angle (chordal surrogate) divided by orientation_scale^2; with
        orientation: symmetric the object's orientation (pose, rollout, measurements) is
        scored against the closest of its indistinguishable poses
    pose terms:
        the object's pose relative to the camera (the observable pose) and the camera's pose
        relative to the anchor for every context frame but the last, which is identity by
        construction
    rollout:
        each body's current state is propagated with constant acceleration to the future frames
        (valid in the anchor frame, which is inertial); errors are scaled like the pose terms.
        With a shape latent, the object's rotation follows the torque-free Euler equations with
        the decoded inertia instead (free flight: no force but gravity, no torque)
    kinematic (twist-acceleration consistency):
        the velocity change between neighbouring intervals must match the accelerations
    gravity:
        direction error 2 (1 - cos angle) / gravity_scale^2, plus the magnitude error divided by
        the RMS std of the object's linear acceleration (gravity is an acceleration)
    locator ("glimpse" read-out only):
        KL divergence (nats) from a Gaussian heatmap of LOCATOR_SIGMA_CELLS feature cells around
        the projected object origin to the locator's softmax; zero when they match
    pose_twist (pose-twist consistency):
        exp(dt omega_hat[k]) R_hat[k] against R_hat[k+1] and (p_hat[k+1] - p_hat[k]) / dt against
        v_hat[k], per body; the object uses its derived anchor-frame poses, so gradients reach the
        camera pose, the object pose relative to the camera and the twists

    surfaces (surface_slots > 0):
        plane normal 2 (1 - cos angle) / surface_normal_scale^2, plus the offset error divided by
        its training-set std. The gap to each surface is derived, not supervised.
    shape (shape_latent_dim > 0):
        extent along the support directions and inertia per unit mass, each divided by its
        training-set std
    measurement (recursive observer):
        the raw per-frame pose and per-interval twist measurements of both passes against their
        targets (scaled like the pose and twist terms), plus the Gaussian negative log-likelihood
        of the errors under each measurement's predicted variance, with the error detached so
        that this part trains only the variances
    belief (recursive observer):
        Gaussian negative log-likelihood, per dimension, of the true state under the belief:
        the pose at every frame under the reported (smoothed) covariance, and pose and twist
        under the forward filter's covariance. Errors are detached: it calibrates the
        covariances (process and measurement noise), the means are trained by the other terms.
        Errors are in units of orientation_scale and the training-set stds.

Composition consistency needs no loss: the object's anchor-frame pose is *derived* as
T_anchor_camera ∘ T_camera_object, so it holds by construction.

No force law appears anywhere: acceleration and gravity are free outputs.

The total is
    pose * (object + camera pose) + twist * (object + camera twist)
    + acceleration * (object + camera acceleration) + rollout * (object + camera rollout)
    + kinematic * (object + camera kinematic) + gravity * (direction + magnitude)
    + pose_twist * (object + camera pose-twist) + locator * locator
    + surfaces * (normal + offset) + shape * (extent + inertia)
    + measurement * (pose + twist + their likelihoods) + belief * (smoothed + forward likelihood)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from ball_world_model.geometry.se3 import (
    chordal_angle_squared,
    rollout_torque_free,
    rollout_world,
    rotation_angle,
    so3_exp,
)
from ball_world_model.models.belief import rotation_log
from ball_world_model.models.glimpse import gaussian_window
from ball_world_model.models.recursive_observer import ROTATION_UNIT_RAD
from ball_world_model.models.state import BodyPrediction, ObserverPrediction

from .targets import AnchorWindowTargets, BodyTargets, FuturePoses

BODIES = ("object", "camera")
# Width of the locator's target heatmap in feature cells (16 px). A heatmap target, not a
# regression of the soft-argmax centre: from a near-uniform softmax over h x w cells the centre
# moves only once one cell dominates, and a short run with centre regression did not learn.
LOCATOR_SIGMA_CELLS = 1.0


@dataclass(frozen=True)
class LossSettings:
    pose: float = 1.0
    twist: float = 1.0
    acceleration: float = 1.0
    rollout: float = 0.1
    rollout_steps: int = 5
    orientation_scale_deg: float = 5.0
    kinematic: float = 0.0
    gravity: float = 1.0
    gravity_scale_deg: float = 5.0
    pose_twist: float = 0.0
    locator: float = 1.0
    surfaces: float = 1.0
    surface_normal_scale_deg: float = 2.0
    shape: float = 1.0
    measurement: float = 1.0
    belief: float = 1.0
    orientation: str = "chordal"

    @property
    def orientation_scale_rad(self) -> float:
        return math.radians(self.orientation_scale_deg)

    @property
    def surface_normal_scale_rad(self) -> float:
        return math.radians(self.surface_normal_scale_deg)

    @property
    def gravity_scale_rad(self) -> float:
        return math.radians(self.gravity_scale_deg)


def scaled_mse(prediction: Tensor, target: Tensor, scale: Tensor) -> Tensor:
    return ((prediction - target) / scale).square().mean()


def orientation_loss(
    prediction: Tensor, target: Tensor, scale_rad: float, symmetries: Tensor | None = None
) -> Tensor:
    """Squared chordal angle over scale^2, rotations [B, ..., 3, 3] (body to frame).

    With symmetries [B, G, 3, 3] (body-frame rotations S under which the body looks identical,
    identity-padded) the target is every equivalent orientation R S and the loss takes the
    closest: an unmarked cube asks for one of its 24 indistinguishable poses, not for the
    average of them.
    """
    if symmetries is None:
        return chordal_angle_squared(prediction, target).mean() / scale_rad**2
    batch = prediction.shape[0]
    prediction, target = prediction.reshape(batch, -1, 3, 3), target.reshape(batch, -1, 3, 3)
    equivalent = target[:, :, None] @ symmetries[:, None]
    return chordal_angle_squared(prediction[:, :, None], equivalent).amin(dim=-1).mean() / (
        scale_rad**2
    )


def kinematic_consistency(
    rates: Tensor, accelerations: Tensor, dt: Tensor, velocity_scale: Tensor
) -> Tensor:
    """Mismatch between the velocity change across neighbouring intervals and the accelerations.

    rates [B, I, 3] interval-mean velocities, accelerations [B, I, 3] interval-mean accelerations,
    dt [B, I]. Interval means sit at interval centres, dt_centre = (dt[k] + dt[k+1]) / 2 apart;
    under a linearly varying acceleration the velocity change between them is
    dt_centre * (a[k] + a[k+1]) / 2. The error is a velocity, scaled by the velocity std.

    Assumes the acceleration varies smoothly between neighbouring intervals. That fails across a
    contact, where the velocity jumps; this term will need masking at contacts.
    """
    centre_dt = 0.5 * (dt[:, 1:] + dt[:, :-1]).unsqueeze(-1)
    velocity_change = rates[:, 1:] - rates[:, :-1]
    implied_change = centre_dt * 0.5 * (accelerations[:, 1:] + accelerations[:, :-1])
    return scaled_mse(velocity_change, implied_change, velocity_scale)


def pose_twist_consistency(
    body: BodyPrediction, dt: Tensor, velocity_scale: Tensor, orientation_scale_rad: float
) -> tuple[Tensor, Tensor]:
    """(rotation term, translation term) of one body's pose-twist consistency, dimensionless.

    Rotation: chordal distance between exp(dt omega[k]) R[k] and R[k+1], over orientation_scale^2
    (chordal instead of the geodesic angle: finite gradients at zero error). Translation:
    (p[k+1] - p[k]) / dt against v[k], over the velocity std. Both use interval means, for which
    one step is exact.
    """
    poses, twists = body.frame_poses, body.interval_twists
    step = so3_exp(dt.unsqueeze(-1) * twists.angular)
    rotation = orientation_loss(
        step @ poses.rotation[:, :-1], poses.rotation[:, 1:], orientation_scale_rad
    )
    mean_velocity = (poses.position[:, 1:] - poses.position[:, :-1]) / dt.unsqueeze(-1)
    translation = scaled_mse(mean_velocity, twists.linear, velocity_scale)
    return rotation, translation


def _rollout(
    body: BodyPrediction,
    future: FuturePoses,
    position_scale: Tensor,
    orientation_scale_rad: float,
    inertia: Tensor | None = None,
    symmetries: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """inertia [B, 3, 3] (body frame): rotate torque-free instead of with constant angular
    acceleration. symmetries: see orientation_loss."""
    state = body.current
    if inertia is None:
        position, rotation = rollout_world(
            state.pose.position, state.pose.rotation, state.twist.linear, state.twist.angular,
            state.acceleration.linear, state.acceleration.angular, future.horizons)
    else:
        position, rotation = rollout_torque_free(
            state.pose.position, state.pose.rotation, state.twist.linear, state.twist.angular,
            state.acceleration.linear, inertia, future.horizons)
    return (
        scaled_mse(position, future.position, position_scale),
        orientation_loss(rotation, future.rotation, orientation_scale_rad, symmetries),
    )


def _motion_terms(
    name: str, body: BodyPrediction, target: BodyTargets, scales: dict[str, Tensor]
) -> dict[str, Tensor]:
    terms = {}
    for kind in ("linear", "angular"):
        terms[f"{name}_{kind}_velocity"] = scaled_mse(
            getattr(body.interval_twists, kind),
            getattr(target, f"interval_{kind}_velocity"),
            scales[f"{name}_{kind}_velocity"],
        )
        terms[f"{name}_{kind}_acceleration"] = scaled_mse(
            getattr(body.interval_accelerations, kind),
            getattr(target, f"interval_{kind}_acceleration"),
            scales[f"{name}_{kind}_acceleration"],
        )
    return terms


def locator_loss(weights: Tensor, target_centres: Tensor | None) -> Tensor:
    """KL(target heatmap || locator softmax), weights [B, T, h, w], target centres [B, T, 2] in
    image coordinates."""
    if target_centres is None:
        raise ValueError(
            "The glimpse read-out needs the projected object centre: the data config has no "
            "focal_length_px (rebuild the effective configs with ball_project)."
        )
    height, width = weights.shape[-2:]
    target = gaussian_window(target_centres.flatten(0, 1), height, width, LOCATOR_SIGMA_CELLS)
    predicted = weights.flatten(0, 1)
    tiny = 1.0e-12
    divergence = target * (torch.log(target + tiny) - torch.log(predicted + tiny))
    return divergence.sum(dim=(-2, -1)).mean()


def gravity_losses(
    prediction: Tensor, target: Tensor, magnitude_scale: Tensor, scale_rad: float
) -> tuple[Tensor, Tensor]:
    """(direction, magnitude) losses of the gravity vector [B, 3], dimensionless."""
    cosine = torch.nn.functional.cosine_similarity(prediction, target, dim=-1)
    direction = (2.0 * (1.0 - cosine)).mean() / scale_rad**2
    magnitude_error = torch.linalg.vector_norm(prediction, dim=-1) - torch.linalg.vector_norm(
        target, dim=-1
    )
    return direction, (magnitude_error / magnitude_scale).square().mean()


def observer_losses(
    prediction: ObserverPrediction,
    targets: AnchorWindowTargets,
    scales: dict[str, Tensor],
    settings: LossSettings,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Total loss and its components; ``targets`` must hold settings.rollout_steps future frames."""
    zero = prediction.gravity.new_zeros(())
    orientation_scale = settings.orientation_scale_rad
    camera_poses = prediction.camera.frame_poses

    symmetries = _symmetries_for(targets, settings)
    components = {
        "object_position": scaled_mse(
            prediction.object_in_camera.position,
            targets.object_in_camera.position,
            scales["object_in_camera_position"],
        ),
        "object_orientation": orientation_loss(
            prediction.object_in_camera.rotation,
            targets.object_in_camera.rotation,
            orientation_scale,
            symmetries,
        ),
        "camera_position": scaled_mse(
            camera_poses.position[:, :-1],
            targets.camera.frame_position[:, :-1],
            scales["camera_position"],
        ),
        "camera_orientation": orientation_loss(
            camera_poses.rotation[:, :-1], targets.camera.frame_rotation[:, :-1], orientation_scale
        ),
        **_motion_terms("object", prediction.object, targets.object, scales),
        **_motion_terms("camera", prediction.camera, targets.camera, scales),
    }
    components["object_locator"] = (
        locator_loss(prediction.object_locator_weights, targets.object_image_centre)
        if prediction.object_locator_weights is not None
        else zero
    )
    magnitude_scale = scales["object_linear_acceleration"].square().mean().sqrt()
    components["gravity_direction"], components["gravity_magnitude"] = gravity_losses(
        prediction.gravity, targets.gravity, magnitude_scale, settings.gravity_scale_rad
    )

    position_scales = {
        "object": scales["object_in_camera_position"],
        "camera": scales["camera_position"],
    }
    futures = {"object": targets.object_future, "camera": targets.camera_future}
    for name in BODIES:
        body = getattr(prediction, name)
        velocity_scale = (scales[f"{name}_linear_velocity"], scales[f"{name}_angular_velocity"])
        components[f"{name}_rollout_position"], components[f"{name}_rollout_orientation"] = (
            _rollout(body, futures[name], position_scales[name], orientation_scale,
                     prediction.shape_inertia if name == "object" else None,
                     symmetries if name == "object" else None)
            if settings.rollout > 0
            else (zero, zero)
        )
        components[f"{name}_kinematic_linear"], components[f"{name}_kinematic_angular"] = (
            (
                kinematic_consistency(
                    body.interval_twists.linear,
                    body.interval_accelerations.linear,
                    prediction.interval_dt,
                    velocity_scale[0],
                ),
                kinematic_consistency(
                    body.interval_twists.angular,
                    body.interval_accelerations.angular,
                    prediction.interval_dt,
                    velocity_scale[1],
                ),
            )
            if settings.kinematic > 0
            else (zero, zero)
        )
        components[f"{name}_pose_twist_rotation"], components[f"{name}_pose_twist_translation"] = (
            pose_twist_consistency(
                body, prediction.interval_dt, velocity_scale[0], orientation_scale
            )
            if settings.pose_twist > 0
            else (zero, zero)
        )

    components.update(_scene_terms(prediction, targets, scales, settings, zero))
    components.update(_belief_terms(prediction, targets, scales, settings, zero))

    def both(*suffixes: str) -> Tensor:
        return sum(components[f"{name}_{suffix}"] for name in BODIES for suffix in suffixes)

    total = (
        settings.pose * both("position", "orientation")
        + settings.twist * both("linear_velocity", "angular_velocity")
        + settings.acceleration * both("linear_acceleration", "angular_acceleration")
        + settings.rollout * both("rollout_position", "rollout_orientation")
        + settings.kinematic * both("kinematic_linear", "kinematic_angular")
        + settings.gravity * (components["gravity_direction"] + components["gravity_magnitude"])
        + settings.pose_twist * both("pose_twist_rotation", "pose_twist_translation")
        + settings.locator * components["object_locator"]
        + settings.surfaces * (components["surface_normal"] + components["surface_offset"])
        + settings.shape * (components["shape_support"] + components["shape_inertia"])
        + settings.measurement * sum(
            components[name]
            for name in (
                "measurement_pose", "measurement_twist",
                "measurement_pose_likelihood", "measurement_twist_likelihood",
            )
        )
        + settings.belief * (components["belief_smoothed"] + components["belief_forward"])
    )
    return total, components


def loss_groups(components: dict[str, Tensor], settings: LossSettings) -> dict[str, Tensor]:
    """The weighted loss terms of observer_losses, gathered by what they teach (for monitoring
    which term drives the updates); terms the model does not have are left out."""
    weighted = {
        "object_position": settings.pose * components["object_position"],
        "object_orientation": settings.pose * components["object_orientation"],
        "object_twist": settings.twist * (
            components["object_linear_velocity"] + components["object_angular_velocity"]),
        "object_acceleration": settings.acceleration * (
            components["object_linear_acceleration"] + components["object_angular_acceleration"]),
        "camera": settings.pose * (components["camera_position"]
                                   + components["camera_orientation"])
        + settings.twist * (components["camera_linear_velocity"]
                            + components["camera_angular_velocity"])
        + settings.acceleration * (components["camera_linear_acceleration"]
                                   + components["camera_angular_acceleration"]),
        "rollout": settings.rollout * sum(
            components[f"{body}_rollout_{kind}"]
            for body in BODIES for kind in ("position", "orientation")),
        "kinematic": settings.kinematic * sum(
            components[f"{body}_kinematic_{kind}"]
            for body in BODIES for kind in ("linear", "angular")),
        "gravity": settings.gravity * (
            components["gravity_direction"] + components["gravity_magnitude"]),
        "locator": settings.locator * components["object_locator"],
        "shape": settings.shape * (components["shape_support"] + components["shape_inertia"]),
        "measurement": settings.measurement * sum(components[name] for name in (
            "measurement_pose", "measurement_twist",
            "measurement_pose_likelihood", "measurement_twist_likelihood")),
        "belief": settings.belief * (components["belief_smoothed"] + components["belief_forward"]),
    }
    return {name: value for name, value in weighted.items() if value.requires_grad}


def gaussian_negative_log_likelihood(error: Tensor, covariance: Tensor) -> Tensor:
    """Mean over leading dimensions of 0.5 (e^T S^-1 e + log det S) / n for errors [..., n] and
    covariances [..., n, n] (float64, via Cholesky)."""
    factor = torch.linalg.cholesky(covariance)
    whitened = torch.linalg.solve_triangular(factor, error[..., None], upper=False).squeeze(-1)
    log_determinant = 2.0 * torch.log(factor.diagonal(dim1=-2, dim2=-1)).sum(-1)
    return (0.5 * (whitened.square().sum(-1) + log_determinant) / error.shape[-1]).mean()


def diagonal_negative_log_likelihood(error: Tensor, log_variance: Tensor) -> Tensor:
    """Mean of 0.5 (e^2 exp(-log_variance) + log_variance) per component."""
    return (0.5 * (error.square() * torch.exp(-log_variance) + log_variance)).mean()


def _belief_terms(
    prediction: ObserverPrediction,
    targets: AnchorWindowTargets,
    scales: dict[str, Tensor],
    settings: LossSettings,
    zero: Tensor,
) -> dict[str, Tensor]:
    """Measurement and belief terms of the recursive observer; zero for the batch observer."""
    names = (
        "measurement_pose", "measurement_twist", "measurement_pose_likelihood",
        "measurement_twist_likelihood", "belief_smoothed", "belief_forward",
    )
    terms = dict.fromkeys(names, zero)
    belief = prediction.object_belief
    if belief is None:
        return terms
    if settings.orientation != "chordal":
        raise NotImplementedError(
            "The recursive observer's measurement and belief terms assume one true orientation: "
            "its filter needs the measured orientation snapped to the pose nearest the "
            "prediction first. Use loss.orientation: chordal with it."
        )
    position_scale = scales["object_in_camera_position"]
    orientation_scale = settings.orientation_scale_rad

    # Raw pose measurements of both passes, relative to the camera, [B, 2, T].
    measured = belief.measured_in_camera
    true_position = targets.object_in_camera.position[:, None].expand_as(measured.position)
    true_rotation = targets.object_in_camera.rotation[:, None].expand_as(measured.rotation)
    terms["measurement_pose"] = scaled_mse(
        measured.position, true_position, position_scale
    ) + orientation_loss(measured.rotation, true_rotation, orientation_scale)
    pose_error = torch.cat(
        (
            rotation_log(true_rotation @ measured.rotation.detach().transpose(-1, -2))
            / ROTATION_UNIT_RAD,
            (true_position - measured.position.detach()) / position_scale,
        ),
        dim=-1,
    )
    terms["measurement_pose_likelihood"] = diagonal_negative_log_likelihood(
        pose_error, belief.measured_pose_log_variance
    )

    # Raw interval twist measurements (angular, linear), [B, 2, I, 6].
    true_twist = torch.cat(
        (targets.object.interval_angular_velocity, targets.object.interval_linear_velocity), -1
    )
    twist_units = torch.cat(
        (scales["object_angular_velocity"], scales["object_linear_velocity"])
    )
    twist_error = (true_twist[:, None] - belief.measured_twist) / twist_units
    terms["measurement_twist"] = twist_error.square().mean()
    terms["measurement_twist_likelihood"] = diagonal_negative_log_likelihood(
        twist_error.detach(), belief.measured_twist_log_variance
    )

    # The belief itself: the true state's likelihood, errors in standardised units.
    pose_units = torch.cat(
        (position_scale.new_full((3,), ROTATION_UNIT_RAD), position_scale)
    ).double()
    poses = prediction.object.frame_poses
    smoothed_error = torch.cat(
        (
            rotation_log(targets.object.frame_rotation @ poses.rotation.detach().transpose(-1, -2)),
            targets.object.frame_position - poses.position.detach(),
        ),
        dim=-1,
    ).double() / pose_units
    smoothed_covariance = belief.smoothed_covariance[..., :6, :6] / (
        pose_units[:, None] * pose_units[None, :]
    )
    terms["belief_smoothed"] = gaussian_negative_log_likelihood(
        smoothed_error, smoothed_covariance
    ).float()
    state_units = torch.cat((pose_units, twist_units.double()))
    forward_error = torch.cat(
        (
            rotation_log(
                targets.object.frame_rotation @ belief.forward_rotation.detach().transpose(-1, -2)
            ),
            targets.object.frame_position - belief.forward_position.detach(),
            targets.object.frame_angular_velocity - belief.forward_angular.detach(),
            targets.object.frame_linear_velocity - belief.forward_linear.detach(),
        ),
        dim=-1,
    ).double() / state_units
    forward_covariance = belief.forward_covariance[..., :12, :12] / (
        state_units[:, None] * state_units[None, :]
    )
    terms["belief_forward"] = gaussian_negative_log_likelihood(
        forward_error, forward_covariance
    ).float()
    return terms


def _symmetries_for(targets: AnchorWindowTargets, settings: LossSettings) -> Tensor | None:
    """The object's symmetry rotations when the loss is symmetric, else None."""
    if settings.orientation == "chordal":
        return None
    if targets.symmetries is None:
        raise ValueError("loss.orientation: symmetric needs the body's symmetry rotations: use a "
                         "manifest with trajectories_path and renders with an appearance.json.")
    return targets.symmetries


def _scene_terms(
    prediction: ObserverPrediction,
    targets: AnchorWindowTargets,
    scales: dict[str, Tensor],
    settings: LossSettings,
    zero: Tensor,
) -> dict[str, Tensor]:
    """Surface-plane and shape losses; zero for outputs the model does not have."""
    terms = dict.fromkeys(
        ("surface_normal", "surface_offset", "shape_support", "shape_inertia"), zero)
    if prediction.surface_normal is not None:
        if targets.surfaces is None:
            raise ValueError("The model estimates surfaces, but the data holds no scene geometry "
                             "(use a manifest with trajectories_path, see combine-manifests).")
        cosine = torch.nn.functional.cosine_similarity(
            prediction.surface_normal, targets.surfaces.normal, dim=-1)
        terms["surface_normal"] = (
            (2.0 * (1.0 - cosine)).mean() / settings.surface_normal_scale_rad**2)
        terms["surface_offset"] = scaled_mse(
            prediction.surface_offset, targets.surfaces.offset, scales["surface_offset"])
    if prediction.shape_support is not None:
        if targets.shape is None:
            raise ValueError("The model has a shape latent, but the data holds no true shape.")
        terms["shape_support"] = scaled_mse(
            prediction.shape_support, targets.shape.support, scales["shape_support"])
        terms["shape_inertia"] = scaled_mse(
            prediction.shape_inertia, targets.shape.inertia, scales["shape_inertia"])
    return terms


@torch.no_grad()
def physical_metrics(
    prediction: ObserverPrediction, targets: AnchorWindowTargets, image_width: int
) -> dict[str, Tensor]:
    """Errors in physical units for logging (anchor frame; object pose relative to the camera)."""

    def rmse(error: Tensor) -> Tensor:
        return error.square().sum(-1).mean().sqrt()

    metrics = {
        "object_position_rmse_m": rmse(
            prediction.object_in_camera.position - targets.object_in_camera.position
        ),
        "object_orientation_error_deg": torch.rad2deg(
            rotation_angle(prediction.object_in_camera.rotation, targets.object_in_camera.rotation)
        ).mean(),
        "camera_position_rmse_m": rmse(
            prediction.camera.frame_poses.position[:, :-1] - targets.camera.frame_position[:, :-1]
        ),
        "gravity_direction_error_deg": torch.rad2deg(
            torch.arccos(
                torch.nn.functional.cosine_similarity(
                    prediction.gravity, targets.gravity, dim=-1
                ).clamp(-1.0, 1.0)
            )
        ).mean(),
    }
    if prediction.object_image_centre is not None and targets.object_image_centre is not None:
        pixels_per_unit = (image_width - 1) / 2.0
        metrics["object_locator_error_px"] = pixels_per_unit * torch.linalg.vector_norm(
            prediction.object_image_centre - targets.object_image_centre, dim=-1
        ).mean()
    for name in BODIES:
        body, target = getattr(prediction, name), getattr(targets, name)
        metrics[f"{name}_linear_velocity_rmse_mps"] = rmse(
            body.interval_twists.linear - target.interval_linear_velocity
        )
        metrics[f"{name}_angular_velocity_rmse_radps"] = rmse(
            body.interval_twists.angular - target.interval_angular_velocity
        )
        metrics[f"{name}_linear_acceleration_rmse_mps2"] = rmse(
            body.interval_accelerations.linear - target.interval_linear_acceleration
        )
    if prediction.surface_normal is not None and targets.surfaces is not None:
        metrics["surface_normal_error_deg"] = unit_vector_angle_deg(
            prediction.surface_normal, targets.surfaces.normal).mean()
        metrics["surface_offset_error_m"] = (
            prediction.surface_offset - targets.surfaces.offset).abs().mean()
    if prediction.object_gap is not None and targets.surfaces is not None:
        metrics["object_gap_error_m"] = (
            prediction.object_gap[:, -1] - targets.surfaces.gap[:, -1]).abs().mean()
    if prediction.shape_support is not None and targets.shape is not None:
        metrics["shape_support_error_m"] = (
            prediction.shape_support - targets.shape.support).abs().mean()
    return metrics


def unit_vector_angle_deg(first: Tensor, second: Tensor) -> Tensor:
    """Angle (deg) between unit vectors [..., 3], via atan2 (accurate near zero)."""
    cross = torch.linalg.vector_norm(torch.linalg.cross(first, second, dim=-1), dim=-1)
    return torch.rad2deg(torch.atan2(cross, (first * second).sum(-1)))
