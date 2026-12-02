"""Typed observer outputs.

Shape conventions: B = batch, T = context frames, I = T - 1 intervals between consecutive frames.
Poses, twists and accelerations are expressed in the window's anchor frame (the camera frame at
the last context frame, OpenCV axes) and measured relative to the static scene, except
``object_in_camera``, which is relative to the camera.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from ball_world_model.geometry.se3 import matrix_to_rotation_6d


@dataclass(frozen=True)
class Pose:
    """Position [..., 3] in m and body-to-frame rotation [..., 3, 3]."""

    position: Tensor
    rotation: Tensor

    def packed(self) -> Tensor:
        return torch.cat((self.position, matrix_to_rotation_6d(self.rotation)), dim=-1)


@dataclass(frozen=True)
class Twist:
    """Linear velocity [m/s] and angular velocity [rad/s], each [..., 3]."""

    linear: Tensor
    angular: Tensor

    def packed(self) -> Tensor:
        return torch.cat((self.linear, self.angular), dim=-1)


@dataclass(frozen=True)
class Acceleration:
    """Linear [m/s^2] and angular [rad/s^2] acceleration, each [..., 3]."""

    linear: Tensor
    angular: Tensor

    def packed(self) -> Tensor:
        return torch.cat((self.linear, self.angular), dim=-1)


@dataclass(frozen=True)
class KinematicState:
    """Second-order rigid-body state at one instant: g, xi and xi_dot."""

    pose: Pose
    twist: Twist
    acceleration: Acceleration


@dataclass(frozen=True)
class BodyPrediction:
    """One rigid body over a window, anchor frame, relative to the static scene.

    frame_poses             pose at every context frame, [B, T, ...]
    interval_twists         mean twist over every interval, [B, I, 3]
    interval_accelerations  mean acceleration over every interval, [B, I, 3]
    current                 instantaneous state at the last context frame (rollout start)
    """

    frame_poses: Pose
    interval_twists: Twist
    interval_accelerations: Acceleration
    current: KinematicState


@dataclass(frozen=True)
class ObjectBelief:
    """The recursive observer's uncertainty and raw measurements of the object.

    Covariances are over the 18-dimensional tangent error [d_theta, d_p, d_w, d_v, d_alpha, d_a]
    of models/belief.py (anchor frame, rotation error on the left), float64.

    smoothed_covariance   [B, T, 18, 18] of the frame poses and twists the observer reports
                          (forward and backward filters combined; forward only at the last frame)
    forward_covariance    [B, T, 18, 18] of the forward filter, which has seen frames 0..k only
    forward_position, forward_rotation, forward_angular, forward_linear
                          the forward filter's mean at every frame, [B, T, 3] and [B, T, 3, 3];
                          velocities are instantaneous
    consistency           squared Mahalanobis distance between the forward filter and the backward
                          prediction at frames 0..T-2, [B, T-1]; chi-squared with 18 degrees of
                          freedom when both beliefs are consistent
    measured_in_camera    the pose measured from each frame alone, T_camera_object, [B, 2, T]
                          (forward and backward pass), and its log-variance [B, 2, T, 6]
                          (rotation in orientation-scale units, then position in units of its
                          training-set std, camera frame)
    measured_twist        the mean twist measured over each interval, (angular rad/s, linear
                          m/s) packed [B, 2, I, 6], and its log-variance [B, 2, I, 6] in units
                          of the training-set std
    crop_centres          image coordinates where each pass read the glimpse, [B, 2, T, 2]
    pose_innovation       measured minus predicted pose before each pose update, [B, 2, T, 6]
                          (rotation in ROTATION_UNIT_RAD, position in its std; anchor axes;
                          zero at a pass's first frame)
    pose_correction       the pose update's change of the belief, same units, [B, 2, T, 6];
                          correction / innovation near 1 follows the image, near 0 the dynamics
    process_log_variance  the learned process-noise log-variance per interval, (angular, linear
                          acceleration) [B, 2, I, 6], in units of the acceleration stds per second
    """

    smoothed_covariance: Tensor
    forward_covariance: Tensor
    forward_position: Tensor
    forward_rotation: Tensor
    forward_angular: Tensor
    forward_linear: Tensor
    consistency: Tensor
    measured_in_camera: Pose
    measured_pose_log_variance: Tensor
    measured_twist: Tensor
    measured_twist_log_variance: Tensor
    crop_centres: Tensor
    pose_innovation: Tensor
    pose_correction: Tensor
    process_log_variance: Tensor


@dataclass(frozen=True)
class ObserverPrediction:
    """Everything the observer estimates from one context window.

    object_in_camera      T_camera_object for every context frame, [B, T] (directly observable)
    camera                camera body; frame poses T_anchor_camera, identity at the last frame
    object                object body; frame poses T_anchor_object = T_anchor_camera ∘
                          T_camera_object, derived by composition, never predicted separately
    gravity               gravity vector in the anchor frame, [B, 3] m/s^2
    interval_dt           interval durations in s, [B, I]
    keypoint_coordinates  soft keypoints ("image" read-out) or the located object centre
                          ("glimpse", K = 1) in image coordinates, [B, T, K, 2] (diagnostics only)
    object_image_centre   located object centre per frame, image coordinates, [B, T, 2]
    object_locator_weights  the locator's softmax over the feature map, [B, T, h, w]
                          (both "glimpse" read-out only, trained by the locator loss; else None)
    surface_normal, surface_offset
                          scene surfaces as planes n . x = offset in the anchor frame, [B, S, 3]
                          and [B, S] m (surface_slots > 0, else None)
    object_gap            signed gap from each surface to the body's closest point at every
                          context frame, [B, T, S] m, derived from the planes, the object's anchor
                          pose and the shape's extent (both surface_slots and shape_latent_dim)
    shape_latent          [B, Z] (shape_latent_dim > 0, else None), decoded into
    shape_support         the body's extent along SUPPORT_DIRECTIONS (body frame), [B, K] m
    shape_inertia         inertia per unit mass, body frame, [B, 3, 3] m^2
    object_belief         uncertainty and raw measurements (recursive observer only, else None)
    """

    object_in_camera: Pose
    camera: BodyPrediction
    object: BodyPrediction
    gravity: Tensor
    interval_dt: Tensor
    keypoint_coordinates: Tensor
    object_image_centre: Tensor | None = None
    object_locator_weights: Tensor | None = None
    surface_normal: Tensor | None = None
    surface_offset: Tensor | None = None
    object_gap: Tensor | None = None
    shape_latent: Tensor | None = None
    shape_support: Tensor | None = None
    shape_inertia: Tensor | None = None
    object_belief: ObjectBelief | None = None
