"""Recursive observer: a Gaussian belief over the object's SE(3) state, updated frame by frame.

The object's latent has two parts:

    structured  a Gaussian belief over its second-order SE(3) state (pose, twist, acceleration)
                in the anchor frame, models/belief.py. It changes only by the SE(3) motion step
                (prediction) and by Bayes' rule given measurements (update).
    learned     a recurrent latent h, updated by a GRU from what each frame shows and from how
                the measurements disagreed with the prediction. It decides how the frames are
                read: the pose and twist measurements and their noise read h, and h sets the
                process noise (how predictable the motion is).

One pass over the context frames, for frame k after the first:

    1. twist update   the mean twist over the interval from the previous frame, measured from the
                      feature-rate encoder pooled around the object, corrects the belief
    2. prediction     the belief moves to frame k (exact SE(3) step, linearised covariance)
    3. look           the glimpse is cropped where the predicted object projects into frame k
                      (pinhole projection with the calibrated focal length); the first
                      ``locator_frames`` crops are placed by the locator instead
    4. pose update    the object pose measured from the crop (relative to the camera, carried
                      into the anchor frame with the estimated camera pose) corrects the belief
    5. latent update  h <- GRU(crop descriptor, interval motion, normalised innovation, twist)

The first frame starts the belief from its pose measurement and a prior on the motion (the
training-set mean and std). The same pass runs backwards in time from the last frame. The
reported frame states combine the forward filter with the backward prediction (each frame's
measurements used once); at the last frame, the rollout start, only the forward filter exists.
Their disagreement is reported as a consistency statistic.

The camera keeps the batch pathway of SE3Observer (camera poses relative to the anchor, camera
motion); its pose uncertainty is not propagated into the object's measurements.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from ball_world_model.geometry.projection import image_coordinates
from ball_world_model.geometry.se3 import compose, inverse

from . import belief as gaussian
from .belief import Belief
from .observer import SE3Observer, SE3ObserverConfig
from .state import (
    Acceleration,
    BodyPrediction,
    KinematicState,
    ObjectBelief,
    ObserverPrediction,
    Pose,
    Twist,
)

# Unit of rotation errors in the noise heads and innovations (rad); losses use the same unit.
ROTATION_UNIT_RAD = math.radians(5.0)
# Learned log-variances (in standardised units) are kept within +-LOG_VARIANCE_BOUND by a tanh:
# a nearly zero or huge variance makes the Kalman update numerically singular.
LOG_VARIANCE_BOUND = 8.0


def bounded_log_variance(raw: Tensor) -> Tensor:
    return LOG_VARIANCE_BOUND * torch.tanh(raw.float() / LOG_VARIANCE_BOUND)


@dataclass
class _Pass:
    """Filter passes, every list in step order (a backward pass visits frame T-1-k at step k)."""

    posterior: list[Belief]
    predicted: list[Belief | None]
    measured_rotation: list[Tensor]
    measured_position: list[Tensor]
    pose_log_variance: list[Tensor]
    measured_twist: list[Tensor]
    twist_log_variance: list[Tensor]
    descriptors: list[Tensor]
    crop_centres: list[Tensor]
    pose_innovation: list[Tensor]
    pose_correction: list[Tensor]
    process_log_variance: list[Tensor]


@dataclass(frozen=True)
class _Context:
    """Per-sequence quantities a pass reads, indexed by frame (or interval); time and camera
    poses in float64."""

    fine_maps: Tensor
    located: Tensor
    camera_rotation: Tensor
    camera_position: Tensor
    time: Tensor
    interval_motion: Tensor
    focal_length_px: Tensor
    image_size: tuple[int, int]


def _mlp(inputs: int, hidden: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(inputs, hidden), nn.SiLU(), nn.Linear(hidden, outputs))


class RecursiveSE3Observer(SE3Observer):
    def __init__(self, config: SE3ObserverConfig | None = None) -> None:
        config = config or SE3ObserverConfig(object_estimator="recursive", object_readout="glimpse")
        if config.object_readout != "glimpse":
            raise ValueError("The recursive observer reads the object through the glimpse.")
        super().__init__(config)
        # The batch object pathway is replaced by the filter's measurement heads.
        del self.object_temporal_mixer, self.object_twist_head, self.object_acceleration_head
        descriptor, motion, latent = config.descriptor_dim, config.motion_dim, config.recurrent_dim
        # Pose relative to the camera from the crop and the latent: position (3), 6D rotation (6).
        self.pose_head = _mlp(descriptor + latent, descriptor, 9)
        self.pose_noise_head = _mlp(descriptor + latent, descriptor, 6)
        # Mean twist over an interval from object and camera motion features and the latent.
        self.twist_head = _mlp(2 * motion + latent, motion, 6)
        self.twist_noise_head = _mlp(2 * motion + latent, motion, 6)
        # Random-walk variances of the angular and linear acceleration, per second.
        self.process_noise_head = nn.Linear(latent, 6)
        self.recurrent = nn.GRUCell(descriptor + 2 * motion + 12, latent)

    def _scale(self, name: str) -> Tensor:
        return getattr(self, f"{name}_std").double()

    def _mean(self, name: str) -> Tensor:
        return getattr(self, f"{name}_mean").double()

    def _twist_units(self) -> Tensor:
        return torch.cat(
            (self._scale("object_angular_velocity"), self._scale("object_linear_velocity"))
        )

    def _crop_target(self, belief: Belief, context: _Context, frame: int) -> Tensor:
        """Image coordinates [B, 2] where the belief's mean projects into a frame; the locator's
        centre where it lies behind the camera."""
        rotation = context.camera_rotation[:, frame]
        in_camera = (
            rotation.transpose(-1, -2)
            @ (belief.position - context.camera_position[:, frame])[..., None]
        ).squeeze(-1)
        height, width = context.image_size
        projected = image_coordinates(
            in_camera[:, None], context.focal_length_px.double(), height, width
        )[:, 0]
        in_front = (in_camera[:, 2:] > 0.05).expand(-1, 2)
        projected = torch.where(in_front, projected.clamp(-1.0, 1.0), context.located[:, frame])
        return projected.float()

    def _measure_pose(
        self, descriptor: Tensor, latent: Tensor, context: _Context, frame: int
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Pose measured from one crop: relative to the camera (rotation, position, log-variance
        [B, 6] in ROTATION_UNIT_RAD and position-std units) and in the anchor frame with its
        noise covariance [B, 6, 6] (float64)."""
        features = torch.cat((descriptor, latent), dim=-1)
        in_camera = self._pose(self.pose_head(features), "object_in_camera_position")
        log_variance = bounded_log_variance(self.pose_noise_head(features))
        rotation_c, position_c = in_camera.rotation.double(), in_camera.position.double()
        camera_rotation = context.camera_rotation[:, frame]
        rotation = camera_rotation @ rotation_c
        position = (camera_rotation @ position_c[..., None]).squeeze(-1) + context.camera_position[
            :, frame
        ]
        variance = log_variance.double().exp()
        units = torch.cat(
            (
                torch.full((3,), ROTATION_UNIT_RAD**2, dtype=torch.float64, device=variance.device),
                self._scale("object_in_camera_position").square(),
            )
        )
        variance = variance * units
        # Errors measured in camera axes, expressed in anchor axes: rotate each 3 x 3 block.
        noise = variance.new_zeros(len(variance), 6, 6)
        for block in (slice(0, 3), slice(3, 6)):
            noise[:, block, block] = (
                camera_rotation
                @ torch.diag_embed(variance[:, block])
                @ camera_rotation.transpose(-1, -2)
            )
        return in_camera.rotation, in_camera.position, log_variance, rotation, position, noise

    def _prior(self) -> dict[str, tuple[Tensor, Tensor]]:
        return {
            "twist_mean": (
                self._mean("object_angular_velocity"), self._mean("object_linear_velocity")
            ),
            "twist_variance": (
                self._scale("object_angular_velocity").square(),
                self._scale("object_linear_velocity").square(),
            ),
            "acceleration_mean": (
                self._mean("object_angular_acceleration"),
                self._mean("object_linear_acceleration"),
            ),
            "acceleration_variance": (
                self._scale("object_angular_acceleration").square(),
                self._scale("object_linear_acceleration").square(),
            ),
        }

    def _innovation(self, belief: Belief, rotation: Tensor, position: Tensor) -> Tensor:
        """Measured minus predicted pose, in ROTATION_UNIT_RAD and position-std units [B, 6]."""
        rotation_error = gaussian.rotation_log(rotation @ belief.rotation.transpose(-1, -2))
        position_error = (position - belief.position) / self._scale("object_in_camera_position")
        return torch.cat((rotation_error / ROTATION_UNIT_RAD, position_error), dim=-1).float()

    def _standardised_twist(self, belief: Belief) -> Tensor:
        twist = torch.cat((belief.angular, belief.linear), dim=-1)
        means = torch.cat(
            (self._mean("object_angular_velocity"), self._mean("object_linear_velocity"))
        )
        return ((twist - means) / self._twist_units()).float()

    def _run(self, frames: int, context: _Context) -> _Pass:
        """Filter the sequences of the context in their frame order (frame k at step k)."""
        batch = context.fine_maps.shape[0]
        latent = context.fine_maps.new_zeros(batch, self.config.recurrent_dim, dtype=torch.float32)
        record = _Pass(*([] for _ in _Pass.__dataclass_fields__))
        belief: Belief | None = None
        no_motion = latent.new_zeros(batch, context.interval_motion.shape[-1])
        for frame in range(frames):
            motion = no_motion
            if frame > 0:
                dt = context.time[:, frame] - context.time[:, frame - 1]
                motion = context.interval_motion[:, frame - 1]
                features = torch.cat((motion, latent), dim=-1)
                twist = self.twist_head(features).float()
                twist_log_variance = bounded_log_variance(self.twist_noise_head(features))
                angular = self._decode(twist[:, :3], "object_angular_velocity").double()
                linear = self._decode(twist[:, 3:], "object_linear_velocity").double()
                noise = torch.diag_embed(
                    twist_log_variance.double().exp() * self._twist_units().square()
                )
                belief = gaussian.update_interval_twist(belief, angular, linear, dt, noise)
                accelerations = torch.cat(
                    (
                        self._scale("object_angular_acceleration"),
                        self._scale("object_linear_acceleration"),
                    )
                )
                process_log_variance = bounded_log_variance(self.process_noise_head(latent))
                process_noise = process_log_variance.double().exp() * accelerations**2
                record.process_log_variance.append(process_log_variance)
                belief = gaussian.predict(belief, dt, process_noise)
                record.measured_twist.append(torch.cat((angular, linear), dim=-1).float())
                record.twist_log_variance.append(twist_log_variance)
            record.predicted.append(belief)

            located = context.located[:, frame]
            crop_at = (
                located
                if frame < self.config.locator_frames
                else self._crop_target(belief, context, frame)
            )
            _, descriptor, _ = self.glimpse.describe_at(
                context.fine_maps[:, frame], located, crop_at
            )
            rotation_c, position_c, log_variance, rotation, position, noise = self._measure_pose(
                descriptor, latent, context, frame
            )
            if belief is None:
                belief = gaussian.initial_belief(rotation, position, noise, **self._prior())
                innovation = correction = latent.new_zeros(batch, 6)
            else:
                innovation = self._innovation(belief, rotation, position)
                predicted = belief
                belief = gaussian.update_pose(belief, rotation, position, noise)
                correction = self._innovation(predicted, belief.rotation, belief.position)
            record.posterior.append(belief)
            record.crop_centres.append(crop_at.detach())
            record.pose_innovation.append(innovation.detach())
            record.pose_correction.append(correction.detach())
            record.measured_rotation.append(rotation_c)
            record.measured_position.append(position_c)
            record.pose_log_variance.append(log_variance)
            record.descriptors.append(descriptor)
            latent = self.recurrent(
                torch.cat((descriptor, motion, innovation, self._standardised_twist(belief)), -1),
                latent,
            )
        return record

    def forward(
        self,
        context_rgb: Tensor,
        context_time: Tensor | None = None,
        focal_length_px: Tensor | None = None,
    ) -> ObserverPrediction:
        """context_rgb [B, T, 3, H, W], context_time [B, T] s, focal_length_px [B] px."""
        if focal_length_px is None:
            raise ValueError("The recursive observer projects into the image: no focal_length_px.")
        frames = context_rgb.shape[1]
        if frames <= self.config.locator_frames:
            raise ValueError("The window needs more frames than locator_frames.")
        fine_maps, maps = self.frame_encoder.levels(context_rgb)
        time = self._times(context_time, context_rgb)
        dt = torch.diff(time, dim=1).clamp_min(1.0e-6)
        located, locator_weights = self.glimpse.locate(maps)
        windows = self.glimpse.interval_windows(located, *maps.shape[-2:])
        camera_poses, camera_motion, camera_raw = self._camera_pathway(maps, time, dt)
        object_motion = self.object_motion_encoder(maps, dt, windows)
        context = _Context(
            fine_maps=fine_maps,
            located=located.detach(),
            camera_rotation=camera_poses.rotation.double(),
            camera_position=camera_poses.position.double(),
            time=time.double(),
            interval_motion=torch.cat((object_motion, camera_raw), dim=-1).float(),
            focal_length_px=focal_length_px,
            image_size=tuple(context_rgb.shape[-2:]),
        )
        # Both passes in one loop: the second half of the batch is the window reversed in time
        # (negative time steps), so its step k visits frame T-1-k.
        def both(value: Tensor) -> Tensor:
            return torch.cat((value, value.flip(1)), dim=0)

        both_passes = self._run(
            frames,
            _Context(
                fine_maps=both(context.fine_maps),
                located=both(context.located),
                camera_rotation=both(context.camera_rotation),
                camera_position=both(context.camera_position),
                time=both(context.time),
                interval_motion=both(context.interval_motion),
                focal_length_px=context.focal_length_px.repeat(2),
                image_size=context.image_size,
            ),
        )
        forward_pass, backward_pass = _split(both_passes, len(context_rgb))

        # Each frame's forward filter (frames 0..k) with the backward prediction (frames k+1..).
        smoothed, consistency = [], []
        for frame in range(frames - 1):
            fused, distance = gaussian.fuse(
                forward_pass.posterior[frame], backward_pass.predicted[frames - 1 - frame]
            )
            smoothed.append(fused)
            consistency.append(distance)
        smoothed.append(forward_pass.posterior[-1])

        def stacked(beliefs: list[Belief], name: str) -> Tensor:
            return torch.stack([getattr(item, name) for item in beliefs], dim=1)

        frame_poses = Pose(
            stacked(smoothed, "position").float(), stacked(smoothed, "rotation").float()
        )
        interval_angular, interval_linear = zip(
            *(item.interval_twist(dt[:, k].double()) for k, item in enumerate(smoothed[:-1])),
            strict=True,
        )
        last = forward_pass.posterior[-1]
        object_body = BodyPrediction(
            frame_poses=frame_poses,
            interval_twists=Twist(
                torch.stack(interval_linear, 1).float(), torch.stack(interval_angular, 1).float()
            ),
            interval_accelerations=Acceleration(
                stacked(smoothed[:-1], "linear_acceleration").float(),
                stacked(smoothed[:-1], "angular_acceleration").float(),
            ),
            current=KinematicState(
                pose=Pose(last.position.float(), last.rotation.float()),
                twist=Twist(last.linear.float(), last.angular.float()),
                acceleration=Acceleration(
                    last.linear_acceleration.float(), last.angular_acceleration.float()
                ),
            ),
        )
        object_in_camera = Pose(
            *compose(
                *inverse(camera_poses.position, camera_poses.rotation),
                frame_poses.position,
                frame_poses.rotation,
            )
        )
        backward_by_frame = {
            name: list(reversed(getattr(backward_pass, name)))
            for name in ("measured_rotation", "measured_position", "pose_log_variance")
        }
        belief = ObjectBelief(
            smoothed_covariance=stacked(smoothed, "covariance"),
            forward_covariance=stacked(forward_pass.posterior, "covariance"),
            forward_position=stacked(forward_pass.posterior, "position").float(),
            forward_rotation=stacked(forward_pass.posterior, "rotation").float(),
            forward_angular=stacked(forward_pass.posterior, "angular").float(),
            forward_linear=stacked(forward_pass.posterior, "linear").float(),
            consistency=torch.stack(consistency, dim=1),
            measured_in_camera=Pose(
                torch.stack(
                    (
                        torch.stack(forward_pass.measured_position, 1),
                        torch.stack(backward_by_frame["measured_position"], 1),
                    ),
                    dim=1,
                ),
                torch.stack(
                    (
                        torch.stack(forward_pass.measured_rotation, 1),
                        torch.stack(backward_by_frame["measured_rotation"], 1),
                    ),
                    dim=1,
                ),
            ),
            measured_pose_log_variance=torch.stack(
                (
                    torch.stack(forward_pass.pose_log_variance, 1),
                    torch.stack(backward_by_frame["pose_log_variance"], 1),
                ),
                dim=1,
            ),
            measured_twist=torch.stack(
                (
                    torch.stack(forward_pass.measured_twist, 1),
                    torch.stack(list(reversed(backward_pass.measured_twist)), 1),
                ),
                dim=1,
            ),
            measured_twist_log_variance=torch.stack(
                (
                    torch.stack(forward_pass.twist_log_variance, 1),
                    torch.stack(list(reversed(backward_pass.twist_log_variance)), 1),
                ),
                dim=1,
            ),
            **{
                name: torch.stack(
                    (
                        torch.stack(getattr(forward_pass, name), 1),
                        torch.stack(list(reversed(getattr(backward_pass, name))), 1),
                    ),
                    dim=1,
                ).detach()
                for name in (
                    "crop_centres", "pose_innovation", "pose_correction", "process_log_variance"
                )
            },
        )
        descriptor = torch.stack(forward_pass.descriptors, dim=1)
        gravity, scene_outputs = self._scene_outputs(maps, descriptor, frame_poses)
        return ObserverPrediction(
            object_in_camera=object_in_camera,
            camera=self._camera_body(camera_poses, camera_motion, dt),
            object=object_body,
            gravity=gravity,
            interval_dt=dt,
            keypoint_coordinates=located.unsqueeze(2),
            object_image_centre=located,
            object_locator_weights=locator_weights,
            object_belief=belief,
            **scene_outputs,
        )


def _split(record: _Pass, batch: int) -> tuple[_Pass, _Pass]:
    """The first and second half of every recorded batch: the forward and backward pass."""

    def half(value, part: slice):
        if value is None:
            return None
        if isinstance(value, Belief):
            fields = value.__dataclass_fields__
            return Belief(**{name: getattr(value, name)[part] for name in fields})
        return value[part]

    return tuple(
        _Pass(**{
            name: [half(item, part) for item in getattr(record, name)]
            for name in record.__dataclass_fields__
        })
        for part in (slice(None, batch), slice(batch, None))
    )


def build_observer(config: SE3ObserverConfig) -> SE3Observer:
    """The batch or the recursive observer, as the config's object_estimator says."""
    if config.object_estimator == "recursive":
        return RecursiveSE3Observer(config)
    return SE3Observer(config)
