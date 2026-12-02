"""SE(3) visual observer of two bodies, camera and object, in the window's anchor frame.

Images I[0..T-1] -> for both bodies a pose per frame and a twist and acceleration per interval,
all relative to the static scene and expressed in the anchor frame (the camera frame at the last
context frame), plus the gravity vector in the anchor frame.

Wiring:

    frames -> CoordinateAwareFrameEncoder -> maps[k]
      maps -> SpatialKeypointEncoder -> pose_head            T_camera_object[k]  (observable)
           or (object_readout "glimpse") stride-8 maps around the located object
              -> ObjectGlimpse -> pose_head
      maps -> object IntervalMotionEncoder -> mixer --+       (glimpse: pooled around the object)
      maps -> camera IntervalMotionEncoder -> mixer --+-> camera twist / acceleration heads
                                                      +-> object twist / acceleration heads
                                                          (object heads read both pathways)
      maps[k], maps[T-1] -> anchor pair encoder -> camera_pose_head   T_anchor_camera[k], k < T-1
      maps[T-1] -> SceneDescriptor -> gravity_head           gravity in the anchor frame

    T_anchor_camera[T-1] = identity                      (by construction, not predicted)
    T_anchor_object[k]   = T_anchor_camera[k] ∘ T_camera_object[k]   (derived, never predicted)

The camera pathways pool over the whole image, so the static scene dominates them. The object
read-out is either the soft keypoints of the whole image ("image", earlier checkpoints) or
object-centred ("glimpse", models/glimpse.py): pose from the shared stride-8 features around the
located object and object motion pooled in a window around it. With per-pixel normalisation in the
frame encoder and a fixed object centre, distant background cannot shift the object pose. This is
not full background invariance: the locator that gives the centre looks at the whole image, and the
object motion encoder's GroupNorm takes statistics over the whole map before the windowed pooling.

Object motion relative to the scene is its motion relative to the camera plus ego-motion, hence
the object heads read the camera features (pooled over the whole image) too.

Why interval quantities: two consecutive frames reveal the *mean* twist over the interval, which
makes one SE(3) step exact,

    p[k+1] = p[k] + dt * v_mean,      R[k+1] = exp(dt * omega_mean) R[k]

(exact for a constant rotation axis). The instantaneous state at the last frame, which starts a
rollout, follows under constant acceleration as xi(t_last) = xi_mean(last) + 0.5 dt xi_dot(last).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import torch
from torch import Tensor, nn

from ball_world_model.data.scene_geometry import SUPPORT_DIRECTIONS
from ball_world_model.geometry.se3 import compose, rotation_6d_to_matrix

from .frame_encoder import (
    CoordinateAwareFrameEncoder,
    Normalisation,
    SpatialKeypointEncoder,
)
from .glimpse import Glimpse, ObjectGlimpse
from .state import Acceleration, BodyPrediction, KinematicState, ObserverPrediction, Pose, Twist
from .temporal_encoder import IntervalMotionEncoder, IntervalTemporalMixer, group_count

# Quantities whose heads predict standardised values; statistics come from training data.
STANDARDISED_QUANTITIES = (
    "object_in_camera_position",  # per frame
    "camera_position",  # per frame, anchor frame
    "object_linear_velocity",  # interval means, anchor frame
    "object_angular_velocity",
    "object_linear_acceleration",
    "object_angular_acceleration",
    "camera_linear_velocity",
    "camera_angular_velocity",
    "camera_linear_acceleration",
    "camera_angular_acceleration",
    "gravity",  # per window, anchor frame
)
# Scalar quantities of the scene and shape outputs, standardised in the same way.
SCENE_QUANTITIES = (
    "surface_offset",  # m, anchor frame
    "shape_support",  # m
    "shape_inertia",  # m^2 per unit mass, diagonal entries
)

class GridAveragePool(nn.Module):
    """AdaptiveAvgPool2d(grid) as two matrix products: [B, C, H, W] -> [B, C, grid, grid].

    The built-in layer has no deterministic CUDA backward.
    """

    def __init__(self, grid: int) -> None:
        super().__init__()
        self.grid = grid

    def _bin_weights(self, size: int, like: Tensor) -> Tensor:
        weights = like.new_zeros(self.grid, size)
        for index in range(self.grid):
            start, end = index * size // self.grid, -(-(index + 1) * size // self.grid)
            weights[index, start:end] = 1.0 / (end - start)
        return weights

    def forward(self, maps: Tensor) -> Tensor:
        rows = self._bin_weights(maps.shape[-2], maps)
        columns = self._bin_weights(maps.shape[-1], maps)
        return rows @ maps @ columns.T


@dataclass(frozen=True)
class SE3ObserverConfig:
    """Architecture sizes and the training-set standardisation.

    standardisation  {quantity: {"mean": [3], "std": [3]}} for STANDARDISED_QUANTITIES; missing
                     quantities use mean 0 and std 1.
    normalisation    frame encoder: "group" (whole-image statistics; earlier checkpoints) or
                     "channel" (per pixel, so distant background cannot shift a frame-encoder
                     feature; the motion encoders and gravity pathway keep GroupNorm)
    object_readout   "image": soft keypoints over the whole image, object motion averaged over
                     the whole map (earlier checkpoints). "glimpse": object-centred, see
                     models/glimpse.py; use with normalisation "channel".
    glimpse_px       crop size in px for "glimpse", a multiple of 8; must hold the object's
                     largest image disc
    surface_slots    number of scene surfaces estimated as planes from the scene descriptor
                     (0: none); slot s is the dataset's surface s
    shape_latent_dim size of the shape latent read from the object descriptors of all frames
                     (0: none), decoded into the body's extent and inertia
    object_estimator "batch": all frames at once (this class); "recursive": a Gaussian belief
                     over the object's SE(3) state updated frame by frame, see
                     models/recursive_observer.py (needs the "glimpse" read-out)
    recurrent_dim    size of the recursive observer's learned recurrent latent
    locator_frames   frames, at the start of each pass, whose crop the locator places; later
                     crops are centred on the predicted object
    """

    feature_channels: int = 128
    descriptor_dim: int = 256
    motion_dim: int = 128
    scene_dim: int = 256
    temporal_layers: int = 2
    keypoints: int = 8
    keypoint_dim: int = 32
    default_dt: float = 0.01
    standardiser_momentum: float = 0.01
    normalisation: Normalisation = "group"
    object_readout: Literal["image", "glimpse"] = "image"
    glimpse_px: int = 96
    surface_slots: int = 0
    shape_latent_dim: int = 0
    object_estimator: Literal["batch", "recursive"] = "batch"
    recurrent_dim: int = 256
    locator_frames: int = 4
    standardisation: dict[str, dict[str, list[float]]] = field(default_factory=dict)


class SceneDescriptor(nn.Module):
    """Whole-image descriptor that keeps the coarse layout (where floor and walls are).

    A strided convolution followed by a fixed 6 x 6 pooling grid and a linear layer, instead of
    global average pooling, so the gravity head can read the orientation of the scene.
    Input [B, C, H, W] -> [B, scene_dim].
    """

    def __init__(self, feature_channels: int, scene_dim: int, grid: int = 6) -> None:
        super().__init__()
        hidden = 64
        self.network = nn.Sequential(
            nn.Conv2d(feature_channels, hidden, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(group_count(hidden), hidden),
            nn.SiLU(),
            #nn.AdaptiveAvgPool2d(grid), # No deterministic backward pass, so GridAveragePool is introduced.
            GridAveragePool(grid),
            nn.Flatten(),
            nn.Linear(hidden * grid * grid, scene_dim),
            nn.LayerNorm(scene_dim),
            nn.SiLU(),
        )

    def forward(self, maps: Tensor) -> Tensor:
        return self.network(maps.float())


class SE3Observer(nn.Module):
    def __init__(self, config: SE3ObserverConfig | None = None) -> None:
        super().__init__()
        config = config or SE3ObserverConfig()
        self.config = config
        motion_dim = config.motion_dim

        self.frame_encoder = CoordinateAwareFrameEncoder(
            config.feature_channels, config.normalisation
        )
        if config.object_readout == "glimpse":
            self.glimpse = ObjectGlimpse(
                config.feature_channels, config.descriptor_dim, config.glimpse_px
            )
        else:
            self.spatial_encoder = SpatialKeypointEncoder(
                config.feature_channels,
                config.keypoints,
                config.keypoint_dim,
                config.descriptor_dim,
            )
        # Object pose relative to the camera: position (3) and continuous 6D rotation (6).
        self.pose_head = nn.Sequential(
            nn.Linear(config.descriptor_dim, config.descriptor_dim),
            nn.SiLU(),
            nn.Linear(config.descriptor_dim, 9),
        )

        self.object_motion_encoder = IntervalMotionEncoder(
            config.feature_channels, motion_dim, config.standardiser_momentum
        )
        self.object_temporal_mixer = IntervalTemporalMixer(motion_dim, config.temporal_layers)
        self.camera_motion_encoder = IntervalMotionEncoder(
            config.feature_channels, motion_dim, config.standardiser_momentum
        )
        self.camera_temporal_mixer = IntervalTemporalMixer(motion_dim, config.temporal_layers)
        self.object_twist_head = nn.Linear(2 * motion_dim, 6)
        self.object_acceleration_head = nn.Linear(2 * motion_dim, 6)
        self.camera_twist_head = nn.Linear(motion_dim, 6)
        self.camera_acceleration_head = nn.Linear(motion_dim, 6)

        # Camera pose relative to the anchor: each context frame paired with the anchor frame.
        self.anchor_pair_encoder = IntervalMotionEncoder(
            config.feature_channels, motion_dim, config.standardiser_momentum
        )
        self.camera_pose_head = nn.Sequential(
            nn.Linear(motion_dim, motion_dim),
            nn.SiLU(),
            nn.Linear(motion_dim, 9),
        )

        self.scene_descriptor = SceneDescriptor(config.feature_channels, config.scene_dim)
        self.gravity_head = nn.Linear(config.scene_dim, 3)

        if config.surface_slots:
            # Per surface: an unnormalised normal (3) and a standardised offset (1).
            self.surface_head = nn.Linear(config.scene_dim, 4 * config.surface_slots)
        if config.shape_latent_dim:
            latent = config.shape_latent_dim
            self.shape_encoder = nn.Sequential(
                nn.Linear(config.descriptor_dim, config.descriptor_dim),
                nn.SiLU(),
                nn.Linear(config.descriptor_dim, latent),
            )
            # Extent along a body-frame direction: h(latent, u), the support function.
            self.support_decoder = nn.Sequential(
                nn.Linear(latent + 3, config.descriptor_dim),
                nn.SiLU(),
                nn.Linear(config.descriptor_dim, config.descriptor_dim),
                nn.SiLU(),
                nn.Linear(config.descriptor_dim, 1),
            )
            # Cholesky factor of the inertia: 3 diagonal, 3 lower off-diagonal entries.
            self.inertia_decoder = nn.Linear(latent, 6)
            self.register_buffer(
                "support_directions", torch.tensor(SUPPORT_DIRECTIONS, dtype=torch.float32)
            )

        for name in SCENE_QUANTITIES:
            entry = config.standardisation.get(name, {"mean": [0.0], "std": [1.0]})
            self.register_buffer(f"{name}_mean", torch.tensor(entry["mean"], dtype=torch.float32))
            self.register_buffer(
                f"{name}_std", torch.tensor(entry["std"], dtype=torch.float32).clamp_min(1.0e-6)
            )
        for name in STANDARDISED_QUANTITIES:
            entry = config.standardisation.get(name, {"mean": [0.0] * 3, "std": [1.0] * 3})
            self.register_buffer(f"{name}_mean", torch.tensor(entry["mean"], dtype=torch.float32))
            self.register_buffer(
                f"{name}_std", torch.tensor(entry["std"], dtype=torch.float32).clamp_min(1.0e-6)
            )

    def scales(self) -> dict[str, Tensor]:
        """Standard deviations used both to decode the heads and to normalise the losses."""
        return {name: getattr(self, f"{name}_std")
                for name in STANDARDISED_QUANTITIES + SCENE_QUANTITIES}

    def _decode(self, raw: Tensor, name: str) -> Tensor:
        return raw * getattr(self, f"{name}_std") + getattr(self, f"{name}_mean")

    def _times(self, time: Tensor | None, frames: Tensor) -> Tensor:
        if time is None:
            steps = torch.arange(frames.shape[1], device=frames.device, dtype=torch.float32)
            return (steps * self.config.default_dt).expand(frames.shape[0], -1)
        return time.float()

    def _pose(self, raw: Tensor, position_name: str) -> Pose:
        raw = raw.float()
        return Pose(self._decode(raw[..., :3], position_name), rotation_6d_to_matrix(raw[..., 3:]))

    def _motion(self, raw: Tensor, body: str, kind: str) -> tuple[Tensor, Tensor]:
        raw = raw.float()
        return (
            self._decode(raw[..., :3], f"{body}_linear_{kind}"),
            self._decode(raw[..., 3:], f"{body}_angular_{kind}"),
        )

    def shape_support(self, latent: Tensor, directions: Tensor) -> Tensor:
        """The body's extent (m) along unit body-frame directions [B, N, 3] -> [B, N]."""
        inputs = torch.cat(
            (latent[:, None].expand(-1, directions.shape[1], -1), directions.float()), dim=-1
        )
        raw = self.support_decoder(inputs.float()).squeeze(-1)
        return (raw * self.shape_support_std + self.shape_support_mean).clamp_min(1.0e-3)

    def _shape_inertia(self, latent: Tensor) -> Tensor:
        """Symmetric positive-definite inertia per unit mass [B, 3, 3] m^2 (body frame)."""
        raw = self.inertia_decoder(latent.float())
        factor = torch.diag_embed(torch.nn.functional.softplus(raw[:, :3]))
        rows, columns = torch.tril_indices(3, 3, offset=-1)
        factor = factor.index_put((torch.arange(len(raw))[:, None], rows, columns), raw[:, 3:])
        return factor @ factor.transpose(-1, -2) * self.shape_inertia_mean

    def _surfaces(self, scene: Tensor) -> tuple[Tensor, Tensor]:
        """Scene descriptor [B, D] -> plane normals [B, S, 3] and offsets [B, S] m."""
        raw = self.surface_head(scene.float()).reshape(len(scene), -1, 4)
        normal = torch.nn.functional.normalize(raw[..., :3], dim=-1)
        return normal, raw[..., 3] * self.surface_offset_std + self.surface_offset_mean

    def object_gap(
        self, latent: Tensor, normal: Tensor, offset: Tensor, object_poses: Pose
    ) -> Tensor:
        """Signed gap [B, T, S] m from each plane to the body's closest point: the centre's
        distance n . p - offset minus the extent along R^T (-n)."""
        centre = torch.einsum("bti,bsi->bts", object_poses.position, normal) - offset[:, None]
        towards = -torch.einsum("btji,bsj->btsi", object_poses.rotation, normal)
        batch, frames, surfaces = towards.shape[:3]
        extent = self.shape_support(latent, towards.reshape(batch, -1, 3))
        return centre - extent.reshape(batch, frames, surfaces)

    def object_glimpse(self, context_rgb: Tensor) -> Glimpse:
        """The read-out behind the object pose (diagnostics; "glimpse" only)."""
        return self.glimpse(*self.frame_encoder.levels(context_rgb))

    def _object_read_out(
        self, context_rgb: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor | None, Glimpse | None]:
        """Stride-16 maps, the descriptor [B, T, D] for the pose head, keypoint coordinates
        [B, T, K, 2] (diagnostics), pooling weights [B, I, h, w] for the object motion encoder
        (None: average over the whole map) and the glimpse ("glimpse" only)."""
        if self.config.object_readout == "image":
            maps = self.frame_encoder(context_rgb)
            spatial = self.spatial_encoder(maps)
            return maps, spatial.frame_descriptor, spatial.coordinates, None, None
        fine_maps, maps = self.frame_encoder.levels(context_rgb)
        glimpse = self.glimpse(fine_maps, maps)
        windows = ObjectGlimpse.interval_windows(glimpse.centres, *maps.shape[-2:])
        return maps, glimpse.descriptor, glimpse.centres.unsqueeze(2), windows, glimpse

    def _camera_pathway(
        self, maps: Tensor, time: Tensor, dt: Tensor
    ) -> tuple[Pose, Tensor, Tensor]:
        """Camera poses T_anchor_camera [B, T] (identity at the anchor), and the camera motion
        features per interval [B, I, D], mixed along time and raw (one interval each)."""
        gap_to_anchor = (time[:, -1:] - time[:, :-1]).clamp_min(1.0e-6)
        anchor = maps[:, -1:].expand(-1, maps.shape[1] - 1, -1, -1, -1)
        pair_features = self.anchor_pair_encoder.encode_pairs(maps[:, :-1], anchor, gap_to_anchor)
        earlier = self._pose(self.camera_pose_head(pair_features), "camera_position")
        batch = maps.shape[0]
        identity = Pose(
            earlier.position.new_zeros(batch, 1, 3),
            torch.eye(3, device=maps.device).expand(batch, 1, 3, 3),
        )
        camera_poses = Pose(
            torch.cat((earlier.position, identity.position), dim=1),
            torch.cat((earlier.rotation, identity.rotation), dim=1),
        )
        raw_motion = self.camera_motion_encoder(maps, dt)
        return camera_poses, self.camera_temporal_mixer(raw_motion), raw_motion

    def _camera_body(
        self, camera_poses: Pose, camera_motion: Tensor, dt: Tensor
    ) -> BodyPrediction:
        return body_prediction(
            camera_poses,
            Twist(*self._motion(self.camera_twist_head(camera_motion), "camera", "velocity")),
            Acceleration(
                *self._motion(
                    self.camera_acceleration_head(camera_motion), "camera", "acceleration"
                )
            ),
            dt,
        )

    def _scene_outputs(
        self, maps: Tensor, descriptor: Tensor, object_poses: Pose
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Gravity [B, 3] from the anchor frame's layout, and the surfaces and shape outputs
        (shape latent from the object descriptors [B, T, D] of all frames)."""
        scene = self.scene_descriptor(maps[:, -1])
        gravity = self._decode(self.gravity_head(scene).float(), "gravity")
        scene_outputs = {}
        if self.config.surface_slots:
            normal, offset = self._surfaces(scene)
            scene_outputs.update(surface_normal=normal, surface_offset=offset)
        if self.config.shape_latent_dim:
            latent = self.shape_encoder(descriptor.float().mean(dim=1))
            directions = self.support_directions.expand(len(latent), -1, -1)
            scene_outputs.update(
                shape_latent=latent,
                shape_support=self.shape_support(latent, directions),
                shape_inertia=self._shape_inertia(latent),
            )
            if self.config.surface_slots:
                scene_outputs["object_gap"] = self.object_gap(latent, normal, offset, object_poses)
        return gravity, scene_outputs

    def forward(
        self,
        context_rgb: Tensor,
        context_time: Tensor | None = None,
        focal_length_px: Tensor | None = None,
    ) -> ObserverPrediction:
        """context_rgb [B, T, 3, H, W], context_time [B, T] in s. focal_length_px is used only
        by the recursive observer."""
        del focal_length_px
        if context_rgb.shape[1] < 3:
            raise ValueError("At least three frames are needed to observe acceleration.")

        maps, descriptor, keypoints, object_windows, glimpse = self._object_read_out(context_rgb)
        time = self._times(context_time, context_rgb)
        dt = torch.diff(time, dim=1).clamp_min(1.0e-6)

        object_in_camera = self._pose(
            self.pose_head(descriptor), "object_in_camera_position"
        )
        camera_poses, camera_motion, _ = self._camera_pathway(maps, time, dt)
        object_motion = self.object_temporal_mixer(
            self.object_motion_encoder(maps, dt, object_windows)
        )
        object_features = torch.cat((object_motion, camera_motion), dim=-1)

        object_poses = Pose(
            *compose(
                camera_poses.position,
                camera_poses.rotation,
                object_in_camera.position,
                object_in_camera.rotation,
            )
        )
        gravity, scene_outputs = self._scene_outputs(maps, descriptor, object_poses)

        return ObserverPrediction(
            object_in_camera=object_in_camera,
            camera=self._camera_body(camera_poses, camera_motion, dt),
            object=body_prediction(
                object_poses,
                Twist(*self._motion(self.object_twist_head(object_features), "object", "velocity")),
                Acceleration(
                    *self._motion(
                        self.object_acceleration_head(object_features), "object", "acceleration"
                    )
                ),
                dt,
            ),
            gravity=gravity,
            interval_dt=dt,
            keypoint_coordinates=keypoints,
            object_image_centre=None if glimpse is None else glimpse.centres,
            object_locator_weights=None if glimpse is None else glimpse.locator_weights,
            **scene_outputs,
        )


def current_state(
    frame_poses: Pose,
    interval_twists: Twist,
    interval_accelerations: Acceleration,
    dt: Tensor,
) -> KinematicState:
    """Instantaneous state at the last frame; constant acceleration over the last interval."""
    half_step = 0.5 * dt[:, -1:]
    last_acceleration = Acceleration(
        interval_accelerations.linear[:, -1], interval_accelerations.angular[:, -1]
    )
    return KinematicState(
        pose=Pose(frame_poses.position[:, -1], frame_poses.rotation[:, -1]),
        twist=Twist(
            linear=interval_twists.linear[:, -1] + half_step * last_acceleration.linear,
            angular=interval_twists.angular[:, -1] + half_step * last_acceleration.angular,
        ),
        acceleration=last_acceleration,
    )


def body_prediction(
    frame_poses: Pose,
    interval_twists: Twist,
    interval_accelerations: Acceleration,
    dt: Tensor,
) -> BodyPrediction:
    return BodyPrediction(
        frame_poses=frame_poses,
        interval_twists=interval_twists,
        interval_accelerations=interval_accelerations,
        current=current_state(frame_poses, interval_twists, interval_accelerations, dt),
    )
