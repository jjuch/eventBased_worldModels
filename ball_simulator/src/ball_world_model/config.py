from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator, ConfigDict


class ImageConfig(BaseModel):
    width: int = Field(default=128, ge=32)
    height: int = Field(default=128, ge=32)
    channels: Literal[3] = 3
    normalization: Literal["imagenet", "unit"] = "imagenet"


class TemporalConfig(BaseModel):
    rendered_fps: float = Field(default=100.0, gt=0.0)
    frame_stride: int = Field(default=1, ge=1)
    context_frames: int = Field(default=10, ge=2)
    prediction_frames: int = Field(default=10, ge=1)
    target_history_frames: int = Field(default=4, ge=1)

    @property
    def required_source_frames(self) -> int:
        return 1 + (
            self.context_frames + self.prediction_frames - 1
        ) * self.frame_stride

    @model_validator(mode="after")
    def validate_target_history(self) -> "TemporalConfig":
        if self.target_history_frames > self.context_frames:
            raise ValueError(
                "target_history_frames cannot exceed context_frames."
            )
        return self


class SamplingConfig(BaseModel):
    """contact_free: only windows whose frames (context and future) contain no contact impulse,
    i.e. the velocity changes by gravity alone within contact_tolerance_mps per interval.
    Trajectories without such a window are left out."""
    windows_per_trajectory: int = Field(default=1, ge=1)
    random_start: bool = False
    seed: int = 20260801
    contact_free: bool = False
    contact_tolerance_mps: float = Field(default=5.0e-3, gt=0.0)


class SplitConfig(BaseModel):
    train_fraction: float = Field(default=0.8, gt=0.0, lt=1.0)
    validation_fraction: float = Field(default=0.1, ge=0.0, lt=1.0)
    test_fraction: float = Field(default=0.1, ge=0.0, lt=1.0)
    seed: int = 20260801

    @model_validator(mode="after")
    def validate_fractions(self) -> "SplitConfig":
        total = self.train_fraction + self.validation_fraction + self.test_fraction
        if abs(total - 1.0) > 1.0e-9:
            raise ValueError(f"Split fractions must sum to 1.0, received {total}.")
        return self


class LoaderConfig(BaseModel):
    batch_size: int = Field(default=8, ge=1)
    workers: int = Field(default=4, ge=0)
    prefetch_factor: int = Field(default=2, ge=1)
    pin_memory: bool = True
    persistent_workers: bool = True


class DataConfig(BaseModel):
    """Rendered dataset and window settings.

    gravity_world  gravity vector [3] in m/s^2, world frame. One constant per dataset, injected
                   from the dataset's trajectories.yaml by ball_project.
    focal_length_px  focal length of the rendered camera in px (one value for both axes),
                   injected from the dataset's rendering.yaml by ball_project. Needed for the
                   object locator target of the glimpse read-out.
    """
    root: Path
    manifest_path: Path | None = None
    gravity_world: tuple[float, float, float]
    focal_length_px: float | None = Field(default=None, gt=0.0)
    image: ImageConfig = ImageConfig()
    temporal: TemporalConfig = TemporalConfig()
    sampling: SamplingConfig = SamplingConfig()
    splits: SplitConfig = SplitConfig()
    loader: LoaderConfig = LoaderConfig()
    require_success_marker: bool = True

    @classmethod
    def from_yaml(cls, path: str | Path) -> "DataConfig":
        path = Path(path)
        with path.open("r", encoding="utf-8") as handle:
            raw = yaml.safe_load(handle)

        config = cls.model_validate(raw)
        # Paths in YAML are interpreted relative to the process working directory.
        return config


# <--- start SE3 --->
class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

class ObserverModelConfig(StrictModel):
    feature_channels: int = Field(default=128, ge=8)
    descriptor_dim: int = Field(default=256, ge=16)
    motion_dim: int = Field(default=128, ge=8)
    temporal_layers: int = Field(default=2, ge=0)
    keypoints: int = Field(default=8, ge=2)
    keypoint_dim: int = Field(default=32, ge=4)
    scene_dim: int = Field(default=256, ge=16)
    default_dt: float = Field(default=0.01, gt=0.0)
    standardiser_momentum: float = Field(default=0.01, gt=0.0, le=1.0)
    # Defaults reproduce the networks of earlier checkpoints; see models/observer.py.
    normalisation: Literal["group", "channel"] = "group"
    object_readout: Literal["image", "glimpse"] = "image"
    glimpse_px: int = Field(default=96, ge=16)
    surface_slots: int = Field(default=0, ge=0)
    shape_latent_dim: int = Field(default=0, ge=0)
    object_estimator: Literal["batch", "recursive"] = "batch"
    recurrent_dim: int = Field(default=256, ge=8)
    locator_frames: int = Field(default=4, ge=1)


class ObserverLossConfig(StrictModel):
    """Loss weights; see ball_world_model.training.losses for the definition of each term."""
    pose: float = Field(default=1.0, ge=0.0)
    twist: float = Field(default=1.0, ge=0.0)
    acceleration: float = Field(default=1.0, ge=0.0)
    rollout: float = Field(default=0.1, ge=0.0)
    rollout_steps: int = Field(default=5, ge=1)
    orientation_scale_deg: float = Field(default=5.0, gt=0.0)
    kinematic: float = Field(default=0.0, ge=0.0)
    gravity: float = Field(default=1.0, ge=0.0)
    gravity_scale_deg: float = Field(default=5.0, gt=0.0)
    pose_twist: float = Field(default=0.0, ge=0.0)
    locator: float = Field(default=1.0, ge=0.0)
    surfaces: float = Field(default=1.0, ge=0.0)
    surface_normal_scale_deg: float = Field(default=2.0, gt=0.0)
    shape: float = Field(default=1.0, ge=0.0)
    measurement: float = Field(default=1.0, ge=0.0)
    belief: float = Field(default=1.0, ge=0.0)
    # "symmetric": the object's orientation is scored against the closest of the poses its
    # images cannot tell apart (needs the symmetry rotations of the data).
    orientation: Literal["chordal", "symmetric"] = "chordal"


class OptimiserConfig(StrictModel):
    learning_rate: float = Field(default=3.0e-4, gt=0.0)
    weight_decay: float = Field(default=5.0e-2, ge=0.0)


class TrainerConfig(StrictModel):
    output_directory: Path = Path("outputs/training")
    epochs: int = Field(default=100, ge=1)
    accelerator: str = "auto"
    devices: str | int | list[int] = "auto"
    precision: str | int = "32-true"
    gradient_clip_norm: float = Field(default=1.0, ge=0.0)
    deterministic: bool = True
    # Seeds model initialisation, shuffling and loader workers, so runs compare at equal seeds.
    seed: int = 0
    log_every_n_steps: int = Field(default=10, ge=1)
    num_sanity_val_steps: int = Field(default=2, ge=0)
    # Every this many training steps, log each loss group's gradient norm on the frame encoder and
    # its share of the total (which term drives the shared features); 0: never.
    gradient_share_every: int = Field(default=0, ge=0)


class CheckpointConfig(StrictModel):
    monitor: str = "validation/loss"
    mode: Literal["min", "max"] = "min"
    save_top_k: int = Field(default=1, ge=-1)
    save_last: bool = True
    # Keep a snapshot every this many epochs (epoch-NNN.ckpt, for probing how the model develops);
    # 0: none.
    every_n_epochs: int = Field(default=0, ge=0)


class TensorBoardConfig(StrictModel):
    name: str = "tensorboard"
    version: str | int | None = None


class KinematicTrainingConfig(StrictModel):
    data_config: Path
    model: ObserverModelConfig = ObserverModelConfig()
    loss: ObserverLossConfig = ObserverLossConfig()
    optimiser: OptimiserConfig = OptimiserConfig()
    training: TrainerConfig = TrainerConfig()
    checkpoint: CheckpointConfig = CheckpointConfig()
    tensorboard: TensorBoardConfig = TensorBoardConfig()

    @classmethod
    def from_yaml(cls, path: str | Path) -> "KinematicTrainingConfig":
        path = Path(path)
        return cls.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
