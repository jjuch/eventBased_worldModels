"""Training of the learned rollout models of experiment A on simulator states.

All data stay in memory on the device; one epoch draws ``windows_per_trajectory`` random windows
of every training trajectory with fresh observation noise. Validation windows and their noise are
fixed. The loss is dimensionless:

    position   mean over components of ((p_hat - p) / displacement_std)^2
    rotation   chordal angle^2 / orientation_scale^2

summed, averaged over all predicted frames of the training horizon.
"""
from __future__ import annotations

import csv
import math
import time
from pathlib import Path
from typing import Literal

import torch
import yaml
from pydantic import BaseModel, ConfigDict, Field
from torch import Tensor, nn
from torch.utils.tensorboard import SummaryWriter

from ball_world_model.config import SplitConfig
from ball_world_model.data.states import (
    ObservationNoise,
    RolloutWindows,
    StateTrajectories,
    fixed_windows,
    load_states,
    make_windows,
    random_window_starts,
    split_states,
)
from ball_world_model.geometry.se3 import chordal_angle_squared
from ball_world_model.models.rollout.context import RolloutScales, StateEncoder
from ball_world_model.models.rollout.se3_dynamics import SE3Dynamics

ModelKind = Literal["se3", "se3_held_acceleration"]


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RolloutDataConfig(_Section):
    """states_path: trajectories.h5 of the state dataset (relative to the working directory)."""
    states_path: Path
    split: SplitConfig = SplitConfig()
    context_frames: int = Field(default=10, ge=3)
    train_horizon: int = Field(default=50, ge=1)  # frames
    eval_horizon: int = Field(default=100, ge=1)  # frames
    windows_per_trajectory: int = Field(default=2, ge=1)
    position_noise_std_m: float = Field(default=0.003, gt=0.0)
    rotation_noise_std_deg: float = Field(default=0.6, gt=0.0)
    evaluation_seed: int = 20261130

    @property
    def noise(self) -> ObservationNoise:
        return ObservationNoise(self.position_noise_std_m, self.rotation_noise_std_deg)


class RolloutModelConfig(_Section):
    kind: ModelKind
    hidden: int = Field(default=320, ge=8)
    latent_dim: int = Field(default=16, ge=1)


class RolloutTrainingConfig(_Section):
    seed: int = 0
    epochs: int = Field(default=100, ge=1)
    batch_size: int = Field(default=256, ge=1)
    learning_rate: float = Field(default=3.0e-4, gt=0.0)
    weight_decay: float = Field(default=0.05, ge=0.0)
    gradient_clip_norm: float = Field(default=1.0, gt=0.0)
    orientation_scale_deg: float = Field(default=15.0, gt=0.0)


class RolloutConfig(_Section):
    data: RolloutDataConfig
    model: RolloutModelConfig
    training: RolloutTrainingConfig = RolloutTrainingConfig()

    @classmethod
    def from_yaml(cls, path: str | Path) -> RolloutConfig:
        return cls.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))


def compute_scales(states: StateTrajectories, context_frames: int, horizon: int) -> RolloutScales:
    """Statistics of the (noise-free) training trajectories."""
    rate = 1.0 / states.frame_dt
    acceleration = (states.linear_velocity[:, 1:] - states.linear_velocity[:, :-1]) * rate
    angular = (states.angular_velocity[:, 1:] - states.angular_velocity[:, :-1]) * rate
    first = context_frames - 1
    displacement = torch.cat([
        states.position[:, first + step] - states.position[:, first]
        for step in range(1, horizon + 1)
    ])
    triple = lambda values: tuple(float(v) for v in values)  # noqa: E731
    spread = lambda values: triple(values.flatten(0, 1).std(0).clamp_min(1.0e-3))  # noqa: E731
    return RolloutScales(
        velocity_std=spread(states.linear_velocity),
        angular_velocity_std=spread(states.angular_velocity),
        acceleration_mean=triple(acceleration.flatten(0, 1).mean(0)),
        acceleration_std=spread(acceleration),
        angular_acceleration_std=spread(angular),
        displacement_std=float(displacement.std(0).square().mean().sqrt()),
    )


def build_model(config: RolloutConfig, scales: RolloutScales, frame_dt: float) -> nn.Module:
    """Every model maps (context_position, context_rotation, horizon) to future poses."""
    noise = config.data.noise
    encoder = StateEncoder(
        scales, config.data.context_frames, frame_dt, noise.position_std_m,
        noise.rotation_std_rad, config.model.hidden, config.model.latent_dim)
    return SE3Dynamics(
        encoder, scales, config.model.hidden, config.model.latent_dim,
        hold_acceleration=config.model.kind == "se3_held_acceleration")


def rollout_loss(
    positions: Tensor,
    rotations: Tensor,
    windows: RolloutWindows,
    position_scale: float,
    orientation_scale_rad: float,
) -> tuple[Tensor, Tensor]:
    """(position term, rotation term), both dimensionless scalars."""
    position = ((positions - windows.future_position) / position_scale).square().mean()
    rotation = chordal_angle_squared(
        rotations, windows.future_rotation).mean() / orientation_scale_rad**2
    return position, rotation


def train_rollout(config_path: str | Path, output: str | Path) -> Path:
    """Train one model with one seed into ``output``; returns the best checkpoint."""
    config = RolloutConfig.from_yaml(config_path)
    output = Path(output)
    if (output / "best.pt").exists():
        raise FileExistsError(f"{output} already holds a trained model.")
    output.mkdir(parents=True, exist_ok=True)
    (output / "rollout.yaml").write_text(
        yaml.safe_dump(config.model_dump(mode="json"), sort_keys=False), encoding="utf-8")
    torch.manual_seed(config.training.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data, training = config.data, config.training

    states = load_states(data.states_path)
    train = split_states(states, data.split, "train").to(device)
    validation = split_states(states, data.split, "validation").to(device)
    scales = compute_scales(train, data.context_frames, data.train_horizon)
    validation_windows = fixed_windows(
        validation, data.context_frames, data.train_horizon, data.windows_per_trajectory,
        data.noise, data.evaluation_seed)

    model = build_model(config, scales, states.frame_dt).to(device)
    parameters = sum(p.numel() for p in model.parameters())
    print(f"{config.model.kind}: {parameters:,} parameters; {len(train)} training and "
          f"{len(validation)} validation trajectories", flush=True)
    optimiser = torch.optim.AdamW(
        model.parameters(), lr=training.learning_rate, weight_decay=training.weight_decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, training.epochs)
    # Window order, starts and noise: their own seeded stream, the same for every model.
    generator = torch.Generator(device).manual_seed(training.seed + 1)
    scale_rad = math.radians(training.orientation_scale_deg)
    writer = SummaryWriter(output / "tensorboard")
    best = math.inf
    rows = []

    def losses(windows: RolloutWindows) -> tuple[Tensor, Tensor]:
        positions, rotations = model(
            windows.context_position, windows.context_rotation, data.train_horizon)
        return rollout_loss(positions, rotations, windows, scales.displacement_std, scale_rad)

    for epoch in range(training.epochs):
        started = time.time()
        model.train()
        index = torch.arange(len(train), device=device).repeat(data.windows_per_trajectory)
        index = index[torch.randperm(len(index), generator=generator, device=device)]
        start = random_window_starts(
            len(index), train.frames, data.context_frames + data.train_horizon, generator)
        totals = torch.zeros(2, device=device)
        for first in range(0, len(index), training.batch_size):
            part = slice(first, first + training.batch_size)
            windows = make_windows(
                train, index[part], start[part], data.context_frames, data.train_horizon,
                data.noise, generator)
            position, rotation = losses(windows)
            optimiser.zero_grad()
            (position + rotation).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), training.gradient_clip_norm)
            optimiser.step()
            totals += torch.stack((position, rotation)).detach() * len(windows.index)
        schedule.step()
        model.eval()
        with torch.no_grad():
            positions, rotations = model(
                validation_windows.context_position, validation_windows.context_rotation,
                data.train_horizon)
            position, rotation = rollout_loss(
                positions, rotations, validation_windows, scales.displacement_std, scale_rad)
            final_error = torch.linalg.norm(
                positions[:, -1] - validation_windows.future_position[:, -1], dim=-1)
        row = {
            "epoch": epoch,
            "train_loss_position": float(totals[0]) / len(index),
            "train_loss_rotation": float(totals[1]) / len(index),
            "validation_loss_position": float(position),
            "validation_loss_rotation": float(rotation),
            "validation_loss": float(position + rotation),
            "validation_final_position_median_mm": 1000 * float(final_error.median()),
            "seconds": time.time() - started,
        }
        if not math.isfinite(row["validation_loss"]):
            raise RuntimeError(f"Non-finite validation loss at epoch {epoch}.")
        rows.append(row)
        for name, value in row.items():
            if name != "epoch":
                writer.add_scalar(name, value, epoch)
        checkpoint = {
            "config": config.model_dump(mode="json"), "scales": vars(scales),
            "frame_dt": states.frame_dt, "state_dict": model.state_dict(), "epoch": epoch,
            "parameters": parameters,
        }
        if row["validation_loss"] < best:
            best = row["validation_loss"]
            torch.save(checkpoint, output / "best.pt")
        torch.save(checkpoint, output / "last.pt")
        with (output / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
            table = csv.DictWriter(handle, fieldnames=list(row))
            table.writeheader()
            table.writerows(rows)
        print(" ".join(f"{k}={v:.4g}" for k, v in row.items()), flush=True)
    writer.close()
    return output / "best.pt"


def load_rollout_model(
    checkpoint: str | Path, device: torch.device | str
) -> tuple[nn.Module, RolloutConfig]:
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    config = RolloutConfig.model_validate(saved["config"])
    model = build_model(config, RolloutScales(**saved["scales"]), saved["frame_dt"])
    model.load_state_dict(saved["state_dict"])
    return model.to(device).eval(), config
