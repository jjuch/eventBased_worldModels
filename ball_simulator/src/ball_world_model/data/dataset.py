from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from scipy.spatial.transform import Rotation

from ball_world_model.config import DataConfig
from .manifest import load_manifest
from .scene_geometry import (
    SUPPORT_DIRECTIONS,
    contact_free_starts,
    load_scene_geometry,
    load_symmetry_rotations,
)
from .transforms import FrameTransform
from .discovery import REQUIRED_STATE_FIELDS, animation_frame_paths

@dataclass(frozen=True, slots=True)
class WindowIndex:
    row_index: int
    window_index: int


class RenderedTrajectoryDataset(Dataset[dict[str, object]]):
    def __init__(
        self,
        manifest: str | Path | pd.DataFrame,
        config: DataConfig,
        *,
        split: str,
    ) -> None:
        frame = (
            load_manifest(manifest) 
            if not isinstance(manifest, pd.DataFrame) else manifest.copy()
        )
        # "all" evaluates a held-out dataset on every trajectory, whatever its split label.
        selected = frame if split == "all" else frame.loc[frame["split"] == split]
        self.frame = selected.reset_index(drop=True)
        if self.frame.empty:
            raise ValueError(f"Manifest contains no trajectories for split {split!r}.")

        self.config = config
        self.split = split
        self.frame_transform = FrameTransform(config.image)
        # First frames allowed per trajectory row; None: every start (no contact filter).
        self.valid_starts: dict[int, np.ndarray] | None = None
        if config.sampling.contact_free:
            self._keep_contact_free_trajectories()
        self.windows = self._build_window_index()

    def _keep_contact_free_trajectories(self) -> None:
        """Find the contact-free window starts of every trajectory and drop trajectories with
        none (see SamplingConfig.contact_free)."""
        required = self.config.temporal.required_source_frames
        if self.config.temporal.frame_stride != 1:
            raise ValueError("contact_free sampling needs frame_stride 1.")
        gravity = np.asarray(self.config.gravity_world, dtype=float)
        starts, keep = {}, []
        for row_index, row in self.frame.iterrows():
            with np.load(Path(row["states_path"])) as states:
                found = contact_free_starts(
                    np.asarray(states["time"], float), np.asarray(states["linear_velocity"], float),
                    gravity, required, self.config.sampling.contact_tolerance_mps)
            if len(found):
                starts[len(keep)] = found
                keep.append(row_index)
        if not keep:
            raise ValueError(
                f"No contact-free window of {required} frames in split {self.split!r}.")
        self.frame = self.frame.loc[keep].reset_index(drop=True)
        self.valid_starts = starts


    def _build_window_index(self) -> list[WindowIndex]:
        required = self.config.temporal.required_source_frames
        windows: list[WindowIndex] = []

        for row_index, row in self.frame.iterrows():
            available = (int(row["frame_count"]) - required + 1 if self.valid_starts is None
                         else len(self.valid_starts[row_index]))
            if available <= 0:
                raise ValueError(
                    f"Trajectory {row['trajectory_id']} has {row['frame_count']} frames, "
                    f"but {required} are required."
                )

            count = min(self.config.sampling.windows_per_trajectory, available)
            for window_index in range(count):
                windows.append(
                    WindowIndex(
                        row_index=row_index,
                        window_index=window_index,
                    )
                )
        return windows


    def __len__(self) -> int:
        return len(self.windows)


    def _start_frame(self, item: WindowIndex, frame_count: int) -> int:
        required = self.config.temporal.required_source_frames
        maximum_start = frame_count - required

        if self.valid_starts is not None:
            starts = self.valid_starts[item.row_index]
            if not self.config.sampling.random_start:
                # Spread the windows over the contact-free starts.
                count = min(self.config.sampling.windows_per_trajectory, len(starts))
                return int(starts[(item.window_index * len(starts)) // count])
            seed = np.random.SeedSequence(
                [self.config.sampling.seed, item.row_index, item.window_index])
            return int(np.random.default_rng(seed).choice(starts))

        if not self.config.sampling.random_start:
            if self.config.sampling.windows_per_trajectory == 1:
                return 0
            return min(item.window_index, maximum_start)

        # Deterministic per item and epoch-independent for reproducible baselines.
        seed = np.random.SeedSequence([
            self.config.sampling.seed,
            item.row_index,
            item.window_index,
        ])
        rng = np.random.default_rng(seed)
        return int(rng.integers(0, maximum_start + 1))


    def _indices(self, start_frame: int) -> tuple[np.ndarray, np.ndarray]:
        temporal = self.config.temporal
        all_indices = start_frame + np.arange(
            temporal.context_frames + temporal.prediction_frames
        ) * temporal.frame_stride
        return (
            all_indices[: temporal.context_frames],
            all_indices[temporal.context_frames :],
        )


    def _load_images(self, rgb_directory: Path, indices: np.ndarray) -> torch.Tensor:
        frame_paths = animation_frame_paths(rgb_directory)

        images = []
        for index in indices:
            # Dataset indices are zero-based.
            # Blender animation frame numbers are one-based.
            zero_based_index = int(index)

            if zero_based_index >= len(frame_paths):
                raise IndexError(
                    f"Requested frame{zero_based_index}, "
                    f"but {rgb_directory} contains only "
                    f"{len(frame_paths)} frames."
                )

            path = frame_paths[zero_based_index]
            with Image.open(path) as image:
                images.append(self.frame_transform(image))
        return torch.stack(images, dim=0)


    @staticmethod
    def _tensor(array: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(np.asarray(array), dtype=torch.float32)


    def __getitem__(self, index: int) -> dict[str, object]:
        window = self.windows[index]
        row = self.frame.iloc[window.row_index]
        frame_count = int(row["frame_count"])
        start_frame = self._start_frame(window, frame_count)
        context_indices, future_indices = self._indices(start_frame)
        rgb_directory = Path(row["rgb_directory"])

        context_rgb = self._load_images(rgb_directory, context_indices)
        future_rgb = self._load_images(rgb_directory, future_indices)

        with np.load(Path(row["states_path"])) as states:
            data = {name: np.asarray(states[name]) for name in REQUIRED_STATE_FIELDS}

        sample: dict[str, object] = {
            "trajectory_id": str(row["trajectory_id"]).zfill(8),
            "camera_mode": str(row["camera_mode"]),
            "gravity_world": torch.as_tensor(self.config.gravity_world, dtype=torch.float32),
            "start_frame": int(start_frame),
            "context_indices": torch.as_tensor(context_indices, dtype=torch.int64),
            "future_indices": torch.as_tensor(future_indices, dtype=torch.int64),
            "context_rgb": context_rgb,
            "future_rgb": future_rgb,
        }

        if self.config.focal_length_px is not None:
            sample["focal_length_px"] = torch.tensor(self.config.focal_length_px)

        for name, array in data.items():
            sample[f"context_{name}"] = self._tensor(array[context_indices])
            sample[f"future_{name}"] = self._tensor(array[future_indices])

        if "trajectories_path" in row.index:
            sample.update(self._scene_targets(str(row["trajectories_path"]), data, context_indices))
        return sample

    def _scene_targets(
        self, trajectories_path: str, data: dict[str, np.ndarray], context_indices: np.ndarray
    ) -> dict[str, object]:
        """True shape and surfaces of the trajectory's dataset (world frame), the gap to each
        surface at every context frame, and the body's symmetry rotations (body frame, when the
        dataset's renders list them)."""
        scene = load_scene_geometry(trajectories_path)
        rotation = Rotation.from_quat(data["quaternion_xyzw"][context_indices]).as_matrix()
        symmetries = load_symmetry_rotations(trajectories_path)
        targets = {} if symmetries is None else {"symmetry_rotations": self._tensor(symmetries)}
        return targets | {
            "shape_kind": scene.shape_kind,
            "shape_support": self._tensor(scene.support(SUPPORT_DIRECTIONS)),
            "shape_inertia": self._tensor(scene.inertia_per_mass),
            "surface_point": self._tensor(scene.surface_points),
            "surface_normal": self._tensor(scene.surface_normals),
            "context_gap": self._tensor(
                scene.gaps(data["position"][context_indices].astype(float), rotation)),
        }


def build_dataloader(
    dataset: RenderedTrajectoryDataset,
    config: DataConfig,
    *,
    shuffle: bool,
) -> DataLoader:
    loader = config.loader
    kwargs: dict[str, object] = {
        "dataset": dataset,
        "batch_size": loader.batch_size,
        "shuffle": shuffle,
        "num_workers": loader.workers,
        "pin_memory": loader.pin_memory and torch.cuda.is_available(),
        "drop_last": False,
    }
    if loader.workers > 0:
        kwargs["prefetch_factor"] = loader.prefetch_factor
        kwargs["persistent_workers"] = loader.persistent_workers

    return DataLoader(**kwargs)
