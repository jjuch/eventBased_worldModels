"""Where the object read-out looks, and how much the background moves the estimates.

attention_plots       one figure per window: the soft keypoints behind the object pose on the
                      last context frame ("image" read-out), or the locator heatmap, the region
                      read by the pose head and its layout channels ("glimpse" read-out).
compare_backgrounds   the same windows (same trajectory, start frame and camera path) rendered in
                      two datasets that differ only in their background: the difference between
                      the two predictions is the background sensitivity of the observer. With
                      identical object pixels a background-invariant observer predicts the same.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from torch.utils.data import default_collate

from ball_world_model.config import DataConfig
from ball_world_model.data.dataset import RenderedTrajectoryDataset
from ball_world_model.data.transforms import denormalise_rgb
from ball_world_model.geometry.se3 import rotation_angle
from ball_world_model.models.glimpse import ObjectGlimpse
from ball_world_model.models.observer import SE3Observer
from ball_world_model.training.module import SE3ObserverModule
from ball_world_model.training.targets import anchor_window_targets

from .plots import file_safe


def _pixels(coordinates: np.ndarray, size: int) -> np.ndarray:
    """Image coordinates in [-1, 1] (pixel centres) -> pixel positions for imshow."""
    return (coordinates + 1.0) / 2.0 * (size - 1)


def _image(frame: torch.Tensor, normalisation: str) -> np.ndarray:
    return denormalise_rgb(frame, normalisation).permute(1, 2, 0).numpy()


def _overlay(axis, image: np.ndarray, heatmap: np.ndarray, title: str) -> None:
    """Heatmap (any resolution) stretched over the image."""
    height, width = image.shape[:2]
    axis.imshow(image.mean(-1), cmap="gray", vmin=0.0, vmax=1.0)
    axis.imshow(
        heatmap, cmap="magma", alpha=0.65, extent=(-0.5, width - 0.5, height - 0.5, -0.5),
        interpolation="nearest",
    )
    axis.set_title(title, fontsize=7)


@torch.inference_mode()
def attention_figure(
    path: Path,
    model: SE3Observer,
    context_rgb: torch.Tensor,
    normalisation: str,
    true_centre: torch.Tensor | None = None,
    title: str = "",
    filter_crop_centre: torch.Tensor | None = None,
) -> None:
    """Read-out of the last context frame of one window; context_rgb [T, 3, H, W] on the model's
    device, true_centre [2] the projected object centre in image coordinates (optional).
    filter_crop_centre [2]: where the recursive observer read its last crop (centred on the
    predicted object); drawn in magenta, and that crop is the one shown."""
    window = context_rgb[None]
    frame = _image(window[0, -1], normalisation)
    height, width = frame.shape[:2]
    if model.config.object_readout == "image":
        keypoints = model.spatial_encoder(model.frame_encoder(window))
        maps = keypoints.attention_maps[0, -1].cpu().numpy()
        coordinates = keypoints.coordinates[0, -1].cpu().numpy()
        confidence = keypoints.confidence[0, -1].cpu().numpy()
        figure, axes = plt.subplots(1, len(maps) + 1, figsize=(2.0 * (len(maps) + 1), 2.6))
        axes[0].imshow(frame)
        axes[0].scatter(_pixels(coordinates[:, 0], width), _pixels(coordinates[:, 1], height),
                        c="red", s=10)
        axes[0].set_title(f"{title}\nkeypoints (whole image)", fontsize=7)
        for index, axis in enumerate(axes[1:]):
            _overlay(axis, frame, maps[index], f"kp{index} conf {confidence[index]:.3f}")
    else:
        glimpse = model.object_glimpse(window)
        locator = glimpse.locator_weights[0, -1].cpu().numpy()
        centre = glimpse.centres[0, -1].cpu().numpy()
        crop_centre = glimpse.crop_centres[0, -1]
        locator_crop_centre = crop_centre
        if filter_crop_centre is not None:
            crop_centre = filter_crop_centre
        size = model.glimpse.glimpse_px
        crop = _image(
            ObjectGlimpse.image_crops(window[0, -1:], crop_centre[None], size)[0].cpu(),
            normalisation,
        )
        layout = glimpse.layout[0, -1]
        if filter_crop_centre is not None:
            fine_maps, _ = model.frame_encoder.levels(window)
            layout = model.glimpse.describe_at(
                fine_maps[:, -1], glimpse.centres[:, -1], filter_crop_centre[None]
            )[0][0]
        layout = layout.abs().cpu().numpy()
        shown = min(len(layout), 8)
        figure, axes = plt.subplots(2, shown, figsize=(2.0 * shown, 4.4))
        for axis in axes.ravel():
            axis.axis("off")
        _overlay(axes[0, 0], frame, locator, f"{title}\nlocator heatmap")
        half = (size - 1) / 2.0
        boxes = [(locator_crop_centre, "cyan")]
        if filter_crop_centre is not None:
            boxes.append((filter_crop_centre, "magenta"))
        for centre_of_box, colour in boxes:
            box_x = _pixels(centre_of_box[0].item(), width)
            box_y = _pixels(centre_of_box[1].item(), height)
            axes[0, 0].add_patch(plt.Rectangle(
                (box_x - half, box_y - half), size, size, fill=False, edgecolor=colour,
                linewidth=1.0,
            ))
        axes[0, 0].scatter(_pixels(centre[0], width), _pixels(centre[1], height), c="red", s=8)
        if true_centre is not None:
            true = true_centre.cpu().numpy()
            axes[0, 0].scatter(_pixels(true[0], width), _pixels(true[1], height), marker="+",
                               c="lime", s=40)
        axes[0, 1].imshow(crop)
        axes[0, 1].set_title(
            "region read by the pose head"
            + (" (filter crop, magenta)" if filter_crop_centre is not None else " (cyan)"),
            fontsize=7,
        )
        for index in range(shown):
            _overlay(axes[1, index], crop, layout[index], f"layout channel {index} (|value|)")
    for axis in np.ravel(axes):
        axis.set_xticks([])
        axis.set_yticks([])
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=90)
    plt.close(figure)


def attention_plots(
    output: Path,
    model: SE3Observer,
    loader,
    device: torch.device,
    count: int,
    normalisation: str,
) -> None:
    """attention_figure for the first ``count`` windows of the loader."""
    drawn = 0
    for batch in loader:
        if drawn >= count:
            break
        centres = _true_centres(batch)
        filter_crops = _filter_crop_centres(model, batch, device)
        for index in range(min(len(batch["context_rgb"]), count - drawn)):
            window = file_safe(batch["trajectory_id"][index])
            name = f"window_{window}_start{int(batch['start_frame'][index])}"
            attention_figure(
                output / f"{name}.png",
                model,
                batch["context_rgb"][index].to(device),
                normalisation,
                None if centres is None else centres[index, -1],
                title=f"{batch['trajectory_id'][index]} ({batch['camera_mode'][index]})",
                filter_crop_centre=None if filter_crops is None else filter_crops[index],
            )
            drawn += 1


@torch.inference_mode()
def _filter_crop_centres(
    model: SE3Observer, batch: dict[str, Any], device: torch.device
) -> torch.Tensor | None:
    """Where the recursive observer's forward pass read its last crop, [B, 2]; None for the
    batch observer."""
    if model.config.object_estimator != "recursive":
        return None
    prediction = model(
        batch["context_rgb"].to(device),
        batch["context_time"].to(device),
        batch["focal_length_px"].to(device),
    )
    return prediction.object_belief.crop_centres[:, 0, -1]


def _true_centres(batch: dict[str, Any]) -> torch.Tensor | None:
    if "focal_length_px" not in batch:
        return None
    return anchor_window_targets(batch).object_image_centre


def _window_key(dataset: RenderedTrajectoryDataset, index: int) -> tuple[str, int]:
    window = dataset.windows[index]
    row = dataset.frame.iloc[window.row_index]
    return str(row["trajectory_id"]).zfill(8), dataset._start_frame(window, int(row["frame_count"]))


def _camera_states(dataset: RenderedTrajectoryDataset, index: int) -> np.ndarray:
    row = dataset.frame.iloc[dataset.windows[index].row_index]
    with np.load(row["states_path"]) as states:
        return np.concatenate((states["camera_position"], states["camera_quaternion_xyzw"]), -1)


def paired_windows(
    first: RenderedTrajectoryDataset, second: RenderedTrajectoryDataset
) -> tuple[list[tuple[int, int]], int]:
    """Index pairs of windows with the same trajectory id, start frame and camera path, and the
    number of candidates skipped because their camera paths differ (e.g. a moving-camera
    trajectory against its fixed-camera twin)."""
    second_index = {_window_key(second, index): index for index in range(len(second))}
    pairs, skipped = [], 0
    for index in range(len(first)):
        match = second_index.get(_window_key(first, index))
        if match is None:
            continue
        if np.allclose(_camera_states(first, index), _camera_states(second, match), atol=1e-6):
            pairs.append((index, match))
        else:
            skipped += 1
    return pairs, skipped


def _describe(values: np.ndarray) -> dict[str, float]:
    return {
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
        "maximum": float(values.max()),
    }


def _angle_deg(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    return torch.rad2deg(rotation_angle(first, second))


@torch.inference_mode()
def _window_quantities(model: SE3Observer, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
    prediction = model(batch["context_rgb"], batch["context_time"], batch.get("focal_length_px"))
    targets = anchor_window_targets(batch)
    return {
        "object_in_camera_position": prediction.object_in_camera.position,
        "object_in_camera_rotation": prediction.object_in_camera.rotation,
        "object_linear_velocity": prediction.object.interval_twists.linear,
        "object_angular_velocity": prediction.object.interval_twists.angular,
        "camera_position": prediction.camera.frame_poses.position,
        "gravity": prediction.gravity,
        "position_error_m": torch.linalg.vector_norm(
            prediction.object_in_camera.position - targets.object_in_camera.position, dim=-1
        ).mean(-1),
        "orientation_error_deg": _angle_deg(
            prediction.object_in_camera.rotation, targets.object_in_camera.rotation
        ).mean(-1),
    }


def _differences(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Per-window difference between the two backgrounds' predictions (means over frames or
    intervals)."""

    def distance(name: str) -> torch.Tensor:
        return torch.linalg.vector_norm(a[name] - b[name], dim=-1).mean(-1)

    # atan2 form: arccos of a cosine near 1 has a float32 floor of about 0.02 degrees.
    gravity_angle = torch.atan2(
        torch.linalg.vector_norm(torch.cross(a["gravity"], b["gravity"], dim=-1), dim=-1),
        (a["gravity"] * b["gravity"]).sum(-1),
    )
    return {
        "object_in_camera_position_m": distance("object_in_camera_position"),
        "object_in_camera_orientation_deg": _angle_deg(
            a["object_in_camera_rotation"], b["object_in_camera_rotation"]
        ).mean(-1),
        "object_linear_velocity_mps": distance("object_linear_velocity"),
        "object_angular_velocity_radps": distance("object_angular_velocity"),
        "camera_position_m": distance("camera_position"),
        "gravity_direction_deg": torch.rad2deg(gravity_angle),
    }


def compare_backgrounds(
    checkpoint_path: str | Path,
    data_configs: Sequence[str | Path],
    output_directory: str | Path,
    split: str = "test",
    maximum_windows: int = 2_000,
    attention_windows: int = 6,
    batch_size: int = 8,
) -> Path:
    """Run one checkpoint on the same windows in two datasets; write metrics.json, per-window
    differences (window_differences.csv) and side-by-side attention figures."""
    first_path, second_path = (Path(path) for path in data_configs)
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    module = SE3ObserverModule.load_from_checkpoint(checkpoint_path, map_location="cpu")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = module.model.to(device).eval()

    configs = [DataConfig.from_yaml(path) for path in (first_path, second_path)]
    datasets = [
        RenderedTrajectoryDataset(config.manifest_path or config.root / "manifest.parquet",
                                  config, split=split)
        for config in configs
    ]
    pairs, skipped = paired_windows(*datasets)
    pairs = pairs[:maximum_windows]
    if not pairs:
        raise ValueError(
            "The two datasets share no windows with the same trajectory, start frame and camera "
            f"path ({skipped} candidates had different camera paths)."
        )

    records: dict[str, list[np.ndarray]] = {}
    modes: list[str] = []
    identifiers: list[str] = []
    for start in range(0, len(pairs), batch_size):
        chunk = pairs[start : start + batch_size]
        batches = []
        for side, dataset in enumerate(datasets):
            batch = default_collate([dataset[pair[side]] for pair in chunk])
            batches.append({
                key: value.to(device) if torch.is_tensor(value) else value
                for key, value in batch.items()
            })
        first, second = (_window_quantities(model, batch) for batch in batches)
        for name, value in _differences(first, second).items():
            records.setdefault(name, []).append(value.cpu().numpy())
        for label, quantities in (("a", first), ("b", second)):
            for name in ("position_error_m", "orientation_error_deg"):
                records.setdefault(f"{name}_{label}", []).append(quantities[name].cpu().numpy())
        modes.extend(batches[0]["camera_mode"])
        identifiers.extend(
            f"{trajectory}:{int(frame)}"
            for trajectory, frame in zip(
                batches[0]["trajectory_id"], batches[0]["start_frame"], strict=True
            )
        )

    values = {name: np.concatenate(parts) for name, parts in records.items()}
    mode_array = np.asarray(modes)
    summary: dict[str, Any] = {
        "checkpoint": str(Path(checkpoint_path).resolve()),
        "dataset_a": str(configs[0].root),
        "dataset_b": str(configs[1].root),
        "split": split,
        "windows": len(pairs),
        "skipped_different_camera": skipped,
        "difference": {name: _describe(value) for name, value in values.items()
                       if not name.endswith(("_a", "_b"))},
        "error_a": {name[:-2]: _describe(value) for name, value in values.items()
                    if name.endswith("_a")},
        "error_b": {name[:-2]: _describe(value) for name, value in values.items()
                    if name.endswith("_b")},
        "difference_by_camera_mode": {
            mode: {
                name: _describe(value[mode_array == mode])
                for name, value in values.items()
                if name.startswith("object_in_camera")
            }
            for mode in sorted(set(modes))
        },
    }
    (output / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (output / "window_differences.csv").open("w", encoding="utf-8") as handle:
        names = sorted(values)
        handle.write("window,camera_mode," + ",".join(names) + "\n")
        for row in range(len(pairs)):
            fields = [f"{values[name][row]:.6g}" for name in names]
            handle.write(f"{identifiers[row]},{mode_array[row]}," + ",".join(fields) + "\n")

    normalisation = configs[0].image.normalization
    for pair in pairs[:attention_windows]:
        for side, dataset in enumerate(datasets):
            sample = default_collate([dataset[pair[side]]])
            centres = _true_centres(sample)
            window = file_safe(sample["trajectory_id"][0])
            name = f"window_{window}_start{int(sample['start_frame'][0])}"
            attention_figure(
                output / "attention" / f"{name}_{'ab'[side]}.png",
                model,
                sample["context_rgb"][0].to(device),
                normalisation,
                None if centres is None else centres[0, -1],
                title=f"{'AB'[side]}: {Path(configs[side].root).parent.name}",
            )
    (output / "datasets.yaml").write_text(
        yaml.safe_dump({"a": str(first_path), "b": str(second_path)}), encoding="utf-8"
    )
    return output
