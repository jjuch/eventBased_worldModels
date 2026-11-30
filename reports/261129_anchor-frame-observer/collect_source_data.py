"""Collect the numbers of the report from an experiment workspace into source_data/.

Outputs (CSV, one row per item):
    source_data/evaluations.csv            key metrics of every evaluation of the report's runs
    source_data/background_comparisons.csv paired background comparisons (prediction differences)
    source_data/training_curves.csv        validation metrics per epoch (TensorBoard)
    source_data/parameter_counts.csv       parameters per architecture and top-level module

Run from the repository root with the project environment, after new runs or evaluations:

    python reports/261129_anchor-frame-observer/collect_source_data.py \
        --workspace local_experiments/accel_magnus
    python reports/261129_anchor-frame-observer/generate_report_figures.py \
        --workspace local_experiments/accel_magnus
    make -C reports/261129_anchor-frame-observer
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
from pathlib import Path

import torch

from ball_world_model.models.observer import SE3Observer, SE3ObserverConfig

REPORT = Path(__file__).resolve().parent
# Runs of the report, in presentation order: (run folder, label, frame of the targets).
RUNS = (
    ("default", "A0 world frame", "world"),
    ("kinematic_loss", "A0 world frame, kinematic loss", "world"),
    ("step0_kinematic", "A1 anchor frame, fixed camera", "anchor"),
    ("step1_moving_ball", "A1 anchor frame, moving camera", "anchor"),
    ("step1_channel_norm", "A2 channel normalisation", "anchor"),
    ("step1_glimpse", "A3 glimpse read-out", "anchor"),
    ("step1_glimpse_random", "A3 glimpse, randomised rooms", "anchor"),
    ("step1_channel_norm_random", "A2 channel normalisation, randomised rooms", "anchor"),
)
CURVE_TAGS = (
    "validation/loss",
    "validation/object_position_rmse_m",
    "validation/object_orientation_error_deg",
    "validation/object_linear_velocity_rmse_mps",
    "validation/object_angular_velocity_rmse_radps",
    "validation/object_locator_error_px",
)
BUFFER_SUFFIXES = ("_mean", "_std", "running_mean", "running_var", "updates", "num_batches_tracked")


def _metrics_files(run_directory: Path) -> list[Path]:
    """metrics.json of every evaluation; older evaluations sit one folder deeper."""
    found = []
    for evaluation in sorted((run_directory / "evaluations").glob("*")):
        for candidate in (evaluation / "metrics.json", evaluation / "evaluation" / "metrics.json"):
            if candidate.is_file():
                found.append(candidate)
                break
    return found


def _mean_r2(entry: dict) -> float | str:
    values = [value for value in entry["r2"] if value is not None]
    return sum(values) / len(values) if values else ""


def _viewing_ray_columns(ray: dict | None) -> dict:
    """Position error over all frames, split along and across the true viewing ray (mm)."""
    if ray is None:
        return {}
    return {
        "all_frames_position_p50_mm": 1000 * ray["position_error_m"]["median"],
        "along_ray_p50_mm": 1000 * ray["along_ray_m"]["median"],
        "across_ray_p50_mm": 1000 * ray["across_ray_m"]["median"],
        "depth_scale": ray["depth_scale"],
        "scale_aligned_position_p50_mm": 1000 * ray["scale_aligned_position_error_m"]["median"],
    }


def _evaluation_row(run: str, label: str, frame: str, path: Path, workspace: Path) -> dict:
    metrics = json.loads(path.read_text(encoding="utf-8"))
    evaluation = path.parent if path.parent.name != "evaluation" else path.parent.parent
    record = evaluation / "evaluation.json"
    dataset = json.loads(record.read_text())["dataset"] if record.is_file() else evaluation.name
    camera = metrics.get("camera", {})
    camera_informative = bool(camera) and camera["position"]["informative"]
    return {
        "run": run,
        "label": label,
        "frame": frame,
        "dataset": dataset,
        "evaluation": evaluation.name,
        "split": metrics.get("split", ""),
        "windows": metrics["windows"],
        "position_p50_mm": 1000 * metrics["position"]["p50_norm_error"],
        "position_rmse_mm": 1000 * metrics["position"]["norm_rmse"],
        "along_ray_bias_mm": 1000 * metrics["viewing_ray"]["along_ray_bias_m"]
        if "viewing_ray" in metrics else "",
        **_viewing_ray_columns(metrics.get("viewing_ray")),
        "orientation_median_deg": metrics["orientation_error_deg"]["median"],
        "orientation_p95_deg": metrics["orientation_error_deg"]["p95"],
        "linear_velocity_r2": _mean_r2(metrics["linear_velocity"]),
        "angular_velocity_r2": _mean_r2(metrics["angular_velocity"]),
        "linear_acceleration_r2": _mean_r2(metrics["linear_acceleration"]),
        "angular_acceleration_r2": _mean_r2(metrics["angular_acceleration"]),
        "rollout_position_median_mm": 1000 * metrics["rollout_position_error"]["median"],
        "rollout_orientation_median_deg": metrics["rollout_orientation_error_deg"]["median"],
        "gravity_direction_median_deg": metrics["gravity_direction_error_deg"]["median"]
        if "gravity_direction_error_deg" in metrics else "",
        "camera_position_p50_mm": 1000 * camera["position"]["p50_norm_error"]
        if camera_informative else "",
        "camera_orientation_median_deg": camera["orientation_error_deg"]["median"]
        if camera_informative else "",
        "camera_linear_velocity_r2": _mean_r2(camera["linear_velocity"])
        if camera_informative else "",
        "camera_angular_velocity_r2": _mean_r2(camera["angular_velocity"])
        if camera_informative else "",
    }


def evaluations(workspace: Path) -> list[dict]:
    rows = []
    for run, label, frame in RUNS:
        for path in _metrics_files(workspace / "runs" / run):
            rows.append(_evaluation_row(run, label, frame, path, workspace))
    return rows


def background_comparisons(workspace: Path) -> list[dict]:
    rows = []
    for run, label, _ in RUNS:
        comparisons = workspace / "runs" / run / "background_comparisons"
        for path in sorted(comparisons.glob("*/metrics.json")):
            metrics = json.loads(path.read_text(encoding="utf-8"))
            difference = metrics["difference"]
            row = {
                "run": run,
                "label": label,
                "pair": path.parent.name,
                "windows": metrics["windows"],
                "skipped_different_camera": metrics.get("skipped_different_camera", ""),
            }
            for name, values in difference.items():
                row[f"{name}_median"] = values["median"]
                row[f"{name}_p95"] = values["p95"]
            for side in ("a", "b"):
                for name, values in metrics[f"error_{side}"].items():
                    row[f"{name}_{side}_median"] = values["median"]
            rows.append(row)
    return rows


def _tensorboard_directories(run_directory: Path) -> list[tuple[str, Path]]:
    """(variant, directory): the run's latest TensorBoard version and archived failed attempts."""
    found = []
    versions = sorted((run_directory / "tensorboard").glob("version_*"))
    if versions:
        found.append(("", versions[-1]))
    for archived in sorted(run_directory.glob("failed_*/tensorboard/version_*")):
        found.append((archived.parent.parent.name, archived))
    return found


def training_curves(workspace: Path) -> list[dict]:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    rows = []
    for run, label, _ in RUNS:
        for variant, directory in _tensorboard_directories(workspace / "runs" / run):
            accumulator = EventAccumulator(str(directory), size_guidance={"scalars": 0})
            accumulator.Reload()
            available = set(accumulator.Tags()["scalars"])
            for tag in CURVE_TAGS:
                if tag not in available:
                    continue
                for epoch, event in enumerate(accumulator.Scalars(tag)):
                    rows.append({
                        "run": run if not variant else f"{run}/{variant}",
                        "label": label if not variant else f"{label} ({variant})",
                        "epoch": epoch,
                        "metric": tag.split("/", 1)[1],
                        "value": event.value,
                    })
    return rows


def parameter_counts(workspace: Path) -> list[dict]:
    """World frame from its checkpoint (that code no longer exists); the others from the model."""
    rows = []
    checkpoint = workspace / "runs" / "default" / "checkpoints" / "best-071.ckpt"
    if checkpoint.is_file():
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"]
        groups = collections.Counter()
        for name, value in state.items():
            if not name.endswith(BUFFER_SUFFIXES):
                groups[name.split(".")[1]] += value.numel()
        rows += [{"architecture": "A0", "module": module, "parameters": count}
                 for module, count in groups.items()]
    sizes = dict(feature_channels=128, descriptor_dim=256, motion_dim=128, temporal_layers=3,
                 keypoints=8, keypoint_dim=32)
    variants = {
        "A1": {},
        "A2": {"normalisation": "channel"},
        "A3": {"normalisation": "channel", "object_readout": "glimpse", "glimpse_px": 96},
    }
    for architecture, overrides in variants.items():
        model = SE3Observer(SE3ObserverConfig(**sizes, **overrides))
        groups = collections.Counter()
        for name, value in model.named_parameters():
            groups[name.split(".")[0]] += value.numel()
        rows += [{"architecture": architecture, "module": module, "parameters": count}
                 for module, count in groups.items()]
    return rows


def _write(name: str, rows: list[dict]) -> None:
    path = REPORT / "source_data" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        fields += [key for key in row if key not in fields]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"{path.relative_to(REPORT)}: {len(rows)} rows")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workspace", type=Path, required=True)
    workspace = parser.parse_args().workspace.resolve()
    _write("evaluations.csv", evaluations(workspace))
    _write("background_comparisons.csv", background_comparisons(workspace))
    _write("training_curves.csv", training_curves(workspace))
    _write("parameter_counts.csv", parameter_counts(workspace))


if __name__ == "__main__":
    main()
