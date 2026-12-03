"""Collect the source data of the report from the experiment workspace (run once, needs the GPU).

Writes source_data/: per-window records of the best checkpoint on all test windows of the four
training shapes and all windows of the held-out box; example windows per shape (frames and
records, for the overlays and the saliency maps); training curves and gradient shares; probe
summaries; chance levels of the symmetry-aware orientation error.

    python reports/261203_observer-probes/collect_source_data.py \
        --workspace local_experiments/rollout_a
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.spatial.transform import Rotation
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from torch.utils.data import DataLoader, default_collate

from ball_simulator.trajectories.config import ShapeConfig
from ball_simulator.trajectories.shapes import build_shape
from ball_world_model.config import DataConfig
from ball_world_model.data.dataset import RenderedTrajectoryDataset, build_dataloader
from ball_world_model.data.scene_geometry import load_symmetry_rotations
from ball_world_model.data.transforms import denormalise_rgb
from ball_world_model.evaluation.evaluator import _collect
from ball_world_model.evaluation.probes import LabelledWindows, load_module, saliency
from ball_world_model.geometry.symmetry import symmetric_rotation_angle

HERE = Path(__file__).resolve().parent
RUN = "runs/v2_batch_probed"
SHAPES = ("sphere", "cube", "pyramid", "tetrahedron", "box")
DIMENSIONS = {"cube": [0.1] * 3, "pyramid": [0.12, 0.12, 0.10], "tetrahedron": [0.1] * 3,
              "box": [0.14, 0.1, 0.06]}
KEEP = (
    "shape_kind", "camera_mode", "trajectory_id", "orientation_error_deg",
    "symmetric_orientation_error_deg", "gravity_direction_error_deg",
    "pred_position", "true_position", "pred_linear_velocity", "true_linear_velocity",
    "pred_angular_velocity", "true_angular_velocity", "pred_linear_acceleration",
    "true_linear_acceleration", "pred_angular_acceleration", "true_angular_acceleration",
    "rollout_current_position", "rollout_current_rotation", "true_future_position",
    "true_future_rotation", "rollout_current_no_acceleration_position_error",
    "rollout_current_gravity_only_position_error",
)


def records_for(workspace: Path, config: Path, split: str, module, device) -> dict:
    data = DataConfig.from_yaml(Path(yaml.safe_load(config.read_text())["data_config"]))
    dataset = RenderedTrajectoryDataset(data.manifest_path, data, split=split)
    records, _ = _collect(module, build_dataloader(dataset, data, shuffle=False), device,
                          len(dataset))
    kept = {key: records[key] for key in KEEP}
    for prefix in ("pred", "true"):
        kept[f"{prefix}_in_camera_position"] = records[f"{prefix}_object_in_camera_position"][:, -1]
        kept[f"{prefix}_in_camera_rotation"] = records[f"{prefix}_object_in_camera_rotation"][:, -1]
        kept[f"{prefix}_rotation"] = records[f"{prefix}_frame_rotation"][:, -1]
        kept[f"{prefix}_interval_angular_velocity"] = records[
            f"{prefix}_interval_angular_velocity"]
    return kept


def symmetry_groups(workspace: Path) -> dict[str, np.ndarray]:
    return {shape: load_symmetry_rotations(str(workspace / "datasets" / f"free_{shape}" /
                                              "trajectories.h5")) for shape in SHAPES}


def chance_levels(groups: dict[str, np.ndarray]) -> dict[str, float]:
    """Median symmetry-aware angle between two independent uniform random rotations."""
    first = torch.tensor(Rotation.random(20000, random_state=0).as_matrix(), dtype=torch.float32)
    second = torch.tensor(Rotation.random(20000, random_state=1).as_matrix(), dtype=torch.float32)
    return {shape: float(np.median(np.rad2deg(symmetric_rotation_angle(
        first, second, torch.tensor(group, dtype=torch.float32)).numpy())))
        for shape, group in groups.items()}


def example_windows(dataset: RenderedTrajectoryDataset, per_shape: int, seed: int) -> dict:
    """Window indices per shape, spread over the split, preferring non-static cameras."""
    rng = np.random.default_rng(seed)
    by_shape: dict[str, list[int]] = {}
    for index, window in enumerate(dataset.windows):
        row = dataset.frame.iloc[window.row_index]
        kind = str(row["dataset"]).removeprefix("free_")
        by_shape.setdefault(kind, []).append(index)
    return {kind: sorted(rng.choice(indices, per_shape, replace=False).tolist())
            for kind, indices in by_shape.items()}


def examples(config: Path, split: str, module, device, per_shape: int, snapshots: dict) -> dict:
    """Frames, estimates, rollouts and saliency maps of a few windows per shape."""
    data = DataConfig.from_yaml(Path(yaml.safe_load(config.read_text())["data_config"]))
    dataset = RenderedTrajectoryDataset(data.manifest_path, data, split=split)
    chosen = example_windows(dataset, per_shape, seed=3)
    out = {}
    rng = np.random.default_rng(0)
    direction = torch.as_tensor(rng.normal(size=6), dtype=torch.float32, device=device)
    for kind, indices in chosen.items():
        loader = DataLoader(LabelledWindows(dataset, indices), batch_size=len(indices),
                            collate_fn=default_collate)
        batch = next(iter(loader))
        batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
        records, _ = _collect(module, [batch], device, len(indices))
        frames = torch.cat((batch["context_rgb"], batch["future_rgb"]), dim=1).cpu()
        frames = denormalise_rgb(frames, data.image.normalization)
        entry = {
            "frames": (frames.permute(0, 1, 3, 4, 2).clamp(0, 1) * 255).round().to(
                torch.uint8).numpy(),
            "labels": batch["context_labels"].cpu().numpy(),
            "trajectory_id": np.asarray(records["trajectory_id"]),
        }
        for key in ("pred_object_in_camera_position", "pred_object_in_camera_rotation",
                    "true_object_in_camera_position", "true_object_in_camera_rotation",
                    "true_camera_frame_position", "true_camera_frame_rotation",
                    "true_future_camera_position", "true_future_camera_rotation",
                    "true_frame_position", "true_frame_rotation", "true_future_position",
                    "true_future_rotation", "rollout_current_position",
                    "rollout_current_rotation", "symmetric_orientation_error_deg"):
            entry[key] = records[key]
        for label, snapshot in snapshots.items():
            entry[f"saliency_{label}"] = saliency(snapshot, batch, direction).cpu().numpy()
        out[kind] = entry
    return out


def curves(run: Path) -> dict:
    points: dict[str, dict[int, float]] = {}
    for path in sorted((run / "tensorboard").rglob("events.out.tfevents.*")):
        accumulator = EventAccumulator(str(path), size_guidance={"scalars": 0})
        accumulator.Reload()
        for tag in accumulator.Tags()["scalars"]:
            if tag.startswith(("validation/", "train/gradient_share/")) or tag in (
                    "train/loss_epoch", "lr-AdamW"):
                for event in accumulator.Scalars(tag):
                    points.setdefault(tag, {})[int(event.step)] = float(event.value)
    return {tag: [[step, value] for step, value in sorted(series.items())]
            for tag, series in points.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    arguments = parser.parse_args()
    workspace = arguments.workspace.resolve()
    run = workspace / RUN
    out = HERE / "source_data"
    out.mkdir(exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    best = sorted((run / "checkpoints").glob("best*.ckpt"))[-1]
    module = load_module(best, untrained=False, seed=0).to(device).eval()

    groups = symmetry_groups(workspace)
    np.savez_compressed(out / "symmetry_groups.npz", **groups)
    (out / "chance_levels.json").write_text(json.dumps(chance_levels(groups), indent=2))
    vertices = {shape: build_shape(ShapeConfig(kind=shape, dimensions=DIMENSIONS[shape]),
                                   0.05).vertices for shape in DIMENSIONS}
    np.savez_compressed(out / "shape_vertices.npz", **vertices)

    for name, config, split in (("test", run / "training.yaml", "test"),
                                ("box", run / "evaluation_box.yaml", "all")):
        records = records_for(workspace, config, split, module, device)
        np.savez_compressed(out / f"records_{name}.npz", **records)
        print(name, len(records["shape_kind"]), "windows")

    snapshots = {label: load_module(run / "checkpoints" / file, untrained=False, seed=0).to(
        device).eval().model for label, file in (("epoch_3", "epoch-002.ckpt"),
                                                 ("epoch_20", "epoch-019.ckpt"))}
    snapshots["untrained"] = load_module(run / "checkpoints" / "epoch-000.ckpt",
                                         untrained=True, seed=0).to(device).eval().model
    for name, config, split in (("test", run / "training.yaml", "test"),
                                ("box", run / "evaluation_box.yaml", "all")):
        for kind, entry in examples(config, split, module, device, 3, snapshots).items():
            np.savez_compressed(out / f"examples_{name}_{kind}.npz", **entry)
            print("examples", name, kind)

    (out / "curves.json").write_text(json.dumps(curves(run)))
    probes = {label: json.loads((run / "probes" / label / "probes.json").read_text())
              for label in ("untrained", "epoch_1", "epoch_3", "epoch_10", "epoch_20")}
    (out / "probes.json").write_text(json.dumps(probes, indent=2))
    first = {label: json.loads((run / "probes_first_attempt" / label / "probes.json").read_text())
             for label in ("untrained", "epoch_20")}
    (out / "probes_first_attempt.json").write_text(json.dumps(first, indent=2))
    for name in ("training_shapes_test", "held_out_box"):
        (out / f"metrics_{name}.json").write_text(
            (run / "evaluations" / name / "metrics.json").read_text())
    acceptance = workspace / "logs" / "data_v2_pilot_acceptance.log"
    (out / "data_v2_pilot_acceptance.txt").write_text(acceptance.read_text())
    print("source data written to", out)


if __name__ == "__main__":
    main()
