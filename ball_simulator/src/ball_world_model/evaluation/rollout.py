"""Open-loop evaluation of rollout models and references on identical windows."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from ball_world_model.data.states import fixed_windows, load_states, split_states  # noqa: E402
from ball_world_model.geometry.se3 import rotation_angle  # noqa: E402
from ball_world_model.models.rollout import references  # noqa: E402
from ball_world_model.training.rollout import load_rollout_model  # noqa: E402

HORIZON_STEP = 10  # frames between reported horizons (0.1 s at 100 fps)


def evaluate_rollout(
    checkpoints: dict[str, Path],
    output: str | Path,
    split: str,
    states_path: str | Path | None = None,
) -> Path:
    """Errors against the horizon of every checkpoint {label: path} and of the references.

    split: train, validation or test of the state dataset the first checkpoint was trained on
    (same split rule), or "all" with ``states_path``, for an extrapolation dataset.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    models = {label: load_rollout_model(path, device) for label, path in checkpoints.items()}
    configs = [config.data for _, config in models.values()]
    data = configs[0]
    if any(other != data for other in configs[1:]):
        raise ValueError("The checkpoints were trained with different data settings.")
    states = load_states(states_path or data.states_path)
    if split != "all":
        states = split_states(states, data.split, split)
    states = states.to(device)
    windows = fixed_windows(
        states, data.context_frames, data.eval_horizon, data.windows_per_trajectory,
        data.noise, data.evaluation_seed)
    horizon, frame_dt = data.eval_horizon, states.frame_dt

    with torch.no_grad():
        predictions = {
            label: model(windows.context_position, windows.context_rotation, horizon)
            for label, (model, _) in models.items()
        }
        predictions["constant_twist"] = references.constant_twist(windows, horizon, frame_dt)
        predictions["gravity_only"] = references.gravity_only(
            windows, horizon, frame_dt, states.gravity)
        predictions["oracle_noisy"] = references.oracle_noisy(states, windows, horizon, data.noise)
        predictions["oracle_clean"] = references.oracle_clean(states, windows, horizon)

    steps = list(range(HORIZON_STEP, horizon + 1, HORIZON_STEP))
    summary: dict[str, dict] = {}
    rows = []
    for label, (positions, rotations) in predictions.items():
        position_mm = 1000 * torch.linalg.norm(positions - windows.future_position, dim=-1)
        orientation_deg = torch.rad2deg(rotation_angle(
            rotations.double(), windows.future_rotation.double()))
        position_mm, orientation_deg = (
            values[:, [step - 1 for step in steps]].cpu().numpy()
            for values in (position_mm, orientation_deg))
        summary[label] = {
            f"{step * frame_dt:.1f}": {
                "position_median_mm": float(np.median(position_mm[:, column])),
                "position_p95_mm": float(np.percentile(position_mm[:, column], 95)),
                "orientation_median_deg": float(np.median(orientation_deg[:, column])),
                "orientation_p95_deg": float(np.percentile(orientation_deg[:, column], 95)),
            }
            for column, step in enumerate(steps)
        }
        for window in range(len(windows.index)):
            for column, step in enumerate(steps):
                rows.append({
                    "model": label,
                    "trajectory_id": states.trajectory_id[int(windows.index[window])],
                    "start": int(windows.start[window]),
                    "horizon_s": round(step * frame_dt, 2),
                    "position_error_mm": float(position_mm[window, column]),
                    "orientation_error_deg": float(orientation_deg[window, column]),
                })
    (output / "metrics.json").write_text(json.dumps({
        "split": split, "states_path": str(states_path or data.states_path),
        "windows": len(windows.index),
        "checkpoints": {label: str(path) for label, path in checkpoints.items()},
        "errors": summary,
    }, indent=2), encoding="utf-8")
    with (output / "window_errors.csv").open("w", newline="", encoding="utf-8") as handle:
        table = csv.DictWriter(handle, fieldnames=list(rows[0]))
        table.writeheader()
        table.writerows(rows)
    _horizon_plot(summary, output / "error_vs_horizon.png", split)
    return output


def _horizon_plot(summary: dict, path: Path, title: str) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    for label, errors in summary.items():
        horizons = [float(h) for h in errors]
        reference = label.startswith(("oracle", "constant", "gravity"))
        for axis, key in zip(axes, ("position_median_mm", "orientation_median_deg"), strict=True):
            axis.plot(horizons, [max(entry[key], 1.0e-3) for entry in errors.values()],
                      label=label, linestyle="--" if reference else "-")
    for axis, name in zip(axes, ("position error [mm]", "orientation error [deg]"), strict=True):
        axis.set_yscale("log")
        axis.set_xlabel("horizon [s]")
        axis.set_ylabel(f"median {name}")
        axis.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    figure.suptitle(f"open-loop rollout, {title}")
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)
