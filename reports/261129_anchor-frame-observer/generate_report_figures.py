"""Figures and LaTeX tables of the report from source_data/ (see collect_source_data.py).

Outputs
    figures/training_curves.pdf         validation pose errors and locator error per epoch
    figures/background_sensitivity.pdf  prediction shift between two backgrounds, per run
    figures/attention_glimpse_comparison.png
                                        A3 read-out of four windows, with and without randomised
                                        training (only with --workspace)
    tables/parameters.tex               parameters per architecture and module group
    tables/fixed_camera.tex             fixed-camera evaluations (ball_magnus, ball_magnus_enclosed)
    tables/moving_camera.tex            moving-camera evaluations
    tables/background.tex               paired background comparisons
    tables/cube.tex                     world-frame observer on the cube

Cells of planned runs without results are printed as "pending", so the tables fill in when the
collector is rerun after new evaluations.

Usage: python generate_report_figures.py [--root REPORT_FOLDER] [--workspace WORKSPACE]

--workspace: experiment workspace with the evaluations, whose attention images and per-window
errors the attention comparison is built from. Without it the existing image is kept.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

PENDING = r"\textit{pending}"
COLOURS = {
    "step1_moving_ball": "#4C78A8",
    "step1_glimpse/failed_attached_locator": "#E45756",
    "step1_glimpse/failed_separate_glimpse": "#B279A2",
    "step1_channel_norm": "#72B7B2",
    "step1_glimpse": "#F58518",
    "step1_glimpse_random": "#54A24B",
    "step0_kinematic": "#9D755D",
}
CURVE_RUNS = {
    "step1_moving_ball": "A1 baseline",
    "step1_channel_norm": "A2 channel norm",
    "step1_glimpse/failed_attached_locator": "A3, locator attached (stopped)",
    "step1_glimpse/failed_separate_glimpse": "A3, separate crop encoder (stopped)",
    "step1_glimpse": "A3 glimpse",
    "step1_glimpse_random": "A3 glimpse, randomised rooms",
}
SHORT = {
    "default": "A0",
    "kinematic_loss": "A0 + kin.",
    "step0_kinematic": "A1 (fixed cam.)",
    "step1_moving_ball": "A1",
    "step1_channel_norm": "A2",
    "step1_glimpse": "A3",
    "step1_glimpse_random": "A3 + rand.",
}
MODULE_GROUPS = {
    "frame_encoder": "frame encoder (backbone)",
    "spatial_encoder": "object read-out (soft keypoints / glimpse)",
    "glimpse": "object read-out (soft keypoints / glimpse)",
    "pose_head": "object pose head",
    "motion_encoder": "object motion pathway",
    "temporal_mixer": "object motion pathway",
    "object_motion_encoder": "object motion pathway",
    "object_temporal_mixer": "object motion pathway",
    "twist_head": "object twist and acceleration heads",
    "acceleration_head": "object twist and acceleration heads",
    "object_twist_head": "object twist and acceleration heads",
    "object_acceleration_head": "object twist and acceleration heads",
    "camera_motion_encoder": "camera motion pathway and heads",
    "camera_temporal_mixer": "camera motion pathway and heads",
    "camera_twist_head": "camera motion pathway and heads",
    "camera_acceleration_head": "camera motion pathway and heads",
    "anchor_pair_encoder": "camera pose (anchor-pair encoder and head)",
    "camera_pose_head": "camera pose (anchor-pair encoder and head)",
    "scene_descriptor": "gravity (scene descriptor and head)",
    "gravity_head": "gravity (scene descriptor and head)",
}


def _number(value, digits: int = 1, scale: float = 1.0) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)) or value == "":
        return "--"
    return f"{float(value) * scale:.{digits}f}"


def training_curves(root: Path) -> None:
    curves = pd.read_csv(root / "source_data" / "training_curves.csv")
    panels = (
        ("object_position_rmse_m", "object position RMSE [m]", True),
        ("object_orientation_error_deg", "object orientation error [deg]", True),
        ("object_locator_error_px", "locator error [px] (A3 only)", True),
    )
    figure, axes = plt.subplots(1, len(panels), figsize=(12.5, 3.4))
    for axis, (metric, title, logarithmic) in zip(axes, panels, strict=True):
        for run, label in CURVE_RUNS.items():
            selected = curves[(curves.run == run) & (curves.metric == metric)]
            if selected.empty:
                continue
            axis.plot(selected.epoch, selected.value, label=label, color=COLOURS[run], lw=1.6)
        axis.set_title(title, fontsize=10)
        axis.set_xlabel("epoch")
        if logarithmic:
            axis.set_yscale("log")
        axis.grid(alpha=0.25)
    axes[0].legend(fontsize=8, frameon=False)
    figure.tight_layout()
    figure.savefig(root / "figures" / "training_curves.pdf")
    plt.close(figure)


def background_sensitivity(root: Path) -> None:
    path = root / "source_data" / "background_comparisons.csv"
    if not path.is_file() or path.stat().st_size == 0:
        return
    comparisons = pd.read_csv(path)
    if comparisons.empty:
        return
    labels = [f"{SHORT.get(run, run)}\n{pair.replace('_vs_', ' vs ')}"
              for run, pair in zip(comparisons.run, comparisons.pair, strict=True)]
    figure, axes = plt.subplots(1, 2, figsize=(12.5, 0.55 * len(labels) + 1.6))
    for axis, (column, title, scale) in zip(axes, (
        ("object_in_camera_position_m_median", "median object position shift [mm]", 1000.0),
        ("object_in_camera_orientation_deg_median", "median object orientation shift [deg]", 1.0),
    ), strict=True):
        axis.barh(range(len(labels)), comparisons[column] * scale,
                  color=[COLOURS.get(run, "#888888") for run in comparisons.run])
        axis.set_yticks(range(len(labels)), labels, fontsize=7)
        axis.set_xscale("log")
        axis.invert_yaxis()
        axis.set_title(title, fontsize=10)
        axis.grid(alpha=0.25, axis="x")
    figure.tight_layout()
    figure.savefig(root / "figures" / "background_sensitivity.pdf")
    plt.close(figure)


def parameter_table(root: Path) -> None:
    counts = pd.read_csv(root / "source_data" / "parameter_counts.csv")
    counts["group"] = counts.module.map(MODULE_GROUPS).fillna(counts.module)
    table = counts.pivot_table(index="group", columns="architecture", values="parameters",
                               aggfunc="sum")
    order = list(dict.fromkeys(MODULE_GROUPS.values()))
    table = table.reindex([group for group in order if group in table.index])
    architectures = [name for name in ("A0", "A1", "A2", "A3") if name in table.columns]
    lines = [
        r"\begin{tabular}{l" + "r" * len(architectures) + "}", r"\toprule",
        "module group & " + " & ".join(architectures) + r" \\", r"\midrule",
    ]
    for group, row in table.iterrows():
        cells = [f"{int(row[name]):,}" if pd.notna(row[name]) else "--" for name in architectures]
        lines.append(f"{group} & " + " & ".join(cells) + r" \\")
    totals = [f"{int(table[name].sum()):,}" for name in architectures]
    lines += [r"\midrule", r"\textbf{total} & " + " & ".join(rf"\textbf{{{t}}}" for t in totals)
              + r" \\", r"\bottomrule", r"\end{tabular}"]
    (root / "tables" / "parameters.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _evaluation_rows(evaluations: pd.DataFrame, plan: list[tuple[str, str, str]],
                     columns: list[tuple[str, int, float]]) -> list[str]:
    lines = []
    for run, dataset, label in plan:
        match = evaluations[(evaluations.run == run) & (evaluations.dataset == dataset)]
        if match.empty:
            lines.append(f"{label} & " + " & ".join([PENDING] + [""] * (len(columns) - 1))
                         + r" \\")
            continue
        row = match.iloc[0]
        lines.append(f"{label} & " + " & ".join(
            _number(row[name], digits, scale) for name, digits, scale in columns) + r" \\")
    return lines


POSE_COLUMNS = [
    ("position_p50_mm", 1, 1.0), ("along_ray_bias_mm", 1, 1.0), ("orientation_median_deg", 2, 1.0),
    ("linear_velocity_r2", 3, 1.0), ("angular_velocity_r2", 3, 1.0),
    ("linear_acceleration_r2", 3, 1.0), ("angular_acceleration_r2", 3, 1.0),
    ("rollout_position_median_mm", 1, 1.0), ("rollout_orientation_median_deg", 2, 1.0),
    ("gravity_direction_median_deg", 2, 1.0),
]
POSE_HEADER = (
    r"run & pos. & ray & orient. & $R^2_v$ & $R^2_\omega$ & $R^2_a$ & $R^2_\alpha$ & "
    r"roll. pos. & roll. or. & grav. \\"
    "\n"
    r" & mm & mm & deg & & & & & mm & deg & deg \\"
)


def _evaluation_table(path: Path, evaluations: pd.DataFrame,
                      blocks: list[tuple[str, list[tuple[str, str, str]]]]) -> None:
    lines = [r"\begin{tabular}{l" + "r" * len(POSE_COLUMNS) + "}", r"\toprule", POSE_HEADER]
    for title, plan in blocks:
        span = len(POSE_COLUMNS) + 1
        lines += [r"\midrule", rf"\multicolumn{{{span}}}{{l}}{{\emph{{{title}}}}} \\"]
        lines += _evaluation_rows(evaluations, plan, POSE_COLUMNS)
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def evaluation_tables(root: Path) -> None:
    evaluations = pd.read_csv(root / "source_data" / "evaluations.csv")
    step1_runs = [("step1_moving_ball", "A1"), ("step1_channel_norm", "A2"),
                  ("step1_glimpse", "A3"), ("step1_glimpse_random", "A3 + rand.")]
    _evaluation_table(root / "tables" / "fixed_camera.tex", evaluations, [
        (r"\texttt{ball\_magnus} test (open scene, the fixed-camera training data of A0 and A1)", [
            ("default", "ball_magnus", "A0 world frame"),
            ("kinematic_loss", "ball_magnus", "A0 world frame + kin. loss"),
            ("step0_kinematic", "ball_magnus", "A1 trained on this data"),
        ] + [(run, "ball_magnus", f"{label} (moving-camera training)")
             for run, label in step1_runs]),
        (r"\texttt{ball\_magnus\_enclosed} test (same windows, textured room)", [
            ("step0_kinematic", "ball_magnus_enclosed", "A1 trained on open scene"),
        ] + [(run, "ball_magnus_enclosed", f"{label} (moving-camera training)")
             for run, label in step1_runs]),
    ])
    _evaluation_table(root / "tables" / "moving_camera.tex", evaluations, [
        (r"\texttt{ball\_magnus\_moving} test (fixed room colours)",
         [(run, "ball_magnus_moving", label) for run, label in step1_runs]),
        (r"\texttt{ball\_magnus\_moving\_random} test (randomised rooms)",
         [(run, "ball_magnus_moving_random", label) for run, label in step1_runs]),
    ])
    _evaluation_table(root / "tables" / "cube.tex", evaluations, [
        (r"\texttt{cube\_tetr4} (all 500 trajectories; held-out shape)", [
            ("default", "cube_tetr4", "A0 world frame"),
            ("kinematic_loss", "cube_tetr4", "A0 world frame + kin. loss"),
        ]),
    ])


def background_table(root: Path) -> None:
    path = root / "source_data" / "background_comparisons.csv"
    comparisons = pd.read_csv(path) if path.is_file() and path.stat().st_size else pd.DataFrame()
    plan = []
    for run in ("step0_kinematic", "step1_moving_ball", "step1_channel_norm", "step1_glimpse",
                "step1_glimpse_random"):
        plan.append((run, "ball_magnus_vs_ball_magnus_enclosed"))
    for run in ("step1_moving_ball", "step1_channel_norm", "step1_glimpse",
                "step1_glimpse_random"):
        plan.append((run, "ball_magnus_moving_vs_ball_magnus_moving_random"))
    columns = [
        ("object_in_camera_position_m_median", 1, 1000.0),
        ("object_in_camera_position_m_p95", 1, 1000.0),
        ("object_in_camera_orientation_deg_median", 2, 1.0),
        ("object_linear_velocity_mps_median", 3, 1.0),
        ("object_angular_velocity_radps_median", 2, 1.0),
        ("gravity_direction_deg_median", 2, 1.0),
        ("position_error_m_a_median", 1, 1000.0),
        ("position_error_m_b_median", 1, 1000.0),
    ]
    lines = [
        r"\begin{tabular}{llrrrrrrrr}", r"\toprule",
        r"run & pair (A vs B) & $\Delta p$ p50 & $\Delta p$ p95 & $\Delta R$ p50 & "
        r"$\Delta v$ p50 & "
        r"$\Delta\omega$ p50 & $\Delta g$ p50 & err.\ A & err.\ B \\",
        r" & & mm & mm & deg & m/s & rad/s & deg & mm & mm \\", r"\midrule",
    ]
    for run, pair in plan:
        pair_label = pair.replace("ball_magnus", "bm").replace("_vs_", " vs ").replace("_", r"\_")
        match = (comparisons[(comparisons.run == run) & (comparisons.pair == pair)]
                 if not comparisons.empty else comparisons)
        if match.empty:
            lines.append(f"{SHORT[run]} & {pair_label} & {PENDING}" + " &" * (len(columns) - 1)
                         + r" \\")
            continue
        row = match.iloc[0]
        cells = [_number(row.get(name), digits, scale) for name, digits, scale in columns]
        lines.append(f"{SHORT[run]} & {pair_label} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (root / "tables" / "background.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


# Windows of the attention comparison, selected to show the failure cases (not a random sample):
# (row label, trajectory, first context frame, evaluation folder of C, evaluation folder of B).
ATTENTION_ROWS = (
    ("open scene", "00000013", 2, "ball_magnus_test", "ball_magnus_test"),
    ("randomised room,\nblue wall", "00000060", 3,
     "ball_magnus_moving_random", "ball_magnus_moving_random_test"),
    ("randomised room,\npale wall", "00000049", 6,
     "ball_magnus_moving_random", "ball_magnus_moving_random_test"),
    ("randomised room,\nblack background", "00000082", 2,
     "ball_magnus_moving_random", "ball_magnus_moving_random_test"),
)
# Locator and crop panels (x0, x1) of a 1440 x 396 px glimpse attention image, and the rows
# (y0, y1) between their titles and the layout channels below.
ATTENTION_PANELS_X = ((0, 181), (181, 362))
ATTENTION_PANELS_Y = (30, 198)
CONTEXT_FRAMES, FRAME_DT = 10, 0.01  # of the evaluated datasets; frame_dt in s


def _panel(image: np.ndarray, columns: tuple[int, int]) -> np.ndarray:
    """The drawn part (not the white margin) of one panel of an attention image [H, W, 3]."""
    cell = image[slice(*ATTENTION_PANELS_Y), slice(*columns), :3]
    drawn = (cell < 0.97).any(axis=-1)
    rows, cols = np.nonzero(drawn.any(axis=1))[0], np.nonzero(drawn.any(axis=0))[0]
    return cell[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]


def _last_frame_orientation_error(evaluation: Path, trajectory: str, start: int) -> float:
    """Orientation error (deg) at the last context frame, the frame the attention image shows."""
    windows = pd.read_csv(evaluation / "window_errors.csv", dtype={"trajectory_id": str})
    time = (start + CONTEXT_FRAMES - 1) * FRAME_DT
    match = windows[(windows.trajectory_id == trajectory) & np.isclose(windows.time, time)]
    if len(match) != 1:
        raise ValueError(f"{evaluation}: no unique window {trajectory} starting at {start}.")
    return float(match.orientation_error_deg.iloc[0])


def attention_comparison(root: Path, workspace: Path) -> None:
    """C (left) against B (right): locator heatmap and the crop read by the pose head."""
    figure, axes = plt.subplots(
        len(ATTENTION_ROWS), 5, figsize=(7.4, 8.1),
        gridspec_kw={"width_ratios": [1, 1, 0.12, 1, 1]},
    )
    for row, (label, trajectory, start, folder_c, folder_b) in enumerate(ATTENTION_ROWS):
        axes[row, 2].axis("off")
        for first, run, folder in ((0, "step1_glimpse_random", folder_c),
                                   (3, "step1_glimpse", folder_b)):
            evaluation = workspace / "runs" / run / "evaluations" / folder
            image = plt.imread(evaluation / "attention" / f"window_{trajectory}_start{start}.png")
            for offset, columns in enumerate(ATTENTION_PANELS_X):
                axes[row, first + offset].imshow(_panel(image, columns), interpolation="none")
                axes[row, first + offset].set_xticks([])
                axes[row, first + offset].set_yticks([])
            error = _last_frame_orientation_error(evaluation, trajectory, start)
            axes[row, first].set_title(
                f"orientation error {error:.1f}\u00b0", fontsize=8, loc="left"
            )
        axes[row, 0].set_ylabel(label, fontsize=8)
    figure.tight_layout(rect=(0, 0, 1, 0.955), w_pad=0.3, h_pad=0.6)
    for first, heading in ((0, "C: A3, randomised training"), (3, "B: A3, fixed-room training")):
        left, right = axes[0, first].get_position(), axes[0, first + 1].get_position()
        figure.text((left.x0 + right.x1) / 2, 0.975, heading, ha="center", fontsize=9,
                    fontweight="bold")
    figure.savefig(root / "figures" / "attention_glimpse_comparison.png", dpi=220)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--workspace", type=Path, help="also build the attention comparison")
    arguments = parser.parse_args()
    root = arguments.root
    (root / "figures").mkdir(exist_ok=True)
    (root / "tables").mkdir(exist_ok=True)
    if arguments.workspace is not None:
        attention_comparison(root, arguments.workspace)
    training_curves(root)
    background_sensitivity(root)
    parameter_table(root)
    evaluation_tables(root)
    background_table(root)
    print("figures and tables written to", root)


if __name__ == "__main__":
    main()
