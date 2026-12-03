"""Figures and tables of the report from source_data/ (written by collect_source_data.py).

    python reports/261203_observer-probes/generate_report_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.patches import Circle, Polygon  # noqa: E402
from scipy.spatial import ConvexHull  # noqa: E402

from ball_world_model.geometry.symmetry import symmetric_rotation_angle  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA, FIGURES, TABLES = HERE / "source_data", HERE / "figures", HERE / "tables"
FOCAL, CENTRE, RADIUS = 341.3333333333333, 192.0, 0.05
TRAINING_SHAPES = ("cube", "tetrahedron", "pyramid", "sphere")
SHAPES = TRAINING_SHAPES + ("box",)
COLOURS = {"cube": "#174A7E", "tetrahedron": "#2E7D32", "pyramid": "#C76B00", "sphere": "#7B1FA2",
           "box": "#A52521"}
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
                     "legend.fontsize": 8, "figure.dpi": 150})


def load_records() -> dict[str, dict[str, np.ndarray]]:
    records = {}
    for name in ("test", "box"):
        with np.load(DATA / f"records_{name}.npz", allow_pickle=True) as stored:
            records[name] = {key: stored[key] for key in stored.files}
    return records


def by_shape(records: dict) -> dict[str, dict[str, np.ndarray]]:
    """Records split per shape (the box comes from its own split)."""
    out = {}
    for part in records.values():
        kinds = part["shape_kind"].astype(str)
        for kind in sorted(set(kinds)):
            mask = kinds == kind
            out[kind] = {key: value[mask] for key, value in part.items()}
    return out


def r2(prediction: np.ndarray, truth: np.ndarray) -> list[float | None]:
    """Per-component R^2; None (undefined) where the target does not vary."""
    residual = ((prediction - truth) ** 2).sum(0)
    total = ((truth - truth.mean(0)) ** 2).sum(0)
    return [None if t < 1e-9 * len(truth) else float(1.0 - r / t)
            for r, t in zip(residual, total, strict=True)]


def _fmt(values: list[float | None]) -> str:
    return " & ".join("n/a" if v is None else f"{v:.2f}" for v in values)


def _mean(values: list[float | None]) -> str:
    defined = [v for v in values if v is not None]
    return "n/a" if not defined else f"{np.mean(defined):.2f}"


def symmetric_rollout(part: dict, group: np.ndarray) -> np.ndarray:
    """Symmetry-aware orientation error (deg) of the rollout from the current state, [N, F]."""
    predicted = torch.tensor(part["rollout_current_rotation"], dtype=torch.float32)
    truth = torch.tensor(part["true_future_rotation"], dtype=torch.float32)
    angle = symmetric_rotation_angle(predicted, truth, torch.tensor(group, dtype=torch.float32))
    return np.rad2deg(angle.numpy())


def plain_angle(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    relative = np.einsum("nji,njk->nik", first, second)
    cosine = np.clip((np.trace(relative, axis1=1, axis2=2) - 1) / 2, -1, 1)
    return np.degrees(np.arccos(cosine))


def shape_statistics(shapes: dict, groups: dict, chance: dict) -> dict:
    stats = {}
    for kind, part in shapes.items():
        truth, prediction = part["true_in_camera_position"], part["pred_in_camera_position"]
        error = prediction - truth
        ray = truth / np.linalg.norm(truth, axis=1, keepdims=True)
        along = (error * ray).sum(1)
        across = np.linalg.norm(error - along[:, None] * ray, axis=1)
        distance = np.linalg.norm(error, axis=1)
        depth = truth[:, 2]
        spin_error = np.linalg.norm(part["pred_angular_velocity"] - part["true_angular_velocity"],
                                    axis=1)
        rollout_position = np.linalg.norm(
            part["rollout_current_position"] - part["true_future_position"], axis=-1)
        rollout_orientation = symmetric_rollout(part, groups[kind])
        symmetric = part["symmetric_orientation_error_deg"]
        stats[kind] = {
            "windows": int(len(distance)),
            "position_median_mm": 1000 * float(np.median(distance)),
            "position_p95_mm": 1000 * float(np.percentile(distance, 95)),
            "along_ray_median_mm": 1000 * float(np.median(np.abs(along))),
            "along_ray_bias_mm": 1000 * float(np.median(along)),
            "across_ray_median_mm": 1000 * float(np.median(across)),
            "depth_slope": float(np.polyfit(depth, prediction[:, 2], 1)[0]),
            "orientation_sym_median_deg": float(np.median(symmetric)),
            "orientation_sym_p25_deg": float(np.percentile(symmetric, 25)),
            "orientation_sym_p75_deg": float(np.percentile(symmetric, 75)),
            "orientation_sym_p95_deg": float(np.percentile(symmetric, 95)),
            "orientation_sym_below_15_share": float(np.mean(symmetric < 15)),
            "orientation_plain_median_deg": float(np.median(part["orientation_error_deg"])),
            "chance_deg": chance[kind],
            "symmetry_rotations": int(len({tuple(np.round(m, 3).ravel()) for m in groups[kind]})),
            "spin_median_radps": float(np.median(spin_error)),
            "spin_r2": r2(part["pred_angular_velocity"], part["true_angular_velocity"]),
            "spin_magnitude_median_radps": float(np.median(np.linalg.norm(
                part["true_angular_velocity"], axis=1))),
            "linear_velocity_r2": r2(part["pred_linear_velocity"], part["true_linear_velocity"]),
            "angular_acceleration_r2": r2(part["pred_angular_acceleration"],
                                          part["true_angular_acceleration"]),
            "angular_acceleration_true_median": float(np.median(np.linalg.norm(
                part["true_angular_acceleration"], axis=1))),
            "linear_acceleration_r2": r2(part["pred_linear_acceleration"],
                                         part["true_linear_acceleration"]),
            "gravity_median_deg": float(np.median(part["gravity_direction_error_deg"])),
            "rollout_position_mm": [1000 * float(np.median(rollout_position[:, k]))
                                    for k in range(rollout_position.shape[1])],
            "rollout_orientation_sym_deg": [float(np.median(rollout_orientation[:, k]))
                                            for k in range(rollout_orientation.shape[1])],
            "rollout_no_acceleration_mm": [1000 * float(np.median(
                part["rollout_current_no_acceleration_position_error"][:, k]))
                for k in range(rollout_position.shape[1])],
            "_distance": distance, "_depth": depth, "_along": along,
            "_sym": symmetric, "_plain": part["orientation_error_deg"],
            "_spin_true": np.linalg.norm(part["true_angular_velocity"], axis=1),
            "_spin_error": spin_error,
        }
    return stats


def table_shapes(stats: dict) -> None:
    rows = []
    for kind in SHAPES:
        s = stats[kind]
        label = kind + (" (held out)" if kind == "box" else "")
        rows.append(
            f"{label} & {s['windows']} & {s['position_median_mm']:.1f} & "
            f"{s['position_p95_mm']:.0f} & "
            f"{s['along_ray_median_mm']:.1f} & {s['across_ray_median_mm']:.1f} & "
            f"{s['orientation_sym_median_deg']:.1f} & {s['chance_deg']:.1f} & "
            f"{100 * s['orientation_sym_below_15_share']:.0f} & {s['spin_median_radps']:.1f} & "
            f"{_mean(s['spin_r2'])} & {_mean(s['angular_acceleration_r2'])} \\\\")
    (TABLES / "per_shape.tex").write_text("\n".join(rows) + "\n")
    rows = []
    for kind in SHAPES:
        s = stats[kind]
        rows.append(
            f"{kind} & {s['symmetry_rotations']} & {s['orientation_plain_median_deg']:.1f} & "
            f"{s['orientation_sym_p25_deg']:.1f} & {s['orientation_sym_median_deg']:.1f} & "
            f"{s['orientation_sym_p75_deg']:.1f} & {s['chance_deg']:.1f} \\\\")
    (TABLES / "symmetry.tex").write_text("\n".join(rows) + "\n")
    rows = []
    for kind in SHAPES:
        s = stats[kind]
        p, o = s["rollout_position_mm"], s["rollout_orientation_sym_deg"]
        n = s["rollout_no_acceleration_mm"]
        rows.append(f"{kind} & {p[0]:.0f} & {p[4]:.0f} & {p[9]:.0f} & {n[9]:.0f} & "
                    f"{o[0]:.1f} & {o[4]:.1f} & {o[9]:.1f} \\\\")
    (TABLES / "rollout.tex").write_text("\n".join(rows) + "\n")
    rows = []
    for kind in SHAPES:
        s = stats[kind]
        rows.append(f"{kind} & {_fmt(s['linear_velocity_r2'])} & {_fmt(s['spin_r2'])} & "
                    f"{_fmt(s['angular_acceleration_r2'])} & "
                    f"{s['angular_acceleration_true_median']:.0f} \\\\")
    (TABLES / "motion_r2.tex").write_text("\n".join(rows) + "\n")


def figure_symmetry(stats: dict) -> None:
    figure, axes = plt.subplots(1, 5, figsize=(12, 2.6), sharey=False)
    bins = np.linspace(0, 180, 37)
    for axis, kind in zip(axes, SHAPES, strict=True):
        s = stats[kind]
        axis.hist(s["_plain"], bins=bins, color="0.75", label="plain angle")
        axis.hist(s["_sym"], bins=bins, color=COLOURS[kind], alpha=0.8, label="modulo symmetry")
        axis.axvline(s["chance_deg"], color="k", linestyle="--", linewidth=1,
                     label="chance (mod. sym.)")
        axis.set_title(f"{kind} ({s['symmetry_rotations']} rotations)")
        axis.set_xlabel("orientation error (deg)")
        axis.set_xlim(0, 180)
    axes[0].set_ylabel("windows")
    axes[0].legend(loc="upper right", frameon=False)
    figure.tight_layout()
    figure.savefig(FIGURES / "symmetry_histograms.pdf")
    plt.close(figure)


def figure_per_shape(stats: dict) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(12, 3))
    x = np.arange(len(SHAPES))
    colours = [COLOURS[k] for k in SHAPES]
    axes[0].bar(x, [stats[k]["position_median_mm"] for k in SHAPES], color=colours)
    axes[0].set_ylabel("median position error (mm)")
    axes[1].bar(x - 0.2, [stats[k]["orientation_sym_median_deg"] for k in SHAPES], 0.4,
                color=colours, label="model")
    axes[1].bar(x + 0.2, [stats[k]["chance_deg"] for k in SHAPES], 0.4, color="0.8",
                label="chance")
    axes[1].set_ylabel("orientation error mod. symmetry (deg)")
    axes[1].legend(frameon=False)
    axes[2].bar(x, [stats[k]["spin_median_radps"] for k in SHAPES], color=colours)
    axes[2].set_ylabel("median spin error (rad/s)")
    for axis in axes:
        axis.set_xticks(x, [{"tetrahedron": "tetra-\nhedron", "box": "box\n(held out)"}.get(k, k)
                             for k in SHAPES])
    figure.tight_layout()
    figure.savefig(FIGURES / "per_shape_bars.pdf")
    plt.close(figure)


def figure_position_distance(stats: dict) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.2))
    edges = np.arange(0.4, 1.75, 0.15)
    centres = 0.5 * (edges[1:] + edges[:-1])
    for kind in SHAPES:
        s = stats[kind]
        medians, biases = [], []
        for low, high in zip(edges[:-1], edges[1:], strict=True):
            mask = (s["_depth"] >= low) & (s["_depth"] < high)
            medians.append(1000 * np.median(s["_distance"][mask]) if mask.sum() > 10 else np.nan)
            biases.append(1000 * np.median(s["_along"][mask]) if mask.sum() > 10 else np.nan)
        axes[0].plot(centres, medians, marker="o", color=COLOURS[kind], label=kind)
        axes[1].plot(centres, biases, marker="o", color=COLOURS[kind], label=kind)
    axes[0].set_ylabel("median position error (mm)")
    axes[1].set_ylabel("median signed error along the viewing ray (mm)")
    axes[1].axhline(0, color="k", linewidth=0.8)
    for axis in axes:
        axis.set_xlabel("true distance to the camera (m)")
    axes[0].legend(frameon=False)
    figure.tight_layout()
    figure.savefig(FIGURES / "position_vs_distance.pdf")
    plt.close(figure)


def figure_spin(stats: dict) -> None:
    figure, axis = plt.subplots(figsize=(5.2, 3.2))
    edges = np.arange(0, 75, 7.5)
    centres = 0.5 * (edges[1:] + edges[:-1])
    for kind in SHAPES:
        s = stats[kind]
        values = [np.median(s["_spin_error"][(s["_spin_true"] >= lo) & (s["_spin_true"] < hi)])
                  if ((s["_spin_true"] >= lo) & (s["_spin_true"] < hi)).sum() > 10 else np.nan
                  for lo, hi in zip(edges[:-1], edges[1:], strict=True)]
        axis.plot(centres, values, marker="o", color=COLOURS[kind], label=kind)
    axis.set_xlabel("true spin magnitude (rad/s)")
    axis.set_ylabel("median spin error (rad/s)")
    axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(FIGURES / "spin_vs_magnitude.pdf")
    plt.close(figure)


def figure_rollout(stats: dict) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.2))
    horizon = np.arange(1, 11) * 10
    for kind in SHAPES:
        s = stats[kind]
        axes[0].plot(horizon, s["rollout_position_mm"], marker="o", color=COLOURS[kind], label=kind)
        axes[1].plot(horizon, s["rollout_orientation_sym_deg"], marker="o", color=COLOURS[kind],
                     label=kind)
        axes[1].axhline(s["chance_deg"], color=COLOURS[kind], linestyle=":", linewidth=0.8)
    axes[0].set_ylabel("median position error (mm)")
    axes[1].set_ylabel("median orientation error mod. symmetry (deg)")
    for axis in axes:
        axis.set_xlabel("rollout horizon after the last context frame (ms)")
    axes[0].legend(frameon=False)
    axes[1].set_title("dotted: chance level of each shape", fontsize=8)
    figure.tight_layout()
    figure.savefig(FIGURES / "rollout_vs_horizon.pdf")
    plt.close(figure)


def _project(points_camera: np.ndarray) -> np.ndarray:
    return FOCAL * points_camera[:, :2] / points_camera[:, 2:3] + CENTRE - 0.5


def _outline(axis, kind, vertices, position, rotation, colour, style, offset):
    if kind == "sphere":
        centre = _project(position[None])[0] - offset
        axis.add_patch(Circle(centre, FOCAL * RADIUS / position[2], fill=False, edgecolor=colour,
                              linestyle=style, linewidth=1.3))
        return
    points = _project(vertices @ rotation.T + position) - offset
    hull = ConvexHull(points)
    axis.add_patch(Polygon(points[hull.vertices], closed=True, fill=False, edgecolor=colour,
                           linestyle=style, linewidth=1.3))


def _to_camera(camera_position, camera_rotation, position, rotation):
    return camera_rotation.T @ (position - camera_position), camera_rotation.T @ rotation


def figure_overlays(vertices: dict) -> None:
    """Truth (white), per-frame estimate (orange, context frames) and rollout from the current
    state (red, future frames) drawn on the rendered frames, cropped around the true object."""
    for split, kinds in (("test", TRAINING_SHAPES), ("box", ("box",))):
        rows = [(kind, index) for kind in kinds for index in range(2)]
        context_shown, future_shown = (0, 7, 13, 19), (0, 2, 5, 9)
        figure, axes = plt.subplots(len(rows), 8, figsize=(13, 1.75 * len(rows)))
        axes = np.atleast_2d(axes)
        for row, (kind, index) in enumerate(rows):
            with np.load(DATA / f"examples_{split}_{kind}.npz") as stored:
                e = {key: stored[key] for key in stored.files}
            frames = e["frames"][index]
            context = e["true_object_in_camera_position"].shape[1]
            panels = [("c", k) for k in context_shown] + [("f", k) for k in future_shown]
            for column, (part, k) in enumerate(panels):
                axis = axes[row, column]
                if part == "c":
                    true_p, true_r = (e["true_object_in_camera_position"][index, k],
                                      e["true_object_in_camera_rotation"][index, k])
                    est_p, est_r = (e["pred_object_in_camera_position"][index, k],
                                    e["pred_object_in_camera_rotation"][index, k])
                    image, colour, title = frames[k], "#FF8C00", f"context {k + 1}"
                else:
                    camera = (e["true_future_camera_position"][index, k],
                              e["true_future_camera_rotation"][index, k])
                    true_p, true_r = _to_camera(*camera, e["true_future_position"][index, k],
                                                e["true_future_rotation"][index, k])
                    est_p, est_r = _to_camera(*camera, e["rollout_current_position"][index, k],
                                              e["rollout_current_rotation"][index, k])
                    image, colour, title = frames[context + k], "#E53935", f"+{(k + 1) * 10} ms"
                centre = _project(true_p[None])[0]
                half = max(40.0, 1.6 * FOCAL * 0.09 / true_p[2])
                x0, y0 = int(max(centre[0] - half, 0)), int(max(centre[1] - half, 0))
                crop = image[y0:int(centre[1] + half), x0:int(centre[0] + half)]
                axis.imshow(crop)
                offset = np.array([x0, y0])
                _outline(axis, kind, vertices.get(kind), true_p, true_r, "white", "-", offset)
                _outline(axis, kind, vertices.get(kind), est_p, est_r, colour,
                         "-" if part == "c" else "--", offset)
                axis.set_xlim(0, crop.shape[1])
                axis.set_ylim(crop.shape[0], 0)
                axis.set_xticks([])
                axis.set_yticks([])
                if row == 0:
                    axis.set_title(title)
                if column == 0:
                    sym = e["symmetric_orientation_error_deg"][index]
                    axis.set_ylabel(f"{kind}\n{sym:.0f} deg", fontsize=8)
        figure.tight_layout()
        figure.savefig(FIGURES / f"overlays_{split}.pdf", dpi=150)
        plt.close(figure)


def figure_examples() -> None:
    figure, axes = plt.subplots(2, 5, figsize=(13, 5.4))
    for column, kind in enumerate(SHAPES):
        split = "box" if kind == "box" else "test"
        with np.load(DATA / f"examples_{split}_{kind}.npz") as stored:
            frames, labels = stored["frames"], stored["labels"]
        for row in range(2):
            axis = axes[row, column]
            last = labels.shape[1] - 1
            axis.imshow(frames[row, last])
            axis.contour(labels[row, last] > 0, levels=[0.5], colors="lime", linewidths=0.7)
            axis.set_xticks([])
            axis.set_yticks([])
            if row == 0:
                axis.set_title(kind + (" (held out)" if kind == "box" else ""))
    figure.tight_layout()
    figure.savefig(FIGURES / "data_examples.pdf", dpi=130)
    plt.close(figure)


def figure_saliency() -> None:
    labels_order = (("untrained", "untrained"), ("epoch_3", "epoch 3"), ("epoch_20", "epoch 20"))
    figure, axes = plt.subplots(len(SHAPES), 4, figsize=(8.6, 2.2 * len(SHAPES)))
    for row, kind in enumerate(SHAPES):
        split = "box" if kind == "box" else "test"
        with np.load(DATA / f"examples_{split}_{kind}.npz") as stored:
            e = {key: stored[key] for key in stored.files}
        last = e["labels"].shape[1] - 1
        mask = e["labels"][0, last] > 0
        ys, xs = np.nonzero(mask)
        cy, cx = int(ys.mean()), int(xs.mean())
        y0, x0 = max(cy - 80, 0), max(cx - 80, 0)
        window = (slice(y0, cy + 80), slice(x0, cx + 80))
        axes[row, 0].imshow(e["frames"][0, last][window])
        axes[row, 0].contour(mask[window], levels=[0.5], colors="lime", linewidths=0.7)
        axes[row, 0].set_ylabel(kind)
        for column, (key, title) in enumerate(labels_order, start=1):
            heat = e[f"saliency_{key}"][0][window]
            axes[row, column].imshow(e["frames"][0, last][window].mean(-1), cmap="gray",
                                     alpha=0.35)
            axes[row, column].imshow(heat / max(heat.max(), 1e-12), cmap="magma", alpha=0.8)
            axes[row, column].contour(mask[window], levels=[0.5], colors="lime", linewidths=0.6)
            if row == 0:
                axes[row, column].set_title(title)
        if row == 0:
            axes[row, 0].set_title("frame (object outlined)")
        for axis in axes[row]:
            axis.set_xticks([])
            axis.set_yticks([])
    figure.tight_layout()
    figure.savefig(FIGURES / "saliency_per_shape.pdf", dpi=130)
    plt.close(figure)


def figure_curves() -> None:
    curves = json.loads((DATA / "curves.json").read_text())
    figure, axes = plt.subplots(1, 4, figsize=(13, 2.8))
    panels = (("validation/loss", "validation loss", 1),
              ("validation/object_position_rmse_m", "position RMSE (m)", 1),
              ("validation/object_angular_velocity_rmse_radps", "spin RMSE (rad/s)", 1),
              ("validation/object_orientation_error_deg", "orientation, plain angle (deg)", 1))
    for axis, (tag, label, _) in zip(axes, panels, strict=True):
        values = [v for _, v in curves[tag]]
        axis.plot(np.arange(1, len(values) + 1), values, marker="o", color="#174A7E")
        axis.set_xlabel("epoch")
        axis.set_title(label)
    train = [v for _, v in curves["train/loss_epoch"]]
    axes[0].plot(np.arange(1, len(train) + 1), train, marker="s", color="0.5", label="training")
    axes[0].legend(["validation", "training"], frameon=False)
    figure.tight_layout()
    figure.savefig(FIGURES / "training_curves.pdf")
    plt.close(figure)

    tags = sorted(t for t in curves if t.startswith("train/gradient_share/"))
    steps = np.array([s for s, _ in curves[tags[0]]])
    values = np.array([[v for _, v in curves[t]] for t in tags])
    keep = values.max(1) > 0.02
    figure, axis = plt.subplots(figsize=(8, 3))
    smoothed = np.array([np.convolve(v, np.ones(15) / 15, mode="same") for v in values[keep]])
    names = [tag.split("/")[-1] for tag, kept in zip(tags, keep, strict=True) if kept]
    axis.stackplot(steps / 1000, smoothed, labels=names, alpha=0.85)
    axis.set_xlabel("optimiser step (thousands)")
    axis.set_ylabel("share of the frame-encoder gradient")
    axis.set_xlim(steps.min() / 1000, steps.max() / 1000)
    axis.set_ylim(0, 1)
    axis.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False)
    figure.tight_layout()
    figure.savefig(FIGURES / "gradient_shares.pdf")
    plt.close(figure)


def figure_probes() -> dict:
    probes = json.loads((DATA / "probes.json").read_text())
    order = ("untrained", "epoch_1", "epoch_3", "epoch_10", "epoch_20")
    x = np.arange(len(order))

    def get(label, *path):
        value = probes[label]
        for key in path:
            value = value[key]
        return value

    series = {
        "locator mass on object": (
            [get(label, "locator_mass_last_frame", "median") for label in order], 0.70),
        "saliency enrichment on object": ([get(label, "saliency_enrichment", "object", "median")
                                           for label in order], 3.0),
        "face identity margin": ([get(label, "face_identity_margin") for label in order],
                                 get("untrained", "face_identity_margin") + 0.05),
        "layout enrichment": ([get(label, "layout_enrichment", "all_channels", "median")
                               for label in order], 2.0),
        "spin reversal cosine": ([get(label, "reversal_cosine_angular_velocity", "median")
                                  for label in order], 0.5),
        "reliance: position (removed / swapped)": (
            [get(label, "reliance", "object_removed", "position_m", "median")
             / get(label, "reliance", "background_swapped", "position_m", "median")
             for label in order], 2.0),
        "reliance: orientation (removed / swapped)": (
            [get(label, "reliance", "object_removed", "orientation_deg", "median")
             / get(label, "reliance", "background_swapped", "orientation_deg", "median")
             for label in order], 2.0),
    }
    figure, axes = plt.subplots(2, 4, figsize=(13, 5))
    for axis, (title, (values, limit)) in zip(axes.ravel(), series.items(), strict=False):
        axis.plot(x, values, marker="o", color="#174A7E")
        axis.axhline(limit, color="#A52521", linestyle="--", linewidth=1)
        axis.set_xticks(x, ["untr.", "1", "3", "10", "20"])
        axis.set_xlabel("epoch")
        axis.set_title(title)
    axes.ravel()[-1].axis("off")
    axes.ravel()[-1].text(0.0, 0.5, "dashed red: pass limit,\nfixed before training\n"
                          "(face margin: untrained + 0.05)", fontsize=9, va="center")
    figure.tight_layout()
    figure.savefig(FIGURES / "probes_course.pdf")
    plt.close(figure)
    rows = []
    for title, (values, limit) in series.items():
        rows.append(f"{title} & " + " & ".join(f"{v:.2f}" for v in values) + f" & {limit:.2f} \\\\")
    (TABLES / "probes.tex").write_text("\n".join(rows) + "\n")
    return series


def main() -> None:
    FIGURES.mkdir(exist_ok=True)
    TABLES.mkdir(exist_ok=True)
    chance = json.loads((DATA / "chance_levels.json").read_text())
    with np.load(DATA / "symmetry_groups.npz") as stored:
        groups = {key: stored[key] for key in stored.files}
    with np.load(DATA / "shape_vertices.npz") as stored:
        vertices = {key: stored[key] for key in stored.files}
    stats = shape_statistics(by_shape(load_records()), groups, chance)
    summary = {kind: {k: v for k, v in s.items() if not k.startswith("_")}
               for kind, s in stats.items()}
    (DATA / "per_shape_summary.json").write_text(json.dumps(summary, indent=2))
    table_shapes(stats)
    figure_symmetry(stats)
    figure_per_shape(stats)
    figure_position_distance(stats)
    figure_spin(stats)
    figure_rollout(stats)
    figure_overlays(vertices)
    figure_examples()
    figure_saliency()
    figure_curves()
    figure_probes()
    for kind, values in summary.items():
        print(kind, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in values.items()
                     if not k.startswith("rollout")})


if __name__ == "__main__":
    main()
