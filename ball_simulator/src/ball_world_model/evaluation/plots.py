"""Evaluation figures for whole windows and rollouts.

Every function takes the ``records`` dictionary built by ``evaluator._collect``:
NumPy arrays with one leading row per evaluated window. Shapes use
N windows, T context frames, I = T - 1 intervals, F future frames and
H = T - 1 + F horizons of the rollout that starts at the first context frame.

Two rollouts are shown:
    rollout from current state: starts at the last context frame (what a world
        model would do), evaluated on the F future frames.
    rollout from first frame:   starts at the estimate for frame 0 and runs open
        loop through the rest of the window and the future frames. It is longer
        (H steps), so it shows how estimation errors grow with the horizon.
Each rollout is also repeated with two baselines: without acceleration
(constant twist) and with gravity only (the predicted gravity vector). The gap to
the gravity-only rollout is what the *learned* acceleration contributes.
All positions are in the window's anchor frame (the camera frame at the last
context frame); overlays draw every frame with its own true camera pose.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse, Polygon
from scipy.spatial import ConvexHull, HalfspaceIntersection

from ball_world_model.data.scene_geometry import SUPPORT_DIRECTIONS

COMPONENTS = ("x", "y", "z")
COMPONENT_COLOURS = ("tab:blue", "tab:orange", "tab:green")

STYLE_TRUE = dict(linestyle="-", linewidth=1.6)
STYLE_ESTIMATE = dict(linestyle="none", marker="o", markersize=4)
STYLE_ROLLOUT_CURRENT = dict(linestyle="--", marker="x", markersize=5, linewidth=1.4)
STYLE_ROLLOUT_FIRST = dict(linestyle=":", linewidth=1.6)


# --------------------------------------------------------------------------------------
# Rollout error versus horizon
# --------------------------------------------------------------------------------------


def file_safe(trajectory_id: str) -> str:
    """Trajectory id usable in a file name ("dataset/00000012" of a combined manifest becomes
    "dataset__00000012")."""
    return str(trajectory_id).replace("/", "__")

def horizon_statistics(records: dict[str, np.ndarray]) -> dict[str, dict[str, list[float]]]:
    """Median, quartiles and p95 of rollout errors per horizon step, for both rollouts."""

    def describe(errors: np.ndarray) -> dict[str, list[float]]:
        return {
            "median": np.median(errors, axis=0).tolist(),
            "p25": np.percentile(errors, 25, axis=0).tolist(),
            "p75": np.percentile(errors, 75, axis=0).tolist(),
            "p95": np.percentile(errors, 95, axis=0).tolist(),
        }

    statistics = {}
    for name, prefix in (("rollout_from_first_frame", "rollout_first"), ("rollout_from_current_state", "rollout_current")):
        statistics[name] = {
            "horizon_s": records[f"{prefix}_horizon"].mean(axis=0).tolist(),
            "position_error_m": describe(records[f"{prefix}_position_error"]),
            "orientation_error_deg": describe(records[f"{prefix}_orientation_error_deg"]),
            "no_acceleration_position_error_m": describe(records[f"{prefix}_no_acceleration_position_error"]),
            "no_acceleration_orientation_error_deg": describe(records[f"{prefix}_no_acceleration_orientation_error_deg"]),
            "gravity_only_position_error_m": describe(records[f"{prefix}_gravity_only_position_error"]),
            "gravity_only_orientation_error_deg": describe(records[f"{prefix}_gravity_only_orientation_error_deg"]),
        }
        if f"{prefix}_symmetric_orientation_error_deg" in records:
            for variant in ("", "no_acceleration_", "gravity_only_"):
                statistics[name][f"{variant}symmetric_orientation_error_deg"] = describe(
                    records[f"{prefix}_{variant}symmetric_orientation_error_deg"])
    return statistics


def rollout_horizon_plot(path: Path, records: dict[str, np.ndarray]) -> None:
    """Rollout position and orientation error against the prediction horizon.

    Dashed coloured lines repeat each rollout without acceleration, dash-dotted
    lines with gravity only. The dashed grey line is the median error of the per-frame estimates: the
    accuracy obtained by simply observing every frame. A rollout that stays close
    to it adds little error of its own. Orientation errors are taken modulo the body's symmetry
    when the data gives one.
    """
    statistics = horizon_statistics(records)
    context_frames = records["frame_time"].shape[1]
    symmetric = "frame_symmetric_orientation_error_deg" in records
    orientation = "symmetric_orientation_error_deg" if symmetric else "orientation_error_deg"
    observation_floor = {
        "position_error_m": np.median(
            np.linalg.norm(records["pred_frame_position"] - records["true_frame_position"], axis=-1)
        ),
        orientation: np.median(records[f"frame_{orientation}"]),
    }
    orientation_label = (
        "Orientation error modulo symmetry [deg]" if symmetric else "Orientation error [deg]"
    )
    panels = (
        ("position_error_m", "Position error [mm]", 1e3),
        (orientation, orientation_label, 1.0),
    )

    figure, axes = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True)
    for axis, (key, label, scale) in zip(axes, panels, strict=True):
        for name, colour, text in (
            ("rollout_from_first_frame", "tab:purple", "from first frame"),
            ("rollout_from_current_state", "tab:red", "from current state"),
        ):
            entry = statistics[name]
            steps = np.arange(1, len(entry["horizon_s"]) + 1)
            median = np.asarray(entry[key]["median"]) * scale
            axis.plot(steps, median, marker="o", color=colour, label=f"{text}: median")
            axis.fill_between(
                steps, np.asarray(entry[key]["p25"]) * scale, np.asarray(entry[key]["p75"]) * scale,
                color=colour, alpha=0.2, label=f"{text}: 25-75 %",
            )
            axis.plot(steps, np.asarray(entry[key]["p95"]) * scale, linestyle=":", color=colour, label=f"{text}: p95")
            axis.plot(steps, np.asarray(entry[f"no_acceleration_{key}"]["median"]) * scale, linestyle="--",
                      marker="s", markersize=3, color=colour, alpha=0.7, label=f"{text}: median, no acceleration")
            axis.plot(steps, np.asarray(entry[f"gravity_only_{key}"]["median"]) * scale, linestyle="-.",
                      marker="^", markersize=3, color=colour, alpha=0.7, label=f"{text}: median, gravity only")
        axis.axhline(observation_floor[key] * scale, color="grey", linestyle="--", label="per-frame estimate (median)")
        axis.axvline(context_frames - 0.5, color="black", linewidth=0.8)
        axis.annotate("first-frame rollout leaves\nthe observed window", (context_frames - 0.4, axis.get_ylim()[1] * 0.9),
                      fontsize=8, va="top")
        axis.set_xlabel("Horizon [frames of 10 ms]")
        axis.set_ylabel(label)
        axis.grid(alpha=0.25)
    axes[0].legend(fontsize=8)
    figure.suptitle(f"Open-loop rollout error vs horizon ({len(records['frame_time'])} test windows)")
    figure.savefig(path, dpi=170)
    plt.close(figure)


# --------------------------------------------------------------------------------------
# Per-window trajectory figures
# --------------------------------------------------------------------------------------

def _style_legend(axis) -> None:
    handles = [
        plt.Line2D([], [], color="black", **STYLE_TRUE, label="true"),
        plt.Line2D([], [], color="black", **STYLE_ESTIMATE, label="estimate per frame / interval"),
        plt.Line2D([], [], color="black", marker="*", markersize=10, linestyle="none", label="current-state estimate"),
        plt.Line2D([], [], color="black", **STYLE_ROLLOUT_CURRENT, label="rollout from current state"),
        plt.Line2D([], [], color="black", **STYLE_ROLLOUT_FIRST, label="rollout from first frame"),
    ]
    handles += [plt.Line2D([], [], color=c, linewidth=3, label=n) for n, c in zip(COMPONENTS, COMPONENT_COLOURS)]
    axis.legend(handles=handles, fontsize=7, loc="best")


def _velocity_panel(axis, index: int, records: dict[str, np.ndarray], name: str, unit: str) -> None:
    frame_time, interval_time = records["frame_time"][index], records["interval_time"][index]
    for component, colour in enumerate(COMPONENT_COLOURS):
        axis.plot(frame_time, records[f"true_frame_{name}"][index, :, component], color=colour, **STYLE_TRUE)
        axis.plot(interval_time, records[f"pred_interval_{name}"][index, :, component], color=colour, **STYLE_ESTIMATE)
        axis.plot(frame_time[-1], records[f"pred_{name}"][index, component], color=colour, marker="*",
                  markersize=11, markeredgecolor="black", linestyle="none")
    axis.set_title(f"{name.replace('_', ' ').capitalize()} [{unit}]  (estimates are interval means)")


def _acceleration_panel(axis, index: int, records: dict[str, np.ndarray], kind: str, unit: str) -> None:
    interval_time = records["interval_time"][index]
    for component, colour in enumerate(COMPONENT_COLOURS):
        axis.plot(interval_time, records[f"true_interval_{kind}_acceleration"][index, :, component], color=colour, **STYLE_TRUE)
        axis.plot(interval_time, records[f"pred_interval_{kind}_acceleration"][index, :, component], color=colour, **STYLE_ESTIMATE)
        axis.plot(interval_time[:-1] + 0.5 * np.diff(interval_time),
                  records[f"pred_inner_{kind}_acceleration_from_twist"][index, :, component],
                  color=colour, linestyle="none", marker="^", markersize=4, alpha=0.5)
    axis.set_title(f"{kind.capitalize()} acceleration [{unit}]  (o head, ^ differenced velocities)")


def _window_figure(path: Path, index: int, records: dict[str, np.ndarray]) -> None:
    frame_time, future_time = records["frame_time"][index], records["future_time"][index]
    all_time = np.concatenate((frame_time, future_time))
    rollout_first_time = all_time[1:]
    true_position = np.concatenate((records["true_frame_position"][index], records["true_future_position"][index]))

    figure = plt.figure(figsize=(18, 14), constrained_layout=True)
    grid = figure.add_gridspec(3, 3)
    position_axis = figure.add_subplot(grid[0, 0])
    linear_axis = figure.add_subplot(grid[0, 1])
    angular_axis = figure.add_subplot(grid[0, 2])
    linear_acceleration_axis = figure.add_subplot(grid[1, 0])
    angular_acceleration_axis = figure.add_subplot(grid[1, 1])
    ablation_axis = figure.add_subplot(grid[1, 2])
    position_error_axis = figure.add_subplot(grid[2, 0])
    orientation_error_axis = figure.add_subplot(grid[2, 1])
    path_axis = figure.add_subplot(grid[2, 2], projection="3d")

    # Position components.
    for component, colour in enumerate(COMPONENT_COLOURS):
        position_axis.plot(all_time, true_position[:, component], color=colour, **STYLE_TRUE)
        position_axis.plot(frame_time, records["pred_frame_position"][index, :, component], color=colour, **STYLE_ESTIMATE)
        position_axis.plot(future_time, records["rollout_current_position"][index, :, component], color=colour, **STYLE_ROLLOUT_CURRENT)
        position_axis.plot(rollout_first_time, records["rollout_first_position"][index, :, component], color=colour, **STYLE_ROLLOUT_FIRST)
    position_axis.set_title("Position [m], anchor frame")
    _style_legend(position_axis)

    _velocity_panel(linear_axis, index, records, "linear_velocity", "m/s")
    _velocity_panel(angular_axis, index, records, "angular_velocity", "rad/s")
    _acceleration_panel(linear_acceleration_axis, index, records, "linear", "m/s²")
    _acceleration_panel(angular_acceleration_axis, index, records, "angular", "rad/s²")

    # What acceleration contributes: rollout position error with and without it.
    ablation_axis.plot(rollout_first_time, 1e3 * records["rollout_first_position_error"][index], color="tab:purple",
                       **STYLE_ROLLOUT_FIRST, label="from first frame, with acceleration")
    ablation_axis.plot(rollout_first_time, 1e3 * records["rollout_first_no_acceleration_position_error"][index],
                       color="tab:purple", linestyle="-", alpha=0.45, label="from first frame, constant twist")
    ablation_axis.plot(rollout_first_time, 1e3 * records["rollout_first_gravity_only_position_error"][index],
                       color="tab:purple", linestyle="-.", alpha=0.7, label="from first frame, gravity only")
    ablation_axis.plot(future_time, 1e3 * records["rollout_current_gravity_only_position_error"][index],
                       color="tab:red", linestyle="-.", alpha=0.7, label="from current state, gravity only")
    ablation_axis.plot(future_time, 1e3 * records["rollout_current_position_error"][index], color="tab:red",
                       **STYLE_ROLLOUT_CURRENT, label="from current state, with acceleration")
    ablation_axis.plot(future_time, 1e3 * records["rollout_current_no_acceleration_position_error"][index],
                       color="tab:red", linestyle="-", alpha=0.45, label="from current state, constant twist")
    ablation_axis.set_title("Rollout position error [mm]: learned vs gravity-only vs no acceleration")
    ablation_axis.legend(fontsize=7)

    # Error norms over time.
    frame_position_error = np.linalg.norm(records["pred_frame_position"][index] - records["true_frame_position"][index], axis=-1)
    position_error_axis.plot(frame_time, 1e3 * frame_position_error, color="black", **STYLE_ESTIMATE, label="estimate per frame")
    position_error_axis.plot(future_time, 1e3 * records["rollout_current_position_error"][index], color="tab:red",
                             **STYLE_ROLLOUT_CURRENT, label="rollout from current state")
    position_error_axis.plot(rollout_first_time, 1e3 * records["rollout_first_position_error"][index], color="tab:purple",
                             **STYLE_ROLLOUT_FIRST, label="rollout from first frame")
    position_error_axis.set_title("Position error [mm]")
    position_error_axis.legend(fontsize=8)

    orientation_error_axis.plot(frame_time, records["frame_orientation_error_deg"][index], color="black", **STYLE_ESTIMATE,
                                label="estimate per frame")
    orientation_error_axis.plot(future_time, records["rollout_current_orientation_error_deg"][index], color="tab:red",
                                **STYLE_ROLLOUT_CURRENT, label="rollout from current state")
    orientation_error_axis.plot(rollout_first_time, records["rollout_first_orientation_error_deg"][index], color="tab:purple",
                                **STYLE_ROLLOUT_FIRST, label="rollout from first frame")
    orientation_error_axis.set_title("Orientation error [deg]")
    orientation_error_axis.legend(fontsize=8)

    for axis in (position_axis, linear_axis, angular_axis, linear_acceleration_axis, angular_acceleration_axis,
                 ablation_axis, position_error_axis, orientation_error_axis):
        axis.axvspan(frame_time[-1], all_time[-1], color="grey", alpha=0.12, linewidth=0)
        axis.set_xlabel("Time [s]  (shaded: future frames, not observed)")
        axis.grid(alpha=0.25)

    # 3-D path.
    path_axis.plot(*true_position.T, color="black", **STYLE_TRUE, label="true")
    path_axis.plot(*records["pred_frame_position"][index].T, color="tab:blue", **STYLE_ESTIMATE, label="estimate per frame")
    path_axis.plot(*records["rollout_current_position"][index].T, color="tab:red", **STYLE_ROLLOUT_CURRENT, label="rollout from current")
    path_axis.plot(*records["rollout_first_position"][index].T, color="tab:purple", **STYLE_ROLLOUT_FIRST, label="rollout from first")
    path_axis.set_xlabel("x [m]"); path_axis.set_ylabel("y [m]"); path_axis.set_zlabel("z [m]")
    path_axis.set_title("Path in the anchor frame (camera at the last context frame)")
    path_axis.legend(fontsize=7)

    figure.suptitle(f"Trajectory {records['trajectory_id'][index]}, window ending at t = {frame_time[-1]:.3f} s")
    figure.savefig(path, dpi=140)
    plt.close(figure)


def trajectory_window_plots(output: Path, records: dict[str, np.ndarray], count: int) -> None:
    """One figure per window for the first ``count`` windows."""
    if count <= 0:
        return
    output.mkdir(parents=True, exist_ok=True)
    for index in range(min(count, len(records["frame_time"]))):
        name = f"window_{file_safe(records['trajectory_id'][index])}_t{records['frame_time'][index, -1]:.3f}.png"
        _window_figure(output / name, index, records)


# --------------------------------------------------------------------------------------
# Object accuracy per camera motion mode
# --------------------------------------------------------------------------------------


def camera_mode_plot(path: Path, records: dict[str, np.ndarray]) -> None:
    """Object errors per camera motion mode. Equal boxes mean ego- and object motion separate."""
    modes = sorted(set(records["camera_mode"].tolist()))
    masks = [records["camera_mode"] == mode for mode in modes]
    panels = (
        (
            "Position error [mm]",
            1e3
            * np.linalg.norm(
                records["pred_position"] - records["true_position"], axis=-1
            ),
        ),
        ("Orientation error [deg]", records["orientation_error_deg"]),
        (
            "Linear velocity error [m/s]",
            np.linalg.norm(
                records["pred_linear_velocity"] - records["true_linear_velocity"],
                axis=-1,
            ),
        ),
        (
            "Angular velocity error [rad/s]",
            np.linalg.norm(
                records["pred_angular_velocity"] - records["true_angular_velocity"],
                axis=-1,
            ),
        ),
        (
            "Rollout error at last future frame [mm]",
            1e3 * records["rollout_current_position_error"][:, -1],
        ),
    )
    figure, axes = plt.subplots(
        1, len(panels), figsize=(4.0 * len(panels), 4.2), constrained_layout=True
    )
    for axis, (title, values) in zip(axes, panels, strict=True):
        axis.boxplot([values[mask] for mask in masks], showfliers=False)
        axis.set_xticks(
            range(1, len(modes) + 1),
            [
                f"{mode}\n(n={mask.sum()})"
                for mode, mask in zip(modes, masks, strict=True)
            ],
        )
        axis.set_title(title, fontsize=10)
        axis.grid(alpha=0.25, axis="y")
    figure.suptitle("Object accuracy per camera motion mode (anchor frame)")
    figure.savefig(path, dpi=160)
    plt.close(figure)


# --------------------------------------------------------------------------------------
# Rollouts drawn on the rendered frames
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class OverlayBody:
    """The true body of one window, for drawing only (never an input of the model).

    vertices       [V, 3] m, body frame (empty for a sphere)
    sphere_radius  m, or None
    symmetries     [G, 3, 3] body-frame rotations S under which the body looks identical
    """

    vertices: np.ndarray
    sphere_radius: float | None
    symmetries: np.ndarray

    @property
    def extent(self) -> float:
        """Largest distance (m) from the centre of mass to the surface."""
        if self.sphere_radius is not None:
            return self.sphere_radius
        return float(np.linalg.norm(self.vertices, axis=-1).max())


def polyhedron_edges(vertices: np.ndarray) -> list[tuple[int, int, np.ndarray, np.ndarray]]:
    """Edges of a convex polyhedron as (vertex, vertex, outward normal of one adjacent face,
    outward normal of the other). Diagonals inside a flat face (between coplanar triangles of
    the hull) are left out."""
    hull = ConvexHull(vertices)
    edges = {}
    for facet, neighbours in enumerate(hull.neighbors):
        for opposite, neighbour in enumerate(neighbours):
            first, second = np.delete(hull.simplices[facet], opposite)
            key = (min(first, second), max(first, second))
            normal, other = hull.equations[facet, :3], hull.equations[neighbour, :3]
            if key not in edges and normal @ other < 1.0 - 1.0e-6:
                edges[key] = (*key, normal, other)
    return list(edges.values())


def support_polytope(support: np.ndarray, directions: np.ndarray) -> np.ndarray:
    """Vertices [V, 3] of the polytope cut by the planes u . x = h(u): the smallest convex body
    with extent ``support`` [N] (m) along the unit directions [N, 3] (body frame). The centre of
    mass lies inside, since every extent is positive."""
    halfspaces = np.column_stack((directions, -np.maximum(support, 1.0e-4)))
    return HalfspaceIntersection(halfspaces, np.zeros(3)).intersections


def symmetric_angle_deg(first: np.ndarray, second: np.ndarray, symmetries: np.ndarray) -> float:
    """Smallest angle (deg) between rotation ``first`` and any orientation second @ S."""
    cosine = (np.trace(first.T @ second @ symmetries, axis1=-2, axis2=-1) - 1.0) / 2.0
    return float(np.rad2deg(np.arccos(np.clip(cosine.max(), -1.0, 1.0))))


class _Camera:
    """Pinhole camera of the rendered frames (principal point at the image centre) in the
    coordinates of ``imshow``, whose pixel centres lie at integers."""

    def __init__(self, focal_length_px: float, height: int, width: int) -> None:
        self.focal = focal_length_px
        self.centre = np.array([width / 2.0, height / 2.0]) - 0.5

    def project(self, points: np.ndarray) -> np.ndarray:
        """Points [..., 3] (m, OpenCV camera axes) -> image coordinates [..., 2]."""
        return self.centre + self.focal * points[..., :2] / points[..., 2:3]

    def from_normalised(self, coordinates: np.ndarray) -> np.ndarray:
        """Encoder image coordinates (first and last pixel centres at -1 and +1) -> imshow's."""
        return (coordinates + 1.0) * self.centre


def _draw_body(axis, camera: _Camera, body: OverlayBody, position, rotation, colour,
               width: float) -> None:
    """The body at a pose relative to the camera: edges on faces turned towards the camera
    solid, hidden edges dotted (a sphere: its outline and the great circle normal to body z)."""
    if body.sphere_radius is not None:
        radius = body.sphere_radius
        axis.add_patch(plt.Circle(camera.project(position), camera.focal * radius / position[2],
                                  fill=False, edgecolor=colour, linewidth=width))
        angle = np.linspace(0.0, 2.0 * np.pi, 73)
        directions = rotation @ np.stack((np.cos(angle), np.sin(angle), np.zeros_like(angle)))
        points = position + radius * directions.T
        visible = np.einsum("ni,ni->n", directions.T, points) < 0.0
        image = camera.project(points)
        for show, style in ((visible, "-"), (~visible, ":")):
            axis.plot(*np.where(show[:, None], image, np.nan).T, color=colour, linewidth=width,
                      linestyle=style)
        return
    points = body.vertices @ rotation.T + position
    image = camera.project(points)
    for first, second, normal, other in polyhedron_edges(body.vertices):
        # A face is turned towards the camera when its outward normal points at the camera.
        facing = [(rotation @ face) @ points[first] < 0.0 for face in (normal, other)]
        axis.plot(*image[[first, second]].T, color=colour, linewidth=width if any(facing)
                  else 0.7 * width, linestyle="-" if any(facing) else ":")


def _draw_silhouette(axis, camera: _Camera, vertices, position, rotation, colour, style) -> None:
    """Outline of a convex body's projection, vertices [V, 3] in the body frame."""
    image = camera.project(vertices @ rotation.T + position)
    outline = image[ConvexHull(image).vertices]
    axis.add_patch(Polygon(outline, closed=True, fill=False, edgecolor=colour, linestyle=style,
                           linewidth=1.2))


def _draw_position_ellipses(axis, camera: _Camera, position, covariance) -> None:
    """1- and 2-sigma ellipses of a position belief [3], covariance [3, 3] (m, m^2, camera axes),
    linearised through the projection."""
    x, y, z = position
    jacobian = camera.focal / z * np.array([[1.0, 0.0, -x / z], [0.0, 1.0, -y / z]])
    values, vectors = np.linalg.eigh(jacobian @ covariance @ jacobian.T)
    angle = np.degrees(np.arctan2(vectors[1, 1], vectors[0, 1]))
    for sigmas in (1.0, 2.0):
        width, height = 2.0 * sigmas * np.sqrt(np.maximum(values[::-1], 0.0))
        axis.add_patch(Ellipse(camera.project(position), width, height, angle=angle, fill=False,
                               edgecolor="tab:cyan", linewidth=1.0,
                               linestyle="-" if sigmas == 1.0 else "--"))


def _to_camera(position, rotation, camera_position, camera_rotation):
    """Anchor-frame pose -> pose relative to a camera given by its anchor-frame pose."""
    return camera_rotation.T @ (position - camera_position), camera_rotation.T @ rotation


def rollout_overlay_plots(
    output: Path,
    records: dict[str, np.ndarray],
    images: np.ndarray,
    windows: list[int],
    bodies: list[OverlayBody],
    focal_length_px: float,
    panels_per_row: int = 5,
) -> None:
    """Draw estimates and rollouts on the rendered frames, cropped around the true body.

    images: uint8 [M, T + F, H, W, 3] (context then future frames) of the windows at the record
    rows ``windows`` [M], bodies: the true body of each of them. Every frame is drawn with its own true camera pose:
    the observer's own motion is given. Top row: context frames with the estimated pose relative
    to the camera (what the observer reads off the image). Bottom row: future frames with the
    rollout from the current state. Black: the true body at the true pose. Orange (context) or
    red (future): the true body at the estimated pose, so the edges compare orientation and
    position. Purple dotted: silhouette of the rollout from the first frame. If the model
    decodes a shape: its silhouette at the estimated pose (blue dashed); a body decoded too
    small and placed too close projects onto nearly the same pixels. If the model keeps a
    belief: the frame's crop centre (cyan +) and the projected 1- and 2-sigma position ellipses.
    Panel titles give the position error and the orientation error modulo the body's symmetry.
    """
    output.mkdir(parents=True, exist_ok=True)
    context_frames = records["frame_time"].shape[1]
    total_frames = images.shape[1]
    rows = (
        np.linspace(0, context_frames - 1, panels_per_row).round().astype(int),
        np.linspace(context_frames, total_frames - 1, panels_per_row).round().astype(int),
    )
    camera = _Camera(focal_length_px, *images.shape[2:4])

    for image, index, body in zip(images, windows, bodies, strict=True):
        camera_position = np.concatenate((records["true_camera_frame_position"][index],
                                          records["true_future_camera_position"][index]))
        camera_rotation = np.concatenate((records["true_camera_frame_rotation"][index],
                                          records["true_future_camera_rotation"][index]))
        true_position = np.concatenate((records["true_frame_position"][index],
                                        records["true_future_position"][index]))
        true_rotation = np.concatenate((records["true_frame_rotation"][index],
                                        records["true_future_rotation"][index]))
        decoded = (support_polytope(records["pred_shape_support"][index], SUPPORT_DIRECTIONS)
                   if "pred_shape_support" in records else None)

        figure, axes = plt.subplots(2, panels_per_row, figsize=(2.6 * panels_per_row, 6.0),
                                    constrained_layout=True)
        for axis, frame in zip(axes.ravel(), np.concatenate(rows), strict=True):
            view = camera_position[frame], camera_rotation[frame]
            axis.imshow(image[frame])
            truth = _to_camera(true_position[frame], true_rotation[frame], *view)
            if frame < context_frames:
                estimate = (records["pred_object_in_camera_position"][index, frame],
                            records["pred_object_in_camera_rotation"][index, frame])
                colour, label = "tab:orange", f"frame {frame}"
            else:
                step = frame - context_frames
                estimate = _to_camera(records["rollout_current_position"][index, step],
                                      records["rollout_current_rotation"][index, step], *view)
                horizon_ms = 1e3 * records["rollout_current_horizon"][index, step]
                colour, label = "tab:red", f"+{horizon_ms:.0f} ms"
            _draw_body(axis, camera, body, *truth, "black", 1.6)
            _draw_body(axis, camera, body, *estimate, colour, 1.3)
            if decoded is not None:
                _draw_silhouette(axis, camera, decoded, *estimate, "tab:blue", "--")
            if frame > 0 and body.sphere_radius is None:
                first = _to_camera(records["rollout_first_position"][index, frame - 1],
                                   records["rollout_first_rotation"][index, frame - 1], *view)
                _draw_silhouette(axis, camera, body.vertices, *first, "tab:purple", ":")
            if "belief_crop_centre" in records and frame < context_frames:
                axis.plot(*camera.from_normalised(records["belief_crop_centre"][index, frame]),
                          marker="+", markersize=9, color="tab:cyan", linestyle="none")
                covariance = (camera_rotation[frame].T
                              @ records["belief_position_covariance"][index, frame]
                              @ camera_rotation[frame])
                _draw_position_ellipses(axis, camera, estimate[0], covariance)

            centre = camera.project(truth[0])
            half = max(24.0, 2.5 * camera.focal * body.extent / truth[0][2])
            axis.set_xlim(centre[0] - half, centre[0] + half)
            axis.set_ylim(centre[1] + half, centre[1] - half)
            error_mm = 1e3 * np.linalg.norm(estimate[0] - truth[0])
            angle = symmetric_angle_deg(estimate[1], truth[1], body.symmetries)
            axis.set_title(f"{label}: {error_mm:.0f} mm, {angle:.0f}°", fontsize=9)
            axis.axis("off")
        handles = [
            plt.Line2D([], [], color="black", label="true"),
            plt.Line2D([], [], color="tab:orange", label="estimate (context)"),
            plt.Line2D([], [], color="tab:red", label="rollout from current state"),
            plt.Line2D([], [], color="tab:purple", linestyle=":", label="rollout from first frame"),
        ]
        if decoded is not None:
            handles.append(plt.Line2D([], [], color="tab:blue", linestyle="--",
                                      label="decoded shape at estimate"))
        if "belief_crop_centre" in records:
            handles.append(plt.Line2D([], [], color="tab:cyan", marker="+", linestyle="-",
                                      label="crop centre, 1σ / 2σ position"))
        figure.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=8,
                      bbox_to_anchor=(0.5, -0.05), facecolor="lightgrey")
        figure.suptitle(
            f"Trajectory {records['trajectory_id'][index]} ({records['camera_mode'][index]} "
            "camera); hidden edges dotted; errors: position, orientation modulo symmetry",
            fontsize=10,
        )
        figure.savefig(output / f"overlay_{file_safe(records['trajectory_id'][index])}.png",
                       dpi=150, bbox_inches="tight")
        plt.close(figure)
