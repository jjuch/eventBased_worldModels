"""Questions to an observer about what it reads, answered with the object labels of the renders.

The renders store per-frame labels from geometry (labels.npz: 0 background, a sphere 1, else the
visible face index + 1). With them each question becomes a measurement:

    locator      does the locator find the object?   softmax mass on cells the object covers
    crop         is the object inside the crop?      share of object pixels outside the glimpse
    reliance     does the output depend on the object? predictions after replacing the
                 background (object kept; the donor window's own object removed) and after
                 removing the object (background kept); orientation changes modulo symmetry
    saliency     where does the orientation output look? input gradient inside the object and
                 along its outline, relative to their share of the image
    faces        are features of a body-fixed face stable over frames? encoder features of the
                 same face in consecutive frames against different faces and the background
    layout       do the layout channels respond to the object? their energy inside the object
    reversal     does spin follow the motion? with a static camera, the clip played backwards
                 should reverse the predicted angular velocity

Each question is also asked of the untrained network (same buffers, fresh weights): what random
features already do is the baseline against which learning is measured.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, default_collate

from ball_world_model.config import DataConfig
from ball_world_model.data.dataset import RenderedTrajectoryDataset
from ball_world_model.data.transforms import denormalise_rgb
from ball_world_model.geometry.se3 import rotation_angle
from ball_world_model.geometry.symmetry import symmetric_rotation_angle
from ball_world_model.models.glimpse import CROP_STRIDE, crop_cells
from ball_world_model.training.module import SE3ObserverModule
from ball_world_model.training.targets import anchor_window_targets

# Stride of the locator's maps and the dilation (px) around the object for the reliance test.
LOCATOR_STRIDE = 16
RING_PX = 8
# Angular speeds (rad/s) below which the reversal test ignores an interval.
MIN_SPIN = 5.0


class LabelledWindows(Dataset):
    """Windows of a dataset with the object labels of their context frames, [T, H, W] uint8."""

    def __init__(self, dataset: RenderedTrajectoryDataset, indices: list[int]) -> None:
        self.dataset, self.indices = dataset, indices

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, position: int) -> dict[str, Any]:
        index = self.indices[position]
        sample = self.dataset[index]
        row = self.dataset.frame.iloc[self.dataset.windows[index].row_index]
        with np.load(Path(row["states_path"]).parent / "labels.npz") as stored:
            labels = stored["labels"][sample["context_indices"].numpy()]
        sample["context_labels"] = torch.as_tensor(labels)
        sample["shape_kind"] = sample.get("shape_kind", "unknown")
        return sample


def load_module(checkpoint: Path, untrained: bool, seed: int) -> SE3ObserverModule:
    """The checkpoint's observer, or with untrained: the same architecture and buffers
    (standardisation and running statistics) with freshly initialised weights."""
    trained = SE3ObserverModule.load_from_checkpoint(checkpoint, map_location="cpu")
    if not untrained:
        return trained
    torch.manual_seed(seed)
    keys = ("model_config", "loss_config", "learning_rate", "weight_decay")
    fresh = SE3ObserverModule(**{key: trained.hparams[key] for key in keys})
    parameter_names = {name for name, _ in fresh.named_parameters()}
    buffers = {name: value for name, value in trained.state_dict().items()
               if name not in parameter_names}
    fresh.load_state_dict(buffers, strict=False)
    return fresh


def _forward(model, batch: dict[str, Any], rgb: Tensor | None = None):
    return model(batch["context_rgb"] if rgb is None else rgb, batch["context_time"],
                 batch.get("focal_length_px"))


def _object_mask(labels: Tensor) -> Tensor:
    return (labels > 0).float()


def _dilated(mask: Tensor, pixels: int) -> Tensor:
    """Binary dilation of masks [N, H, W] by a square of 2 * pixels + 1."""
    return F.max_pool2d(mask[:, None], 2 * pixels + 1, stride=1, padding=pixels)[:, 0]


def locator_mass(prediction, labels: Tensor) -> Tensor:
    """Share of the locator's softmax on cells the object covers, [B, T]."""
    weights = prediction.object_locator_weights
    batch, frames, height, width = weights.shape
    covered = F.max_pool2d(_object_mask(labels).flatten(0, 1)[:, None], LOCATOR_STRIDE)[:, 0]
    return (weights * covered.reshape(batch, frames, height, width)).sum((-2, -1))


def crop_outside(glimpse, labels: Tensor, glimpse_px: int) -> Tensor:
    """Share of the object's pixels outside the glimpse crop, [B, T]."""
    mask = _object_mask(labels)
    batch, frames, height, width = mask.shape
    centres = glimpse.crop_centres                          # image coordinates
    centre_x = (centres[..., 0] + 1.0) / 2.0 * (width - 1) + 0.5
    centre_y = (centres[..., 1] + 1.0) / 2.0 * (height - 1) + 0.5
    columns = torch.arange(width, device=mask.device) + 0.5
    rows = torch.arange(height, device=mask.device) + 0.5
    half = glimpse_px / 2.0
    inside_x = (columns - centre_x[..., None]).abs() <= half
    inside_y = (rows - centre_y[..., None]).abs() <= half
    inside = inside_y[..., :, None] & inside_x[..., None, :]
    area = mask.sum((-2, -1)).clamp_min(1.0)
    return (mask * (~inside).float()).sum((-2, -1)) / area


def _object_removed(rgb: Tensor, labels: Tensor) -> Tensor:
    """Frames with the object's pixels replaced by the mean of a ring around it."""
    mask = _object_mask(labels).flatten(0, 1)
    ring = _dilated(mask, RING_PX) - mask
    images = rgb.flatten(0, 1)
    fill = (images * ring[:, None]).sum((-2, -1)) / ring.sum((-2, -1)).clamp_min(1.0)[:, None]
    removed = images * (1.0 - mask[:, None]) + fill[..., None, None] * mask[:, None]
    return removed.reshape(rgb.shape)


def _background_swapped(rgb: Tensor, labels: Tensor) -> Tensor:
    """Frames with the object kept and the background of the next window in the batch, whose own
    object is removed first (else the image would hold two objects)."""
    mask = _object_mask(labels)[:, :, None]
    other = _object_removed(rgb, labels).roll(1, dims=0)
    return rgb * mask + other * (1.0 - mask)


def _outputs(prediction) -> dict[str, Tensor]:
    return {
        "position": prediction.object_in_camera.position[:, -1],
        "rotation": prediction.object_in_camera.rotation[:, -1],
        "angular": prediction.object.interval_twists.angular,
    }


def _changes(
    first: dict[str, Tensor], second: dict[str, Tensor], symmetries: Tensor | None
) -> dict[str, Tensor]:
    """Change of the outputs; orientation modulo the body's symmetry (symmetries [B, G, 3, 3],
    None: plain angle), so a jump between indistinguishable poses does not count."""
    if symmetries is None:
        orientation = rotation_angle(first["rotation"], second["rotation"])
    else:
        orientation = symmetric_rotation_angle(first["rotation"], second["rotation"], symmetries)
    return {
        "position_m": torch.linalg.vector_norm(first["position"] - second["position"], dim=-1),
        "orientation_deg": torch.rad2deg(orientation),
        "angular_velocity_radps": torch.linalg.vector_norm(
            first["angular"] - second["angular"], dim=-1).mean(-1),
    }


def saliency(model, batch: dict[str, Any], direction: Tensor) -> Tensor:
    """|d (orientation output . direction) / d pixel| of the last frame, [B, H, W]; direction [6]
    is a fixed projection of the first two rotation columns."""
    rgb = batch["context_rgb"].clone().requires_grad_(True)
    with torch.enable_grad():
        prediction = _forward(model, batch, rgb)
        rotation = prediction.object_in_camera.rotation[:, -1]
        six = torch.cat((rotation[..., 0], rotation[..., 1]), dim=-1)
        (gradient,) = torch.autograd.grad((six * direction).sum(), rgb)
    return gradient[:, -1].abs().sum(1)


def saliency_enrichment(maps: Tensor, labels: Tensor) -> dict[str, Tensor]:
    """Share of the saliency inside the object and along its outline (+-3 px), divided by their
    share of the image (1: no preference), [B] each."""
    mask = _object_mask(labels)
    outline = _dilated(mask, 3) - (1.0 - _dilated(1.0 - mask, 3))
    total = maps.sum((-2, -1)).clamp_min(1e-12)
    pixels = float(maps.shape[-1] * maps.shape[-2])
    return {
        name: ((maps * region).sum((-2, -1)) / total) / (region.sum((-2, -1)) / pixels).clamp_min(
            1e-6)
        for name, region in (("object", mask), ("outline", outline))
    }


def face_similarity(fine_maps: Tensor, labels: Tensor) -> dict[str, list[float]]:
    """Cosine similarity of encoder features (stride-8 maps [B, T, C, h, w]) of a face in
    consecutive frames ("same"), of two different faces in consecutive frames ("different") and
    of a face and the background ("background"). A face's feature is the mean over cells it
    covers at least half; spheres (one label) give no pairs."""
    result = {"same": [], "different": [], "background": []}
    batch, frames = labels.shape[:2]
    for b in range(batch):
        faces = [int(face) for face in torch.unique(labels[b]) if face > 0]
        if len(faces) < 2:
            continue
        features = {}
        background = []
        for k in range(frames):
            maps = fine_maps[b, k]                                   # [C, h, w]
            object_cells = F.avg_pool2d(
                (labels[b, k] > 0).float()[None, None], CROP_STRIDE)[0, 0]
            free = object_cells == 0
            background.append(F.normalize(maps[:, free].mean(-1), dim=0) if free.any() else None)
            for face in faces:
                share = F.avg_pool2d((labels[b, k] == face).float()[None, None], CROP_STRIDE)[0, 0]
                cells = share >= 0.5
                if cells.any():
                    features[(k, face)] = F.normalize(maps[:, cells].mean(-1), dim=0)
        for k in range(frames - 1):
            for face in faces:
                if (k, face) not in features:
                    continue
                first = features[(k, face)]
                if (k + 1, face) in features:
                    result["same"].append(float(first @ features[(k + 1, face)]))
                for other in faces:
                    if other != face and (k + 1, other) in features:
                        result["different"].append(float(first @ features[(k + 1, other)]))
                if background[k + 1] is not None:
                    result["background"].append(float(first @ background[k + 1]))
    return result


def layout_enrichment(glimpse, labels: Tensor) -> Tensor:
    """Per window and layout channel, the share of the channel's energy on crop cells the object
    covers, divided by the share of such cells, [B, L] (1: no preference)."""
    batch, frames = labels.shape[:2]
    covered = F.avg_pool2d(_object_mask(labels).flatten(0, 1)[:, None], CROP_STRIDE)
    cells = glimpse.layout.shape[-1]
    # The model crops around the locator's centre (crop_cells snaps it to the cell grid).
    inside, _ = crop_cells(covered, glimpse.centres.flatten(0, 1), cells)        # [N, 1, S, S]
    energy = glimpse.layout.flatten(0, 1).float().square()                       # [N, L, S, S]
    share = (energy * inside).sum((-2, -1)) / energy.sum((-2, -1)).clamp_min(1e-12)
    area = inside.mean((-2, -1)).clamp_min(1e-6)
    return (share / area).reshape(batch, frames, -1).mean(1)


def reversal_cosine(model, batch: dict[str, Any]) -> Tensor:
    """Cosine between the angular velocity predicted for the clip played backwards and the
    reversed, negated forward prediction, per interval whose true spin exceeds MIN_SPIN; static
    cameras only (both anchor frames are then the same camera frame)."""
    forward = _forward(model, batch).object.interval_twists.angular
    rgb = batch["context_rgb"].flip(1)
    backward = _forward(model, batch, rgb).object.interval_twists.angular
    expected = -forward.flip(1)
    true = anchor_window_targets(batch).object.interval_angular_velocity
    keep = torch.linalg.vector_norm(true, dim=-1) > MIN_SPIN
    cosine = F.cosine_similarity(backward, expected, dim=-1)
    return cosine[keep]


def _describe(values) -> dict[str, float] | None:
    values = np.asarray([float(v) for v in values], dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return None
    return {"median": float(np.median(values)), "mean": float(values.mean()),
            "p10": float(np.percentile(values, 10)), "p90": float(np.percentile(values, 90)),
            "count": int(len(values))}


def _loader(dataset: RenderedTrajectoryDataset, indices: list[int], workers: int) -> DataLoader:
    return DataLoader(LabelledWindows(dataset, indices), batch_size=4, shuffle=False,
                      num_workers=workers, collate_fn=default_collate)


def _figure(path: Path, batch: dict[str, Any], maps: Tensor, normalisation: str,
            title: str) -> None:
    """Last frame, object outline and saliency of up to four windows."""
    frames = denormalise_rgb(batch["context_rgb"][:, -1:].cpu(), normalisation)[:, 0]
    count = min(4, len(frames))
    figure, axes = plt.subplots(2, count, figsize=(3.2 * count, 6.4))
    axes = np.asarray(axes).reshape(2, count)
    for column in range(count):
        image = frames[column].permute(1, 2, 0).numpy().clip(0, 1)
        mask = (batch["context_labels"][column, -1] > 0).cpu().numpy()
        axes[0, column].imshow(image)
        axes[0, column].contour(mask, levels=[0.5], colors="lime", linewidths=0.8)
        heat = maps[column].cpu().numpy()
        axes[1, column].imshow(image * 0.35)
        axes[1, column].imshow(heat / max(heat.max(), 1e-12), cmap="magma", alpha=0.75)
        axes[1, column].contour(mask, levels=[0.5], colors="lime", linewidths=0.6)
        for axis in axes[:, column]:
            axis.set_xticks([])
            axis.set_yticks([])
    axes[0, 0].set_title(title, fontsize=8, loc="left")
    axes[1, 0].set_title("orientation-output saliency (object outlined)", fontsize=8, loc="left")
    figure.tight_layout()
    figure.savefig(path, dpi=90)
    plt.close(figure)


@torch.no_grad()
def probe_observer(
    checkpoint: Path,
    training_config: Path,
    output: Path,
    split: str = "test",
    windows: int = 200,
    saliency_windows: int = 32,
    untrained: bool = False,
    seed: int = 0,
    workers: int = 4,
) -> dict[str, Any]:
    """Answer the questions of the module docstring on ``windows`` windows of ``split``; write
    probes.json and saliency figures to ``output``."""
    output.mkdir(parents=True, exist_ok=True)
    configuration = yaml.safe_load(training_config.read_text(encoding="utf-8"))
    data = DataConfig.from_yaml(Path(configuration["data_config"]))
    dataset = RenderedTrajectoryDataset(data.manifest_path, data, split=split)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    module = load_module(checkpoint, untrained, seed).to(device).eval()
    model = module.model
    rng = np.random.default_rng(seed)
    chosen = sorted(rng.choice(len(dataset), min(windows, len(dataset)), replace=False).tolist())
    static = [index for index in range(len(dataset))
              if dataset.frame.iloc[dataset.windows[index].row_index]["camera_mode"] == "static"]
    static = sorted(rng.choice(static, min(windows, len(static)), replace=False).tolist()) \
        if static else []
    direction = torch.as_tensor(rng.normal(size=6), dtype=torch.float32, device=device)

    collected: dict[str, list] = {key: [] for key in (
        "locator_mass", "crop_outside", "removed_position_m", "removed_orientation_deg",
        "removed_angular_velocity_radps", "swapped_position_m", "swapped_orientation_deg",
        "swapped_angular_velocity_radps", "position_error_m", "saliency_object",
        "saliency_outline", "face_same", "face_different", "face_background", "layout")}
    by_shape: dict[str, dict[str, list]] = {}
    saliency_done = 0
    for batch in _loader(dataset, chosen, workers):
        batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
        labels = batch["context_labels"].long()
        prediction = _forward(model, batch)
        glimpse = model.object_glimpse(batch["context_rgb"])
        mass = locator_mass(prediction, labels)[:, -1]
        collected["locator_mass"] += mass.tolist()
        collected["crop_outside"] += crop_outside(glimpse, labels, model.glimpse.glimpse_px)[
            :, -1].tolist()
        targets = anchor_window_targets(batch)
        error = torch.linalg.vector_norm(
            prediction.object_in_camera.position[:, -1] - targets.object_in_camera.position[:, -1],
            dim=-1)
        collected["position_error_m"] += error.tolist()
        original = _outputs(prediction)
        symmetries = batch.get("symmetry_rotations")
        removed = _changes(original, _outputs(
            _forward(model, batch, _object_removed(batch["context_rgb"], labels))), symmetries)
        for name, value in removed.items():
            collected[f"removed_{name}"] += value.tolist()
        swapped = None
        if len(labels) > 1:
            swapped = _changes(original, _outputs(
                _forward(model, batch, _background_swapped(batch["context_rgb"], labels))),
                symmetries)
            for name, value in swapped.items():
                collected[f"swapped_{name}"] += value.tolist()
        fine_maps, _ = model.frame_encoder.levels(batch["context_rgb"])
        faces = face_similarity(fine_maps, labels)
        for name in ("same", "different", "background"):
            collected[f"face_{name}"] += faces[name]
        collected["layout"] += layout_enrichment(glimpse, labels).tolist()
        for index, kind in enumerate(batch["shape_kind"]):
            entry = by_shape.setdefault(kind, {"locator_mass": [], "removed_orientation_deg": [],
                                               "swapped_orientation_deg": []})
            entry["locator_mass"].append(float(mass[index]))
            entry["removed_orientation_deg"].append(float(removed["orientation_deg"][index]))
            if swapped is not None:
                entry["swapped_orientation_deg"].append(float(swapped["orientation_deg"][index]))
        if saliency_done < saliency_windows:
            maps = saliency(model, batch, direction)
            enrichment = saliency_enrichment(maps, labels[:, -1])
            collected["saliency_object"] += enrichment["object"].tolist()
            collected["saliency_outline"] += enrichment["outline"].tolist()
            if saliency_done == 0:
                _figure(output / "saliency.png", batch, maps, data.image.normalization,
                        f"{'untrained' if untrained else checkpoint.name}")
            saliency_done += len(labels)

    reversal = []
    for batch in _loader(dataset, static, workers):
        batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
        reversal += reversal_cosine(model, batch).tolist()

    layout = np.asarray(collected["layout"])
    summary = {
        "checkpoint": str(checkpoint), "untrained": untrained, "split": split,
        "windows": len(chosen), "static_windows": len(static),
        "locator_mass_last_frame": _describe(collected["locator_mass"]),
        "crop_object_outside_last_frame": _describe(collected["crop_outside"]),
        "position_error_m": _describe(collected["position_error_m"]),
        "reliance": {
            "object_removed": {name: _describe(collected[f"removed_{name}"]) for name in (
                "position_m", "orientation_deg", "angular_velocity_radps")},
            "background_swapped": {name: _describe(collected[f"swapped_{name}"]) for name in (
                "position_m", "orientation_deg", "angular_velocity_radps")},
        },
        "saliency_enrichment": {"object": _describe(collected["saliency_object"]),
                                "outline": _describe(collected["saliency_outline"])},
        "face_similarity": {name: _describe(collected[f"face_{name}"])
                            for name in ("same", "different", "background")},
        "layout_enrichment": {"all_channels": _describe(layout.ravel()) if layout.size else None,
                              "per_channel_median": (np.median(layout, axis=0).tolist()
                                                     if layout.size else None)},
        "reversal_cosine_angular_velocity": _describe(reversal),
        "by_shape": {kind: {name: _describe(values) for name, values in entry.items()}
                     for kind, entry in sorted(by_shape.items())},
    }
    same, different = summary["face_similarity"]["same"], summary["face_similarity"]["different"]
    summary["face_identity_margin"] = (same["mean"] - different["mean"]
                                       if same and different else None)
    (output / "probes.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
