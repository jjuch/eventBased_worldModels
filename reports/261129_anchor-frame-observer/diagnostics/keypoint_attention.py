"""For observers that read the object pose with whole-image soft keypoints
(object_readout "image"): where is the attention, and where does the object's predicted image
position land?

For the last context frame of the first test windows of a dataset:
    mass near object   fraction of each keypoint's attention within 1.5 cells (24 px) of the
                       projected object origin, mean over keypoints
    shrink slope       least-squares slope of the predicted against the true image coordinates
                       of the object (1: unbiased; < 1: pulled towards the image centre)
    bearing error      median distance (px) between predicted and true image position

Usage (from the repository root): keypoint_attention.py WORKSPACE RUN DATASET [BATCHES]
Prints one line per call; the report quotes them in the results section.
"""
import sys
from pathlib import Path

import torch

from ball_world_model.config import DataConfig
from ball_world_model.data.dataset import RenderedTrajectoryDataset, build_dataloader
from ball_world_model.training.module import SE3ObserverModule
from ball_world_model.training.targets import anchor_window_targets, image_coordinates

workspace, run, dataset = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
batches = int(sys.argv[4]) if len(sys.argv) > 4 else 40
checkpoint = sorted((workspace / "runs" / run / "checkpoints").glob("best*.ckpt"))[-1]
module = SE3ObserverModule.load_from_checkpoint(checkpoint, map_location="cuda").eval()
model = module.model
# The run's evaluation of this dataset: folder DATASET (training dataset) or DATASET_test.
evaluations = workspace / "runs" / run / "evaluations"
evaluation = next(evaluations / name for name in (dataset, f"{dataset}_test")
                  if (evaluations / name / "effective" / "data.yaml").is_file())
data = DataConfig.from_yaml(evaluation / "effective" / "data.yaml")
if data.focal_length_px is None:  # evaluations made before the locator target existed
    dataset_config = workspace / "datasets" / dataset / "effective" / "data.yaml"
    data.focal_length_px = DataConfig.from_yaml(dataset_config).focal_length_px
data.loader.workers = 2
loader = build_dataloader(RenderedTrajectoryDataset(data.manifest_path, data, split="test"),
                          data, shuffle=False)
mass, predicted, true = [], [], []
with torch.no_grad():
    for index, batch in enumerate(loader):
        if index == batches:
            break
        batch = {k: v.cuda() if torch.is_tensor(v) else v for k, v in batch.items()}
        targets = anchor_window_targets(batch)
        keypoints = model.spatial_encoder(model.frame_encoder(batch["context_rgb"]))
        maps = keypoints.attention_maps[:, -1]  # [B, K, h, w]
        h, w = maps.shape[-2:]
        centre = targets.object_image_centre[:, -1]  # [B, 2]
        y, x = torch.meshgrid(torch.linspace(-1, 1, h, device=maps.device),
                              torch.linspace(-1, 1, w, device=maps.device), indexing="ij")
        cells = torch.sqrt(((x[None] - centre[:, 0, None, None]) / (2 / (w - 1))) ** 2
                           + ((y[None] - centre[:, 1, None, None]) / (2 / (h - 1))) ** 2)
        mass.append((maps * (cells[:, None] <= 1.5)).sum((-2, -1)).mean(1))
        prediction = model(batch["context_rgb"], batch["context_time"])
        position = prediction.object_in_camera.position[:, -1:]
        focal = batch["focal_length_px"].float()
        predicted.append(image_coordinates(position, focal, *batch["context_rgb"].shape[-2:])[:, 0])
        true.append(centre)
mass, predicted, true = torch.cat(mass), torch.cat(predicted), torch.cat(true)
slope = float((predicted * true).sum() / (true * true).sum())
bearing_px = float(torch.linalg.norm(predicted - true, dim=-1).median() * 191.5)
print(f"{run} on {dataset}: windows {len(mass)}, mass near object {float(mass.mean()):.3f}, "
      f"shrink slope {slope:.3f}, bearing error {bearing_px:.1f} px")
