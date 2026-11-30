"""Object-centred read-out: locate the object in the whole image, then look only at a crop.

    feature maps F[k] [B, T, C, h, w] -> locator -> centre c[k] in image coordinates [-1, 1]
    frames I[k] [B, T, 3, H, W] -> G x G px crop around c[k] (sub-pixel, c detached)
        -> glimpse encoder (per-pixel normalisation) -> soft keypoints inside the crop
        -> keypoint coordinates in image coordinates: c[k] + offset inside the crop

Only pixels inside the crop reach the object pose, so background far from the object cannot
shift it. Expressing the keypoints in image coordinates makes the crop placement cancel: a crop
placed further left shifts the in-crop offsets right by the same amount.

The locator is trained only by its own target, a heatmap around the object origin projected
into the image (loss.locator); c[k] is detached wherever else it is used. Both parts matter:
- without the target the locator does not find the ball: a crop without the ball carries no pose
  signal, so no gradient moves the crop (a short run stayed at its initial 24 px median error);
- with c[k] attached in the keypoint coordinates the pose loss pulls on it as a free bias, which
  moves the crop off the ball: in a 75-epoch run the locator reached 1.5 px after one epoch and
  drifted to 40-80 px once the pose head started learning position.

Image coordinates follow the frame encoder: x right, y down, the centres of the first and last
pixel at -1 and +1.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .frame_encoder import ConvBlock, SpatialFeatures, SpatialKeypointEncoder

# Width of the Gaussian window around the object centre that pools the object motion features,
# in feature cells (16 px): about the ball's image radius plus its motion over one interval.
WINDOW_SIGMA_CELLS = 1.5


@dataclass(frozen=True)
class Glimpse:
    """One crop per frame.

    centres          object centre per frame, image coordinates, [B, T, 2]
    locator_weights  softmax of the locator over the feature map, [B, T, h, w]
    crops            the crop, normalised RGB, [B, T, 3, G, G]
    keypoints        soft keypoints of the crop, coordinates in image coordinates
    """

    centres: Tensor
    locator_weights: Tensor
    crops: Tensor
    keypoints: SpatialFeatures


def pixel_grid(height: int, width: int, like: Tensor) -> Tensor:
    """Image coordinates of every pixel centre, [height, width, 2] as (x, y)."""
    y = torch.linspace(-1.0, 1.0, height, device=like.device, dtype=like.dtype)
    x = torch.linspace(-1.0, 1.0, width, device=like.device, dtype=like.dtype)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    return torch.stack((xx, yy), dim=-1)


def soft_argmax(logits: Tensor) -> tuple[Tensor, Tensor]:
    """logits [N, h, w] -> expected image coordinates [N, 2] and softmax weights [N, h, w]."""
    count, height, width = logits.shape
    weights = torch.softmax(logits.flatten(1), dim=-1)
    grid = pixel_grid(height, width, logits).reshape(-1, 2)
    return weights @ grid, weights.reshape(count, height, width)


def gaussian_window(centres: Tensor, height: int, width: int, sigma_cells: float) -> Tensor:
    """Normalised Gaussian weights [N, h, w] around centres [N, 2] (image coordinates)."""
    grid = pixel_grid(height, width, centres)
    # One cell is 2 / (size - 1) in image coordinates.
    scale = torch.tensor(
        [2.0 / max(width - 1, 1), 2.0 / max(height - 1, 1)], device=centres.device
    ) * sigma_cells
    offsets = (grid[None] - centres[:, None, None, :]) / scale
    weights = torch.exp(-0.5 * offsets.square().sum(-1))
    return weights / weights.sum(dim=(-2, -1), keepdim=True)


class ObjectGlimpse(nn.Module):
    """Locate the object on the feature maps and encode a G x G px crop around it."""

    def __init__(
        self,
        feature_channels: int,
        keypoints: int,
        keypoint_dim: int,
        descriptor_dim: int,
        glimpse_px: int,
    ) -> None:
        super().__init__()
        self.glimpse_px = glimpse_px
        self.locator = nn.Conv2d(feature_channels, 1, 1)
        # Three stride-2 blocks: a 96 px crop becomes a 12 x 12 map of 8 px cells.
        self.encoder = nn.Sequential(
            ConvBlock(5, 32, "channel"),
            ConvBlock(32, 64, "channel"),
            ConvBlock(64, feature_channels, "channel"),
        )
        self.keypoints = SpatialKeypointEncoder(
            feature_channels, keypoints, keypoint_dim, descriptor_dim
        )

    def locate(self, maps: Tensor) -> tuple[Tensor, Tensor]:
        """maps [B, T, C, h, w] -> centres [B, T, 2] and locator weights [B, T, h, w]."""
        batch, time = maps.shape[:2]
        logits = self.locator(maps.flatten(0, 1).float()).squeeze(1)
        centres, weights = soft_argmax(logits)
        return centres.reshape(batch, time, 2), weights.reshape(batch, time, *weights.shape[1:])

    def crop(self, frames: Tensor, centres: Tensor) -> tuple[Tensor, Tensor]:
        """frames [N, 3, H, W], centres [N, 2] -> crops [N, 3, G, G] and their grid [N, G, G, 2].

        No gradient reaches the crop placement: bilinear sampling has no deterministic CUDA
        backward, and the locator has its own target.
        """
        height, width = frames.shape[-2:]
        size = self.glimpse_px
        steps = torch.arange(size, device=frames.device, dtype=torch.float32) - (size - 1) / 2
        offsets_x, offsets_y = steps * (2.0 / (width - 1)), steps * (2.0 / (height - 1))
        grid = torch.stack(torch.meshgrid(offsets_y, offsets_x, indexing="ij")[::-1], dim=-1)
        grid = grid[None] + centres.detach()[:, None, None, :]
        crops = F.grid_sample(
            frames.float(), grid, mode="bilinear", padding_mode="zeros", align_corners=True
        )
        return crops, grid

    def forward(self, frames: Tensor, maps: Tensor) -> Glimpse:
        """frames [B, T, 3, H, W] normalised RGB, maps [B, T, C, h, w] from the frame encoder."""
        batch, time, _, height, width = frames.shape
        centres, locator_weights = self.locate(maps)
        crops, grid = self.crop(frames.flatten(0, 1), centres.flatten(0, 1))
        # The crop's image coordinates tell the encoder where in the image it looks (bearing).
        crop_input = torch.cat((crops, grid.permute(0, 3, 1, 2)), dim=1)
        crop_maps = self.encoder(crop_input)
        crop_maps = crop_maps.reshape(batch, time, *crop_maps.shape[1:])
        # The crop's map spans (G - 1) pixel steps, i.e. +-(G - 1) / (W - 1) in image coordinates.
        extent = (self.glimpse_px - 1) / (width - 1)
        keypoints = self.keypoints(crop_maps, origin=centres.detach(), extent=extent)
        return Glimpse(
            centres=centres,
            locator_weights=locator_weights,
            crops=crops.reshape(batch, time, *crops.shape[1:]),
            keypoints=keypoints,
        )

    @staticmethod
    def interval_windows(centres: Tensor, height: int, width: int) -> Tensor:
        """Pooling weights per interval [B, I, h, w]: mean of both frames' windows (detached)."""
        batch, time = centres.shape[:2]
        windows = gaussian_window(
            centres.detach().flatten(0, 1), height, width, WINDOW_SIGMA_CELLS
        ).reshape(batch, time, height, width)
        return 0.5 * (windows[:, :-1] + windows[:, 1:])
