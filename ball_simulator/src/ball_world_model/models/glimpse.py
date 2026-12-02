"""Object-centred read-out: locate the object, then read the shared features only around it.

    stride-16 maps F[k] [B, T, C, h, w] -> locator -> centre c[k] in image coordinates [-1, 1]
    stride-8 maps E[k] [B, T, C, 2h, 2w] (block 3 of the shared frame encoder)
        -> S x S cells (S = G / 8, G px) around the cell nearest to c[k] (c detached)
        -> layout descriptor (1x1 conv, flattened S x S layout, MLP) with c[k] and its offset
           from the crop centre -> object pose head

With per-pixel normalisation in the frame encoder a feature depends only on its receptive field,
so for a fixed centre c[k] only pixels in the receptive field of the cropped cells reach the object
pose: background far from the object cannot shift it through the crop's features.

This is not full background invariance. The locator looks at the whole image, and c[k] places the
crop, is an input of the pose head and places the motion window. The object motion encoder uses
GroupNorm, whose statistics cover the whole map although only the window is pooled. The crop also
contains the background next to the object. Insensitivity to the background therefore has to be
learned from the training data and measured (compare-backgrounds).

Why shared features and not a separate crop encoder: a separate glimpse CNN, trained only by the
pose loss, stayed at chance orientation (127 degrees after 22 epochs), with soft keypoints inside
the crop or with a layout read-out. Reading the shared encoder lets the pose loss train the whole
backbone together with the motion, camera and gravity losses, as in the whole-image observer;
with it the orientation error fell to 12 degrees after 8 epochs.

The locator is trained only by its own target, a heatmap around the projected object origin
(loss.locator); c[k] is detached wherever else it is used. Without the target the locator does not
find the ball; with c[k] attached, the pose loss uses it as a free bias and drags the crop away.

Image coordinates follow the frame encoder: x right, y down, the centres of the first and last
pixel (or cell) at -1 and +1.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

# Width of the Gaussian window around the object centre that pools the object motion features,
# in feature cells (16 px): about the ball's image radius plus its motion over one interval.
WINDOW_SIGMA_CELLS = 1.5
# Channels of the crop layout: the crop of the shared maps is reduced to this many.
LAYOUT_CHANNELS = 16
# Pixels per cell of the shared maps the crop is taken from (block 3 of the frame encoder).
CROP_STRIDE = 8


@dataclass(frozen=True)
class Glimpse:
    """The object read-out of every frame.

    centres          located object centre, image coordinates, [B, T, 2]
    locator_weights  softmax of the locator over the stride-16 map, [B, T, h, w]
    crop_centres     image coordinates of the crop's centre (on the cell grid), [B, T, 2]
    layout           the reduced crop that the descriptor flattens, [B, T, L, S, S]
    descriptor       object descriptor for the pose head, [B, T, D]
    """

    centres: Tensor
    locator_weights: Tensor
    crop_centres: Tensor
    layout: Tensor
    descriptor: Tensor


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


def crop_cells(maps: Tensor, centres: Tensor, size: int) -> tuple[Tensor, Tensor]:
    """size x size cells of maps [N, C, h, w] around the cell nearest to centres [N, 2].

    Returns the crops [N, C, size, size] (zero outside the map) and the image coordinates of the
    crop centres [N, 2]. Integer indexing keeps the backward pass deterministic and lets the
    pose loss train the shared maps; the crop placement itself gets no gradient.
    """
    count, _, height, width = maps.shape
    size_xy = centres.new_tensor([width, height])
    # Nearest cell to the centre (cell centres at -1 + 2 j / (n - 1)).
    nearest = torch.round((centres.detach() + 1.0) / 2.0 * (size_xy - 1)).long()
    start = nearest - size // 2
    padded = F.pad(maps, (size, size, size, size))
    steps = torch.arange(size, device=maps.device)
    rows = (start[:, 1, None] + steps[None] + size)[:, :, None]  # [N, size, 1]
    columns = (start[:, 0, None] + steps[None] + size)[:, None, :]  # [N, 1, size]
    batch_index = torch.arange(count, device=maps.device)[:, None, None]
    crops = padded.permute(0, 2, 3, 1)[batch_index, rows, columns].permute(0, 3, 1, 2)
    # The centre of an even crop lies half a cell past the nearest cell.
    centre_cells = start.float() + (size - 1) / 2.0
    crop_centres = -1.0 + 2.0 * centre_cells / (size_xy - 1)
    return crops, crop_centres


class CropLayoutDescriptor(nn.Module):
    """Crop [N, C, S, S] and location [N, 4] -> layout [N, L, S, S] and descriptor [N, D].

    A 1 x 1 convolution to LAYOUT_CHANNELS, flattened over the S x S cells so the descriptor keeps
    where features sit inside the crop (marker positions), and a two-layer MLP. The location is
    the located centre and its offset from the crop centre (image coordinates).
    """

    def __init__(self, feature_channels: int, cells: int, descriptor_dim: int) -> None:
        super().__init__()
        self.reduce = nn.Conv2d(feature_channels, LAYOUT_CHANNELS, 1)
        self.project = nn.Sequential(
            nn.Linear(LAYOUT_CHANNELS * cells * cells + 4, descriptor_dim),
            nn.LayerNorm(descriptor_dim),
            nn.SiLU(),
            nn.Linear(descriptor_dim, descriptor_dim),
            nn.LayerNorm(descriptor_dim),
            nn.SiLU(),
        )

    def forward(self, crops: Tensor, location: Tensor) -> tuple[Tensor, Tensor]:
        layout = self.reduce(crops.float())
        return layout, self.project(torch.cat((layout.flatten(1), location.float()), dim=-1))


class ObjectGlimpse(nn.Module):
    """Locate the object on the stride-16 maps and read the stride-8 maps around it."""

    def __init__(self, feature_channels: int, descriptor_dim: int, glimpse_px: int) -> None:
        super().__init__()
        if glimpse_px % CROP_STRIDE:
            raise ValueError(f"glimpse_px must be a multiple of {CROP_STRIDE}.")
        self.glimpse_px = glimpse_px
        self.cells = glimpse_px // CROP_STRIDE
        self.locator = nn.Conv2d(feature_channels, 1, 1)
        self.descriptor = CropLayoutDescriptor(feature_channels, self.cells, descriptor_dim)

    def locate(self, maps: Tensor) -> tuple[Tensor, Tensor]:
        """maps [B, T, C, h, w] -> centres [B, T, 2] and locator weights [B, T, h, w]."""
        batch, time = maps.shape[:2]
        logits = self.locator(maps.flatten(0, 1).float()).squeeze(1)
        centres, weights = soft_argmax(logits)
        return centres.reshape(batch, time, 2), weights.reshape(batch, time, *weights.shape[1:])

    def forward(self, fine_maps: Tensor, maps: Tensor) -> Glimpse:
        """fine_maps [B, T, C, 2h, 2w] (stride 8), maps [B, T, C, h, w] (stride 16)."""
        batch, time = maps.shape[:2]
        centres, locator_weights = self.locate(maps)
        flat_centres = centres.detach().flatten(0, 1)
        layout, descriptor, crop_centres = self.describe_at(
            fine_maps.flatten(0, 1), flat_centres, flat_centres
        )
        return Glimpse(
            centres=centres,
            locator_weights=locator_weights,
            crop_centres=crop_centres.reshape(batch, time, 2),
            layout=layout.reshape(batch, time, *layout.shape[1:]),
            descriptor=descriptor.reshape(batch, time, -1),
        )

    def describe_at(
        self, fine_maps: Tensor, located: Tensor, crop_at: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Read the crop of fine_maps [N, C, 2h, 2w] centred near crop_at [N, 2]; located [N, 2]
        is the locator's centre, given to the descriptor with its offset from the crop centre
        (both image coordinates). Returns layout [N, L, S, S], descriptor [N, D] and the crop
        centres [N, 2]."""
        crops, crop_centres = crop_cells(fine_maps, crop_at.detach(), self.cells)
        location = torch.cat((located.detach(), located.detach() - crop_centres), dim=-1)
        layout, descriptor = self.descriptor(crops, location)
        return layout, descriptor, crop_centres

    @staticmethod
    def image_crops(frames: Tensor, centres: Tensor, size_px: int) -> Tensor:
        """size_px x size_px RGB crops of frames [N, 3, H, W] around centres [N, 2] (display)."""
        height, width = frames.shape[-2:]
        steps = torch.arange(size_px, device=frames.device, dtype=torch.float32)
        steps = steps - (size_px - 1) / 2
        offsets_x, offsets_y = steps * (2.0 / (width - 1)), steps * (2.0 / (height - 1))
        grid = torch.stack(torch.meshgrid(offsets_y, offsets_x, indexing="ij")[::-1], dim=-1)
        grid = grid[None] + centres.detach()[:, None, None, :]
        return F.grid_sample(
            frames.float(), grid, mode="bilinear", padding_mode="zeros", align_corners=True
        )

    @staticmethod
    def interval_windows(centres: Tensor, height: int, width: int) -> Tensor:
        """Pooling weights per interval [B, I, h, w]: mean of both frames' windows (detached)."""
        batch, time = centres.shape[:2]
        windows = gaussian_window(
            centres.detach().flatten(0, 1), height, width, WINDOW_SIGMA_CELLS
        ).reshape(batch, time, height, width)
        return 0.5 * (windows[:, :-1] + windows[:, 1:])
