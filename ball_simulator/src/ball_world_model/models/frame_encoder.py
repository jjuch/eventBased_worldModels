"""Coordinate-aware image encoder retained from the successful observer idea."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor, nn

# "group": GroupNorm, statistics over the whole image, so distant background shifts the features
#          at the object. "channel": LayerNorm over the channels of each pixel; a feature depends
#          only on its receptive field.
Normalisation = Literal["group", "channel"]


class ChannelNorm(nn.Module):
    """LayerNorm over the channels at every pixel: [N, C, H, W] -> [N, C, H, W]."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, value: Tensor) -> Tensor:
        return self.norm(value.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


def normalisation_layer(kind: Normalisation, channels: int, groups: int) -> nn.Module:
    if kind == "group":
        return nn.GroupNorm(groups, channels)
    if kind == "channel":
        return ChannelNorm(channels)
    raise ValueError(f"Unknown normalisation {kind!r}.")


class ConvBlock(nn.Module):
    def __init__(
        self, input_channels: int, output_channels: int, normalisation: Normalisation = "group"
    ) -> None:
        super().__init__()
        groups = min(8, output_channels)
        self.net = nn.Sequential(
            nn.Conv2d(input_channels, output_channels, 3, stride=2, padding=1, bias=False),
            normalisation_layer(normalisation, output_channels, groups),
            nn.SiLU(),
            nn.Conv2d(output_channels, output_channels, 3, padding=1, bias=False),
            normalisation_layer(normalisation, output_channels, groups),
            nn.SiLU(),
        )

    def forward(self, value: Tensor) -> Tensor:
        return self.net(value)


class CoordinateAwareFrameEncoder(nn.Module):
    """RGB + image coordinates [B, T, 3, H, W] -> feature maps [B, T, C, H/16, W/16]."""

    def __init__(self, feature_channels: int = 128, normalisation: Normalisation = "group") -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            ConvBlock(5, 32, normalisation),
            ConvBlock(32, 64, normalisation),
            ConvBlock(64, feature_channels, normalisation),
            ConvBlock(feature_channels, feature_channels, normalisation),
        )

        self.feature_channels = feature_channels

    @staticmethod
    def _coordinates(batch: int, height: int, width: int, reference: Tensor) -> Tensor:
        y = torch.linspace(-1.0, 1.0, height, device=reference.device, dtype=reference.dtype)
        x = torch.linspace(-1.0, 1.0, width, device=reference.device, dtype=reference.dtype)
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        return torch.stack((xx, yy), dim=0).unsqueeze(0).expand(batch, -1, -1, -1)

    def forward(self, frames: Tensor) -> Tensor:
        batch, time, channels, height, width = frames.shape
        flat = frames.reshape(batch * time, channels, height, width)
        flat = torch.cat((flat, self._coordinates(len(flat), height, width, flat)), dim=1)
        maps = self.backbone(flat)
        return maps.reshape(batch, time, *maps.shape[1:])


@dataclass(frozen=True)
class SpatialFeatures:
    coordinates: Tensor       # [B, T, K, 2]
    descriptors: Tensor       # [B, T, K, D]
    confidence: Tensor        # [B, T, K]
    attention_maps: Tensor    # [B, T, K, H, W]
    frame_descriptor: Tensor  # [B, T, E]

class SpatialKeypointEncoder(nn.Module):
    """Soft keypoints retain the object and marker positions that global pooling loses.

    The read-out always runs in float32: keypoint coordinates are soft-argmax expectations whose frame-to-frame changes are smaller than bfloat16 resolution.
    """
    def __init__(self, feature_channels: int, keypoints: int = 8, keypoint_dim: int = 32, descriptor_dim: int = 256) -> None:
        super().__init__()
        self.keypoints = keypoints
        self.attention = nn.Conv2d(feature_channels, keypoints, 1)
        self.descriptor_map = nn.Conv2d(feature_channels, keypoint_dim, 1)
        self.project = nn.Sequential(
            nn.Linear(keypoints * (2 + keypoint_dim + 1), descriptor_dim),
            nn.LayerNorm(descriptor_dim), 
            nn.SiLU(),
            nn.Linear(descriptor_dim, descriptor_dim), 
            nn.LayerNorm(descriptor_dim), 
            nn.SiLU(),
        )

    def forward(
        self, maps: Tensor, origin: Tensor | None = None, extent: float = 1.0
    ) -> SpatialFeatures:
        """maps [B, T, C, h, w]. Keypoint coordinates are ``origin + extent * u`` with u in the
        map's own [-1, 1] coordinates; origin [B, T, 2] places a crop's map in the full image."""
        with torch.autocast(device_type=maps.device.type, enabled=False):
            return self._read_out(maps.float(), origin, extent)

    def _read_out(self, maps: Tensor, origin: Tensor | None, extent: float) -> SpatialFeatures:
        batch, time, channels, height, width = maps.shape
        flat = maps.flatten(0, 1)
        logits = self.attention(flat).flatten(-2)
        weights = torch.softmax(logits, dim=-1)

        y = torch.linspace(-1, 1, height, device=maps.device, dtype=maps.dtype)
        x = torch.linspace(-1, 1, width, device=maps.device, dtype=maps.dtype)
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        grid = torch.stack((xx, yy), dim=-1).reshape(-1, 2)

        coordinates = torch.einsum("bkn,nc->bkc", weights, grid)
        if origin is not None:
            coordinates = origin.float().reshape(-1, 1, 2) + extent * coordinates
        descriptor_map = self.descriptor_map(flat).flatten(-2)
        descriptors = torch.einsum("bkn,bdn->bkd", weights, descriptor_map)
        confidence = weights.amax(dim=-1)

        packed = torch.cat((coordinates, descriptors, confidence.unsqueeze(-1)), dim=-1).flatten(1)
        frame_descriptor = self.project(packed)
        
        return SpatialFeatures(
            coordinates.reshape(batch, time, self.keypoints, 2),
            descriptors.reshape(batch, time, self.keypoints, -1),
            confidence.reshape(batch, time, self.keypoints),
            weights.reshape(batch, time, self.keypoints, height, width),
            frame_descriptor.reshape(batch, time, -1),
        )
