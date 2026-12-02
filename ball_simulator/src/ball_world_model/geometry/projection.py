"""Pinhole projection of the rendered camera (calibrated, principal point at the image centre)."""

from __future__ import annotations

from torch import Tensor


def image_coordinates(
    points_camera: Tensor, focal_length_px: Tensor, height: int, width: int
) -> Tensor:
    """Pinhole projection of points [B, N, 3] (m, OpenCV camera axes) -> [B, N, 2] (x, y).

    The convention of the frame encoder: x right, y down, the centres of the first and last pixel
    at -1 and +1. The renderer's principal point is the image centre, and pixel i covers
    [i, i + 1) in continuous pixel coordinates (rendering/camera_axes.CameraIntrinsics).
    """
    size = points_camera.new_tensor([width, height])
    pixels = size / 2 + focal_length_px[:, None, None] * points_camera[..., :2] / points_camera[
        ..., 2:3
    ]
    return -1.0 + 2.0 * (pixels - 0.5) / (size - 1)
