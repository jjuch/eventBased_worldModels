"""Per-frame labels of the object from geometry: which pixels it covers and which face is seen.

EEVEE has no object-index pass, and nothing occludes the object in the empty rendered room, so a
pixel belongs to the object exactly when its ray hits the body at its true pose, and the face the
ray enters first is the visible face. Only numpy is used: the Blender script loads this file by
path (Blender's Python has no scipy) and the evaluation code imports it.

Label images are uint8 [H, W]: 0 background; a sphere is 1; a convex polyhedron labels face i
with i + 1 (faces as in the body description, so the label identifies the same face in every
frame of a trajectory).
"""

from __future__ import annotations

import numpy as np

# Pixels added around the object's projected bounding disc, for the ray tests.
WINDOW_MARGIN_PX = 3


def rotation_from_quaternion_xyzw(quaternion: np.ndarray) -> np.ndarray:
    """Rotation matrices [..., 3, 3] of unit quaternions [..., 4] (x, y, z, w)."""
    x, y, z, w = np.moveaxis(np.asarray(quaternion, dtype=float), -1, 0)
    return np.stack((
        1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
    ), axis=-1).reshape(*np.shape(w), 3, 3)


def face_planes(vertices: np.ndarray, faces) -> tuple[np.ndarray, np.ndarray]:
    """Outward unit normals [F, 3] and offsets [F] (n . x <= offset inside), body frame; faces
    are listed counter-clockwise seen from outside, as the shape builder orients them."""
    normals, offsets = [], []
    for face in faces:
        a, b, c = (np.asarray(vertices[index], dtype=float) for index in face[:3])
        normal = np.cross(b - a, c - a)
        normal /= np.linalg.norm(normal)
        normals.append(normal)
        offsets.append(normal @ a)
    return np.array(normals), np.array(offsets)


def frame_labels(
    body: dict,
    rotation: np.ndarray,
    position: np.ndarray,
    focal_px: float,
    size: tuple[int, int],
) -> np.ndarray:
    """Labels [H, W] of one frame. body: the render job's body description (sphere_radius, or
    vertices and faces); rotation [3, 3] body to camera and position [3] m of the body in the
    camera frame (OpenCV axes); focal_px the pinhole focal length, principal point at the centre;
    size (height, width)."""
    height, width = size
    labels = np.zeros((height, width), dtype=np.uint8)
    if position[2] <= 0.0:
        return labels
    radius = float(body["bounding_radius"])
    centre = np.array([width / 2, height / 2]) + focal_px * position[:2] / position[2]
    half = focal_px * radius / position[2] + WINDOW_MARGIN_PX
    x0, x1 = int(max(np.floor(centre[0] - half), 0)), int(min(np.ceil(centre[0] + half), width))
    y0, y1 = int(max(np.floor(centre[1] - half), 0)), int(min(np.ceil(centre[1] + half), height))
    if x1 <= x0 or y1 <= y0:
        return labels
    columns, rows = np.meshgrid(np.arange(x0, x1) + 0.5, np.arange(y0, y1) + 0.5)
    rays = np.stack(((columns - width / 2) / focal_px, (rows - height / 2) / focal_px,
                     np.ones_like(rows)), axis=-1)
    if body["sphere_radius"] is not None:
        unit = rays / np.linalg.norm(rays, axis=-1, keepdims=True)
        closest = unit @ position
        labels[y0:y1, x0:x1] = ((position @ position - closest**2) <= radius**2).astype(np.uint8)
        return labels
    normals, offsets = face_planes(np.asarray(body["vertices"]), body["faces"])
    normals_camera = normals @ rotation.T
    offsets_camera = offsets + normals_camera @ position
    along = rays @ normals_camera.T                         # [h, w, F]
    with np.errstate(divide="ignore", invalid="ignore"):
        distance = offsets_camera / along
    entering = np.where(along < 0, distance, -np.inf)
    leaving = np.where(along > 0, distance, np.inf)
    parallel_outside = ((along == 0) & (offsets_camera < 0)).any(-1)
    entry, exit_ = entering.max(-1), leaving.min(-1)
    hit = (entry <= exit_) & (exit_ > 0) & ~parallel_outside
    labels[y0:y1, x0:x1] = np.where(hit, entering.argmax(-1) + 1, 0).astype(np.uint8)
    return labels


def trajectory_labels(
    body: dict,
    states: dict[str, np.ndarray],
    focal_px: float,
    size: tuple[int, int],
) -> np.ndarray:
    """Labels [T, H, W] of a trajectory from its object and camera states (world frame; camera
    in OpenCV axes): position, quaternion_xyzw, camera_position, camera_quaternion_xyzw."""
    camera = rotation_from_quaternion_xyzw(states["camera_quaternion_xyzw"])
    body_rotation = rotation_from_quaternion_xyzw(states["quaternion_xyzw"])
    labels = []
    for k in range(len(states["position"])):
        position = camera[k].T @ (states["position"][k] - states["camera_position"][k])
        labels.append(frame_labels(body, camera[k].T @ body_rotation[k], position, focal_px, size))
    return np.stack(labels)
