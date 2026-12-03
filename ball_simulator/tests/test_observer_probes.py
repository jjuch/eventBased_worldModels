"""Probes of what an observer reads, on synthetic labels and maps with known answers; the loss
groups used to monitor gradient shares add up to the training loss."""

from __future__ import annotations

from types import SimpleNamespace

import torch
from test_recursive_observer import _observer
from test_targets_and_losses import FUTURE, _batch

from ball_world_model.evaluation.probes import (
    _background_swapped,
    _object_removed,
    crop_outside,
    face_similarity,
    layout_enrichment,
    locator_mass,
    saliency_enrichment,
)
from ball_world_model.models.observer import SE3ObserverConfig
from ball_world_model.models.recursive_observer import build_observer
from ball_world_model.training.losses import LossSettings, loss_groups, observer_losses
from ball_world_model.training.targets import anchor_window_targets

H = W = 64


def _square_labels(top: int, left: int, size: int, frames: int = 2, face: int = 1) -> torch.Tensor:
    labels = torch.zeros(1, frames, H, W, dtype=torch.long)
    labels[:, :, top:top + size, left:left + size] = face
    return labels


def test_locator_mass_counts_softmax_on_object_cells():
    labels = _square_labels(16, 16, 16)                     # exactly cell (1, 1) of the 4 x 4 grid
    weights = torch.zeros(1, 2, 4, 4)
    weights[..., 1, 1] = 0.7
    weights[..., 3, 3] = 0.3
    mass = locator_mass(SimpleNamespace(object_locator_weights=weights), labels)
    torch.testing.assert_close(mass, torch.full((1, 2), 0.7))


def test_crop_outside_measures_the_object_beyond_the_crop():
    labels = _square_labels(0, 0, 16)                      # object in the top-left corner
    centre = torch.tensor([[[-1.0, -1.0], [1.0, 1.0]]])   # frame 0 on it, frame 1 far away
    outside = crop_outside(SimpleNamespace(crop_centres=centre), labels, glimpse_px=48)
    assert outside[0, 0] < 0.01 and outside[0, 1] > 0.99


def test_object_removal_and_background_swap_change_the_intended_pixels():
    labels = torch.cat((_square_labels(20, 20, 8), _square_labels(30, 30, 8)), dim=0)
    rgb = torch.stack((torch.zeros(2, 3, H, W), torch.ones(2, 3, H, W)))
    rgb[0, :, :, 20:28, 20:28] = 5.0                      # object of window 0 differs from its room
    removed = _object_removed(rgb, labels)
    assert torch.allclose(removed[0, :, :, 20:28, 20:28], torch.zeros(1))
    rgb[1, :, :, 30:38, 30:38] = 7.0                      # window 1 has its own object too
    swapped = _background_swapped(rgb, labels)
    assert torch.allclose(swapped[0, :, :, 20:28, 20:28], torch.full((1,), 5.0))   # object kept
    assert torch.allclose(swapped[0, :, :, 0, 0], torch.ones(1))   # background of window 1
    # window 1's object does not appear in window 0's image: it is filled with its surroundings
    assert torch.allclose(swapped[0, :, :, 30:38, 30:38], torch.ones(1))


def test_saliency_enrichment_is_one_without_preference_and_large_on_the_object():
    labels = _square_labels(16, 16, 16)[:, 0]
    uniform = torch.ones(1, H, W)
    torch.testing.assert_close(saliency_enrichment(uniform, labels)["object"], torch.ones(1))
    focused = torch.zeros(1, H, W)
    focused[:, 16:32, 16:32] = 1.0
    assert saliency_enrichment(focused, labels)["object"] > 10.0


def test_face_similarity_separates_stable_faces_from_other_faces():
    labels = torch.zeros(1, 3, H, W, dtype=torch.long)
    labels[:, :, 16:32, 16:32] = 1
    labels[:, :, 16:32, 32:48] = 2
    maps = torch.zeros(1, 3, 2, H // 8, W // 8)
    maps[:, :, 0, 2:4, 2:4] = 1.0                          # face 1 lights channel 0
    maps[:, :, 1, 2:4, 4:6] = 1.0                          # face 2 lights channel 1
    result = face_similarity(maps, labels)
    assert min(result["same"]) > 0.99 and max(result["different"]) < 0.01


def test_layout_enrichment_finds_channels_on_the_object():
    labels = _square_labels(24, 24, 16, frames=1)
    centres = torch.zeros(1, 1, 2)                         # crop centred on the image
    layout = torch.zeros(1, 1, 2, 4, 4)
    layout[:, :, 0, 1:3, 1:3] = 1.0                        # channel 0 on the object's cells
    layout[:, :, 1] = 1.0                                  # channel 1 everywhere
    enrichment = layout_enrichment(SimpleNamespace(centres=centres, layout=layout), labels)
    assert enrichment[0, 0] > 3.0
    torch.testing.assert_close(enrichment[0, 1], torch.tensor(1.0))


def test_loss_groups_add_up_to_the_training_loss():
    model = build_observer(SE3ObserverConfig(**{**_observer().config.__dict__,
                                                "object_estimator": "batch"})).train()
    batch = _batch()
    batch["focal_length_px"] = torch.full((2,), 60.0, dtype=torch.float64)
    batch["context_rgb"] = torch.randn(2, batch["context_time"].shape[1], 3, H, H)
    prediction = model(batch["context_rgb"], batch["context_time"].float(),
                       batch["focal_length_px"])
    settings = LossSettings(rollout_steps=FUTURE, kinematic=0.1)
    total, components = observer_losses(
        prediction, anchor_window_targets(batch, FUTURE), model.scales(), settings)
    groups = loss_groups(components, settings)
    assert {"object_position", "object_orientation", "locator", "camera"} <= set(groups)
    torch.testing.assert_close(sum(groups.values()), total, rtol=1e-5, atol=1e-5)
