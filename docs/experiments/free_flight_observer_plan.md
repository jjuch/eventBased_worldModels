# Free-flight observer for the contact datasets

Status: **decided 1 December 2026; full training started.** Branch `free-flight-observer`.

## Purpose

An observer that estimates, from images of a moving camera, everything a collision model needs
before an impact: the body's pose and motion, the scene's surfaces, the body's shape, and the gap
between body and surfaces. The collision model is the next step and is not part of this plan.

## Decisions

- **Walls:** the observer estimates each surface as a plane (normal, offset) in the anchor frame.
  The gap to the body is derived, not predicted: `gap = n . p - offset - h(R^T (-n))`. A gap
  measured at one instant would not predict when contact happens, because it changes as the body
  moves and rotates; the plane is static and the body pose is already estimated.
- **Shape:** a continuous latent from the object descriptors of all context frames, decoded into
  the extent `h` along a body-frame direction (support function) and the inertia per unit mass.
  No mesh is an input; the true geometry is used only as a training target. The inertia drives
  torque-free rigid-body (Euler) equations in the free-flight forecast, so non-symmetric bodies
  precess. A category label would not describe an unseen shape; the support function does.
- **Material:** not estimated: friction, restitution and stiffness have no effect in free flight.
  The collision model can infer them from observed impacts.

## Data

U-box contact datasets in `local_experiments/rollout_a` (Drake, 1 m wide box, spin up to 60 rad/s,
following cameras, 384 px). Only **contact-free windows** (10 context + 5 future frames) are used:
in free flight the velocity changes by `g dt` alone, so any other change marks a contact.

| set | shapes | trajectories / windows |
|---|---|---|
| training | sphere, cube, pyramid, tetrahedron | 1169 / 2315 (train), 159 / 316 (validation), 163 / 325 (test) |
| held out | box (not inertially symmetric, never trained) | 568 windows, all splits |

Combined manifests and configs: `runs/free_flight_observer/configs/`.

## Model and training

The moving-camera observer with the object-centred read-out and per-pixel normalisation, plus
3 surface slots (left wall, right wall, floor) and a 16-dimensional shape latent. Trained from
scratch, 75 epochs, seed 0, same optimiser and losses as the earlier moving-camera runs, with
surface (weight 1, normal scale 2 deg) and shape (weight 1) losses, each divided by its
training-set std. About 2.7 h on the RTX 5090.

## Pass limits (fixed before training)

Median errors at the last context frame on the test split of the training shapes:

| quantity | limit |
|---|---|
| object position (relative to the camera) | 10 mm |
| object orientation | 3 deg |
| surface offset | 10 mm |
| surface normal | 2 deg |
| gap | 10 mm |
| extent (support function, mean over 64 directions) | 5 mm |

On the held-out box the extent and inertia errors are reported without a limit.

## Smoke test (3 epochs, before the inertia scale fix)

Pipeline only, not a result: training and per-shape evaluation run end to end. A fix followed:
the inertia per unit mass (about 1e-3 m^2) had its loss scale floored at 1e-3; it now has its own
floor (1e-6).

## Evaluation

`ball_world_model evaluate-kinematic` with the training config (test split) and with
`evaluation_box.yaml` (held-out box, `--split all`). `metrics.json` holds `scene` and `by_shape`
sections: position, orientation, surface normal and offset, gap (all and within 0.1 m), extent,
inertia, and free-flight forecast errors after 5 frames.
