# Free-flight observer for the contact datasets

Status: **record; trained and evaluated 1 December 2026.** Branch `free-flight-observer`. Outcome
at the end. Its walls-as-planes and derived-gap read-out carries over to contact (roadmap step 5);
its shape code is replaced by body points (`docs/observer_architecture.md`).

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

## Outcome

Median errors at the last context frame (`evaluations/training_shapes_test`, 325 windows;
`evaluations/held_out_box`, 568 windows):

| quantity | limit | training shapes | held-out box |
|---|---|---|---|
| object position | 10 mm | 17.9 mm (miss) | 61.2 mm |
| object orientation | 3 deg | 3.89 deg (miss) | 15.5 deg |
| surface normal | 2 deg | 0.09 deg | |
| surface offset | 10 mm | 4.0 mm | |
| gap | 10 mm | 8.6 mm | 20.5 mm |
| extent | 5 mm | below 1 mm | 10.3 mm |

By shape (position, orientation): sphere 13.6 mm, 3.8 deg; tetrahedron 17.3 mm, 3.4 deg; cube
19.1 mm, 3.5 deg; pyramid 23.6 mm, 7.2 deg.

Diagnosis:
- **Depth.** Position errors are mostly along the viewing ray. The following cameras kept the
  object at 0.72-1.0 m, so the predicted depth follows the truth with slope 0.82 (box: 0.40, with
  a bias of -43 mm). Sideways, the locator is accurate to 1.1 px, but converting pixels to metres
  through a network costs 3-6 px.
- **Gravity and roll.** Cameras never rolled, so gravity's x component and the linear
  acceleration's x component are always zero in the anchor frame and were never learned.
- **Spin acceleration.** Zero for sphere, cube and tetrahedron; for the pyramid a median of
  45 rad/s^2. Over the 10 context frames precession changes spin by about 4 rad/s, below the
  spin error of about 8 rad/s, so it cannot be measured from the frames (R^2 0.29-0.53).
- **Labels.** Extent, inertia and the projected centre of mass were supervised with their true
  values, which an unseen shape does not have; this does not meet roadmap principle 10.

Next: the body-latent discussion and a dedicated free-flight dataset (roadmap, section 6 and
step 3). This observer is the baseline to beat.
