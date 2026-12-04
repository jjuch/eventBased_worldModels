# Recursive observer (R1) on free-flight shape datasets

> **Archived 4 December 2026.** R1 was built (`models/recursive_observer.py`, `models/belief.py`)
> and trained on data version 1, where no observer learned orientation; it was stopped after 13
> epochs and never evaluated. Its loop and pass limits carry over into
> `docs/observer_architecture.md`. Kept for history; not current.

Status: **decided 1 December 2026; data rendering, training queued.** Branch `recursive-observer`.

## Purpose

Test whether observing **recursively** helps: a belief over the object's SE(3) state that is
predicted with the exact SE(3) step and corrected frame by frame, with a learned recurrent latent
that decides how the frames are read. The comparison is against the batch observer (all context
frames at once) on the same data. This is step R1. Step R2 replaces the shape code by learned
body-frame points with appearance descriptors (roadmap, section 6).

## Data

Five datasets `free_<shape>` in `local_experiments/rollout_a`, created from the contact datasets'
configs (`queue/free_flight_configs.py`):

- Drake, no contact: 0.5 s of free flight (51 frames, 100 fps), random orientation, spin up to
  69 rad/s about random axes (per axis +-40 rad/s; below a cube's aliasing limit of 78 rad/s),
  thrown upward. Non-symmetric bodies precess and tumble.
- Shapes as before: sphere, cube, pyramid, tetrahedron (600 trajectories each, training) and the
  box (300, held out).
- Cameras independent of the object: a base camera 0.5-1.5 m from the centre of the object's
  path, azimuth 220-320 deg, elevation 0-40 deg, a constant roll of +-30 deg; static 20 %,
  drift 40 %, tracking 40 %.
- Randomised rooms and lights. No markers: polyhedra get a random colour and noise texture per
  trajectory (plain in 30 %), the sphere one fixed two-tone pattern that breaks its symmetry.
  The object's colour keeps an RGB distance of at least 0.3 from every wall colour.
- A first render was stopped: with the default key light and AgX colour management, the objects
  washed out to near white and blended with light walls. The key light was weakened (500 W
  instead of 1400 W) and the colour rule added (pilot: object-surroundings RGB distance median
  0.35, below 0.10 in at most 6 % of frames).

Windows: 20 context + 10 future frames, two per trajectory, contact-free check as before.

## Models (equal except the object estimator)

The moving-camera observer with the object-centred read-out and per-pixel normalisation, a
128 px glimpse (a cube at 0.45 m spans about 130 px), the 16-dimensional shape code (extent and
inertia, supervised by the true geometry as in the free-flight observer) and no surface slots.

- **Batch:** pose per frame from its crop; twists and accelerations from the feature-rate encoder
  mixed over all intervals.
- **Recursive** (`models/recursive_observer.py`, `models/belief.py`): per frame a twist update,
  the SE(3) prediction, a crop where the predicted object projects (the locator places the first
  four), a pose update, and a GRU update of a 256-dimensional latent that sets the measurements,
  their noise and the process noise. Forward and backward passes; reported frame states combine
  them; the last frame uses the forward filter only. Extra losses: the raw measurements with
  their variances, and the likelihood of the true state under the belief (calibration).

Not in R1: body-frame points, Euler's equations inside the filter, uncertainty of the camera
pose, motion features pooled at the predicted position (they use the locator), early stopping.

Training: seed 0, 40 epochs, batch 4, same optimiser and loss weights; both runs side by side on
the shared GPU. Smoke test (pilot datasets, 2 epochs): pipeline runs end to end, no result.

## Pass limits (fixed before training)

Medians at the last context frame, test split of the training shapes:

| criterion | limit |
|---|---|
| accuracy against the batch observer | recursive <= batch for position, orientation and spin |
| absolute | position <= 10 mm, orientation <= 3 deg (both observers) |
| calibration of the forward belief | 1-sigma coverage 55-80 % (Gaussian: 68 %), 2-sigma 90-98 % (95 %) |
| evidence accumulates | forward-filter position and spin errors at frame 20 below those at frame 5 |
| forward-backward agreement | median consistency per degree of freedom within a factor 2 of 1 |

The held-out box is reported without limits.

## Evaluation

`queue/recursive_observer_comparison.sh`: `evaluate-kinematic` on the test split
(`evaluations/training_shapes_test`) and on the box (`evaluations/held_out_box`) for
`runs/free_shapes_batch` and `runs/free_shapes_recursive`. `metrics.json` holds `by_shape`
(position, orientation, spin) and, for the recursive observer, `belief` (coverage, errors and
sigmas by frame, consistency). The attention figures show the locator's crop, not the crop the
recursive observer reads at the last frame.
