# Geometry test with an unknown body, and a classical reference (steps 0 and 0b)

Status: **record, 4 December 2026** (outcome below). Branch `recursive-observer`. Design: `docs/observer_architecture.md`, section 5, steps 0 and 0b.

## Questions

- **Step 0.** The geometry test (`trajectory_fit_ceiling_plan.md`) gave the solver the body's true
  points and inertia. A new body's shape is not known. Does fitting one rigid trajectory still
  reach the ceiling when the body points and the inertia are unknowns of the fit too, and does
  the recursive form (short sub-windows, the belief as prior) still match the joint fit?
- **Step 0b.** What does a classical pipeline reach on the rendered frames: corners detected,
  followed across frames, split into scene and object by rigidity, and fitted by step 0's
  solver? Its accuracy sets the pass limits of the learned observer (rule below). It is a
  measuring stick, never a part of the observer.

## Step 0: method

Same 300 windows (`runs/v2_batch_probed/trajectory_fit_ceiling/windows.npz`; 60 per shape, box
held out), same simulated measurements (true points projected, 20 % dropped, Gaussian noise,
same seeds), true camera, gravity of known magnitude along the true direction, the batch
observer's estimate as first guess. Implementation: `evaluation/structure_fit.py`.

Unknowns: the 13 state numbers, 3 per body point (body frame, in units of the body's size) and 5
for the inertia (trace-normalised, J = I + S). Two directions are conventions and fixed in the
first fit: the body frame's orientation (the start's) and the points' size unit (their RMS
distance from the origin; set to the true points' value so that the scale reads as before,
which is a choice of unit, not information). The origin is the centre of mass: the only point
that moves on a parabola. A weak prior keeps the inertia near isotropic (std 0.5 on S; every
rigid body's principal moments obey the triangle inequality, which bounds S to [-1, 0.5]).
Points are started by back-projecting their first detection to the depth predicted for the
body's centre.

Scoring: the estimated points are aligned to the true ones by rotation (labelled Kabsch); the
orientation is then compared modulo symmetry, as before. The shape error is the RMS distance of
the aligned points (mm at the true size).

Conditions (training shapes and box; position, orientation, spin, scale, shape):

| condition | what it tests |
|---|---|
| `known/frames_20` | the geometry test's fit (points and inertia known), same windows |
| `points_inertia/frames_{5,10,15,20}`, σ = 1 px | joint fit with unknown points and inertia, against frames used |
| `points_inertia/frames_20`, σ = 0.5, 2, 4 px | noise |
| `points_from_truth/frames_20` | the same, points started at the truth: information against initialisation |
| `points_inertia/recursive_lag_5/sub_windows_4` | four 5-frame updates, each with the previous belief as prior |
| `points_inertia/recursive_lag_10/sub_windows_4` | four updates, each re-fitting the last 10 frames with the belief from before them as prior (fixed-lag smoother; same delay) |

## Step 0: reading, fixed before the full run

Disclosure: the solver was debugged on 20 windows (4 per shape) before this was written, and
those trial numbers were seen. They showed the joint fit near the ceiling and every recursive
form failing (scale drift; the sphere's orientation lost). The trial also led to two changes:
the weak inertia prior (without it, short fits made J indefinite) and dropping "points unknown,
inertia known" (not well posed: the fit's body frame is a convention, so the true inertia cannot
be placed in it except for isotropic bodies).

Medians on the training shapes, σ = 1 px:

1. **The ceiling holds for an unknown body** if `points_inertia/frames_20` reaches orientation
   ≤ 3° and spin ≤ 1 rad/s (the geometry test's limits).
2. **The recursion holds** if `points_inertia/recursive_lag_5` or `_lag_10` stays within a
   factor 2 of `points_inertia/frames_20` in orientation and spin.

Position is reported, not judged: with an unknown size it depends on the gravity ruler as
before.

## Step 0b: method

- Same windows, all 20 context frames, the rendered images (`free_<shape>` datasets).
- **Look:** a crop around the body's true projection, its image radius plus 6 px (as in the
  detector measurement). Step 1 also reads crops at the true pose, so the comparison is fair.
- **Detect:** the corner detector of `classical_features.py` (λ_min, Förstner sub-pixel).
- **Follow:** detections linked frame to frame in crop-centred coordinates: a track's next point
  is predicted at constant velocity; a candidate lies within 4 px of the prediction (15 px for
  a track's second point) and its 7 × 7 colour patch has normalised cross-correlation ≥ 0.7 with
  the track's last patch; one-to-one, best correlation first. Tracks of at least 3 frames are
  kept.
- **Split by rigidity:** each track is triangulated as a static point with the true cameras;
  reprojection RMS ≤ 1.5 px means the static scene (those points are the camera's, step 3), the
  rest are object candidates.
- **Fit:** step 0's joint fit over 20 frames with points and inertia unknown, from the batch
  first guess, with Cauchy weights (scale 2 px, re-estimated three times) so that tracks that do
  not move with the body lose their weight.
- **Score:** position, spin and scale as in step 0. Orientation: track points have no labels,
  so the points with weight ≥ 0.5 are aligned to the true vertices without labels (rotation
  search, trimmed nearest-vertex matching, then Kabsch on the matches) and compared modulo
  symmetry; not scored for the sphere (its true pattern points are not modelled).
- **Diagnostics for "how many frames tell object from background":** per track, on the body or
  not (majority of its points inside the true silhouette); precision and recall of the rigidity
  split by track length (3-4, 5-9, 10-20 frames); share of tracks the fit keeps (weight ≥ 0.5)
  that lie on a true corner.

## Rule for the pass limits of the learned observer (fixed now)

For orientation and spin, medians on the training shapes at σ-free real frames:

    limit = min(2 × classical reference (0b), joint fit at 2 px with unknown body (step 0))

The first term is the author's rule ("twice as bad as classical"); the second keeps the limit
tight when the classical pipeline fails. Steps 1 and 2 use these limits, computed once both runs
are done and written into `docs/observer_architecture.md` before any training. Step 1 scores
its learned points with the same solver and the same unlabelled orientation alignment as 0b.

## Outcome (4 December 2026)

Results: `runs/v2_batch_probed/structure_fit/` and `classical_reference/` (`summary.json`,
`results.jsonl`). Medians, training shapes (240 windows), σ = 1 px unless stated.

### Step 0: unknown body

| condition | orientation | spin | position | shape |
|---|---|---|---|---|
| points and inertia known, 20 frames | 1.02° | 0.34 rad/s | 19 mm | - |
| unknown, joint, 20 frames | 2.00° | 1.05 rad/s | 46 mm | 18 mm |
| unknown, joint, 15 frames | 2.63° | 1.64 rad/s | 96 mm | 20 mm |
| unknown, joint, 10 frames | 5.11° | 4.45 rad/s | 318 mm | 22 mm |
| unknown, joint, 5 frames | 15.3° | 16.4 rad/s | 1131 mm | 34 mm |
| unknown, points started at the truth | 1.82° | 0.92 rad/s | 34 mm | 12 mm |
| unknown, σ = 0.5 / 2 / 4 px | 1.00 / 5.47 / 11.6° | 0.43 / 2.98 / 7.30 rad/s | | |
| recursive, lag 5 (232/240 fits) | 28.7° | 13.9 rad/s | 226 mm | 89 mm |
| recursive, lag 10 (227/240 fits) | 41.8° | 16.4 rad/s | 185 mm | 78 mm |
| batch observer (first guess) | 34.6° | 8.7 rad/s | 32 mm | - |

Held-out box, unknown, joint 20 frames: 1.61°, 1.03 rad/s, 33 mm. Per shape (joint, 20
frames): cube 1.53° / 0.62 rad/s, pyramid 2.01° / 1.29, tetrahedron 1.69° / 0.90, sphere
4.94° / 1.75.

Reading:

1. **The ceiling holds in orientation, narrowly not in spin:** 2.00° ≤ 3°, but 1.05 rad/s >
   1 rad/s. Not passed by the rule as written. Not knowing the body costs about a factor 2 in
   orientation and 3 in spin over 20 frames; started at the true points the fit is barely
   better (1.82°, 0.92 rad/s), so the loss is information, not initialisation. Accuracy falls
   fast with fewer frames: 15 frames is still usable, 10 frames is not.
2. **The recursion does not hold:** lag 5 is 14× (orientation) and 13× (spin) worse than the
   joint fit, lag 10 is 21× and 16×. Re-fitting more raw frames does not help. Cause: with the
   points unknown, a 5-frame fit's posterior is far from Gaussian (one window: actual cost 212
   at the recursive solution, against ~53 predicted by the Gaussian belief), so carrying it as
   a Gaussian prior drifts the scale and loses the sphere's orientation. A Gaussian belief
   cannot be bootstrapped from 5 frames of an unknown body. Step 0c
   (`shape_prior_plan.md`) measures what prior, or what longer first update, fixes this.

### Step 0b: classical reference

| | orientation | spin | position | fits |
|---|---|---|---|---|
| training shapes (orientation without the sphere) | 34.0° | 13.3 rad/s | 200 mm | 219/240 |
| cube | 25.9° | 2.34 rad/s | 84 mm | |
| pyramid | 57° | 4.61 rad/s | | |
| tetrahedron | 35° | 4.92 rad/s | | |
| sphere | - | 43.7 rad/s | 592 mm | |
| box (held out) | 30.6° | 7.0 rad/s | | |

Per window: 25 tracks, 14 kept by the fit (weight ≥ 0.5); of the kept, 69 % on the body and
46 % on a true corner. Rigidity split, object precision / recall by track length: 3-4 frames
0.68 / 0.88 (4010 tracks), 5-9 frames 0.70 / 0.97 (1766), 10-20 frames 0.84 / 1.00 (263).

Reading: the classical pipeline is no better than the batch observer's first guess. Its
limits are the front end, not the solver: under half of the points it keeps are real corners,
a third are off the body, and short tracks cannot be told from the background (precision 0.68
at 3-4 frames). Tracks long enough to be split reliably (10+ frames) are rare (likely
cause, not measured: the bodies turn fast, so corners change appearance or turn away). "How many frames tell object from background":
about 10 by rigidity alone.

### Pass limits by the rule

    orientation: min(2 × 34.0°, 5.47°) = 5.5°
    spin:        min(2 × 13.3 rad/s, 2.98 rad/s) = 3.0 rad/s

Both limits come from the second term (joint fit at 2 px): the classical reference is too weak
to bind. The author chose these for steps 1 and 2 (4 December 2026);
recorded in `docs/observer_architecture.md`, section 5.

## Running

```bash
R=local_experiments/rollout_a/runs/v2_batch_probed
mkdir -p $R/structure_fit && setsid nohup ball_world_model structure-fit-ceiling \
  --windows $R/trajectory_fit_ceiling/windows.npz --output $R/structure_fit --workers 20 \
  > $R/structure_fit/nohup.log 2>&1 &
```

Resumable: rerun the same command; finished windows in `results.jsonl` are skipped.
