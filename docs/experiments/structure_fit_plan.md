# Geometry test with an unknown body, and a classical reference (steps 0 and 0b)

Status: **decided 4 December 2026; step 0 running, step 0b implemented next.** Branch
`recursive-observer`. Design: `docs/observer_architecture.md`, section 5, steps 0 and 0b.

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

## Running

```bash
R=local_experiments/rollout_a/runs/v2_batch_probed
mkdir -p $R/structure_fit && setsid nohup ball_world_model structure-fit-ceiling \
  --windows $R/trajectory_fit_ceiling/windows.npz --output $R/structure_fit --workers 20 \
  > $R/structure_fit/nohup.log 2>&1 &
```

Resumable: rerun the same command; finished windows in `results.jsonl` are skipped.
