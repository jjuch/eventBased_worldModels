# Geometry test: how well can one rigid-body trajectory be fitted to the context frames?

Status: **decided 3 December 2026, run before any learned front end.** Branch
`recursive-observer`. Background: `docs/seeing_rigid_bodies.md`, sections 4 and 7.

## Question

If body-fixed points of the object could be found in every frame to a given pixel accuracy, how
accurately would one SE(3) trajectory fitted to them give the state at the last context frame?
And does a recursive fit over short sub-windows, each one updating the belief left by the
previous ones, match one joint fit over the same frames? No training: true points, projected and perturbed. This
gives the ceiling a learned front end could reach. It also shows whether the solver finds the
right minimum from the batch observer's first guess, and where the frame rate limits what can be
observed.

## Data

Windows of the free-flight shape datasets, data version 2, as evaluated for `runs/v2_batch_probed`:
60 test windows per training shape (sphere, cube, pyramid, tetrahedron), drawn with a fixed seed,
and 60 windows of the held-out box. Truth: the simulator's per-frame poses and the true camera
poses (anchor frame), focal length 341.3 px, 384 × 384 images, 100 fps.

## Measurements (simulated)

- **Points.** The body's corners (cube 8, box 8, pyramid 5, tetrahedron 4). For the sphere, 12
  points on its surface (icosahedron directions), standing in for its two-tone pattern. Corners
  only, no edge or texture points, which is conservative.
- **Visibility.** A point counts as seen when a face it lies on faces the camera (convex
  bodies). Seen points are additionally dropped at random with probability 0.2.
- **Noise.** Gaussian image noise σ ∈ {0.5, 1, 2, 4} px per point and frame, the same noise
  realisation for every condition at a given σ (paired comparisons).
- **Identity.** Point identities are known within a window, meaning points can be followed from
  frame to frame. For symmetric bodies the labels are chosen to match the first guess's symmetric
  pose, which is no advantage because orientation is scored modulo symmetry.

## Model fitted

State at the last frame of the fitted frames: orientation, position, angular velocity
(anchor frame), linear velocity, and optionally log scale. Translation is ballistic. The linear
acceleration is either gravity with known magnitude 9.81 m/s² along the true gravity direction
(like the true camera; the batch observer's direction is a separate condition), or three free
parameters. Rotation follows the torque-free Euler equations with the
body's inertia (shape assumed known up to scale). The projection uses the pinhole camera and the
camera poses, either true or estimated. Position and linear velocity are estimated in
scale-free coordinates (divided by the scale): the images fix these, and only a ruler (gravity,
a known size, the camera's own motion) fixes the scale, so along the size-depth ambiguity only
the log scale changes and a Gaussian belief stays valid (the reason for inverse-depth coordinates
in monocular SLAM). The solver is Levenberg-Marquardt with a numerical Jacobian. It starts from the batch observer's estimate (orientation snapped to the symmetric pose
nearest the truth, scale from its decoded extent) and from a mirror start (the orientation
reflected in depth about the camera's image plane, spin reflected accordingly). It keeps the
lower cost. Uncertainty: σ² (JᵀJ)⁻¹ at the optimum.

## Conditions

| name | frames fitted (ending at frame 19) | scale | acceleration | camera | σ |
|---|---|---|---|---|---|
| main | 5, 10, 15, 20 | unknown | gravity, known magnitude | true | 0.5, 1, 2, 4 |
| recursive | 2, 3 or 4 sub-windows of 5 frames; each is fitted with the belief left by the previous ones as prior | unknown | gravity | true | 0.5, 1, 2, 4 |
| sub-windows fused | the same sub-windows, each fitted alone, propagated to frame 19 and fused by their covariances | unknown | gravity | true | 0.5, 1, 2, 4 |
| size known | 5, 10, 20 | known | gravity | true | 1 |
| no ruler | 5, 10, 20 | unknown | free | true | 1 |
| estimated camera | 20 | unknown | gravity | batch observer's | 1 |
| estimated gravity | 20 | unknown | gravity along the batch observer's direction | true | 1 |

**Recursive fit.** The belief is a mean state and an information matrix, both at the end of
the previous sub-window. In the next fit each candidate state is carried back to that time by
free flight at every solver iterate and compared there with the belief, so the dynamics stay
exact and only the earlier belief is approximated as Gaussian (fixed-lag smoothing). The first
sub-window starts from a weak size prior only: the batch observer's decoded size within a factor
1.65 (log-scale standard deviation 0.5). Five frames alone leave the scale unbounded, because
gravity bends the path by about 3 px in 0.04 s at 1 m. The starts are the batch observer's
estimate, its mirror and the previous belief carried forward.

A model check precedes the fits: fitted to the noise-free projected points, started at the
truth, the model must reproduce them to below 0.05 px RMS. A window that fails is excluded from
the statistics and listed. The residual at the simulator's stored state, before fitting, is
reported as well.

## Reported

Per shape and condition: median and 75th percentile of position error (also along the viewing
ray), orientation error modulo symmetry, angular-velocity error and scale error; the share of fits
ending more than 15° from the truth (wrong minimum); the share where the mirror start won; the
calibration of the covariance (share of position and spin errors within 1σ and 2σ). The batch
observer's errors on the same windows as the reference. Errors against the rotation per frame,
relative to half the body's smallest symmetry angle: beyond that limit consecutive frames can no
longer be matched, like a signal sampled below its Nyquist rate.

## Decision rule (fixed before running)

On the training shapes, condition main, 20 frames, σ = 1 px, true camera: median spin error
≤ 1 rad/s, median orientation error modulo symmetry ≤ 3° and median position error ≤ 10 mm. If
it holds, a learned point front end with this solver is worth one training run. If it fails, the
reported breakdown (wrong minima, visibility, scale) says what to change first. The box, the
other conditions, the recursive and the fused sub-windows are reported without limits.

## Amendment before the run (3 December 2026)

A synthetic check (a precessing box, solver-independent truth, σ = 1 px) was run before any
real window. Its outcome changed the plan:

- A joint fit over 20 frames reached 5–25 mm, 0.3–0.8° and 0.3–0.4 rad/s on four noise draws. A
  5-frame fit alone can leave the scale unbounded (one ran to an infinite scale).
- Fusing independently fitted sub-windows failed (811 mm, scale 220 % off), because each
  sub-window's Gaussian is wrong far from its own minimum. It stays in the plan as the negative
  reference.
- The recursive condition was added. Its first version (positions in metres, the belief
  propagated once and linearised at its mean) became confident in a wrong scale (z-scores near
  10). With scale-free coordinates, the prior evaluated at the belief's own time and the weak
  initial size prior, 4 recursive sub-windows gave 9–31 mm, 0.4–0.8° and 0.3–0.4 rad/s on the
  same draws, with position z-scores below 2.

The decision rule above is unchanged.

## Second amendment (3 December 2026, after the first 53 real windows)

The first real run failed the model check on every window (median 0.8 px, up to 6 px), so none of
its fits counted and it was stopped. Two causes, both measured on the collected windows:

- The fits used the batch observer's gravity direction, which is 0.5–6° off on this data (about
  3° typical). Over 0.19 s gravity moves the body 0.18 m, so 3° is about 1 px. The fits now use
  the true direction, like the true camera; the observer's direction became the condition
  *estimated gravity*.
- With the true direction a residual of 0.02–0.08 px (training shapes) and 0.07–0.30 px (box)
  remained at the stored state. The simulator's positions lie on an exact parabola (residual
  below 0.1 µm), but its stored velocities differ from that parabola's by 0.981 mm/s = g h / 2
  with its step h = 0.2 ms: the half-step offset of a fixed-step integrator, not an error of the
  model. The check therefore fits the noise-free points from the truth: residual 0.000 px on the
  sphere, cube and tetrahedron, 0.002 px on the pyramid, 0.003–0.03 px on the box (the
  simulator's rotational integration of a precessing body). Velocity errors have a floor of
  1 mm/s for the same reason, negligible against the errors measured.

The first run's output is kept as `trajectory_fit_ceiling_first_attempt/`.

## Running

From the repository root (run folder `R = local_experiments/rollout_a/runs/v2_batch_probed`):

```bash
mkdir -p $R/trajectory_fit_ceiling && setsid nohup env OMP_NUM_THREADS=1 ball_world_model trajectory-fit-ceiling \
  --checkpoint $R/checkpoints/best-018.ckpt --config $R/training.yaml \
  --held-out-config $R/evaluation_box.yaml --output $R/trajectory_fit_ceiling \
  --workers 16 > $R/trajectory_fit_ceiling/nohup.log 2>&1 &
```

It writes the collected windows (GPU, a few minutes), one result line per window (resumable:
the same command continues an interrupted run), `summary.json`, figures and `run.log`. Detached,
it does not depend on an open session.
