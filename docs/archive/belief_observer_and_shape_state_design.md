# Design note: evaluator overlays, a belief observer with window measurements, and shape as state

> **Archived 4 December 2026.** Superseded by `docs/observer_architecture.md`. Section 1 (evaluator
> overlays) was built (commit 293d075). The measurements of section 2 still hold and are summarised
> in the architecture document. The belief design of sections 3-5 is replaced there. Kept for
> history; not current.

Status: **design, 3 December 2026; to be agreed before any code.** Branch `recursive-observer`.

Three parts, in the order they would be built: the evaluator draws what the observer sees (no
training); what the current estimates say about where a filter can help (measured, below); and
the design of the next observer, a Gaussian belief fed by short-window measurements, with the
body's shape and scale inside the belief.

## 1. Evaluator overlays

### Why

The rollout overlays in the report (`reports/261203_observer-probes`) were drawn by the report's
own script. The evaluator draws a ball of fixed radius 0.10 m, and only when it is given
`--rendering-config`, which the evaluation queue did not pass. Its rollout orientation error is
the plain angle, which is at chance for symmetric bodies.

### Changes

| file | change |
|---|---|
| `evaluation/evaluator.py` | Frames for `trajectory_plots` windows are always collected. Each window's intrinsics and true geometry (`ShapeGeometry` from its dataset's `trajectories.h5`) come from the manifest, which knows the window's dataset, so no flag is needed and combined datasets work. The geometry is used for drawing and scoring only, never given to the model. Symmetry-aware rollout orientation error per horizon step in the records, summarised by shape. The `ball_radius` setting goes. |
| `evaluation/plots.py` | The true body drawn as its edges (polyhedra) or outline (sphere) at the true pose; the estimate and the rollouts drawn the same way at their poses. Body axes of the estimate drawn in the symmetric pose nearest the truth, so axes can be compared by eye. If the model has a shape latent: the decoded shape (the polytope cut by the 64 support planes) drawn at the estimated pose, next to the true shape there. This shows the size-depth trade directly: a box decoded too small and placed too close projects almost onto the right pixels. The horizon plot uses the symmetric error where a symmetry group exists. |
| `evaluation/plots.py` (recursive observer only) | The crop centre the filter read in each frame, and the projected 1σ and 2σ ellipses of the belief's position. |
| tests | Overlay of a synthetic cube window. Symmetric rollout error is zero for a rollout rotated by a symmetry. The decoded polytope of a cube's support values is the cube. |

Check: re-evaluate `runs/v2_batch_probed` on the test split and the box. The numbers must equal
the report's (for example cube rollout at 100 ms: 49 mm, 30.8°), and the figures must match its
overlays.

## 2. What the current estimates say (measured)

A read-only pass of the best checkpoint of `runs/v2_batch_probed` over all 1,518 test windows and
all 1,498 box windows, keeping every context frame's pose estimate, every interval's twist, and
the shape outputs. One run, one seed.

### Position: half the per-frame error changes from frame to frame

The error of each frame's position (object relative to camera) is split into its window mean (a
per-window offset) and the rest (frame-to-frame jitter).

| shape | per-frame error, median | window offset, median | offset RMS | jitter RMS | lag-1 autocorrelation of the along-ray jitter |
|---|---|---|---|---|---|
| cube | 28.6 mm | 15.3 mm | 33.7 mm | 39.6 mm | 0.34 |
| pyramid | 36.4 | 18.1 | 41.1 | 53.0 | 0.34 |
| sphere | 27.5 | 18.3 | 39.8 | 38.5 | 0.50 |
| tetrahedron | 33.9 | 17.6 | 45.5 | 49.1 | 0.36 |
| box (held out) | 109.0 | 75.3 | 94.9 | 94.9 | 0.57 |

- The batch observer's pose head reads each frame on its own: nothing fuses poses over time. The
  jitter is as large as the offset, and only weakly correlated from one frame to the next.
  Fusing frames can remove most of the jitter, and then the error approaches the window offset
  (median 15-18 mm on the training shapes, against 27-36 mm now). That is an upper bound on what
  temporal fusion of position can gain, not a prediction.
- The window offset lies almost entirely along the viewing ray (along-ray offset RMS equals the
  total offset RMS to within 1 mm). It is a depth error constant over the window: averaging
  cannot remove it. It needs information about scale (section 3.4).

### Spin and velocity: the error is constant over the window

| shape | spin error per interval, RMS | of which window offset | of which jitter | linear velocity: offset / jitter RMS |
|---|---|---|---|---|
| cube | 10.0 rad/s | 9.7 | 2.2 | 0.38 / 0.16 m/s |
| pyramid | 11.7 | 10.9 | 4.3 | 0.45 / 0.20 |
| sphere | 15.0 | 14.8 | 2.4 | 0.37 / 0.13 |
| tetrahedron | 9.4 | 9.1 | 2.5 | 0.43 / 0.18 |
| box | 17.2 | 14.2 | 9.6 | 0.47 / 0.23 |

- Averaging more twist measurements will not improve spin: the temporal mixer already averages,
  and what is left is a per-window error. It is not shrinkage towards the mean either: the slope
  of predicted against true mean spin is 0.86-0.96.
- The orientation track is no independent second channel for spin either. Spin fitted from the
  per-frame orientations, unwrapped through the symmetry group, has a median error of 16-21 rad/s
  (cube, pyramid, tetrahedron), against 7-9 rad/s from the motion pathway.
- So spin improves only through **better measurements**, not through fusion. One candidate is
  feature changes computed in crops that follow the object (section 3.2).

### Orientation: the per-frame estimates jump between symmetric poses

For each frame, the symmetric pose nearest the truth is found. It changes between consecutive frames in 24 % of
frame pairs (cube), 24 % (tetrahedron), 14 % (pyramid) and 9 % (box). Within a window the
per-frame error varies by 12-23° (median standard deviation). A filter that compares each
measurement with its prediction would see these as jumps of 90° or 120°, so the filter needs
symmetry handling before it can use orientation at all (section 3.3).

### Shape latent: a classifier on the training shapes, an interpolation on the box

- On the training shapes the 16-dimensional latent forms four tight clusters. Spread within a
  shape is 0.09-0.37, distance between shape centres is 4.0-12.5. The decoded extent is exact
  (mean error 0.1-1.1 mm over 64 directions). With one fixed size per shape, nothing else is
  possible: the data has no continuous variation to learn.
- The box lands between the cube (distance 2.3) and the pyramid (1.8), where cube and pyramid are
  4.0 apart. Its decoded extent has part of the elongation: max/min extent 1.97 against the true
  2.35, correlation with the true extent over directions 0.63. It is 5.5 % too small overall
  (mean extent 71 mm against 75 mm).
- The box is also placed 7.3 % too close (median depth ratio 0.927). Smaller and closer is what
  the pinhole law asks for, and in aggregate the two agree. Per window they correlate only
  weakly (0.23 between log depth ratio and log size ratio): the pose head does not read the
  shape latent, so the coupling is incidental.

### Caveats

- Interval twists are outputs of a temporal mixer, so their low jitter is partly the mixer's
  doing. The raw measurement noise of a per-interval twist is not known.
- Window means include slow changes, such as depth changing within 0.2 s, so "offset" and
  "jitter" are a decomposition, not a noise model.

## 3. The belief observer

R1 (`recursive_observer_plan.md`, `models/recursive_observer.py`, `models/belief.py`) is built,
but it was trained only on data version 1, where no observer learned orientation. It was stopped
after 13 epochs and never evaluated. The design below starts from R1 and changes it where
section 2 says it must.

### 3.1 What a filter can and cannot gain here

| quantity | can fusion over frames help? | why (section 2) |
|---|---|---|
| position | yes, the frame-to-frame part | jitter ≈ offset, weakly correlated across frames |
| position along the ray | no | per-window offset, a scale error |
| spin, linear velocity | not by averaging | per-window offset; needs better measurement |
| orientation | only with symmetry handling | estimates jump between symmetric poses |
| acceleration | yes, and only there | it needs the whole window (3.2) |
| uncertainty | new | the batch observer has none; contact needs it (report, section 10) |

### 3.2 Window measurements (the author's proposal)

Each new frame k gives a measurement from the last W frames (W = 4 or 5) instead of from one
crop:

- **Inputs:** crops of the shared stride-8 maps at the belief's predicted object position in
  frames k-W+1..k, and their first and second differences over time. Differences of crops that
  follow the predicted position remove most of the object's translation from the feature change.
  What remains comes from rotation, depth change and shading, which is where spin is visible. The
  current motion encoder differences the whole map pooled around the locator centre, so
  translation dominates its feature change. Whether this helps spin is open: it is the
  hypothesis that step 2 below tests.
- **Outputs:** the pose at frame k and the mean twist over the last interval, each with
  log-variances.
- **Not acceleration.** For a least-squares fit over N equally spaced samples with independent
  noise (dt = 10 ms):
  - acceleration from positions with σ = 30 mm: N = 5 gives σ_a ≈ 160 m/s²; N = 20 gives
    4.5 m/s².
  - acceleration from velocities with σ = 0.15 m/s: N = 5 gives σ_a ≈ 4.7 m/s²; N = 19 gives
    0.6 m/s².

  Even optimistically, a 5-frame acceleration measurement is noise at the scale of g.
  Acceleration stays a filter state: estimated through the process model over all frames, not
  measured.

**Independence.** The Kalman update assumes each measurement's error is independent of the
prior's and of earlier measurements'. Overlapping windows reuse each frame up to W times, so the
filter would count it up to W times and become overconfident. Options:

| option | updates | sound? | cost |
|---|---|---|---|
| (a) disjoint windows (frames 0-3, 4-7, ...) | every W frames | as far as pixels go | fewer updates; the latent still links them |
| (b) overlapping windows, learned noise | every frame | no; the noise heads must learn to inflate | calibration measured on held-out data |
| (c) R1's single-frame pose, 2-frame twist | every frame | no; the recurrent latent already carries all past frames | as now |

No learned measurement is guaranteed independent, R1's included, because the latent that sets
the measurement has seen earlier frames. The only real check is calibration on held-out windows,
which is already one of R1's pass limits. Recommendation: (b), with (a) as the fallback if
calibration fails.

### 3.3 Symmetry inside the filter

The symmetric loss cannot be used as is: the filter compares each measurement with its
prediction, and section 2 shows the raw estimates switch symmetric pose in 9-24 % of frame
pairs. Snapping each measurement to the symmetric pose nearest the prediction needs the
symmetry group at inference, which is an object-specific label. That is not allowed.

Proposal: **the orientation measurement is a correction of the prediction.** The pose head
receives the predicted relative pose and outputs a small rotation δ, with R_measured =
exp(δ) R_predicted. The training loss on R_measured is the symmetric loss. The head then has
every reason to output the small δ that stays in the prediction's symmetric pose, and needs no
group at inference. The first frame (no prediction) uses the absolute head and the symmetric
loss, as the batch observer does. This is the iterative-refinement pattern of learned 6D pose
trackers (DeepIM, Li et al. 2018).

The catch: the measurement now depends on the prediction, so its error is no longer independent
of the prior. The calibration limit is the check. If it fails, the alternative is the body-frame
point measurement of `data_v2_and_point_latent_design.md`, which removes the group label by
matching point sets.

### 3.4 Shape and scale as part of the belief

**What a single image gives.** One calibrated image fixes, without ambiguity: the bearing to the
object, its orientation, its shape up to scale, its depth in units of its own size, and its image
motion, which gives the twist with the translational part also in units of size. Everything
metric about translation is these scale-free quantities times **one number per body, its scale
s**. The roadmap's step 2 ("scale-free translation plus a metric scale per body") says the same.
Section 2 shows what happens without it: the box's whole along-ray offset is one scale error,
divided between "too small" and "too close".

**Proposal.**
- The measurement predicts scale-free quantities. Position becomes s · (depth / size) ·
  bearing, using the pinhole law, which is universal.
- The belief carries `log s` and a normalised shape code z̃ as constant states (tiny process
  noise), measured by every window.
- The covariance then carries the correlation between scale and depth along the ray: the
  ambiguity becomes explicit instead of hidden in a biased estimate.
- The batch observer can test the same factorisation without a filter: pose head reads the
  descriptor and `log s`, position from scale-free outputs times s.

**What informs s.** The scale is observable only through metric cues:
- the room: the training rooms have consistent dimensions, and the camera's pose and motion are
  learned in metres from them;
- the object's size distribution in the training data, which is useless on new sizes;
- gravity: free-flight acceleration in pixels relates to 9.81 m/s².

Using gravity explicitly, by tying the free-flight acceleration state to the estimated gravity
vector, would put a force law into the observer, against the current rules. Recommendation: do
not build it in. Let the learned measurements use whatever cues they find, and measure whether
the scale error shrinks over the window (the roadmap's own acceptance test). This is a decision
for the author.

**Shape in the dynamics.** Euler's equations with the inferred inertia J(z̃, s) in the
prediction step replace the acceleration random walk for the angular part: α = J⁻¹(−ω × Jω),
torque-free, in body axes. This is a law for every rigid body. Then:
- inertia becomes observable from motion: the filter's cross-covariance updates the shape state
  from the spin measurements, whenever the body precesses;
- the linearisation through the decoder comes from autograd.
- Only the pyramid and the box precess. Cube, regular tetrahedron and sphere have isotropic
  inertia, so their torque-free spin is constant.
- This matches the report: angular acceleration is predictable only for the pyramid (R² 0.53)
  and the box (0.12).

### 3.5 Structure of the shape latent

The author's point: shapes are related, so the latent should not be a classifier. One
correction, with the point still standing: two square pyramids joined at their bases make an
octahedron, not a cube. A cube splits into six pyramids meeting at its centre, or three congruent
ones meeting at a corner.

**The data decides first.** With one size per shape, any encoder becomes a classifier
(section 2). Continuous variation in the data comes before any structure in the latent.

**The geometry offers exact composition rules.** These hold for every body, so they are laws, not
object facts:

| operation | support function h(u) | second moment M (per unit mass) |
|---|---|---|
| uniform scale s | s · h(u) | s² M |
| stretch by a symmetric matrix A | h_AK(u) = h_K(A u) | A M Aᵀ |
| rounding by radius r (Minkowski sum with a ball) | h(u) + r | (changes; not needed here) |
| convex hull of a union of parts | max over parts of h_i(u) | mass-weighted sum, with parallel-axis terms |

Inertia per unit mass follows as J = tr(M) I − M. Contact with a plane (walls, floor) depends
only on the convex hull, so the support function is a complete description for plane contact.
Contact between objects, or with non-convex bodies, needs the parts.

**Options.**

| option | latent | box = stretched cube? | needs |
|---|---|---|---|
| Z1 | unstructured code (now) + varied data | only if learned | data with variation |
| Z2 | scale s, stretch A (symmetric, 6 numbers), base code z₀, decoded with the rules above | exact: z₀ of the cube, A = diag(1.4, 1.0, 0.6) | data with variation |
| Z3 | several parts, each Z2, combined by max (extent) and sums (inertia) | yes, and octahedron = two pyramids | non-convex shapes or object-object contact |

Recommendation: Z2 now, Z3 when non-convex bodies or object-object contact enter.

Z2 allows a sharp composition test:
- Train on random scales for all shapes, and random stretches for spheres (ellipsoids), pyramids
  and tetrahedra.
- Hold out the stretched cube (the box).
- The test passes if the box's extent is within the limit and its base code lands on the cube's.
  This is the shape counterpart of the project's claim: structure generalises where a classifier
  cannot.

It needs a data version 3 with per-trajectory size and stretch. I have not yet checked whether
the simulator's shape configs can vary per trajectory.

## 4. Order of work (one change at a time)

| step | change | baseline | question | GPU time (estimate) |
|---|---|---|---|---|
| 0 | evaluator overlays (section 1) | report figures | none, tooling | none |
| 1 | R1 on data v2, with the orientation measured as a correction (3.3) | `v2_batch_probed` | does fusion remove the position jitter? | ~15 h (R1 ran at ~3,900 steps/h) |
| 2 | window measurements with object-following feature differences (3.2) | step 1 | better spin? calibrated? | ~15 h |
| 3 | scale and shape code in the belief, scale-free pose measurement (3.4) | step 2 | is the box's along-ray offset a scale error, and does it shrink? | ~15 h |
| 4 | data v3 (size and stretch variation) and the Z2 latent (3.5) | step 3 on v3 | composition: box from cube and stretch | render + ~15 h |
| 5 | Euler's equations in the prediction step | step 4 | inertia from motion; angular acceleration of pyramid and box | ~15 h |

Expectation stated before step 1, from section 2 (not a pass limit):
- position could approach the per-window offset (median 15-18 mm), not the 10 mm limit;
- spin should stay where it is (7-9 rad/s);
- the box's along-ray offset should stay.

R1's pass limits, fixed on 1 December, stand unchanged. The absolute limits (10 mm, 3°) will
probably not be met at step 1.

## 5. Decisions for the author

1. Go-ahead for section 1, the evaluator overlays (several files).
2. The order of section 4, or another.
3. Window measurements: overlapping with learned noise (recommended) or disjoint windows.
4. Orientation measured as a correction of the prediction, accepting the independence caveat.
5. Gravity as a metric ruler: not built in (recommended), or tied to the acceleration state.
6. Shape latent: Z2 with data v3; when to render v3.
7. Pass limits for steps 2-5: to be fixed before each run.
