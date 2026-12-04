# The observer: a recursive SE(3) latent fed by body-fixed points

Status: **current design, 4 December 2026.** Branch `recursive-observer`. This is the one
observer architecture the project builds. Every proposal is a step of it and says which part of
the loop (section 3) it changes. The batch observer (`runs/v2_batch_probed`) is its baseline and
its first guess, not a second target. Decided and open points: section 7. Steps 0, 0b and 0c
are done (section 2); the pass limits of steps 1 and 2 are fixed (section 5).

It replaces four notes, now in `docs/archive/`: the belief and shape-state design, part 2 of the
data-v2 design, the R1 plan and the literature note on seeing rigid bodies. Their measurements
are summarised in section 2; the literature is in `reports/261203_observer-probes/literature.tex`.

## 1. What it is

A body's latent is a **belief over its SE(3) state** plus a **learned latent**:

- the belief: pose, twist and acceleration in the anchor frame, with an information matrix;
  position and velocity scale-free, with one log scale per body; the body's points in its own
  frame, up to that scale;
- the learned latent h: what a filter cannot write as a Gaussian, such as which points to trust,
  how predictable the motion is, and later whether a contact happened.

The belief changes only through the laws (the exact SE(3) step, torque-free Euler equations,
gravity of known magnitude, the pinhole camera) and through measurements. The measurements are
**body-fixed points** that a network finds in the frames: corners, edge ends, marks of a texture.
A point that moves with the body is a fixed point of its rigid motion; that is what makes the
pose, the spin and, through gravity, the scale observable. This is how the design ties together
the Kalman-like belief, recursive updates, and what human vision uses for depth and shape
(corners, edges, rigidity and the known fall of objects).

## 2. What is known (measured)

**Baseline, the batch observer** (`v2_batch_probed`, data version 2, seed 0, 20 epochs; test
split, last context frame; plan and outcome `docs/experiments/observer_probes_plan.md`):

| shape | position | orientation mod symmetry (chance) | spin |
|---|---|---|---|
| cube | 27.1 mm | 14.5° (42.4) | 7.8 rad/s |
| tetrahedron | 33.2 mm | 24.5° (53.7) | 7.5 rad/s |
| pyramid | 39.2 mm | 34.1° (93.1) | 10.3 rad/s |
| sphere | 30.7 mm | 104.8° (132.5) | 12.0 rad/s |
| box (held out) | 110.8 mm | 73.8° (78.6) | 14.6 rad/s |

Its errors, decomposed over each window (all 1,518 test and 1,498 box windows):
- **Position:** frame-to-frame jitter is as large as the per-window offset (cube 39.6 against
  33.7 mm RMS). The offset lies along the viewing ray: a scale error that averaging cannot remove.
- **Spin:** almost all of the error is a per-window offset (cube 9.7 of 10.0 rad/s RMS). Fusion
  cannot fix it; only better measurements can.
- **Orientation:** the per-frame estimate jumps to another symmetric pose in 9-24 % of frame
  pairs. A filter that compares measurement and prediction cannot use such estimates.
- **Shape latent:** a classifier on the training shapes (one size per shape). The box lands
  between cube and pyramid, is decoded 5.5 % too small and placed 7.3 % too close.

**Geometry test** (no learning; `docs/experiments/trajectory_fit_ceiling_plan.md`): one rigid
trajectory fitted to true body points with 1 px noise, true camera, 20 frames, training shapes:
- orientation 1.0°, spin 0.35 rad/s (batch on the same windows: 34.6°, 8.7 rad/s);
- position 19.4 mm, all along the ray and set by the scale (5.9 mm with the size known);
- the ruler is the object's acceleration relative to the camera across the viewing ray; with
  the batch observer's camera estimate it is lost (233 mm, 2.0°, 0.84 rad/s);
- a recursive fit over 5-frame sub-windows, each with the previous belief as prior, equals the
  joint fit (4 sub-windows: 21 mm, 1.0°, 0.35 rad/s); fused independent fits fail;
- orientation and spin are good after 10 frames; position needs the ruler's time;
- noise 2 px and 4 px: 2.0° and 4.0°.

What it assumed and a learned front end must supply: the body's points (its shape up to scale),
their identities across frames, and its inertia.

**Geometry test with an unknown body** (step 0, no learning; `docs/experiments/structure_fit_plan.md`):
the same windows, with the body's points and inertia unknowns of the fit too:
- joint fit over 20 frames: orientation 2.0°, spin 1.05 rad/s, position 46 mm (box 1.6°,
  1.03 rad/s); about twice the known-body ceiling in orientation, three times in spin. Started at
  the true points it is barely better (1.8°, 0.92 rad/s): the loss is information, not
  initialisation. 15 frames: 2.6°, 1.6 rad/s; 10 frames: 5.1°, 4.5 rad/s;
- noise 0.5 / 2 / 4 px: 1.0° / 5.5° / 11.6°, spin 0.43 / 2.98 / 7.3 rad/s;
- **the recursion fails for an unknown body:** four 5-frame updates, each with the previous
  belief as Gaussian prior, give 28.7° and 13.9 rad/s; re-fitting the last 10 frames (fixed-lag)
  gives 41.8° and 16.4 rad/s. With the points unknown, a 5-frame fit's posterior is far from
  Gaussian, so the belief drifts in scale and the sphere loses its orientation. With the
  points known the same recursion equals the joint fit (above).

**What the first update needs** (step 0c, `docs/experiments/shape_prior_plan.md`; medians,
training shapes; the joint 20-frame fit is 2.0° and 1.05 rad/s):
- a **15-frame first fit**, then 5-frame updates: 2.3°, 1.25 rad/s, the best tails (p75 7.4°)
  and no failed fit; costs 15 frames of delay before the first estimate. 10 frames: 3.9°,
  2.1 rad/s, narrowly outside 2× in spin;
- a **view prior on the points** (one view's 3D layout, true identities, noise 2-20 mm per
  coordinate; bodies about 87 mm in RMS radius): every std up to 20 mm holds at the median
  (2.5-3.2°, 1.3-1.9 rad/s), but the tails are heavy (p75 12-36°) and the sphere fails;
- a **generic compact prior** (points within the body's size of its centre): fails, 25°.

**Classical reference** (step 0b, the same solver fed by classical corners followed across
frames and split by rigidity; same plan): 34.0° (sphere excluded), 13.3 rad/s, 200 mm: no
better than the batch observer. The front end limits it: of the points the fit keeps, 69 % lie
on the body and 46 % on a true corner; the rigidity split's object precision is 0.68 for tracks
of 3-4 frames and 0.84 for 10-20 frames, which are rare.

**Classical corner detection on the same frames** (a measuring stick, not a component;
`docs/experiments/corner_edge_front_end_design.md`): 83 % of visible corners found, 0.37 px from
the truth, so sub-pixel points are in these images. But only 26 % of detections lie on a true
corner and 66 % on the textured background. On the body itself 78 % of detections are true
corners. The hard part is telling body from background, which the predicted projection and
rigidity address; finding corners on the body is not the hard part.

**Consequences for the design:**
1. The measurement must be points, at a resolution finer than the stride-8 maps (a corner is
   about one cell there).
2. Points must be followed by identity, so the fit sees a continuous pose and never a jump to a
   symmetric one.
3. Frames are combined by a rigid trajectory, not by averaging per-frame poses.
4. Scale needs a good estimate of the camera's acceleration; without it position stays where the
   batch observer is.
5. The first update cannot be a plain 5-frame fit of an unknown body summarised as a Gaussian.
   A 15-frame first fit works without any learned prior (at 15 frames' delay); a learned
   single-view lift of the points works at the median if its error is ≤ 20 mm, but leaves
   heavy tails. A generic prior does not suffice. Once started, 5-frame updates hold.
6. A classical front end is no reference to aim at: the pass limits come from the geometry test
   at 2 px (section 5).

## 3. The loop

Per sub-window of S frames (S = 5 to start; one update per sub-window):

| step | what happens | built in (law) | learned |
|---|---|---|---|
| predict | the belief is carried to the sub-window's frames | exact SE(3) step; torque-free Euler equations with the body's inertia; gravity 9.81 m/s², direction from the scene | process noise (from h) |
| look | a crop of the frame at full resolution where the body is predicted to project, sized by its predicted image size; the predicted projections of the body's points as attention | pinhole projection | which points to look for (from h) |
| measure | a keypoint network on the crop: K points, each a sub-pixel position (soft-argmax), a 2×2 information matrix and a descriptor | – | all of it |
| update | iterated least squares over the sub-window: one rigid trajectory and the body points explain all measured points, with the belief as prior at its own time; gives the new mean and information | the model and the solver | point weights (from h and the information matrices) |
| latent update | h ← GRU(residuals, information, descriptors, crop) | – | all of it |

**State of the belief.** Rotation, scale-free position p̃ = p/s and velocity ṽ = v/s, log s,
angular velocity, linear acceleration (gravity plus a learned residual, zero in free flight),
angular acceleration (from Euler's equations once inertia is a state); body points X_k in the body
frame, in units of the body's size; descriptors per point. One belief for the object; the camera
keeps the existing anchor-pair pathway until step 3 (section 5).

**Prior at its own time.** The update evaluates each candidate trajectory at the belief's time
and compares there (fixed-lag smoothing): the dynamics stay exact and a wrong scale cannot become
confidently wrong. Validated in the geometry test (`evaluation/trajectory_fit.py`: `Belief`,
`sequential_fit`).

**Body points as states.** For an unseen body the points are unknown. They are estimated in the
fit together with the trajectory (a small bundle adjustment over the sub-window), initialised by
back-projecting the first measurements at the first guess's depth, and then carried as constant
states. The body frame's origin is the centre of mass, the point that moves on a parabola in free
flight; its axes are fixed by the first frame.

**First sub-window.** The batch observer's pose and twist are the first guess, with a weak prior
on the log scale (std 0.5) and none on the rest. Later sub-windows need no first guess. For an
unknown body a 5-frame first fit fails (section 2, step 0). Measured (step 0c): a 15-frame first
fit works; a learned view prior of the points (≤ 20 mm) works at the median with heavy tails.
Decided: the 15-frame first fit now, a learned view prior added from step 1 (section 7).

**Symmetry.** Points carry identities through the descriptors and the predicted projection, so
the fit follows one continuous pose; no symmetry group is needed at inference. Orientation is
scored modulo symmetry, through the points.

**The sphere.** No corners and a sliding outline: rotation comes only from its pattern. Its
points are pattern marks; its outline gives position and size, never rotation.

**Uncertainty.** The fit's information matrix is the belief's; per point, the 2×2 information
says how well it constrains each image direction (a corner in two, an edge end in one). Mirror
and symmetric ambiguities are multimodal; while they persist, h carries the evidence for the
alternatives (the geometry test: mirror start won in 18 % of windows, wrong minima in 2.9 %).

## 4. Training signals

| signal | what it trains | kind |
|---|---|---|
| fixed-point loss: per keypoint and window, triangulate one body-frame point X from all its image positions, penalise the reprojection residual | points that move with the body; highlights, shadows and background rejected | structural; with true poses first, then the estimated ones |
| state targets: pose per frame, interval twists, accelerations, gravity | the whole loop end to end | scaffold (simulation) |
| calibration: likelihood of the true state under the belief | the information matrices and h's noise | scaffold |
| descriptor agreement of a point across frames | identity | structural |
| optional: projected true corners, matched as a set (Chamfer) | corners found early | scaffold; the box is held out to test transfer |
| later: future frames through the predicted points | prediction | no labels |

The fixed-point loss is the main nudge: it tells the network to find what stays fixed on the body,
not to find corners as such. Corners, edge ends and pattern marks are what satisfies it. Classical
corner and edge channels on the crop are an ablation only; the detector measurement says a fixed
corner score mostly points at the background.

## 5. Steps

One change at a time, each against a fixed baseline at equal seed, pass limits fixed before the
run. Data: version 2 (`free_<shape>`, 20 context + 10 future frames), training shapes, the box
held out.

| step | changes | baseline | question | cost |
|---|---|---|---|---|
| 0 | geometry test with unknown body points and unknown inertia (no learning; the geometry test's 300 windows of data version 2, no new render) | geometry test | does the ceiling hold when the points are estimated too? | done: joint fit near the ceiling, recursion fails |
| 0b | classical reference: corners followed, split by rigidity, fitted by the step-0 solver | batch observer | what do images allow without learning? | done: no better than the batch observer |
| 0c | the recursion of step 0 with a view prior on the points (2-20 mm), a generic compact prior, or a 10-15-frame first fit (`docs/experiments/shape_prior_plan.md`) | step-0 joint fit | what must the first update get to make the recursion work? | done: 15-frame start holds; view prior ≤ 20 mm holds at the median, heavy tails; compact prior fails |
| 1 | measure: keypoint network on the full-resolution crop, trained by the fixed-point loss with true poses; its points into the step-0 solver, true camera | geometry test at 1-2 px; batch observer | do learned points reach the geometry test's ceiling? | GPU, ~1 day |
| 2 | the whole loop: look at the prediction, measure, update with the belief as prior, latent; fixed-point loss with estimated poses | `v2_batch_probed` | does the recursive SE(3) latent beat the batch observer? | GPU, ~1-2 days |
| 3 | the camera as a body: its motion from the static scene's points, found and fitted by the same machinery | step 2 | does the ruler come back (position, scale)? | GPU |
| 4 | shape: inertia from the points' hull, Euler's equations in the prediction; data with sizes and stretches varying per trajectory | step 3 | box from cube and stretch; angular acceleration of pyramid and box | render + GPU |
| later | backward pass (disagreement marks a contact), contact flag in h | – | contact (roadmap step 5) | – |

**Pass limits** (fixed 4 December 2026 for steps 1 and 2; medians at the last context frame, test
split, training shapes, seed 0; the box reported without limits):

- Step 0 (done): orientation ≤ 3° and spin ≤ 1 rad/s at 1 px and 20 frames: 2.0° and
  1.05 rad/s, spin narrowly above.
- **Rule of section 7:** orientation min(2 × 34.0°, 5.47°) = **5.5°** and spin
  min(2 × 13.3, 2.98) = **3.0 rad/s**, both from the joint fit with unknown body at 2 px.
  Chosen by the author for steps 1 and 2.
- Step 1: orientation ≤ 5.5° and spin ≤ 3.0 rad/s with the learned points in place of the true
  ones, scored with the step-0 solver and 0b's unlabelled alignment; matched point reprojection
  residual ≤ 2 px.
- Step 2, against `v2_batch_probed`:

  | criterion | limit |
  |---|---|
  | orientation mod symmetry | ≤ 5.5° (median over the training shapes; per shape reported) |
  | spin | ≤ 3.0 rad/s |
  | position | ≤ the batch observer's, per shape (the absolute 10 mm waits for step 3) |
  | calibration | 1σ coverage 55-80 %, 2σ 90-98 % |
  | evidence accumulates | errors after 4 sub-windows below those after 1 |

## 6. Not part of this design

- **Improving the batch observer as a goal**, for example a fixed-point loss on its glimpse: it
  stays the baseline and the first guess.
- **A classical corner or edge detector as the front end, or a fixed corner bias:** 66 % of its
  detections lie on the background.
- **Fusing independently fitted sub-windows:** fails in the geometry test.
- **Measuring orientation as a correction of the prediction** (archived belief design): replaced
  by points followed by identity, which need no symmetry group and keep the measurement a
  measurement.
- **Spin from feature differences of overlapping windows** (same note): spin comes from the
  rigid trajectory through the points.
- **Gravity not built in** (same note): reversed on 3 December 2026; its magnitude is a law.

## 7. Decisions

Decided (4 December 2026):
1. **Camera motion from the static scene's points** (principle 4: one machinery for every body).
   Until step 3, position cannot reach 10 mm.
2. **K = 16 points** (a cube shows at most 7 corners at once), **sub-window S = 5 frames**
   (report 3-10).
3. **Data with sizes and stretches per trajectory at step 4.**
4. **Pass limits as tight as is realistic, set relative to what the images allow**, as measured
   without learning. Rule: limit = min(2 × classical reference, joint fit with unknown body at
   2 px). Computed and chosen for steps 1 and 2: orientation ≤ 5.5°, spin ≤ 3.0 rad/s
   (section 5).

5. **How the recursion starts** (step 0c): a 15-frame first fit now, which needs no learning
   and costs 0.15 s of delay; a learned single-view prior on the points is added from step 1
   to test whether it shortens that wait (it must reach ≤ 20 mm).

Open:
6. The crop: raw pixels at full resolution (about 64-96 px around the body) or stride-2 maps.

## 8. Code

| part | where | state |
|---|---|---|
| belief, prediction, update by Bayes' rule (per-frame pose) | `models/belief.py` | built (18-dim error-state filter) |
| loop: predict, look, measure, update, latent; forward and backward | `models/recursive_observer.py` | built for the glimpse pose measurement; step 2 replaces measure and update |
| sub-window fit with prior at its own time, scale-free coordinates | `evaluation/trajectory_fit.py` | built, NumPy/SciPy, true points; step 0 extends it, step 2 ports it to a differentiable form |
| first guess | `models/observer.py` (batch observer) | built; `runs/v2_batch_probed` |
| sub-window fit with the body's points and inertia unknown; recursion with priors on the points | `evaluation/structure_fit.py` | built, NumPy/SciPy (steps 0 and 0c) |
| measuring stick for points | `evaluation/classical_features.py` | built; scoring against projected true corners |
| classical reference: tracks, rigidity split, fit with the body unknown | `evaluation/classical_reference.py` | built (step 0b) |
