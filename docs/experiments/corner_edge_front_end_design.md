# Design note: a corner and edge front end for the trajectory fit

Status: **record, 4 December 2026.** The measurement (sections 5, 5a) is the record. The design
of sections 3 and 4 is superseded by `docs/observer_architecture.md`: points are learned through
a fixed-point loss, and classical channels are an ablation only. Branch `recursive-observer`.
Background: the geometry test (`trajectory_fit_ceiling_plan.md`, section Outcome) and
`docs/archive/seeing_rigid_bodies.md`.

## 1. Why

The geometry test showed that if body-fixed points are found to about 1 px and followed across
frames, one rigid-body trajectory fitted to them gives orientation to 1.0° and spin to
0.35 rad/s on the training shapes. The batch observer reaches about 35° and 8.7 rad/s on the same
windows. At 2 px the fit still gives 2.0°, at 4 px 4.0°. The information is in the frames; what is
missing is a front end that delivers such points. Corners and edges of the body are the obvious
candidates. The question is how to bring what is known about detecting them into a learned
network without falling back on a hand-built image-processing pipeline (rejected in
`roadmap.md` section 5).

## 2. What classical edge and corner detection offers

From the lecture notes on edges and corners (Huttenlocher, Cornell CS664, 2003) and the work they
summarise:

- **Edges** are sudden intensity changes, found as maxima of the gradient of a Gaussian-smoothed
  image (Canny: the derivative of Gaussian is optimal for a step edge), thinned by non-maximum
  suppression and kept by hysteresis thresholds.
- **Corners** are regions where the intensity changes in two directions: both eigenvalues of
  the 2×2 scatter matrix of gradients (the structure tensor), summed over a small window, are
  large (Harris; KLT/Shi-Tomasi use the smaller eigenvalue).
- **Causes of edges:** a change of surface normal, of depth, of surface marking or of
  illumination. The first three are what the body is; the last is not.
- **Corner detectors also fire on textured regions.**

Four consequences for this project:

1. **Not every edge is body-fixed.** Normal edges (polyhedron edges) and markings are fixed to
   the body. Depth edges (the outline) are body-fixed for a polyhedron but not for a smooth body:
   the outline of the sphere slides over its surface as it turns, so it gives position and size,
   never rotation. Shadows and highlights move with the light.
2. **The structure tensor is a measurement's information.** Two large eigenvalues (a corner)
   constrain a point in two image directions, one (an edge) only across the edge (the aperture
   problem), none (a flat region) nothing. Its 2×2 matrix is the weight a least-squares solver
   needs for that point. Corners and edges enter the fit in one formalism.
3. **Texture is a hazard and an asset.** The polyhedra get random textures per render and the
   rooms are textured, so a fixed corner score fires on texture. Texture corners on the body are
   body-fixed and track the body perfectly; texture corners on the background do not. Rigidity
   tells them apart, a fixed detector cannot.
4. **Resolution.** The observer's glimpse crops the stride-8 feature maps: a 33 px body is about
   4 × 4 cells. Corners to 1-2 px need the crop read at full resolution.

## 3. Proposed front end

| part | what it is |
|---|---|
| crop | full-resolution RGB crop (about 64 × 64 px) where the belief predicts the object, not a crop of the stride-8 maps |
| crop network | small CNN at stride 1-2; the first layer may include fixed derivative-of-Gaussian filters and the structure tensor's eigenvalues as extra channels |
| outputs | K point heatmaps and an edge map with direction, a descriptor per point |
| points | sub-pixel coordinates by soft-argmax; per point a 2×2 information matrix from its local structure tensor and the heatmap's sharpness |
| attention bias | point logits = learned logits + β · log(corner score), β learned (may go to zero) |
| solver | the trajectory fit of the geometry test, with point and edge residuals weighted by their information |

Training signals, from scaffold to label-free:

1. **Scaffold:** projected true corners and edges as heatmap targets (simulation only; judged on
   the held-out box).
2. **Solver loss:** the state error after the differentiable fit.
3. **Rigidity, without labels:** a point that does not move with the fitted rigid trajectory (a
   shadow, a highlight, a background corner) leaves a large residual and loses weight.

The separate glimpse CNN that failed before (`models/glimpse.py`: 127° orientation) was trained
only by the pose loss, one ambiguous number per frame. Here the targets are dense and local and
the pose comes from geometry.

## 4. Options and expected value

| option | what changes | expected value |
|---|---|---|
| A. edge and corner channels or an attention bias in the current observer | a prior on where to look; output, resolution and fusion unchanged | small: a CNN's first layers learn such filters; the current errors come from resolution, the pose-regression output and per-frame fusion |
| B. point and edge heads on a full-resolution crop, fitted by the solver | output becomes geometry; frames are combined by one rigid trajectory | large if points reach a few pixels with identities kept: the geometry test's ceiling is 30 times better in orientation |
| C. B with the classical bias (fixed filters, structure-tensor weights, corner-score bias) | B plus the priors of section 2 | uncertain: worthwhile if classical corners land on true corners more often than on texture (section 5) |

## 5. Measurement: what do classical detectors find in these renders?

**Question.** On the rendered frames of the geometry test's windows, how accurately and how
selectively do classical corner and edge detectors find the projected true corners and edges of
the body? This tests whether 1-2 px is attainable from these images and whether a corner score is
informative enough to bias attention.

**Method.**
- Windows: the 300 windows of the geometry test (60 per shape, box held out), all 20 context
  frames. Truth: corners and edges projected with the simulator's poses and the true camera;
  visible when a face they lie on faces the camera. Crop: around the projected body, its image
  radius plus 6 px.
- Corners: colour structure tensor (derivative-of-Gaussian gradients, σ = 1 px, summed over RGB,
  window σ = 1.5 px); score its smaller eigenvalue; non-maximum suppression in 5 × 5 px; keep
  scores above 5 % of the crop's maximum; refine each to sub-pixel by the gradient-orthogonality
  (Förstner) estimate in a 7 × 7 px window. A detection matches a visible true corner within
  3 px.
- Edges: colour gradient (largest eigenvalue of the unsmoothed tensor) and its direction,
  non-maximum suppression across the edge, hysteresis at 10 % and 20 % of the crop's maximum,
  sub-pixel by a parabola across the edge. Visible true edges are sampled every pixel; a sample
  matches an edge pixel within 2 px whose direction is within 20° of the true one.
- Polyhedra only for matching (cube, pyramid, tetrahedron, box). The sphere has no corners; its
  detections are counted on the body and on the background.

**Reported per shape.** Corners: recall (visible corners matched), median and 75th percentile of
the matched error (px), mean signed offset (a convention check), and where the detections lie:
on a true corner, elsewhere on the body (texture, shading), on the background. Edges: recall,
median distance across the edge, and the share of edge pixels on a true edge.

**Reading, fixed before running.**
- If matched corners lie within 1 px (median) and at least 70 % of visible corners are found,
  1-2 px points are attainable from these images, at least where corners are visible.
- If fewer than 30 % of corner detections lie on a true corner, a fixed corner score mostly
  points at texture and background: a fixed bias alone (option A) is not worth it, and selection
  has to come from learning and rigidity (options B, C).
- These numbers guide the design; they are not a decision to train.

## 5a. Outcome (4 December 2026)

Run: 300 windows, 6000 frames, finished; output in
`runs/v2_batch_probed/classical_feature_baseline/` (`summary.json`, `examples.png`). The mean
offset between matched corners and the projected truth is at most 0.03 px per axis, so the
projection and frame conventions agree.

| shape | corner recall | matched corner error, median / p75 (px) | detections per frame | on a true corner | elsewhere on the body | on the background | edge recall | edge distance, median (px) | edge pixels on a true edge |
|---|---|---|---|---|---|---|---|---|---|
| cube | 79 % | 0.39 / 0.61 | 15.2 | 36 % | 9 % | 56 % | 86 % | 0.24 | 48 % |
| pyramid | 85 % | 0.38 / 0.64 | 20.3 | 19 % | 7 % | 74 % | 87 % | 0.23 | 31 % |
| tetrahedron | 88 % | 0.33 / 0.57 | 12.7 | 26 % | 7 % | 66 % | 88 % | 0.26 | 37 % |
| training polyhedra | 83 % | 0.37 / 0.61 | 16.1 | 26 % | 7 % | 66 % | 87 % | 0.24 | 38 % |
| box (held out) | 78 % | 0.39 / 0.61 | 17.5 | 31 % | 7 % | 63 % | 86 % | 0.24 | 45 % |
| sphere | – | – | 9.5 | – | 62 % | 38 % | – | – | – |

**Reading against section 5.**

- **Localisation: yes.** Matched corners lie 0.37 px from the truth (median; within 1 px) and 83 %
  of visible corners are found (at least 70 %). Points of 1-2 px are attainable from these
  images where corners are visible; a classical detector is at 0.4 px.
- **Selectivity: no.** Only 26 % of corner detections lie on a true corner (below 30 %); 66 % lie
  on the background. A fixed corner score mostly points at the textured room, so a fixed bias
  alone (option A) is not worth it; selection has to come from learning and rigidity.

Not fixed before the run, reported as an observation: on the body itself, detections are mostly
true corners (26 % against 7 % elsewhere on the body, i.e. 78 % of on-body detections). The
problem is telling body from background, which the belief's predicted silhouette and rigidity
address, not finding corners on the body. The background share depends on the crop: the square
crop around the body's image radius contains much background. Edges behave alike: 87 % of true
edge length is found at 0.24 px, but only 38 % of edge pixels lie on a true edge. The figure
shows faint edges between faces of similar brightness (missed), and busy room textures (most of
the false detections).

## 6. Risks

- Identity across frames: at 1.2 turns per window corners disappear and reappear; descriptors and
  the belief's predicted projection must re-identify them (motion per frame stays below half the
  smallest symmetry angle, so the prediction is local).
- Small bodies: at 1.4 m a 0.1 m body spans about 24 px; corners are a few pixels apart from the
  next edge.
- The sphere has no corners: rotation must come from its pattern.
- Real cameras add blur and noise that the renders lack.

## 7. Related work (cited from memory, not checked in this session)

- Harris and Stephens (1988), a combined corner and edge detector; Shi and Tomasi (1994), good
  features to track; Canny (1986), edge detection; Förstner and Gülch (1987), sub-pixel corner
  location.
- SuperPoint (DeTone, Malisiewicz, Rabinovich, 2018): a learned corner detector with descriptors,
  pre-trained on synthetic polyhedra with known corners.
- HED (Xie and Tu, 2015): learned edge detection.
- Model-based edge tracking: RAPiD (Harris, 1990s) and Drummond and Cipolla (2002) fit an SE(3)
  pose to image edges by searching along the normals of the projected model edges.
