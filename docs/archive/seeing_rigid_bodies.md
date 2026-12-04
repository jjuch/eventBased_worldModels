# Seeing a rigid body: lessons from perception, photography, tomography and state estimation

> **Archived 4 December 2026.** The literature is maintained in
> `reports/261203_observer-probes/literature.tex` (chapter 2, with the outcome of the geometry
> test); the design that followed is `docs/observer_architecture.md`; the decisions of section 8
> are in `docs/roadmap.md`. Kept for history; not current.

Status: **discussion note, 3 December 2026; decisions in section 8.** Branch
`recursive-observer`. The geometry test of section 7 is planned in
`experiments/trajectory_fit_ceiling_plan.md` and implemented in
`ball_world_model/evaluation/trajectory_fit.py`.

The question: is there a better way to use the context frames than estimating each frame's pose
and fusing afterwards, which section 2 of `experiments/belief_observer_and_shape_state_design.md`
shows to be at best an incremental gain? Can the observer use depth, symmetry and the laws of
motion the way a human seems to, without markers and without a larger model?

Numbers below come from the probed batch observer (`runs/v2_batch_probed`, test split and held-out
box) and from the data's camera and object statistics; anything that is an estimate or an
assumption says so.

## 1. Summary

The context window is not 20 pictures of an object: it is **one rigid body, seen from many sides,
moving by one known law**. At the data's median spin (39 rad/s), the body turns 1.2 times in the
0.19 s window, so the window is close to a full multi-view scan. The observer throws most of this
away: it estimates each frame's pose on its own (per-frame errors of 14-35° and 27-39 mm) and
then smooths.

Fields that face the same problem solve it the other way round: they **explain all the data with
one model**. Tomography and cryo-EM reconstruct one 3D object from projections at unknown poses.
Bundle adjustment explains all images of a scene with one geometry. Human vision recovers 3D
structure from motion through the rigidity of the object (the kinetic depth effect). The
proposal that follows from them:

> Fit one SE(3) trajectory of one body (about 20 numbers, plus scale and shape) to the features
> of all context frames jointly, through the pinhole projection and the rigid-body equations.
> Learned perception supplies per-frame features and is memoryless; all memory and all coupling
> between frames is physics.

This keeps SE(3) in the latent, gives the belief (covariance) for free, makes each frame's
evidence independent by construction (the same image always gives the same features), and
replaces most of the network's temporal machinery by a small differentiable solver. Idealised
error estimates (section 4.4) suggest an order of magnitude on spin and orientation. They assume
features that can be located to about a pixel. Whether a learned front end delivers that is
the open question, and a geometry-only test without any training can answer most of it first
(section 7).

## 2. The two problems, made precise

### 2.1 Depth and size

- **Depth barely changes the image.** A 0.1 m body at the median distance (1.02 m, focal length
  341 px) spans 33 px. One pixel of apparent size is 3 % of the distance, about 30 mm. A 10 mm
  depth error is a third of a pixel of size. The current per-frame position errors (27-39 mm,
  mostly along the ray) correspond to roughly one pixel of size error per frame.
- **And size is unknown.** The image fixes distance in units of the body's size, never in
  metres. With one size per training shape, the network learned the sizes, and on the box (not
  trained) it decoded the size 5.5 % too small and placed the box 7.3 % too close.
- **A correction: the dynamics do not need the mass.** Free flight is the same for every mass
  (the equivalence principle). Impact on a static wall depends on the geometry (where the
  body touches), the inertia per unit mass (which grows with size squared) and the contact
  parameters. Mass enters only as a ratio between two moving bodies. So a scale error corrupts
  contact through geometry and through the spin response to an impulse (which scales as one
  over size), not through mass.

So depth has two separate limits: **precision** (sub-pixel edges are needed; more measurements
must be combined) and **ambiguity** (a metric ruler is needed; more measurements of the same kind
do not help).

### 2.2 Orientation

- **The regime is nearly orthographic.** The body subtends about 6° of the view, and its front
  and back differ in distance by about ±5 %. Under orthographic projection the motion of a
  rigid body's outline is consistent with two 3D interpretations, mirror images in depth.
  This is the spinning-dancer illusion: a silhouette with no depth cues, and observers who flip
  between clockwise and anticlockwise. It is a property of the projection, not a failure of the
  network. What breaks it is occlusion (which faces and edges are visible), shading under
  consistent light, and strong perspective.
- **Symmetric bodies have no absolute orientation,** but they do have an unambiguous rotation
  from one frame to the next, as long as the body turns less than half its smallest symmetry
  angle per frame (cube: 45°, against at most 40° per frame at the data's maximum spin).
  Absolute orientation is global and ambiguous; relative rotation is local and unambiguous. The
  observer currently regresses the ambiguous quantity in every frame, and its estimates jump
  between symmetric poses in 9-24 % of consecutive frames.
- A per-frame orientation error of 14° on a 33 px cube is about 4 px of corner displacement. A
  feature front end good to about 1 px would give about 3-4° per frame before any fusion.

### 2.3 What one window contains

| quantity (test split) | value |
|---|---|
| mean spin over the window, median | 39.4 rad/s |
| rotation within the 0.19 s window | median 1.2 turns, 10th percentile 0.7 |
| object distance | median 1.02 m (10-90 %: 0.67-1.37 m) |
| body size in the image | about 33 px at the median distance |
| fall under gravity within the window | 0.18 m (plus the throw) |

Within one window the body shows almost all its sides, and falls by almost twice its own size.
Both are information the per-frame regression cannot use: the first is a multi-view scan, the
second a metric ruler.

## 3. What other fields know

### 3.1 Human vision

- **Structure from motion.** Wallach and O'Connell (1953) showed that the shadow of a rotating
  wire object looks flat when still and three-dimensional when it turns (the kinetic depth
  effect). Ullman (1979) proved that a few views of a few points of a rigid body determine its
  structure and motion under orthographic projection, up to a mirror reflection in depth. The
  brain uses rigidity as a constraint across time, not a pose per moment.
- **Bistability is the reflection ambiguity.** The spinning dancer flips because a silhouette
  under near-orthographic projection is consistent with two motions. Troje and McAdam (2010)
  showed that observers resolve it with a prior, a preference for viewpoints from above. The
  brain keeps two hypotheses and chooses by prior when the evidence is equal.
- **Inverse graphics with a fast first guess.** Yildirim et al. (2020) model face perception as
  a feedforward network that inverts a 3D graphics model in one pass. The model explains the
  hollow-face illusion and maps onto a face-processing circuit in the primate brain. Recognition
  gives a fast estimate of the 3D causes of an image; analysis by synthesis can refine it.
- **An internal model of gravity.** Astronauts in weightlessness start catching movements too
  early (McIntyre et al., 2001): the brain predicts with 1 g. Watson et al. (1992) proposed that
  gravity's known acceleration is a cue to absolute distance and size. Hecht et al. (1996) found
  that people can use it, but less well than they could and with more weight on average
  velocity. The information is in the image even if humans use it poorly.
- **Noisy Newton.** Sanborn, Mansinghka and Griffiths (2013) explain people's apparent biases in
  judging collisions as exact Newtonian mechanics combined with noisy perception by Bayesian
  inference. This is this project's design (exact SE(3) dynamics, uncertain perceptual state)
  stated as a theory of human physical reasoning.
- **Shading alone does not fix relief.** Belhumeur, Kriegman and Yuille (1999): under unknown
  lighting, a surface and a flattened or deepened version of it (the generalised bas-relief
  transformation) give the same set of images. Small motions do not resolve it; only large
  changes of view do. A spinning body provides exactly those large changes of view.

**Lesson:** humans do not estimate pose frame by frame. They hold a 3D model of the object,
explain its motion as rigid, use priors only for what the evidence leaves open, and keep both
hypotheses where the projection is ambiguous.

### 3.2 Photography and film

- **Forced perspective** (the Ames room, miniatures shot as full-size sets) works because size
  and distance cannot be separated in one image. Film-makers sell scale with cues the image does
  contain: **defocus** and **motion**. Held et al. (2010) showed that the pattern of blur alone
  changes perceived absolute size and distance, which is why tilt-shift photos look like
  miniatures. Depth of field depends on absolute distance, so blur is a metric cue. Miniature
  effects in films are also shot at high frame rates so falling debris looks heavy: viewers read
  scale from how fast things fall, which is the gravity ruler again.
- **Motion blur** in one exposure is the velocity times the exposure time, a velocity measurement
  in a single frame.
- **Stacking.** Astrophotography aligns many short exposures by the known motion of the sky and
  adds them (shift-and-add). With the right motion the stack is sharp; with the wrong one it
  blurs. The sharpness of the aligned stack scores the motion. Event cameras use the same idea:
  contrast maximisation (Gallego et al., 2018) finds the motion that makes warped events align
  into the sharpest image, with no labels and no feature matching.

**Lesson:** our renders are ideal pinhole images with no defocus and no motion blur, so two
metric cues a real camera has are absent by construction. More important, stacking says how to
use a window: align all frames under one candidate motion and score the alignment.

### 3.3 Tomography and cryo-electron microscopy

Cryo-EM reconstructs a molecule from tens of thousands of noisy 2D projections at **unknown
orientations**, often of **symmetric** particles, and of **structures that vary**. The field
learned:
- pose is a latent variable to infer per image, against one 3D model in the particle's own frame;
- symmetry is handled in the model (a symmetric map), so the pose only needs to be found modulo
  the group;
- variation in shape is better modelled as a continuous low-dimensional manifold than as a few
  discrete classes. cryoDRGN (Zhong et al., 2021) learns a per-particle latent decoded by a
  network into a 3D density, replacing "3D classification". This is the cryo-EM version of the
  question about the shape latent: shapes are not separate classes.

**Lesson:** the window is a tomographic series of one body. Reconstruct it once, in its body
frame, and explain each frame as a projection of that model at a pose on one trajectory.

### 3.4 SLAM and state estimation

- **Filtering or optimisation.** Strasdat, Montiel and Davison (2010), "Real-time monocular
  SLAM: why filter?": for the same compute, jointly optimising a few keyframes (bundle
  adjustment) is more accurate than filtering, which summarises the past in a Gaussian too
  early. The field moved from EKF-SLAM to sliding-window optimisation with the old states
  marginalised into a prior.
- **Differentiable least squares** is a standard layer: Theseus (Pineda et al., 2022), and the
  dense bundle-adjustment layer of DROID-SLAM (Teed and Deng, 2021), train the features through
  a few Gauss-Newton steps. With implicit differentiation, the gradient does not even need the
  unrolled iterations.
- **Gravity as the metric scale.** GraviCap (Dabral et al., 2021) recovers metric scale from
  monocular video by fitting free-flight trajectories (initial position and velocity, gravity
  direction, focal length) over many frames jointly. Scale from free fall is established;
  orientation, spin, unknown shape and contact are not part of that work.
- **Inertia from rotation alone.** Spacecraft attitude estimation identifies a tumbling body's
  inertia from its attitude history through Euler's equations: only up to a common factor, and
  not at all for spin about a principal axis. Found in a recent preprint on attitude-only
  inertia estimation (Kobayashi and Putkaradze, 2026); I have only its abstract.

### 3.5 Object pose estimation and tracking

- **Distributions over rotations instead of one answer.** Implicit-PDF (Murphy et al., 2021)
  scores any candidate rotation given the image and represents the full set of symmetric poses
  without being told the symmetry.
- **Particle filters for pose.** PoseRBPF (Deng et al., 2019) samples translations and keeps a
  discretised distribution over rotations per particle, which tracks symmetric objects without a
  predefined symmetry.
- **Keypoints learned for pose, without labels.** KeypointNet (Suwajanakorn et al., 2018) learns
  3D keypoints as latent variables optimised for recovering the relative pose between two views,
  and beats a supervised baseline. This is the training signal for body-frame points.
- **Unknown objects.** BundleSDF (Wen et al., 2023) tracks the 6D pose of an unseen object while
  reconstructing it as a neural object field, jointly with pose-graph optimisation. It needs RGB-D
  video and has no dynamics.
- **Render and compare** (DeepIM, FoundationPose; report, section 11): iterative refinement
  by comparing a rendering of the model at the current pose with the image.

### 3.6 Differentiable physics with rendering

gradSim (Murthy et al., 2021) recovers mass, friction and elasticity from video by differentiating
through simulation and rendering together. Physically embodied Gaussian splatting (Abou-Chakra
et al., 2024) runs a particle-based physics model and renders it with Gaussians; differences
between the rendered and observed images correct the physical state at 30 Hz, with three cameras.
Visual de-animation and Galileo (report, section 11) are the earlier analysis-by-synthesis
versions. These systems put physics inside the perception loop; none of them targets a monocular
rigid-body world model with unknown shapes.

## 4. The idea: explain the whole window with one motion of one body

### 4.1 The parts

| part | what it is | learned or law |
|---|---|---|
| body model | K points in the body frame (on edges, corners, texture) with appearance descriptors, plus the shape code (extent, inertia) and one scale s | learned per window from the images; shape family through a continuous latent (3.3) |
| per-frame perception | feature maps of each frame alone; no recurrent state | learned, memoryless |
| trajectory | pose and twist at one frame, linear acceleration, torque-free Euler equations with the inertia | law (SE(3) kinematics, rigid-body equations) |
| projection | pinhole camera, the camera poses of the camera pathway, visibility (a point is seen when its surface faces the camera) | law |
| solver | a few Gauss-Newton or Levenberg-Marquardt steps on the trajectory, scale and shape, minimising the mismatch between projected body points and each frame's features | law (least squares), differentiable |
| first guess | the current batch observer | learned (the "fast inverse graphics" of 3.1) |
| uncertainty | the inverse of the solver's Gauss-Newton Hessian at the optimum (Laplace) | law |

The parameters solved per window: 6 (pose) + 6 (twist) + 3 (linear acceleration, or gravity
when the ruler is allowed) + 1 (scale) + a few shape numbers. That is about 20 numbers against
about 2 × K × 20 measured image coordinates. With K = 8 visible points, that is 320 numbers.

### 4.2 Why this addresses both problems

- **Orientation and symmetry.** Each point is followed from frame to frame, where the motion is
  small and the match is local. Absolute orientation is solved once for the whole window. For a
  symmetric body every symmetric pose fits equally well, and that does no harm because the body
  model is itself symmetric. No symmetry group is needed at inference.
- **Bistability.** The reflection ambiguity becomes two local minima of one cost. Starting the
  solver from both mirror hypotheses (and from a few symmetric or spin-direction alternatives)
  and keeping the lower cost is the explicit version of the brain's two hypotheses. Visibility
  decides between them: in the mirrored solution the faces predicted visible are the ones the
  image does not show.
- **Depth precision.** Size is measured from every edge in every frame, not from one regression
  per frame.
- **Depth ambiguity.** If gravity's magnitude is allowed as a known constant (section 6), the
  trajectory's curvature fixes the metric scale independently of the shape, as in GraviCap.
- **Independence.** Each frame enters only through its own features, a fixed function of that
  image: the same picture always gives the same evidence. The Kalman and least-squares
  assumption of independent measurement errors then holds by construction, as far as pixel noise
  goes. That is not true of the recurrent observer, where the latent that sets each measurement
  has seen the earlier frames.

### 4.3 What happens to the belief and the Kalman filter

They stay, with a different role. Within a window, joint optimisation is the smoother, which
is the "why filter?" lesson. The solver's Hessian is the belief's inverse covariance. Across
windows, or through a contact, the previous window's belief becomes a prior term of the next fit:
the recursive (Kalman) form of the same likelihood. A contact shows up as residuals that one
smooth trajectory cannot explain, which is the forward-backward test of R1 in another form.

### 4.4 How much better could it be? (idealised)

Least-squares error of N = 20 equally spaced frames, with independent image noise σ per point
and frame:

| quantity | estimate | value at σ = 1 px | now |
|---|---|---|---|
| spin, from one point at 17 px from the centre (5 cm at 1 m) | σ_ω = (σ/17) · √(12 / (N(N²-1))) / dt | 0.23 rad/s per point; 0.1 rad/s with 4 visible points | 7-9 rad/s median |
| orientation (window average, modulo symmetry) | σ_θ ≈ (σ/17) / √(points × frames) | about 0.4° with 4 points | 14-35° |
| depth with the gravity ruler (image curvature against g, centroid noise σ) | σ_Z / Z = σ · √(720 / (N(N²-1)(N²-4))) / dt² / (f g / Z) | 4.6 % per pixel of centroid noise (centroid of many edge points: well below a pixel) | 7 % on the box, unknown on new sizes |
| depth from size with the size known | σ_Z / Z ≈ σ_size / 33 px / √(frames × edges) | under 1 % (3 % per frame, 20 frames, 4 edges) | 3 % per frame |

These are ceilings. They assume:
- the points can be found to about a pixel and matched across frames;
- each point is visible for much of the window (occlusion roughly halves the count);
- the camera's own motion is known;
- the solver lands in the right minimum.

None of these is shown yet. Even a factor of ten worse than the ceiling would still beat the
current spin and orientation errors.

### 4.5 Delay, observability and many points

- **Delay.** A fit over the last 20 frames still estimates the state at the newest frame, so it
  adds no lag in steady state. It costs latency at the start (20 frames = 0.2 s before the first
  estimate), at every contact (the smooth trajectory must restart), and in compute. Hence the
  recursive form (section 4.3) with short sub-windows of a few frames: each update waits only
  for its own frames, and the belief carries what earlier ones showed. Accuracy is reported
  against the number of frames used.
- **Observability is bounded by the frame rate, like aliasing.** With a fixed sampling time, a
  body that turns more than half its smallest symmetry angle between frames cannot be followed:
  a cube at 100 fps above about 78 rad/s (45° per frame), a tetrahedron above about 105 rad/s,
  a body without symmetry above about 314 rad/s (180°). This is the Nyquist limit of the
  orientation signal. Faster motion lies outside the test, as a frequency above half the
  sampling rate lies outside what a sampled signal can represent. The geometry test reports its
  errors against rotation per frame relative to this limit.
- **Many rigidly connected points beat one point's pixel accuracy.** The distances between a
  rigid body's points cannot change, so K points measured to σ px each fix about 7 numbers (pose
  and scale) from 2K coordinates per frame. The pose error then falls roughly as σ/√(2K) per
  frame and further over frames. Sub-pixel accuracy of the whole body follows from rigidity, not
  from sub-pixel accuracy of any single feature. For an unknown shape the distances are unknown
  too, but they are the same in every frame, so every frame adds information about them.

### 4.6 Size

It is smaller than the current observer:
- the shared frame encoder stays (0.58 M parameters);
- keypoint and descriptor heads are added;
- the temporal mixers, motion encoders and per-frame pose and twist heads are removed;
- the solver has no parameters.

## 5. What is new relative to existing work

| work | has | lacks for this problem |
|---|---|---|
| GraviCap (2021) | metric scale from free flight over many frames, monocular | orientation, spin, shape; point-like objects |
| BundleSDF (2023) | unknown object, joint model and pose optimisation | needs depth; no dynamics, no prediction |
| PoseRBPF (2019), Implicit-PDF (2021) | symmetric objects, multimodal rotations | known objects; no dynamics or scale |
| gradSim (2021), embodied Gaussians (2024) | physics inside the perception loop | system identification by full rendering (slow); several cameras; no learned shape family |
| spacecraft attitude-only inertia estimation | inertia from torque-free motion | attitudes given; one known body |
| cryoDRGN (2021) | continuous shape latent, poses at unknown orientations | static structures, no dynamics |
| this project now | learned observer with an SE(3) state, shape latent, rollout | per-frame regression; uses neither rigidity across frames nor a metric ruler |

I found no work that fits, from monocular RGB, the SE(3) trajectory of an unknown rigid body from
a continuous shape family (including spin, inertia and metric scale) as the observer of a
learned world model that feeds a contact model. That is a statement about what I found, not proof
that it does not exist.

## 6. Risks and assumptions that may not hold

- **Fast spin and local minima.** At 40° per frame, a poor first guess can lock onto the wrong
  rotation (aliasing). The batch observer's first guess (14-35° per frame) may not be inside the
  basin; multi-start helps; section 7 measures it.
- **Correspondence across views.** At 1.2 turns per window every point disappears and reappears.
  Descriptors must recognise the same corner from another side, or each point contributes only
  while it is visible (fine for the least squares, but fewer residuals).
- **Learning the body model from one window.** BundleSDF builds its model from many RGB-D frames.
  With one RGB window, the shape family (support-function latent, corners) has to carry the
  geometry, and only the appearance comes from the window.
- **The camera's translation is currently not recovered** (report: position R² about 0). The
  gravity ruler measures the object's acceleration relative to the static scene, so it needs
  the camera's acceleration. With static cameras (20 % of windows) the test is clean.
- **Gravity as a ruler versus the project's rule.** CLAUDE.md excludes gravity as a force law from
  the network and the losses. The argument to reconsider: by the equivalence principle, free fall
  is the same for every body. It is a universal law, not an object-specific fact, and so falls
  under the project's own criterion for what may be built in. Aerodynamic forces break it for
  light or fast-spinning objects; the residual of the fit shows when. The decision is the
  author's.
- **Contacts.** One smooth trajectory per window holds only between contacts; windows with
  contact need either a split at the impact or the contact model inside the fit.
- **Rendering realism.** Defocus and motion blur are absent from the renders. Real cameras add
  them as cues, but also as problems, such as smeared corners at 2 m/s surface speeds.

## 7. A first test without training

Before any learned component, test whether the geometry delivers. This costs hours of CPU and
no GPU training.

- **Setup.** On the test windows: take the true body vertices and edge points and project them
  with the true camera poses. Keep only visible points. Add image noise σ ∈ {0.5, 1, 2, 4} px
  and drop detections at random.
- **Fit.** The trajectory (pose, twist, acceleration or gravity, scale), by Levenberg-Marquardt
  over all 20 frames:
  - started from the batch observer's saved estimates, the real first-guess distribution;
  - with and without multi-start;
  - with the size known, unknown, and unknown with the gravity ruler.
- **Report.** Spin, orientation modulo symmetry, position along and across the ray, the share of
  wrong minima, and the Laplace covariance's calibration.
- **Decision rule (to fix before running).** Proposal: if at σ = 1 px the fit reaches spin
  ≤ 1 rad/s, orientation ≤ 3° and position ≤ 10 mm (with the ruler, static cameras), a learned
  front end is worth one training run. If not, the reason (minima, occlusion, scale) says what to
  change before any GPU time.

The training run that would follow:
- per-frame corner and edge heatmaps with descriptors, trained through the solver with a
  window-level loss against the true trajectory;
- the vertex scaffold of `data_v2_and_point_latent_design.md` as an auxiliary;
- compared with `v2_batch_probed` at equal data and seed.

## 8. Decisions (3 December 2026)

1. **Both, joined.** Fit a trajectory to a few frames, then to the next few, and correct the
   belief with each: physics is the expectation, the fit of the new frames the correction. The
   belief left by one sub-window is the prior of the next fit. Within a sub-window, the joint fit;
   across sub-windows, the recursion.
2. **Gravity's magnitude may be used as a known constant.** Its direction is estimated.
3. **The geometry test runs** (plan: `experiments/trajectory_fit_ceiling_plan.md`).
4. **Blur is deferred:** whether it is a feature or a bug of perception is open. **Depth maps
   are excluded** as input: they do not exist for an unknown object, and humans have none.

A synthetic check before the real run supported decision 1 in a specific form. Sub-windows of 5
frames fitted independently and fused afterwards fail: 5 frames alone can leave the scale
unbounded, and a Gaussian taken at a wrong minimum misleads the fusion. Fitted recursively, each
with the previous belief as prior (evaluated at the belief's own time, so the dynamics stay
exact), and with position and velocity in scale-free coordinates (the inverse-depth idea of
monocular SLAM, Civera, Davison and Montiel 2008), four sub-windows reached the joint 20-frame
fit with calibrated uncertainty.

## References

- Abou-Chakra, Rana, Dayoub, Sünderhauf (2024). Physically embodied Gaussian splatting: a
  realtime correctable world model for robotics. arXiv:2406.10788.
- Belhumeur, Kriegman, Yuille (1999). The bas-relief ambiguity. IJCV 35, 33-44.
- Civera, Davison, Montiel (2008). Inverse depth parametrization for monocular SLAM. IEEE
  T-RO 24(5), 932-945.
- Dabral et al. (2021). Gravity-aware monocular 3D human-object reconstruction (GraviCap). ICCV.
- Deng, Mousavian, Xiang, Xia, Bretl, Fox (2019). PoseRBPF: a Rao-Blackwellized particle filter
  for 6D object pose tracking. RSS; IEEE T-RO 2021.
- Gallego, Rebecq, Scaramuzza (2018). A unifying contrast maximization framework for event
  cameras. CVPR, 3867-3876.
- Hecht, Kaiser, Banks (1996). Gravitational acceleration as a cue for absolute size and
  distance? Perception & Psychophysics 58(7), 1066-1075.
- Held, Cooper, O'Brien, Banks (2010). Using blur to affect perceived distance and size. ACM
  TOG 29(2), 19.
- McIntyre, Zago, Berthoz, Lacquaniti (2001). Does the brain model Newton's laws? Nature
  Neuroscience 4, 693-694.
- Kobayashi, Putkaradze (2026). Estimation of spacecraft inertia tensor using attitude-only
  data from torque-free motion. arXiv:2608.08886.
- Murphy, Esteves, Jampani, Ramalingam, Makadia (2021). Implicit-PDF: non-parametric
  representation of probability distributions on the rotation manifold. ICML.
- Murthy (Jatavallabhula) et al. (2021). gradSim: differentiable simulation for system
  identification and visuomotor control. ICLR.
- Pineda et al. (2022). Theseus: a library for differentiable nonlinear optimization. NeurIPS.
- Sanborn, Mansinghka, Griffiths (2013). Reconciling intuitive physics and Newtonian mechanics for
  colliding objects. Psychological Review 120(2), 411-437.
- Strasdat, Montiel, Davison (2010). Real-time monocular SLAM: why filter? ICRA, 2657-2664.
- Suwajanakorn, Snavely, Tompson, Norouzi (2018). Discovery of latent 3D keypoints via end-to-end
  geometric reasoning (KeypointNet). NeurIPS.
- Teed, Deng (2021). DROID-SLAM: deep visual SLAM for monocular, stereo and RGB-D cameras.
  NeurIPS.
- Troje, McAdam (2010). The viewing-from-above bias and the silhouette illusion. i-Perception
  1(3), 143-148.
- Ullman (1979). The interpretation of visual motion. MIT Press.
- Wallach, O'Connell (1953). The kinetic depth effect. Journal of Experimental Psychology 45,
  205-217.
- Watson, Banks, von Hofsten, Royden (1992). Gravity as a monocular cue for perception of
  absolute distance and/or absolute size. Perception 21(1), 69-76.
- Wen et al. (2023). BundleSDF: neural 6-DoF tracking and 3D reconstruction of unknown objects.
  CVPR.
- Yildirim, Belledonne, Freiwald, Tenenbaum (2020). Efficient inverse graphics in biological face
  processing. Science Advances 6(10).
- Zhong, Bepler, Berger, Davis (2021). CryoDRGN: reconstruction of heterogeneous cryo-EM
  structures using neural networks. Nature Methods 18, 176-185.

Checked against publisher or arXiv listings in this session: all except Ullman (1979), Wallach and
O'Connell (1953) and Teed and Deng (2021), which are standard references cited from memory, and
the spacecraft inertia preprint (title, authors and abstract only). The claim about film-makers shooting miniatures
at high frame rates is common practice, not a cited result.
