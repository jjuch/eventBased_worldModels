# Roadmap: SE(3) latent world model

Living document. It records the design principles, the planned steps with acceptance criteria,
and ideas we considered and rejected. It is not a to-do list for code assistants: implement a step
only when asked.

## 1. Where we are

Stage 1 with a fixed camera showed that an observer trained on rendered RGB frames recovers the
SE(3) state of a marked ball: position 2.7 mm, orientation 0.6°, linear velocity R² ≈ 0.99,
angular velocity R² ≈ 0.99, linear acceleration R² 0.83–0.94, angular acceleration R² ≈ 0.92.
Learned acceleration beats a gravity-only rollout (16.9 vs 26.8 mm and 11.9° vs 34.6° after
140 ms). The kinematic-consistency loss acts as a regulariser.

Evaluating on a cube (`cube_tetr4`) exposed the limits of that formulation:

- Position failed by a 0.6 m offset along the viewing ray (9 mm sideways): the observer infers
  depth from apparent size, calibrated on one object. Monocular size and depth are ambiguous.
- Orientation (16° median) and angular velocity (R² 0.6–0.8) degraded although the markers were
  identical: the network used sphere-specific appearance, not only the markers.
- Targets were absolute world coordinates from one fixed camera, so the camera pose was memorised.
- The motion heads were not tied to the predicted poses and memorised per-trajectory constants.

The perception result stands. The formulation of the state was too narrow.

Since then (report v1.0, `reports/261129_anchor-frame-observer`, tag `step1-observer-report-v1.0`):
- The anchor-frame observer (A1) handles a moving camera: 5.0 mm and 1.1° on moving-camera test
  windows, gravity to 0.04°, camera pose to 2.5 mm. Object errors do not depend on camera motion.
- It does not handle background change. Trained on fixed room colours, its errors on the original
  open scene are 380 mm and 20°, and on randomised rooms 620 mm and 100°. The cause is partly the
  whole-image keypoints and partly the whole-image normalisation (both now documented).
- An object-centred read-out trained on randomised rooms (C) is the only configuration that is
  robust across the tested rooms: 10.2 mm and 2.1° on the open scene, 11.2 mm and 2.3° on randomised
  rooms, paired shifts of 5 mm. It narrowly misses the position limit (10 mm) set before the
  results, and costs about twice the error on familiar rooms.
- It does not transfer to a different object: on the 10 cm cube with the same marker directions, C
  places the object 270 mm too far along the viewing ray and has a 33° orientation error.
- The open checks for Step 1 are still open: fixed-camera A1 against A0 at equal seed and test
  windows, and A1's rollouts against gravity only.

Free-flight observer on the contact datasets (1 December 2026, plan and outcome:
`docs/experiments/free_flight_observer_plan.md`): one observer for sphere, cube, pyramid and
tetrahedron with walls as planes, a shape latent and a derived gap.
- Walls, gap and extent pass (normal 0.09°, offset 4.0 mm, gap 8.6 mm, extent below 1 mm);
  position 17.9 mm and orientation 3.9° miss. The held-out box: 61 mm, 15.5°, gap 20 mm.
- Three causes are specific and fixable, not reasons to drop the approach:
  - the following camera kept the object at 0.72–1.0 m, so depth barely varied (predicted depth
    follows the truth with slope 0.82, on the box 0.40) and cameras never rolled (gravity's x
    component was always zero);
  - turning a pixel position into metres is left to a network, which loses 3–6 px of the
    locator's 1.1 px accuracy;
  - spin acceleration is below the observation noise over 10 frames (precession changes spin
    by about 0.45 rad/s per frame; the spin error is about 8 rad/s).
- The shape latent was trained on true extent and inertia labels and the locator on the true
  projected centre of mass: object-specific facts given as labels, which an unseen shape does not
  have (principle 10).

## 2. Design principles

1. **Kinematics is hard-coded or enforced, dynamics is learned.** How a pose evolves under a twist,
   and how frames compose, holds for every rigid body and through contacts. So do the rigid-body
   (Newton–Euler) equations: how a force and torque change velocity and spin through mass and
   inertia, including the torque-free precession of a non-symmetric body. Forces (gravity's
   direction, air, contact) and object properties are learned. No force law in the network or the
   losses. The one known constant is gravity's magnitude, 9.81 m/s² (decided 3 December 2026):
   every body falls the same, so it is a universal law, and it is the metric ruler (principle 6).
2. **Relative to what, expressed in which coordinates.** Motion is measured relative to the static
   scene (inertial, where physics is simple) and expressed in observer-centred coordinates
   (observable, no world origin). Gravity is a property of the static scene, expressed in
   observer coordinates.
3. **No arbitrary choices in the targets.** No world origin, no starting camera pose. Each window
   uses its own anchor frame: the camera frame at the last context frame, frozen.
4. **Every body is a rigid body.** The static scene, the observer (camera) and each object are
   SE(3) bodies; they differ only in their dynamics prior: stationary, action-driven, or
   free flight plus contact. Ego-motion is the motion of the static scene seen from the camera,
   inverted.
5. **A body is an SE(3) state plus body-frame features.** Pose, twist and acceleration are what
   explain how a body's features (corners, edges, prints, or markers on a symmetric body) move in
   the image: a feature's image position is its body-frame position projected through
   camera ∘ ego ∘ object poses. The static scene's features drive ego-motion. The same body-frame
   features later describe contact geometry for the GNN. Markers are only a special case, and
   coloured markers are not used on new data: they are too specific to one rendering.
6. **Observable now, or a latent revealed by motion.** Appearance gives a prior; dynamics update
   it. Object size (hence depth scale), mass ratios, restitution, friction and the spin of a
   featureless sphere are latents with uncertainty, sharpened over time. Gravity fixes an object's
   metric scale through its free-fall curvature; contact links an object's scale to the scene's.
   Scale is per body: the static scene and ego-motion share one, each moving object has its own.
7. **Symmetry is not a problem.** For a symmetric body only orientation modulo its symmetry group
   is observable, and its dynamics have the same symmetry: absolute orientation is not needed.
   Evaluate with symmetry-aware errors. Spin stays observable while the rotation per frame is
   below half the symmetry angle (a cube at 100 fps: below about 78 rad/s). Only a continuous
   symmetry (a plain sphere) hides spin; there a generic surface texture makes it visible, as a
   seam does on a real ball.
8. **Own motion is the action.** In an action-conditioned world model, the observer's future motion
   is given (planned), not predicted by the physics. Object dynamics never need the camera motion.
9. **Structured part, free part.** Each body slot = SE(3) state (integrated by the dynamics) +
   free embedding (appearance, shape, features, uncertainty, physical latent `c`). The SE(3) state
   changes only through the dynamics network, which may read `c`, so the free part cannot quietly
   do the dynamics.
10. **Universal laws in, object-specific facts inferred.** Laws that hold for every rigid body and
    every calibrated camera (SE(3) kinematics, pinhole projection, Newton–Euler) may be built in:
    the network then does not have to approximate them separately for each shape. Facts that
    differ between objects (shape, size, centre of mass, inertia, material) are never inputs.
    They are latents inferred from images and motion. Their true values are privileged labels: a
    scaffold that must be replaceable by structural identities and future prediction, and the
    model is judged on shapes for which no such label was used.
11. **Delay is a cost.** Every frame an estimate waits for is latency in a closed loop. Accuracy
    is reported against the number of frames used, and short sub-windows updated recursively
    are preferred over long batch windows when they reach the same accuracy.
12. **RGB frames only.** No per-object depth maps or other inputs that would not exist for an
    unknown object; humans have none either. Depth comes from size, motion, gravity and the
    camera's own motion.

## 3. Three teaching signals

| signal | examples | where it works |
|---|---|---|
| privileged ground truth | anchor-frame poses, twists, accelerations of camera and object; gravity; wall planes | simulation only (scaffold) |
| structural identities | pose–twist and twist–acceleration consistency; pose composition; static points stay fixed in the anchor frame; gravity constant in the anchor frame; feature projection | everywhere, no labels |
| future-observation prediction | future frames or future features | everywhere, no labels |

Train with all three in simulation; keep the last two on real video.
Dynamics can be trained on simulator states without images, and perception trained to produce
the state the dynamics consume (privileged-teacher pattern). This lets contact work start before
perception is finished.

## 4. Steps

Each step changes one thing and has an acceptance test. Earlier datasets stay as regression tests.

### Step 0: frame change only (fixed camera)
Anchor-frame targets on `ball_magnus`. Accept: metrics match the world-frame runs.

### Step 1: anchor-frame observer with a moving camera (current)
Two bodies, camera and object, both in the anchor frame; gravity in the anchor frame; soft
pose–twist and composition losses. Data: smooth camera motion over a textured static scene,
including the hard cases (camera tracking the ball; camera moving with the ball) and a static
subset. Accept:
- fixed-camera subset matches step 0;
- object metrics do not degrade with camera motion (ego/object motion separated);
- gravity direction error reported, and rollouts in the anchor frame beat gravity-only.

Status: the first two criteria are met for moving camera (above); the fixed-camera comparison at
equal seeds and the rollout check against gravity-only are open. The background criterion
(robustness to room changes) was added by the background study and is not yet met: see C above.

### Step 2: scale as an explicit quantity
Scale-free translation (bearing + inverse depth, or units of object size) plus a metric scale per
body. Shape and size randomisation. Accept: on objects of unseen size, bearing and orientation hold
and the scale error shrinks over the window (gravity as a ruler).

### Step 3: features instead of markers
Objects with intrinsic asymmetry (printed faces, seams, unequal boxes) and plain symmetric objects.
Lift the image-space soft keypoints to body-frame features; add the feature-projection identity.
Accept: markerless objects reach marker-level accuracy where observable; symmetric objects are
scored modulo symmetry.

Proposed data (1 December 2026, details not yet decided): a dedicated free-flight dataset of all
shapes without coloured markers, with many orientations, spins and spin axes (including the
unstable intermediate axis of a box), longer free flight so gravity can act as a ruler, and
cameras that move independently of the object at 0.5–1.5 m with roll.

### Step 4: belief state
Recurrent observer with uncertainty (mean and covariance in the SE(3) tangent space, plus `c`),
updated every frame. Accept: uncertainty is calibrated and shrinks as motion is observed.

Decided form (1 December 2026): the body latent is a Gaussian belief over the SE(3) state
(pose, twist, acceleration), changed only by the exact SE(3) prediction and by Bayes' rule given
measurements, plus a learned recurrent latent that decides how the frames are read (measurements,
their noise, the process noise). Each frame: predict, crop where the prediction projects,
correct. The same filter runs backwards in time; where forward and backward estimates disagree,
the dynamics failed (a contact) or the state is not observable. The covariance is the confidence
(an update could stop once it is small enough). The observer and the forecaster share one
dynamics model.
- R1 (`docs/experiments/recursive_observer_plan.md`): the belief and recurrent latent with the
  current shape code, against the batch observer on free-flight shape datasets.
- R2: the shape code replaced by learned body-frame points with appearance descriptors; the pose
  measurement becomes the projection of those points (feature tracking on the object).

Revised direction (3 December 2026, `docs/seeing_rigid_bodies.md`): the measurement is not one
frame but a short **sub-window**. Memoryless per-frame features (body-fixed points) of a few
frames are explained by one rigid-body trajectory (exact kinematics, torque-free Euler
equations, gravity of known magnitude, the pinhole camera), fitted by differentiable least
squares. The fit's mean and information matrix are the belief; the next sub-window's fit uses it
as prior, evaluated at the belief's own time so the dynamics stay exact (fixed-lag smoothing).
Position and velocity are carried in scale-free coordinates with a separate log scale, so the
size-depth ambiguity stays a straight line in the belief. Physics is the memory; perception has
none. Many rigidly connected points fix a pose to well below one pixel each.
- First, without learning, the geometry test (`docs/experiments/trajectory_fit_ceiling_plan.md`):
  true body points with image noise, the fit's accuracy against frames used, noise and rotation
  per frame. A synthetic check before it showed that independently fitted sub-windows cannot be
  fused (one sub-window leaves the scale unbounded), while the recursive form reaches the joint
  fit with calibrated uncertainty.
- If the ceiling is good enough: a learned point front end with this solver, one training run.

### Step 5: contact
Wall planes from the static scene; contact GNN in the anchor frame over body-frame features;
restitution, friction and unseen spin as latents inferred from the bounce. Train the GNN on
simulator states first. Accept: post-contact rollouts beat a generic latent world model.

### Step 6: several objects and self-supervision
Object slots, object–object contact, future-observation losses, first real videos.

### Parallel experiments (tests of the central claim)
These run next to the steps above. They test whether the explicit state helps the prediction, and
they separate that question from perception.

**Experiment A: SE(3) dynamics with learned contact, across shapes** (plan:
`docs/experiments/a_rollout_plan.md`). On simulator states (no images): spinning sphere, cube, box,
pyramid and tetrahedron hitting walls and the floor, elastic to strongly inelastic. Ours: exact SE(3)
free flight plus a contact graph network whose impulses act through the rigid-body equations.
Against a FIGNet-style mesh graph network, a DreamerV3-style latent model and an ablation without
the impulse structure. Trained on sphere and cube; tested on unseen shapes, unseen restitution and
friction, fewer training trajectories and fewer context frames. It brings roadmap steps 3 and 5
forward in state space. Accept: the pass limits in section 7 of the plan, fixed before training.
Depends on: per-trajectory restitution in the MuJoCo backend.

**Experiment B: rollouts from images** (after A). The anchor-frame observer, followed by the SE(3)
rollout, against a pretrained video joint-embedding model (V-JEPA 2) with a pose probe, and against
an image-level version of M2 that receives the same pose labels. Accept: to be fixed after A.
Depends on: the Step 1 checks above, and the robustness question of C.

## 5. Considered and rejected

- **Comparing forecasters on free flight only:** free flight between impacts is nearly analytic
  (SE(3) step, gravity, a small spin force), so it does not test the claim; contact does (pilot of
  30 Nov 2026, summarised in the experiment plan).
- **LeWorldModel as the image-level reference:** it predicts a single summary vector per frame
  without any pose output, expects an action at every step, and uses 224 px ViT-tiny frames. It
  cannot give pose or velocity errors, so it does not answer the question. Replaced by the state-level
  baselines of experiment A and by V-JEPA 2 with a pose probe in experiment B. The submodule stays
  in `external/` only for reference.
- **World-frame targets with a moving camera:** world origin is unobservable; forces memorisation.
- **Object relative to camera only:** a moving camera adds fictitious forces to the dynamics.
- **One flat latent vector:** fixed object count, no shared dynamics, identity heads.
- **Fully unsupervised latent, hoping SE(3) emerges:** removes the research claim; auxiliary only.
- **Dense scene reconstruction in the latent:** physics needs a few contact surfaces, not depth maps.
- **Depth maps as input:** not available for an unknown object (principle 12).
- **Fusing independently fitted short sub-windows:** a 5-frame fit alone cannot fix the scale,
  and its Gaussian is wrong far from its own minimum (synthetic check, 3 December 2026). The
  sub-windows are fitted recursively instead, each with the previous belief as prior.
- **Relative accelerations as targets:** mix Coriolis and centrifugal terms of the camera into the
  object's dynamics.
- **A hand-built PnP or image-processing front end:** perception stays learned; structure lives in
  the state and the losses.
- **Force laws in the model (Magnus or drag coefficients as heads):** would fit this simulator,
  teach nothing general. At most an interpretability probe.
- **A constant-acceleration fit as the motion estimator:** wrong across contacts; evaluation
  diagnostic only.
- **A camera that follows the object at a fixed distance:** removes depth variation from the data,
  so depth is learned as a constant (free-flight observer, 1 December 2026). Cameras move
  independently of the object, at varying distance and with roll.
- **Coloured markers on every shape:** too specific; corners, edges and generic textures carry the
  orientation, and symmetric ambiguity is acceptable (principle 7).
- **Free equivariant features as the body-frame part:** vectors that rotate with the body but are
  not tied to points on it; nothing controls what they encode (a highlight would do).

## 6. Open questions

- **The body latent** (1 December 2026). Agreed: the latent is an SE(3) element plus a part that
  does not change under the group (body-frame quantities), and dynamics act only through the
  group. Decided: the body-frame part is a **learned set of body-frame points with a common margin
  radius**, compared against the shape code with decoders of the free-flight observer (baseline).
  The points' support function is `max_k u·p_k + r`; projected points tie them to the image;
  points near a wall are contact candidates; with uniform density (true in the simulator) their
  hull gives the inertia per unit mass. The parts are coupled, not separate zones: a point at
  distance `r` from the centre of mass moves at `|ω × r|`, so spin, size and the points' image
  motion must agree, and a point must stay fixed in the body frame across frames, which rejects
  features that do not move with the body (a highlight, a shadow). Rejected: features that
  merely rotate with the body without being points (no control over what they encode).
  Open: which signals replace the shape labels (consistency across frames, projection,
  prediction, the zero gap at an impact), how the body frame is fixed for an unseen shape (centre
  of mass as the point that moves on a parabola in free flight, principal axes from precession),
  whether points also carry an appearance descriptor, and how evidence is pooled over frames.
- **Training shapes for perception:** decided to keep the current five shapes.
- **Surface appearance:** polyhedra without markers, their texture randomised per render (as the
  rooms were) so that corners and edges, not a texture, carry the orientation. The sphere is the
  degenerate case (continuous symmetry, constant extent) but common, so it stays; it needs a
  pattern that breaks its symmetry. Open: one fixed pattern, or a random asymmetric one per render.
- **Glimpse resolution:** at 1.5 m a 10 cm object spans about 23 px, three cells of the stride-8
  maps the glimpse reads. Enough for shape, or does the read-out need finer maps?
- How smooth must camera motion be for ego-motion to stay easy at 100 fps?
- Does the camera head need its own pathway (global scene features) separate from the object read-out?
- Uncertainty representation: Gaussian in the tangent space, or samples? A Gaussian in
  scale-free coordinates was calibrated in the synthetic check; symmetric and mirror ambiguities
  are multimodal and still need several hypotheses.
- **Motion blur:** a cue (it encodes velocity within one frame) or a nuisance? Deferred; the
  current renders have none.
- **Sub-window length:** the shortest that still fixes orientation and spin, given the delay
  (principle 11) and the rotation per frame (principle 7).
- What does the dynamics model consume: the SE(3) state only, or also the features?
