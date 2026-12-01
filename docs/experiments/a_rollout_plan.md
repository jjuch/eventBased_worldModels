# Experiment A: SE(3) rigid-body dynamics with learned contact, generalising across shapes

Status: **rewritten 30 Nov 2026; proposed, not approved.** It replaces the free-flight-only
comparison, whose findings are summarised in section 10. No training of this plan has started.

## 1. Question and hypotheses

Can a model that keeps an explicit SE(3) state per rigid body, integrates free flight exactly and
learns only the response to contact, predict impacts of spinning objects of any shape against walls
and floors, including inelastic impacts, and generalise to shapes it was not trained on, better than
existing learned simulators and world models?

- **H1, shape generalisation.** Trained on few shapes (sphere and cube), it predicts the motion after
  impact of unseen shapes (box, pyramid, tetrahedron) better than the baselines trained on the same
  data.
- **H2, data efficiency.** It reaches a given error with fewer training trajectories.
- **H3, few observations.** It needs fewer context frames, and infers restitution and friction from
  an observed impact.
- **H4, physical consistency.** Its impacts never create kinetic energy, and it predicts no
  contact force where there is no contact ("phantom" forces).

## 2. The proposed novelty, and how it is isolated

**What is learned.** A local contact law: a graph network over contact candidates (points, edges and
faces of the body near a surface, and the surface) predicts the contact impulse and where it acts.
The rigid-body equations (Newton-Euler, with the inertia computed from the shape at uniform density)
turn the impulse into the change of velocity and spin; the exact SE(3) step advances the pose.
Shape enters only through geometry and inertia, not through weights learned per shape.

**Contrast with FIGNet** (Allen et al., 2023; summary from memory, to be checked against the paper
and code): a graph network over mesh nodes and faces that predicts the motion of the mesh nodes and
recovers the rigid motion afterwards. It learns the response of the whole object.

**Claim to test:** because the learned function is local and the rigid-body equations are exact,
fewer training shapes and less data suffice. FIGNet may also generalise well; then the contribution
must rest on H2 or H3.

**Ablation that isolates the SE(3) and Newton-Euler structure:** the same contact graph network
predicting the change of velocity and spin directly, without impulse and inertia.

## 3. Data (simulator states only, no images, MuJoCo)

| setting | value |
|---|---|
| shapes | sphere, cube, box (unequal sides), pyramid, tetrahedron; uniform density; sizes varied |
| environment | floor and walls (existing single-wall and U-box environments) |
| motion | speeds 1-5 m/s, spin up to 60 rad/s, random orientation, so corner-, edge- and face-first impacts all occur |
| energy loss | restitution from bouncy to strongly inelastic, per trajectory; friction per trajectory |
| length | 1.0 s with 1-3 impacts; observations at 100 fps |
| training shapes | sphere and cube |
| held-out sets | box, pyramid, tetrahedron; restitution and friction outside the training range |
| amount | 5000 trajectories of the training shapes; data-efficiency runs with 250 and 1000 |

**Simulator work needed first** (MuJoCo backend):
- Restitution is set by the contact's damping ratio (`solref`), today one global setting. It must
  become per-trajectory, stored with the trajectory like friction.
- Validation before any training: drop tests per shape to measure the coefficient of restitution
  against the setting; check corner-first impacts and the time step for stiff contacts.
- Risk: models learn MuJoCo's soft-contact behaviour, not real contact. Reported as a limitation;
  a second simulator is a possible later check.

## 3a. Survey of existing tools and data (30 Nov 2026, web search; to be verified in detail)

- **Codebase:** the native simulator already uses a Hertz / Hunt-Crossley normal force (energy
  loss that grows with impact speed), but only for spheres. The MuJoCo backend handles convex
  meshes and multi-point contact; its energy loss comes from `solref` (one global setting), so
  restitution there is an emergent effect, not a parameter.
- **Engines:** PyBullet (used by Kubric) takes a restitution coefficient per object; for Python
  3.12 only a source package is available (must be compiled). Drake models Hunt-Crossley
  dissipation, also for meshes (hydroelastic contact), and has a Python wheel. MuJoCo is installed.
- **Engine validation on real impacts** (Acosta, Yang, Posa, RA-L 2022): fitted to 570 real tosses
  of a 10 cm cube, Drake and Bullet tracked trajectories to roughly 13-15 % of the cube width,
  MuJoCo to about 25 %; all handled inelastic impacts well and elastic ones poorly.
- **Real data:** the ContactNets cube-toss dataset (Pfrommer, Halm, Posa; DAIR lab, Penn): 570
  tosses of a 10 cm acrylic cube on wood, pose from AprilTags. Usable to calibrate and validate the
  simulated energy loss, and as a real-world test set.
- **Benchmark of the competitors:** FIGNet and FIGNet* are evaluated on Kubric MOVi-A, -B and -C
  (several objects tossed together, generated with PyBullet and Blender). RigidFormer (NeurIPS 2026)
  reports better results than FIGNet on the same splits; its code is announced for publication.
  FIGNet has no official code that we found; an unofficial PyTorch re-implementation exists
  (github.com/jongyaoY/fignet).
- **Consequence:** the strongest competitor is now RigidFormer, and the comparable benchmark is MOVi,
  which has object-object contact (roadmap step 6), not only object-surface contact.

## 3b. Simulator choice: Drake hydroelastic contact (decided 30 Nov 2026)

Goal set by the author: contact must be intricate and nonlinear, since a learned model is only
worth it where simple models fail; physical accuracy is secondary. PyBullet was tried and removed
(never committed): impulse-based rigid contact with one restitution for every impact speed,
inaccurate for flat multi-point impacts, and energy gains of up to 23 % at restitution >= 0.8.

Drake 1.58, hydroelastic contact (soft contact patch with a pressure field), Hunt-Crossley
dissipation, Coulomb friction; discrete plant with the "similar" approximation, time step 0.1 ms;
compliant objects (modulus 5 MPa), rigid walls. Strict hydroelastic mode is required: with the
fallback option, compliant walls silently reduced every contact to a single point.
Checks (`local_experiments/rollout_a/diagnostics/drake_contact_tests.py`, output saved there):

| check | result |
|---|---|
| restitution against impact speed (gravity off) | falls with speed, e.g. sphere at dissipation 0.5 s/m: 0.81, 0.70, 0.56, 0.39 at 0.5, 1, 2, 4 m/s |
| shape and orientation | cube face-first 0.62-0.36, corner-first 0.84-0.40 (same settings) |
| spinning sphere into a wall at 2 m/s | spin turns into sideways velocity: 20 rad/s -> 0.29 m/s, 120 rad/s -> 1.17 m/s; energy lost 25 % without spin, 45 % at 120 rad/s |
| cube tilted 20 deg, dropped at 2 m/s | 0.74 m/s horizontal velocity and 12 rad/s spin from a vertical impact |
| energy over random spinning throws (sphere, cube, tetrahedron) | never increases |
| speed | 1 s of a bouncing cube: about 0.2 s of computing |

Per-trajectory material parameters for the dataset: hydroelastic modulus, Hunt-Crossley
dissipation and friction. Open: calibration against the real cube tosses.

**Time step** (`drake_time_step_check.txt`): results converge as the step shrinks; 0.05 ms is within
1-3 % of 0.025 ms, 0.1 ms gives 3-6 % lower restitution. Datasets use 0.05 ms.

**Implementation:** `simulation.backend: drake` in `ball_simulator` (commit `0191d0e`), with the
camera optimiser restricted to the inner side of the scene's surfaces and the trajectories stage
using the configured environment (`434953f`).

**First datasets** (`local_experiments/rollout_a/datasets/`, rendered unattended, started
30 Nov 2026 18:42): a 1 m wide U-box (two walls and a floor, open at the front and back), 1.0 s
at 100 fps, spin up to 60 rad/s, modulus 1-20 MPa, dissipation 0.1-3 s/m, friction 0.2-0.8 drawn
per trajectory; fixed camera from the optimiser. Training shapes: `contact_sphere`,
`contact_cube` (500 each); held-out: `contact_box`, `contact_pyramid`, `contact_tetrahedron`
(300 each). Objects slide far along the open side after floor impacts (up to 1.9 m): a fixed camera
that keeps every position in view showed the object at only 15-27 px, and the walls left the
interior dark. Those renders were stopped and replaced (commit `e6158c3`, started 19:39):
following cameras (70 % translate and rotate, 30 % co-moving) from a close camera per trajectory,
0.8 m in front of the object's start, kept inside the walls; lights inside the box footprint.
Cube: 481 of 500 trajectories get a camera path; object size 35-46 px (5th-95th percentile),
median 41 px.

## 4. Inputs and targets

- **Phase 1:** the true pose and twist of the context frames, the shape (body-frame mesh vertices)
  and the surface planes. Restitution and friction are not given; they must be inferred.
- Restitution cannot be known before the first impact is seen. Tests therefore separate
  predicting a first impact (expected floor on accuracy) from impacts after one has been observed.
- **Phase 2:** observer-like errors, using the measured errors of the image observer (section 10).
- **Targets:** poses over 1.0 s. Simulator contact forces are kept for diagnostics only.

## 5. Models (same inputs and data; parameter counts reported and matched where possible)

| model | what it is |
|---|---|
| **SE(3) + contact graph network** (ours) | exact SE(3) free flight with gravity; contact impulses from the graph network through Newton-Euler |
| ablation | the same graph network predicting the change of velocity and spin directly |
| FIGNet-style | mesh-based graph network: official code if available and usable, otherwise a minimal re-implementation with a table of differences |
| DreamerV3-style | generic latent world model; shape given as padded body-frame vertices |
| references | free flight without contact (no bounce); simulator with the true parameters |

## 6. Evaluation

- Pose error against time since the first impact; velocity and spin errors after each impact;
  kinetic energy change per impact.
- Per shape and per impact type (corner, edge, face: from the simulator's contact points).
- Held-out shapes; held-out restitution and friction.
- Error against the number of training trajectories (250, 1000, 5000).
- Error against the number of context frames (2, 3, 5, 10).
- Physical checks: impacts that create energy; predicted contact force without contact.
- Three seeds per model. Validation split for all tuning, with equal effort for every model.
  Test and held-out sets untouched until settings are frozen.

## 7. Pass limits (first target: parity; fixed before the first training run)

Decided 30 Nov 2026: the first goal is to be on par with the strongest competitor; outperforming it
is a later target.

1. **H1, parity on unseen shapes:** on held-out shapes, our median position error 0.3 s after the
   first impact is at most 1.0 times the best of the FIGNet-style and DreamerV3-style models.
2. **H2:** reported as curves (error against 250, 1000, 5000 trajectories); no limit yet.
3. **H3:** reported as curves (error against 2, 3, 5, 10 context frames); no limit yet.
4. **H4:** fewer than 1 % of predicted impacts increase kinetic energy.
5. **Ablation:** reported; tells whether the impulse and inertia structure is what helps.

## 8. Order of work

1. Simulator: per-trajectory restitution, a contact-rich dataset, drop-test validation.
2. Literature check of FIGNet (code, inputs, outputs) and the final baseline choice.
3. Our model on true states, trained on sphere and cube.
4. Baselines and the ablation.
5. Phase 2: observer-like errors; later, per-frame correction (roadmap step 4).

## 9. Risks

- Learned MuJoCo artefacts instead of contact physics.
- FIGNet already generalising well, which would shift the claim to H2 or H3.
- First impacts unpredictable without an observed impact (restitution unknown).
- Inertia from the shape at uniform density: assumed known, as FIGNet also receives the mesh.

## 10. Background: the free-flight pilot (superseded)

Kept for reference; code at commits `083279b` to `1e0f73a` on `rollout-testing`.

- Free flight between impacts is nearly analytic (SE(3) step, gravity, a small spin force). Comparing
  forecasters on free flight alone does not test the claim, which is why the plan was rewritten.
- A learned acceleration trained only through a 0.5 s rollout loss missed the Magnus force, even from
  the true initial state; fitted directly to accelerations, the same network learned it.
- The simulator's semi-implicit Euler differs from the exact SE(3) step by h/2 times the change of
  the twist (tested).
- **Measured errors of the image observer** (validation images, last frame, medians), for phase 2:

  | | fixed room colours | randomised rooms |
  |---|---|---|
  | position / orientation | 5.6 mm / 1.12 deg | 11.2 mm / 2.33 deg |
  | velocity / spin | 0.19 m/s / 2.39 rad/s | 0.30 m/s / 3.68 rad/s |
  | linear acceleration (gravity only: 2.54 m/s^2) | 1.43 m/s^2 | 1.61 m/s^2 |

  The errors are strongly correlated over the window (78-96 % of the variance of velocity, spin and
  acceleration is one offset per window), heavier-tailed than Gaussian, and the observer
  underestimates non-gravity accelerations (slope 0.69-0.76). Script and residuals:
  `local_experiments/rollout_a/diagnostics/`.
- Reusable: the state loader, the SE(3) step and its tests, the reference predictors, the evaluator.
