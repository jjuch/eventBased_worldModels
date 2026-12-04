# Probing what the observer reads (data version 2)

Status: **record; done 3 December 2026 (outcome at the end).** Branch `recursive-observer`. The
trained run, `v2_batch_probed`, is the baseline and first guess of
`docs/observer_architecture.md`.

## Purpose

Not a new architecture: the existing batch observer, trained on data version 2, asked whether it
extracts the object features we expect. Earlier runs failed at chance level for orientation and
spin without telling why. These probes use the object labels of the new renders (`labels.npz`:
the object's pixels and the visible face, from geometry) to ask the model directly.

## Run

`runs/v2_batch_probed`, configs from `queue/observer_probe_configs.py`: the batch observer of the
free-flight runs (glimpse 128 px, shape latent 16, no surface slots), context 20 + 10 future
frames, `loss.orientation: symmetric`, `orientation_scale_deg: 60` (the smaller orientation term
the sphere runs called for), seed 0, 20 epochs, training shapes sphere, cube, pyramid,
tetrahedron (2,000 trajectories each), box held out (800). A checkpoint is kept after every epoch;
the gradient norm of each loss group on the frame encoder, and its share, is logged every 200
steps.

## Probes (`ball_world_model probe-observer`, `evaluation/probes.py`)

On 200 test windows (spin reversal: up to 200 static-camera windows), at the untrained network
(fresh weights, same buffers) and after epochs 1, 3, 10 and 20:

| # | question | measure |
|---|---|---|
| 1 | does the locator find the object? | share of its softmax on cells the object covers (last frame) |
| 2 | is the object inside the crop? | share of the object's pixels outside the 128 px crop |
| 3 | does the output depend on the object? | change of position and orientation when the object is removed (filled with its surroundings), against the change when only the background is replaced |
| 4 | where does the orientation output look? | input-gradient saliency inside the object and along its outline, divided by their share of the image (1: no preference) |
| 5 | are features of a body-fixed face stable? | cosine similarity of encoder features of the same face in consecutive frames minus that of different faces (identity margin) |
| 6 | do the layout channels respond to the object? | their energy on object cells divided by the object's share of the crop |
| 7 | does spin follow the motion? | static cameras, clip played backwards: cosine of the predicted angular velocity with the reversed, negated forward prediction (+1 reads the motion; -1 the output ignores the time order) |

## Pass limits (fixed before training; final model, epoch 20)

| # | limit |
|---|---|
| 1 | median locator mass on the object >= 0.70 |
| 2 | median share of the object outside the crop < 0.02, 90th percentile < 0.10 |
| 3 | removing the object changes position and orientation at least twice as much as replacing the background (ratio of medians) |
| 4 | median saliency enrichment on the object >= 3 and above the untrained network's |
| 5 | face identity margin above the untrained network's by at least 0.05 |
| 6 | median layout enrichment >= 2 |
| 7 | median reversal cosine >= 0.5 |

The earlier checkpoints are reported without limits: they show whether and when each property
appears, possibly before the losses move. The gradient shares are reported without limits.

## Smoke test (2 December 2026)

Two epochs on 28 cube trajectories, probes on 12 test windows: the pipeline runs end to end
(training with snapshots and gradient shares; probes of the trained and the untrained network;
`probes.json`, `saliency.png`). Not a result. Two readings it confirmed: the briefly trained
model ignores its input (removing the object changes its orientation by 0.1 deg against 54 deg for
the untrained network; reversal cosine -1.00), and with one shape the shape loss dominates the
gradient (its targets do not vary, so their standardisation floors), which four shapes avoid.

## Evaluation

After the probes: `evaluate-kinematic` of the best checkpoint on the test split
(`evaluations/training_shapes_test`) and on the held-out box (`evaluations/held_out_box`).
Snapshots not probed are deleted afterwards.

## Outcome (3 December 2026)

20 epochs (about 61,000 steps, 3,050 per epoch), best checkpoint
at epoch 19. Probes rerun after two fixes to the reliance test (first version kept in
`probes_first_attempt/`): the donor background still contained its own object, and orientation
changes were plain angles, which count jumps between indistinguishable poses. The first test
evaluation stopped at 1,000 windows and missed the tetrahedron; rerun on all 1,518.

### Probes, final model (limits fixed before training)

| # | measure | untrained | epoch 20 | limit | result |
|---|---|---|---|---|---|
| 1 | locator mass on the object | 0.02 | 0.80 | >= 0.70 | pass |
| 2 | object outside the crop | 0.001 | 0.000 | < 0.02 | pass |
| 3 | removed / swapped, position | 0.33 | 3.08 (0.154 / 0.050 m) | >= 2 | pass |
| 3 | removed / swapped, orientation (mod symmetry) | 0.45 | 1.54 (55.8 / 36.3 deg) | >= 2 | fail |
| 4 | saliency enrichment on the object | 4.7 | 14.0 | >= 3, above untrained | pass |
| 5 | face identity margin | 0.167 | 0.444 | untrained + 0.05 | pass |
| 6 | layout enrichment | 0.96 | 3.5 | >= 2 | pass |
| 7 | reversal cosine of spin | -0.96 | 0.98 | >= 0.5 | pass |

Course over training: locator, crop, reversal (0.96 at epoch 3) and the position reliance are in
place by epoch 3. Saliency on the object peaks at epoch 3 (40.6) and falls to 14.0; the
orientation reliance ratio falls from 2.5 (epochs 1-3) to 1.5: later in training the orientation
output draws more on the crop's background (saliency figure: concentrated on the object at epoch
3, spread over the crop at epoch 20), while the train/validation loss gap grows (3.4 against 5.6).
Spin depends on the object (removing it changes spin by 35 rad/s, swapping the background by 8).

### Test split (1,518 windows) and held-out box (1,000 windows)

| shape | position (median) | orientation mod symmetry (median; chance) | spin error (median) |
|---|---|---|---|
| cube | 27.1 mm | 14.5 deg (42.4) | 7.8 rad/s |
| tetrahedron | 33.2 mm | 24.5 deg (53.7) | 7.5 rad/s |
| pyramid | 39.2 mm | 34.1 deg (93.1) | 10.3 rad/s |
| sphere | 30.7 mm | 104.8 deg (132.5) | 12.0 rad/s |
| box (held out) | 110.8 mm | 73.8 deg (78.6) | 14.6 rad/s |

Position R^2 0.98, 0.98, 0.94 (depth follows the truth over 0.4-1.6 m; scatter grows with
distance, error 25 mm below 1 m, 57 mm beyond 1.3 m); spin R^2 0.94, 0.88, 0.90 (earlier data:
about 0); angular acceleration R^2 0.45-0.53; gravity direction 2.5 deg; camera orientation
1.2 deg; rollout from the current state 31 mm after one frame, 52 mm after ten (the learned
acceleration equals gravity, as it should in free flight). The held-out box: depth biased by
-73 mm along the viewing ray (an unseen size), spin R^2 0.76-0.84. The rollout orientation error
in the plots is a plain angle and not meaningful for symmetric shapes.

Per-shape analysis on all windows (box: 1,498), symmetric rollout orientation, overlays and
the literature: `reports/261203_observer-probes/`.
