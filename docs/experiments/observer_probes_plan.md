# Probing what the observer reads (data version 2)

Status: **decided 2 December 2026; queued behind the render of data version 2.** Branch
`recursive-observer`.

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
