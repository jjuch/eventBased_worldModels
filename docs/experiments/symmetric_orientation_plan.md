# Symmetry-aware orientation loss on the free-flight shape datasets

Status: **decided 2 December 2026; run queued.** Branch `recursive-observer`.

## Why

The batch observer trained for 40 epochs on the free-flight shape datasets (plan:
`recursive_observer_plan.md`) stayed at chance level for orientation, also on the training
windows: median error 125-137 deg on the test split, while two random rotations differ by 132 deg.
Scored modulo the shapes' symmetry it was still at chance (cube 44 deg against a chance level of
42, tetrahedron 53 against 54, pyramid 87 against 93). Depth was nearly constant: the position
error is smallest at mid distance and grows towards both ends.

One cause is known. A cube, pyramid, tetrahedron or box without markers looks identical under
its symmetry rotations, but the plain orientation loss asks for one exact pose, so the best
answer under it is an average. Other candidates are not excluded: small, hard-to-see objects
(checker cells as large as the objects, some faces rendered black) and the training settings.

## Change

`loss.orientation: symmetric` scores the object's orientation (pose, rollout) against the closest
pose its images cannot tell apart: `min over S of chordal(R_pred, R_true S)^2 / scale^2`, with the
body's symmetry rotations S read from the renderer's `appearance.json` (cube 24, tetrahedron 12,
pyramid and box 4, sphere identity only: its fixed pattern makes its orientation observable).
The group is a training scaffold, never an input of the model. The default stays `chordal`.
Not supported with the recursive observer yet: its filter assumes a continuous orientation and
needs the measurement snapped to the pose nearest its prediction first.

## Orientation is scored modulo symmetry

The orientation limit of the earlier plans (3 deg) applies modulo symmetry for the polyhedra; the
sphere is scored plainly. The value is unchanged. The evaluator reports
`symmetric_orientation_error_deg` per shape.

## Experiment

The batch observer of `runs/free_shapes_batch` with `loss.orientation: symmetric`, same data,
seed and settings, **8 epochs** (cosine schedule over 8 epochs), `runs/symmetric_orientation_batch`.
The baseline is the 40-epoch run with the plain loss, which is at chance: a longer baseline is the
harder one to beat.

## Pass limits (fixed before the run)

Median orientation error modulo symmetry on the test split, below 70 % of the chance level:

| shape | chance level | limit |
|---|---|---|
| cube | 42 deg | < 30 deg |
| tetrahedron | 54 deg | < 38 deg |
| pyramid | 93 deg | < 65 deg |

Position, the sphere and the held-out box are reported without limits. If the limits fail, the
next candidates are visibility of the objects (checker cell size, black faces) and the training
settings.

## Outcome (2 December 2026)

The run failed the limits: median orientation error modulo symmetry 44.9 deg (cube, limit 30),
50.0 (tetrahedron, limit 38), 87.4 (pyramid, limit 65); all at chance level. Validation
orientation error stayed at 125-127 deg over the 8 epochs. The predicted orientations vary (96 deg
between pairs, 132 deg for the true ones) but carry no information: their symmetry-aware error
(59.6 deg) equals that of one constant pose (59.7 deg).

Checks since then:
- The objects are readable in the renders: 13 % of frames differ from their surroundings by less
  than 0.05 in luminance, 10 % have at least 20 % black pixels (tetrahedron 20 %).
- Corner-to-corner extents exceed the 112 px that a 7.5 px locator error could clip in the
  128 px glimpse in 1-5 % of windows; a corner is about one cell of the stride-8 features.
- The locator is within 10 px of the true centre in 62 % of windows (earlier data: 1.1 px).
- The sphere, whose orientation is observable and whose loss is unambiguous, is also at chance
  (135 deg), so neither symmetry nor visibility explains the failure on its own.

Next check: the batch observer on the sphere alone, plain loss, 8 epochs. Fixed before the run:
it learns orientation if the validation error is below 92 deg (70 % of chance) at epoch 8.

## Sphere-only check: outcome and correction (2 December 2026)

The 8-epoch sphere-only run failed its criterion (orientation 140 deg, limit 92; position R^2
about 0). It was too short to mean anything: 8 epochs of the sphere set are about 1,800
optimiser steps, while on the marked data orientation stayed at chance for the first ~2,900 steps
and only then fell (130 deg -> 64 deg by epoch 9). Epochs, not steps, were matched by mistake.

Sphere diagnosis, two runs side by side, sphere only, 60 epochs (about 13,600 steps), equal
settings except the orientation term:
- `sphere_long`: orientation_scale_deg 15 (as before);
- `sphere_long_light_orientation`: orientation_scale_deg 60, an orientation term 16x smaller,
  to test whether the unlearned, dominating orientation term starves the other terms.

Fixed before the runs, on the sphere test split: a run learns orientation if the median error is
below 92 deg (70 % of chance), and learns position if the position RMSE on validation is below
0.23 m (80 % of the 0.29 m plateau). If only the light run learns, the dominating orientation
term is a cause; if neither learns in 13,600 steps, the read-out or the data is.
