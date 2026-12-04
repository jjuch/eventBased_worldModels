# Symmetry-aware orientation loss on the free-flight shape datasets

Status: **record; closed 2 December 2026.** Branch `recursive-observer`. The symmetric loss is in
use; the sphere diagnosis led to data version 2, whose pilot is at the end.

## Why

The batch observer trained for 40 epochs on the free-flight shape datasets (plan:
`docs/archive/recursive_observer_plan.md`) stayed at chance level for orientation, also on the training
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

## Sphere diagnosis: outcome (2 December 2026)

Two sphere-only runs of 60 epochs (about 13,600 steps), equal except for the orientation term
(`orientation_scale_deg` 15, and 60 for a 16x smaller term). Criteria fixed before the runs:

| run | test orientation median (limit < 92 deg) | validation position RMSE (limit < 0.23 m) |
|---|---|---|
| `sphere_long` | 122.5 deg: fail | 0.242 m: fail |
| `sphere_long_light_orientation` | 134.5 deg: fail | 0.127 m: pass |

- Orientation and spin were not learned by either run (validation orientation flat at 125-128 deg
  for 60 epochs; spin R^2 -0.4 to -0.6). Training orientation error fell to 93 deg in the plain
  run: memorisation, not generalisation.
- Position was learned only with the small orientation term, and only late: validation RMSE stayed
  at 0.285 m until epoch 40 and fell to 0.131 m by epoch 50 (test median 100 mm, R^2 0.90 and 0.87
  for y and z, 0.03 for x). With the plain term it reached 0.24 m. The locator error fell from 57
  px to 4.5 px (light) and 7.5 px (plain).
- Reading: the orientation term, which no model can reduce, dominates the loss and slows the
  learning of everything else, so it is a cause of the slow position learning. It is not the cause
  of the missing orientation and spin: a sphere with a clearly visible fixed pattern still does
  not learn them in 13,600 steps. One seed, sphere only.

## Data version 2 pilot: acceptance results (2 December 2026)

12 trajectories per shape (`pilot_v2_*`), same trajectories and camera paths as version 1; the
object's mask and visible faces come from geometry (EEVEE has no object-index pass):

| check | limit | version 1 | version 2 |
|---|---|---|---|
| frames with >= 5 % near-black object pixels | below 2 % | 30.8 % | 8.0 %: fail |
| frames with object/surroundings luminance difference < 0.05 | below 5 % | 13.2 % | 0.8 %: pass |
| median luminance difference, two brightest faces | at least 0.08 | 0.196 | 0.174: pass |
| median corner response, object / background | at least 2 | 4.2 | 33,000: not meaningful |
| background gradient energy | at least half of version 1 | 0.0945 | 0.0006: fail |

Cause of the gradient failure: the scenes are 4.6 times darker (mean luminance 0.09 against 0.42),
because the drawn lights, aimed at the object, leave the walls dim; relative to brightness the
texture is as strong as before (gradient over luminance 0.26 against 0.33). The corner ratio is
huge only because the background has almost no corners. Next: lift the room's brightness
independently of the object's, then repeat the pilot.
