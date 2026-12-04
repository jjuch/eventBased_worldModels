# How good must a prior on the body's points be for the recursion to work? (step 0c)

Status: **record, 4 December 2026** (outcome below). Branch `recursive-observer`. Design:
`docs/observer_architecture.md`, section 5. Follows `structure_fit_plan.md` (steps 0 and 0b).

## Question

Step 0 showed that the recursive observer (four 5-frame updates, each with the previous belief
as a Gaussian prior) fails for an unknown body: 28.7° and 13.9 rad/s, against 2.0° and
1.05 rad/s for the joint 20-frame fit. With unknown points, a 5-frame fit's posterior is far
from Gaussian (the first window's actual cost at the recursive solution was 212, against the
Gaussian's ~53), so the belief drifts in scale and the sphere loses its orientation.

Three ways to start the recursion better, and what each costs:

1. **A view prior:** a 3D estimate of the visible points from one view, as a learned lift would
   give. How accurate must it be? Its required accuracy is the target for the learned part.
2. **A generic prior:** the points lie within about the body's size of its centre. It holds for
   every body, so it generalises by construction. Is it enough?
3. **A longer first update:** fit 10 or 15 frames jointly before recursing. No prior, but the
   first estimate waits 10 or 15 frames (delay).

## Method

Same 300 windows, measurements (σ = 1 px, 20 % dropped, same seeds), true camera, gravity and
first guess as step 0. Body points and inertia unknown throughout. Implementation:
`evaluation/structure_fit.py` (`run_prior_test`), command `structure-prior-test`.

| condition | what it tests |
|---|---|
| `points_inertia/frames_20` | reference: the joint fit over all 20 frames |
| `view_prior_{2,5,10,20}mm/recursive_lag_5/sub_windows_4` | recursion; the first update has a prior on the points detected in its last frame: their true layout as seen from the camera, plus independent Gaussian noise of that std per coordinate |
| `compact_prior/recursive_lag_5/sub_windows_4` | recursion; the first update's points (all seen in its 5 frames) have a prior mean at the centre, std unit/√3 per coordinate |
| `long_start_{10,15}/recursive_lag_5` | first update fits 10 or 15 frames jointly, then 5-frame updates |

The view prior carries the orientation relative to the camera, as a single view does; it is
placed in the start's body frame, so the fit's starting orientation is consistent with it. With
a view prior the mirror-in-depth start is dropped (the layout decides it). The compact prior
carries no information beyond the size convention that the gauge already fixes; it only makes
the first fit's point posterior proper.

## Reading, fixed before the full run

Disclosure: one window per shape was run as a smoke test before this was written, and its
numbers were seen. On those 5 windows: the view priors held for cube, pyramid and tetrahedron
at every std; the sphere failed at every std; the box failed at 2 and 10 mm but held at 5 and
20 mm (not monotonic, so local minima of the start and not only the prior's accuracy are at
play); the compact prior held for cube and tetrahedron; the long starts failed on 4 of 5.
Nothing was changed after the smoke test.

Medians on the training shapes, σ = 1 px, against `points_inertia/frames_20` on the same
windows:

1. A condition **holds** if its orientation and spin medians are both within a factor 2 of the
   reference (about ≤ 4.0° and ≤ 2.1 rad/s, if the reference repeats step 0).
2. **Required accuracy of a learned lift:** the largest view-prior std that holds. If none
   holds, a single-view prior on the points does not rescue the 5-frame recursion and the
   update step itself must change (several hypotheses, or a non-Gaussian belief over the
   points).
3. **Generic prior:** if `compact_prior` holds, no learned shape prior is needed for the
   recursion to start; the learned part of the observer then has only to find the points.
4. **Delay:** if a long start holds and no prior does, the observer pays 10 or 15 frames of
   delay before its first estimate; reported, judged by the author.

Per shape and the held-out box are reported too, and the share of windows where the
condition's fit failed (`missing`). Position is reported, not judged.

## Outcome (4 December 2026)

Results: `runs/v2_batch_probed/structure_prior/` (`summary.json`, `results.jsonl`).

**A bug, found and fixed before reading.** In the first full run the long starts were not what
they claimed: the first update fitted only the last 5 of its 10 or 15 frames (the lag limit was
applied to it too). Found because "long start 15" was far worse than the 15-frame joint fit of
step 0; fixed in commit `2b41c88`, all 300 windows rerun. The first run is kept in
`structure_prior/first_run_long_start_bug/`; the view- and compact-prior conditions came out
identical in both runs. The smoke test's long-start numbers in the disclosure above came from the
bug too.

Medians and 75th percentiles, training shapes (240 windows), σ = 1 px. Reference: the joint
20-frame fit. Ratio = median / reference median; holds if both ratios ≤ 2.

| condition | orientation (p75) | spin (p75) | ratios | holds | shape | failed fits |
|---|---|---|---|---|---|---|
| joint fit, 20 frames (reference) | 2.00° (4.6) | 1.05 rad/s (2.2) | | | 18 mm | 0 |
| view prior 2 mm | 2.50° (11.9) | 1.29 (6.8) | 1.25 / 1.22 | yes | 2.5 mm | 4 |
| view prior 5 mm | 2.68° (22.1) | 1.31 (9.6) | 1.34 / 1.25 | yes | 4.4 mm | 3 |
| view prior 10 mm | 2.69° (18.1) | 1.70 (9.4) | 1.34 / 1.61 | yes | 6.5 mm | 2 |
| view prior 20 mm | 3.23° (36.0) | 1.90 (14.9) | 1.61 / 1.81 | yes | 15 mm | 7 |
| compact prior | 25.3° (63.0) | 11.6 (55.7) | 12.6 / 11.0 | no | 58 mm | 3 |
| long start 10 frames | 3.87° (35.5) | 2.14 (11.0) | 1.93 / 2.03 | no (spin, narrowly) | 56 mm | 1 |
| long start 15 frames | 2.31° (7.4) | 1.25 (2.9) | 1.15 / 1.19 | yes | 45 mm | 0 |

For scale: the bodies' points lie at an RMS distance of 86-87 mm from the centre (sphere
50 mm), so 20 mm is about a quarter of the body's size.

Per shape (orientation / spin medians):

| | joint 20 | view 2 mm | view 20 mm | long start 15 |
|---|---|---|---|---|
| cube | 1.53° / 0.62 | 1.47 / 0.79 | 1.92 / 0.96 | 1.48 / 0.83 |
| pyramid | 2.01 / 1.29 | 2.40 / 1.31 | 2.60 / 1.49 | 2.73 / 1.23 |
| tetrahedron | 1.69 / 0.90 | 1.53 / 0.84 | 2.89 / 1.52 | 1.84 / 0.94 |
| sphere | 4.94 / 1.75 | 15.2 / 7.04 | 35.6 / 11.2 | 7.70 / 2.89 |
| box (held out) | 1.61 / 1.03 | 2.03 / 1.46 | 3.04 / 2.80 | 2.21 / 1.44 |

Reading, by the rules fixed above:

1. **Required accuracy of a learned lift: 20 mm** (the largest std tested; all held). But the
   medians hide heavy tails: the 75th percentile is 12-36° with a view prior, against 4.6° for
   the joint fit, and the sphere fails at every std (11-36°). A view prior fixes the points
   but not the first 5-frame fit's other ambiguities (spin from 5 frames, wrong minima).
2. **The generic compact prior does not hold** (25°, 12 rad/s): a prior that holds for every
   body carries too little to start the recursion. It works on the cube only (2.1°).
3. **A 15-frame first fit holds**, with the best tails of all recursive conditions (p75 7.4°,
   2.9 rad/s) and every fit succeeding; 10 frames narrowly fails in spin (2.03×). Its cost is
   delay: the first estimate comes after 15 frames (0.15 s at 100 fps), and after that every 5.
   Its shape error is larger than the joint fit's (45 against 18 mm), without hurting the pose.

Not tested, and the obvious next combination: a view prior together with a longer first fit, or
a first fit that keeps several hypotheses for its first 10-15 frames. Both target the tails.


```bash
R=local_experiments/rollout_a/runs/v2_batch_probed
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p $R/structure_prior && setsid nohup ball_world_model structure-prior-test \
  --windows $R/trajectory_fit_ceiling/windows.npz --output $R/structure_prior --workers 16 \
  > $R/structure_prior/nohup.log 2>&1 < /dev/null &
```

Resumable: rerun the same command; finished windows in `results.jsonl` are skipped. About
10 minutes on 16 cores.
