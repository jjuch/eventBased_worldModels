# How good must a prior on the body's points be for the recursion to work? (step 0c)

Status: **decided 4 December 2026; running.** Branch `recursive-observer`. Design:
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

## Running

```bash
R=local_experiments/rollout_a/runs/v2_batch_probed
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p $R/structure_prior && setsid nohup ball_world_model structure-prior-test \
  --windows $R/trajectory_fit_ceiling/windows.npz --output $R/structure_prior --workers 16 \
  > $R/structure_prior/nohup.log 2>&1 < /dev/null &
```

Resumable: rerun the same command; finished windows in `results.jsonl` are skipped. About
10 minutes on 16 cores.
