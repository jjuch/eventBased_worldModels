# Documentation: what is current

Where to look for the truth, in this order. If two documents disagree, the higher one wins.

| document | role |
|---|---|
| `roadmap.md` | design principles, steps, rejected ideas, open questions; long-term and authoritative |
| `observer_architecture.md` | **the current design**: the recursive SE(3)-latent observer, its loop, training signals, steps and proposed pass limits |
| `experiments/` | records of single experiments: the plan as fixed before running, then the outcome. A record is not changed after its outcome, except its status line |
| `archive/` | superseded design notes, kept for history; each starts with a note naming what replaced it |

## Experiment records

| record | status |
|---|---|
| `experiments/free_flight_observer_plan.md` | done 1 Dec 2026; walls, gap and shape code on the contact datasets |
| `experiments/symmetric_orientation_plan.md` | closed 2 Dec 2026; symmetric loss, sphere diagnosis, data v2 pilot |
| `experiments/observer_probes_plan.md` | done 3 Dec 2026; `v2_batch_probed`, the baseline |
| `experiments/trajectory_fit_ceiling_plan.md` | done 3 Dec 2026; the geometry test |
| `experiments/corner_edge_front_end_design.md` | done 4 Dec 2026; classical detectors measured (its design part superseded) |
| `experiments/structure_fit_plan.md` | done 4 Dec 2026; steps 0 and 0b: unknown body, classical reference, pass-limit rule |
| `experiments/shape_prior_plan.md` | done 4 Dec 2026; step 0c: what the recursion's first update needs |
| `experiments/a_rollout_plan.md` | proposed 30 Nov 2026, not approved; experiment A (dynamics with contact, on simulator states) |

## Elsewhere

- Reports with figures and the literature: `reports/` (the latest:
  `reports/261203_observer-probes/`, with `literature.tex`).
- Working rules for code assistants: `CLAUDE.md` at the repository root.

## Rules for adding a document

- A new experiment gets one record in `experiments/`, with its pass limits fixed before the run.
- A design that replaces another moves the old one to `archive/` with a note at its top.
- Decisions go into `roadmap.md` (principles, rejected ideas) or `observer_architecture.md`
  (the design), not into a new note.
