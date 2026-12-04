# Code

- `pilot.py` — the training/pruning driver executed for every unit of the
  study: builds each architecture, performs the recipe (budget search,
  protection probe, channel pruning, recovery training), and runs the per-job
  audit battery. It is shipped byte-identical to the audited version for
  inspection; its digest is recorded in `results/PROVENANCE.json`.
- `aggregate_evaluator.py` — the aggregate-only evaluator source snapshot for scoring frozen checkpoints and computing per-job metrics. Its original `gate5` imports are retained for
  source-level provenance.
- `requirements.txt` — the pinned environment that produced the results
  (CUDA GPU required for training; the analysis notebooks in `../notebooks/`
  need only Matplotlib and Jupyter).
- `reproduce.py` (repository root) — recomputes the 15 checked headline
  statistics from the shipped artifacts; no GPU needed.

## Execution scope

These Python modules are inspection-only source snapshots, not a standalone
training distribution. The `gate5` helper package, run configurations, protocol
locks, and hardware drivers required by the original execution layout are
retained in the private evidence set and are available from the corresponding
author on request. The supported public entry points are `reproduce.py` and the
two analysis notebooks.

Internal naming note: a few strings inside `pilot.py` reference the
development-only stage labels retained by the private evidence tree; they
have no methodological meaning.
