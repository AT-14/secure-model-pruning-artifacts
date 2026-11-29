# Code

- `pilot.py` — the training/pruning driver executed for every unit of the
  study: builds each architecture, performs the recipe (budget search,
  protection probe, channel pruning, recovery training), and runs the per-job
  audit battery. Shipped **byte-identical** to the audited version; its digest
  is recorded in the private evidence set. Modify only if you intend a new
  experiment, not a replication.
- `aggregate_evaluator.py` — the aggregate-only evaluator applied downstream
  of the released per-row data (imports `pilot` locally).
- `requirements.txt` — the pinned environment that produced the results
  (CUDA GPU required for training; the analysis notebooks in `../notebooks/`
  need only matplotlib).
- `reproduce.py` (repository root) — recomputes the paper's headline numbers
  from the shipped artifacts; no GPU needed.

Internal naming note: a few strings inside `pilot.py` reference the
development-only stage labels retained by the private evidence tree; they
have no methodological meaning.
