# Reproducibility guide

## What you can do from this repository alone

**Recompute the shipped accuracy and hardware summaries** (recommended first
step):

```bash
pip install matplotlib jupyter
jupyter execute notebooks/01_sealed_results_overview.ipynb   # or run interactively
jupyter execute notebooks/02_hardware_measurements.ipynb
```

Notebook 01 rebuilds `results/sealed_test_summary.json` and
`figures/sealed_accuracy_summary.png` from `results/sealed_test_release.json`.
Notebook 02 rebuilds `results/hardware_efficiency_summary.json` and
`figures/latency_vs_macs_scatter.png` from `results/hardware_efficiency.json`.
Both overwrite only these derived outputs; their source artifacts remain
unchanged.

Run `python paper/analysis_tables.py` to reproduce the accuracy-tier, model-contrast, and architecture-specific runtime tables from the released JSON. With Matplotlib installed, `python paper/analysis_figures.py` regenerates the three vector figures from the sealed rows, technical reports and paired hardware measurements.

Run `python paper/analysis_supplement.py` to rebuild the session coverage table and supplementary CSVs. Their definitions are in `paper/supplement/README.txt`.

**Read the per-unit results.** `results/technical_reports/<architecture>_seed_<seed>.json`
contains each unit's condition rows (technical pass flags, achieved budgets,
structural checks) — these records supply the completion and budget-fidelity tables.

**Browse the sealed evaluation.** `results/sealed_test_release.json` holds one
row per logical job (170 rows, 168 distinct checkpoint digests: top-1/top-5 accuracy, macro-F1, NLL,
calibration error, per-class accuracies), each bound to its checkpoint digest,
with the withheld test set's digest in the document header.

**Verify integrity of the shipped files.** `results/PROVENANCE.json` lists the
SHA-256 of each hashed core artifact and, in plain language, which measurement
produced it.

## Inspection-only execution sources

`code/pilot.py` and `code/aggregate_evaluator.py` are byte-preserved source
snapshots supplied for inspection. Their historical helper imports, run
configuration, protocol locks, and hardware drivers belong to the private
evidence set and are not included in this curated repository; these files are
therefore not standalone re-execution entry points. The public reproduction
scope is the artifact verification and summary recomputation described above.
The complete execution configuration and helper files are available from the
corresponding author on request.

## Scope of the released measurements

- The authors report one blinded sealed-test evaluation. The release provides its outcomes. The protocol locks and inspection history are outside the public artifact set.
- Statistical stance is descriptive (paired comparisons; no rejection-based
  confirmatory claims with five seeds).
- Hardware conclusions rest on the pairs that passed strict validity gates;
  all batch-128 blocks were gate-excluded and no batch-128 claim is made.
