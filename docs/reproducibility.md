# Reproducibility guide

## What you can do from this repository alone

**Recompute the paper's summaries from the shipped artifacts** (recommended
first step):

```bash
pip install matplotlib
jupyter execute notebooks/01_sealed_results_overview.ipynb   # or run interactively
jupyter execute notebooks/02_hardware_measurements.ipynb
```

Notebook 01 rebuilds `results/sealed_test_summary.json` and
`figures/sealed_accuracy_summary.png` from `results/sealed_test_release.json`.
Notebook 02 rebuilds `results/hardware_efficiency_summary.json` and
`figures/latency_vs_macs_scatter.png` from `results/hardware_efficiency.json`.
Both write new derived files and do not modify the shipped artifacts.

**Read the per-unit results.** `results/technical_reports/<architecture>__<seed>.json`
contains each unit's condition rows (technical pass flags, achieved budgets,
structural checks) — the tables in the paper are direct views of these.

**Browse the sealed evaluation.** `results/sealed_test_release.json` holds one
row per trained model (170 rows: top-1/top-5 accuracy, macro-F1, NLL,
calibration error, per-class accuracies), each bound to its checkpoint digest,
with the withheld test set's digest in the document header.

**Verify integrity of the shipped files.** `results/PROVENANCE.json` lists the
SHA-256 of every shipped artifact and, in plain language, which measurement
produced each one.

## What needs the full environment (code/service)

- Re-training runs require the pinned environment (see `code/requirements.txt`)
  and a CUDA GPU; `code/pilot.py` is the training/pruning driver and
  `code/aggregate_evaluator.py` the aggregate-sealing evaluator. These modules
  are provided for inspection and re-execution on your own hardware; the exact
  run configuration they consumed is described in `docs/methodology.md`.

## Honesty notes (also stated in the paper)

- The sealed test was evaluated once, blind, after all design decisions; the
  numbers here are from that single evaluation.
- Statistical stance is descriptive (paired comparisons; no rejection-based
  confirmatory claims with five seeds).
- Hardware conclusions rest on the pairs that passed strict validity gates;
  all batch-128 blocks were gate-excluded and no batch-128 claim is made.
