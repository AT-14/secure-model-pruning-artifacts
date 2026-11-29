# Secure Model Pruning with Deterministic Training for Hardware-Efficient AI

**Official artifact repository for the paper** (Neurocomputing submission).

One question drove this study: *when everything else is controlled, which
ingredients of a structured-pruning recipe actually matter?* We ran the full
factorial experiment — 13 units, **170 deterministically trained models**,
budgets matched within 0.66 pp — and evaluated **each logical job's checkpoint
exactly once, blind**, against a withheld 10,000-image test set.

## Headline results (sealed test)

| Architecture | Dense | 25% MACs cut | 40% MACs cut |
|---|---|---|---|
| VGG16-BN | 73.81% | 73.26% (−0.55 pp) | 72.85% (−0.96 pp) |
| ResNet34 | 78.67% | 77.77% (−0.90 pp) | 77.43% (−1.24 pp) |
| MobileNetV3-Small | 45.48% | — | 41.21% (−4.27 pp, heterogeneous) |

- Pruning + a uniform recovery budget keeps **≥96% of dense accuracy at the
  40% target** on VGG16-BN and ResNet34, in every registered condition.
- **Protection shows no advantage** at matched budgets on the larger
  architectures (−0.15 to +0.02 pp) and **harms the smallest** (−3.2 to
  −11.2 pp at 40%). Reported as an honest, descriptive negative outcome.
- **MAC reduction is weakly correlated with wall-clock latency** (median
  latency ratio 0.97–0.98; Pearson r = −0.07), while checkpoint size drops
  reliably to 0.61–0.66 of dense.

## Verify in one command

```bash
python reproduce.py
```

This recomputes the 15 checked study-count, dense/tier-mean, and hardware
statistics directly from `results/` and prints PASS/FAIL per check (currently
15/15). No GPU, no training — the shipped artifacts are the inputs.

For the derivation step by step, run the notebooks:

```bash
pip install matplotlib jupyter
jupyter notebook notebooks/01_sealed_results_overview.ipynb   # accuracy summary
jupyter notebook notebooks/02_hardware_measurements.ipynb     # hardware medians + r
```

## Claim → evidence map

| Paper claim | Shipped artifact | Verified by |
|---|---|---|
| 13 audited units / 170 logical jobs | `results/experiment_registry.json` | `reproduce.py` |
| Per-unit condition results, budget fidelity | `results/technical_reports/<architecture>_seed_<seed>.json` | tables in `paper/` |
| Sealed-test accuracies (170 rows) | `results/sealed_test_release.json` | `reproduce.py` + notebook 01 |
| Per-tier means (dense/recovery/25/40) | `results/sealed_test_summary.json` | `reproduce.py` + notebook 01 |
| Hardware medians, ratios, r | `results/hardware_efficiency.json` | `reproduce.py` + notebook 02 |
| SHA-256 integrity anchors for the core artifacts | `results/PROVENANCE.json` | re-hash any listed file |

## Repository layout

| Path | Contents |
|---|---|
| `paper/` | manuscript (PDF + LaTeX, Neurocomputing format), tables, highlights |
| `figures/` | all paper figures |
| `results/` | the frozen artifact set described above |
| `notebooks/` | the two analysis notebooks |
| `code/` | the training/pruning driver (`pilot.py`) and aggregate evaluator |
| `data/` | dataset provenance and handling statement |
| `docs/` | methodology summary, reproducibility guide, provenance note |

## Data statement

The study uses the public CIFAR-100 dataset (50,000 training images: 45,000
train + 5,000 validation). The official 10,000-image test set was withheld
outside the development environment, bound by digest, and accessed exactly
once for the single sealed evaluation whose release is shipped in
`results/sealed_test_release.json` — it is not redistributed here. See
`data/README.md` and `docs/provenance_note.md`.

## Citation

Cite the paper and this artifact set via `CITATION.cff`.

## License

MIT — see `LICENSE`. Artifacts are provided as-is for study and verification.
