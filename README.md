# Structured Pruning at Matched Compute Budgets: Effects of Root Protection and Pruning Schedule

**Official artifact repository for the paper** (Neurocomputing submission). The historical repository URL is retained for existing citations.

One question drove this study: *when everything else is controlled, which
ingredients of a structured-pruning recipe actually matter?* We ran the full
factorial experiment — 13 units, **170 logical jobs** (168 distinct released checkpoint digests),
budgets matched within 0.66 pp — and evaluated **each logical job's checkpoint
exactly once, blind**, against a withheld 10,000-image test set.

## Headline results (sealed test)

Across the same four core conditions, mean paired losses against dense recovery were 0.38 and 0.51 points at 25% MAC reduction and 0.85 and 0.97 at 40% for VGG16-BN and ResNet34, respectively.

The table below gives the secondary comparison with the original dense model. The 25% column averages four core conditions and the 40% column includes four additional controls (changes computed before rounding).
The primary endpoint uses the seed-matched dense recovery control.

| Architecture | Dense | 25% MACs cut | 40% MACs cut |
|---|---|---|---|
| VGG16-BN | 73.81% | 73.26% (−0.56 pp) | 72.85% (−0.96 pp) |
| ResNet34 | 78.67% | 77.77% (−0.89 pp) | 77.43% (−1.23 pp) |
| MobileNetV3-Small | 45.48% | — | 41.21% (−4.27 pp, heterogeneous) |

- At 40% on VGG16-BN and ResNet34, both one-shot core conditions met the strict accuracy tier (≤1 pp loss against dense recovery). Both progressive conditions met the relaxed tier (≤2 pp).
- On VGG16-BN and ResNet34, mean protected-minus-unprotected accuracy differences ranged from −0.15 to +0.02 pp when averaged across both targets within each schedule. On MobileNet at 40%, the differences were −3.2 pp for one-shot and −11.2 pp for progressive pruning (three seeds).
- **The observed linear correlation of MAC reduction with latency ratio is near zero** (median
  latency ratio 0.97–0.98; Pearson r = −0.07), while checkpoint size drops
  to 0.61–0.66 of dense.

Run `python paper/analysis_tables.py` to regenerate the paired accuracy tiers, internally specified model contrasts, and architecture-specific hardware tables. Run `python paper/analysis_supplement.py` for secondary endpoints, resource measurements, root counts and planned versus retained coverage. No valid batch-128 primary throughput estimate was available.

The [Editorial Manager source archive](paper/neurocomputing-source.zip) contains the manuscript, tables, and vector figures in a single directory. The [supplementary tables S1–S4](paper/supplementary-tables.zip) and [highlights](paper/highlights.txt) are separate upload files.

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
