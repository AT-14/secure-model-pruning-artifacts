# Data

This study uses the **CIFAR-100** dataset (Krizhevsky, 2009 — University of
Toronto). License: none was provided with the dataset (recorded as
`NOASSERTION` after a provenance review; the dataset is publicly distributed
by its authors for research use).

## Splits used (exactly 60,000 images total)

| Split | Images | Use |
|---|---|---|
| Training | 45,000 | model training (from the official 50,000-image train partition) |
| Validation | 5,000 | held out from the same train partition; model selection + all intermediate accuracy feedback |
| **Sealed test** | 10,000 | the official test partition — **withheld outside the development environment**, bound by SHA-256 digest, accessed exactly once |

## What is (and is not) shipped here

- The dataset itself is **not redistributed** (download it from the canonical
  source, or it downloads automatically via `torchvision.datasets.CIFAR100`).
- The sealed test's identity travels as a digest inside
  `results/sealed_test_release.json` (`sealed_test_sha256`), so the single
  evaluation on record is tied to the exact withheld file.
- The deterministic split and training-only normalization procedures are
  described in `paper/manuscript.tex` (Architectures and Dataset).

No new human-subject or animal data were collected for this study.
