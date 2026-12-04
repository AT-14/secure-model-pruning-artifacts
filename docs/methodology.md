# Methodology

*A short, plain-language summary of the study's design rules. This is a
reading aid; the complete machine-readable rules and their version history
live in the authors' private evidence set.*

## What was run

A factorial study of structured channel pruning on **CIFAR-100** over three
convolutional architectures:

| Architecture | Role | Seeds | Menu per seed-unit |
|---|---|---|---|
| VGG16-BN | confirmatory | 2026–2030 (5) | 12 pruning recipes + 2 reference runs = 14 |
| ResNet34 | confirmatory | 2026–2030 (5) | same as VGG16-BN |
| MobileNetV3-Small | exploratory (descriptive reporting only) | 2026–2028 (3) | the 8 recipes at the 40% target + 2 reference runs = 10 |

**Total: 13 units, 170 logical jobs and 168 distinct checkpoint digests. The sealed release contains one row per job.**

## The recipes (what each condition isolates)

All recipes prune **whole Conv2d output channels** (filters, with their coupled
BatchNorm, bias, and downstream kernels), using a dependency-graph pruning
implementation, then apply 30 epochs of recovery when inheriting weights. The from-scratch control follows a separate 190-epoch schedule.

1. **Core axis (at 25% and 40% MACs-reduction targets):** global-L2 ranking ×
   {one-shot, progressive four-stage schedule} × {protection on/off}.
   A local 10% probe measures the calibration-loss increase for each scorable root on 1,024 fixed examples. The protected condition excludes the top quarter of scored roots, rounded up, from direct pruning.
2. **Ranking-alternative axes (40% only):** Taylor importance, matched-random
   protection (equal root count and closest direct root MAC total among the candidate sets examined), and a uniform
   local-L2 variant.
3. **Weight-origin control (40% only):** the from-scratch condition trains the
   pruned *shape* from random weights, never inheriting the dense solution.
4. **Recovery control:** the dense model retrained (no pruning) with the same
   recovery budget, providing the seed-matched reference for accuracy loss. No pruned arm omitted recovery.

## The fixed rules (selected)

- Deterministic training: fixed seeds controlling all random choices; deterministic
  operations in the pinned environment; identical data order for the branches compared.
- Budget tolerance: realized compression must land within **1.0 percentage
  point** of the requested target; observed worst case **0.66 pp**.
- Data handling: the official test set was withheld physically outside the
  workspace, bound by digest, and accessed exactly once (after every training
  and design decision was complete).
- Analysis posture: descriptive, no confirmatory significance claims with 5
  seeds per architecture; comparisons are within-architecture, paired on the
  seed.

## How the rules evolved

The authors report an internal freeze of version 1.0 on 19 September 2026 and describe amendments 001–013 as preceding inspection of comparative outcomes. The public repository includes outcomes alongside the manuscript. The protocol locks are private and no public log dates the first inspection. Amendment 014 documented collection of run records, handling of missing measurements, and sealed evaluation. The
sealed evaluation was executed once, on a GPU-matched environment, under a
frozen authorization listing its exact inputs before any score was read.
