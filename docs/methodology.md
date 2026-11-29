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

**Total: 13 units, 170 trained models, every one evaluated once on the sealed
test.**

## The recipes (what each condition isolates)

All recipes prune **whole Conv2d output channels** (filters, with their coupled
BatchNorm, bias, and downstream kernels), using a dependency-graph pruning
implementation, then apply the same 30-epoch recovery retraining.

1. **Core axis (at 25% and 40% MACs-reduction targets):** global-L2 ranking ×
   {one-shot, progressive four-stage schedule} × {protection on/off}.
   Protection = the 25% of convolution layers whose damage (measured by a
   10%-probe test cut against a fixed 1,024-image calibration set) is largest —
   — get shielded from the pruning score at the same fixed target.
2. **Ranking-alternative axes (40% only):** Taylor importance, random
   protection (the shield list chosen at random — a control), and a uniform
   local-L2 variant.
3. **Weight-origin control (40% only):** the from-scratch condition trains the
   pruned *shape* from random weights, never inheriting the dense solution.
4. **Recovery control:** the dense model retrained (no pruning) with the same
   recovery budget, bounding how much of any change is "just extra training".

## The fixed rules (selected)

- Deterministic training: fixed seeds controlling all random choices; exact
  GPU arithmetic; identical data order for the branches compared.
- Budget tolerance: realized compression must land within **1.0 percentage
  point** of the requested target; observed worst case **0.66 pp**.
- Data handling: the official test set was withheld physically outside the
  workspace, bound by digest, and accessed exactly once (after every training
  and design decision was complete).
- Analysis posture: descriptive, no confirmatory significance claims with 5
  seeds per architecture; comparisons are within-architecture, paired on the
  seed.

## How the rules evolved

The rules were frozen before any results existed. All later adjustments were
tooling and process fixes recorded as 14 numbered amendments; none changed a
measured quantity, a threshold, an eligibility rule, or a claim level. The
sealed evaluation was executed once, on a GPU-matched environment, under a
frozen authorization listing its exact inputs before any score was read.
