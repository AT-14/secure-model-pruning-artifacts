Supplementary tables for Structured Pruning at Matched Compute Budgets
Abdallah Abu Zaid and Mohammad Masud

S1, accuracy.csv. Arithmetic means across architecture-specific seeds for each
condition, including dense baseline and recovery. Top-1 and top-5 are percentages.
Macro-F1 and 15-bin equal-width expected calibration error are on the 0–1 scale.
Negative log-likelihood is in natural-log units. A blank target denotes dense.
Targets 0.25 and 0.4 are fractions of baseline MACs removed.

S2, per_class.csv. Mean top-1 accuracy (%) for each official CIFAR-100 fine-label
index (0–99) within the same cells. Each seed was scored on the same test set,
with 100 images per class. Seed-level values are in the sealed release.

S3, resources.csv. One row per observed architecture, target, condition and batch.
Baseline is the paired dense recovery control. Structural means weight each
seed checkpoint once in its cell. Memory medians weight each retained paired
measurement once. Absolute memory and serialized state-dict sizes are in bytes.
Ratios use the corresponding paired baseline. Missing batch/architecture cells
have no retained observations. Repeated sessions are not independent models.

S4, protection.csv. One row per architecture and seed at the 40% target.
roots_per_set is the audited matched count. identical_checkpoint compares
the two one-shot checkpoint digests. Root names and intersection counts were
not released. Identical weights alone do not establish identical exclusion sets.

Regenerate these CSVs with python paper/analysis_supplement.py in the repository.
