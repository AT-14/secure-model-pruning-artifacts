# Provenance note

Shipped result values are **verbatim values** produced by the study's measured
pipeline; no measurement was recalculated to fit the narrative. One stale
non-measurement label in `resnet34_cifar_seed_2026.json` was normalized from
`"overall_status": "in_progress"` to `"completed_eligible"` at close-out,
consistent with its execution, pass, and eligibility fields and the frozen
registry. `results/PROVENANCE.json` maps each listed public artifact to its
SHA-256 and a plain-language statement of which measurement produced it.

Where the full evidence lives: the authors retain the complete digest-verified
execution record — per-job manifests, protocol version locks, kernel logs,
retrieval receipts — in a private evidence set. That set can be audited on
request; its purpose is to allow any number here to be traced backwards to the
run that produced it (paper number → release row → checkpoint digest → audited
unit → frozen training rules).

Derived files are identified by `"derived"` in their `origin` descriptions in
the provenance index. The two notebook-built summaries and notebook-built
figures are recomputed from the shipped artifacts by the notebooks in this
repository, so a reader can reproduce them and confirm the paper's statements.

## About path strings inside the JSON artifacts

Some evidence fields quote the private evidence tree's internal folders (`results/phase2_scientific/...`). Those folders carry two historical stage-name tokens used during development (a numbering scheme for the study's build stages). They are retained for traceability and are not part of the study's methods. Absolute local paths were normalized to repository-relative form in these copies.
