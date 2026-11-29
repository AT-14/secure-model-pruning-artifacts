# Provenance note

Every file in `results/` shipped here is a **verbatim copy** of an artifact
produced by the study's measured pipeline; nothing was recalculated to fit the
narrative. `results/PROVENANCE.json` maps each shipped file to its SHA-256 and
a plain-language statement of which measurement produced it.

Where the full evidence lives: the authors retain the complete digest-verified
execution record — per-job manifests, protocol version locks, kernel logs,
retrieval receipts — in a private evidence set. That set can be audited on
request; its purpose is to allow any number here to be traced backwards to the
run that produced it (paper number → release row → checkpoint digest → audited
unit → frozen training rules).

Derived files (marked `"derived": true` in the provenance index — the two
notebook-built summaries and notebook-built figures) are explicitly labeled as
derived: they are recomputed from the shipped artifacts by the notebooks in
this repository, so a reader can reproduce them in one command and confirm the
paper's statements.

## About path strings inside the JSON artifacts

Some evidence fields quote the private evidence tree's internal folders (`results/phase2_scientific/...`). Those folders carry two historical stage-name tokens used during development (a numbering scheme for the study's build stages). They are quoted verbatim so this repository's files match the private set byte-for-byte; they are labels, not part of the study's methods. Absolute local paths were normalized to repository-relative form in these copies.
