# Neurocomputing submission review

## Professor’s comments

| Point | Disposition in the revised manuscript |
|---|---|
| “Secure” title and repository | The paper, README and citation metadata identify the pruning question. The original repository URL is retained to preserve existing links. |
| Protection, local pruning and matched random control | Sections 3 and 6 describe direct exclusion of convolution roots. Uniform-local pruning applies one nominal ratio. The random control matches root count and selects the closest direct MAC sum among at most 1,000 candidate sets. |
| Prespecified practical tiers and model | Table 3 gives all 32 accuracy cells against paired dense recovery. Table 4 reports the registered model fitted during revision to the 80 core rows, with protection contrasts and approximate intervals. Section 5.2 gives the common interval half-width for the fitted cell means. |
| Latency and missing throughput | Section 5.4 distinguishes the 2.9% pooled batch-1 reduction from the 5% improvement threshold and the descriptive ±3% band. Five allocations ran and four contributed retained pairs. The abstract reports the missing batch-128 primary endpoint. Each batch-128 job records only attempt 1, marked invalid. The public aggregate gives report digests and paths. Block-level failure reasons and a contemporaneous explanation for stopping retries are unavailable. |
| Size of accuracy differences and reliability | “Less than one percentage point” is scoped to the condition means on VGG16-BN and ResNet34. MobileNet’s range is 12.82 points. Section 5 reports the paired losses by schedule and explains the limitations of three seeds. |
| Near-zero correlation, timing harness, per-architecture hardware | The paper reports Pearson’s r of −0.07 for the pooled MAC reduction and latency ratio. Table 5 separates architectures and batches. Section 5.4 discloses the separate 25-warm-up, 100-repeat harness and excludes it from endpoint estimates. |
| Results order, section references and roadmap | Section 5.2 presents the primary comparison first. Section 5.1 points to the two accuracy subsections. The introduction includes the conclusion in its roadmap. |
| Scratch architecture, budget dispersion, failure legend, pilot seed | Section 4.2 identifies the unprotected one-shot topology and reinitialization. Table 2 defines the sample standard deviation. Figure 1 omits the empty failure legend. The pilot seed differs from both fixed data-selection seeds. |
| Jargon, declarations, acknowledgment and terminology | Replaced the amendment jargon, consolidated the AI disclosure, credited Kaggle, and standardized the paper’s spelling, model names, notation and device name. The abstract describes runtime measurements and the missing primary endpoint in 197 whitespace-delimited words. |
| Citations | Updated the source supporting post-pruning recovery and the PMLR, ICLR, ECCV and NeurIPS entries. The Neural Networks paper has an article number. Wang et al. is cited as published online because the publisher lists it in Articles in Advance. DOIs use a common URL format. |
| Wording and conclusion | Rewrote the MobileNet range, the two schedule-specific losses and informal phrases. The conclusion distinguishes the one-shot and progressive accuracy tiers at 40% on the larger architectures. |

## Additional checks

- Cross-checked the split seeds, augmentation, model constructors, treatment logic and candidate-set selection against the released driver. The paper now records reflection padding, deterministic spatial means and the sampled candidate pool.
- Reconciled 170 sealed rows with the registered jobs. Two pairs share checkpoint digests, giving 168 distinct digests. The original training and timed GPU runs were not repeated.
- Linked the dataset and model families to their original publications. The final manuscript contains 22 cited bibliography entries, a corresponding-author email, six keywords, CRediT roles, funding, competing-interest, data-availability and AI-use statements. The separate file has five highlights, each at most 77 characters.
- Built the figures directly from the measured rows as vector PDFs. Compiled the flat LaTeX source ZIP in a clean directory and compared the extracted PDF text with the repository build. The 12-page build resolves its figure, table, section and bibliography references.

## Author sign-off

Use the manuscript and files from the same revision. The corresponding author should confirm the author declarations with the coauthor, complete the live portal fields, and inspect the portal-generated PDF before final approval. The journal-specific guide could not be retrieved during this check. Article-type-specific prompts, declarations and other upload fields therefore remain subject to the live submission workflow. The journal decides suitability and acceptance.

[Elsevier’s Editorial Manager LaTeX instructions](https://www.elsevier.support/publishing/answer/how-to-submit-a-latex-file-in-editorial-manager) · [Neurocomputing Guide for Authors](https://www.sciencedirect.com/journal/neurocomputing/publish/guide-for-authors) · [Wang et al., publisher record](https://doi.org/10.1287/ijoc.2024.0991)
