# Neurocomputing submission review

## Submission candidate

Use the manuscript PDF, source ZIP, supplementary ZIP and highlights from the same revision. The cover letter is supplied separately to the corresponding author.

| Check | Outcome |
|---|---|
| Released results | All 170 job IDs reconcile to the registry. All 170 row digests verify. The class counts reproduce every top-1 score. The two pairs of jobs sharing checkpoint digests also share all released metrics. |
| Hardware | For all 288 retained pairs, achieved MAC reduction and checkpoint bytes agree with the technical reports. Paired latency, throughput, memory and size ratios reproduce from the recorded numerator and denominator. |
| Analysis | All 15 headline checks pass. Both notebooks reproduce the released JSON summaries. The table, supplement and figure scripts regenerate their outputs. The four supplementary tables match the upload archive byte for byte. |
| Methods | The manuscript now gives the implemented dense learning-rate schedule, the validation window and tie rule for inherited recovery, and the final-epoch selection for the from-scratch control. The random-protection and dense-recovery descriptions in the repository match the study design. |
| Submission files | All 53 provenance hashes verify. A clean build of the editable source ZIP reproduces the text of the 15-page PDF, with all bibliography entries cited and no unresolved references. Figure 3 is on page 11 and Discussion begins on page 12. The five highlights are each within 85 characters. |

The [initial artifact commit](https://github.com/AT-14/secure-model-pruning-artifacts/commit/90355a663770be1425ba64b52fb0f86cb3874f0b) contains both the authors’ account of the internal freeze and the outcome files. The protocol locks are private. The date of first comparative inspection and prospective public registration cannot be verified from that commit. The manuscript distinguishes this from the documented post-release statistical model fit. The released data support reanalysis, while independent retraining and private execution history remain outside this verification. The CIFAR-100-only design, low MobileNet baseline, incomplete hardware coverage and unavailable root identities are disclosed. Author sign-off and the journal's live submission checks remain.

## Earlier manuscript revision (superseded page and table numbers)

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
| Jargon, declarations, acknowledgment and terminology | Replaced the amendment jargon, consolidated the AI disclosure, and standardized the paper’s spelling, model names, notation and device name. The abstract describes runtime measurements and the missing primary endpoint in 197 whitespace-delimited words. |
| Citations | Updated the source supporting post-pruning recovery and the PMLR, ICLR, ECCV and NeurIPS entries. The Neural Networks paper has an article number. Wang et al. is cited as published online because the publisher lists it in Articles in Advance. DOIs use a common URL format. |
| Wording and conclusion | Rewrote the MobileNet range, the two schedule-specific losses and informal phrases. The conclusion distinguishes the one-shot and progressive accuracy tiers at 40% on the larger architectures. |

## Checks on the earlier manuscript revision

- Cross-checked the split seeds, augmentation, model constructors, treatment logic and candidate-set selection against the released driver. The paper now records reflection padding, deterministic spatial means and the sampled candidate pool.
- Reconciled 170 sealed rows with the registered jobs. Two pairs share checkpoint digests, giving 168 distinct digests. The original training and timed GPU runs were not repeated.
- Linked the dataset and model families to their original publications. The final manuscript contains 22 cited bibliography entries, a corresponding-author email, six keywords, CRediT roles, funding, competing-interest, data-availability and AI-use statements. The separate file has five highlights, each at most 77 characters.
- Built the figures directly from the measured rows as vector PDFs. Compiled the flat LaTeX source ZIP in a clean directory and compared the extracted PDF text with the repository build. The 12-page build resolves its figure, table, section and bibliography references.

## Final submission audit, 4 December 2026

The current paper, source archive and supplements should be taken from the same commit.

| Review point | Finding and disposition |
|---|---|
| Secondary quality endpoints | All 170 released rows contain the metrics. S1 reports all 38 architecture/condition/target means including dense comparators. S2 gives the corresponding 3,800 class means. The class-wise correct counts reproduce top-1 for every job. No new test predictions were generated. |
| Parameters, memory and size | S3 reports absolute counts, bytes, peak allocated bytes and paired ratios across the retained populations. The matched-random comparison leaves a parameter imbalance, especially on ResNet34. |
| Four versus eight conditions | Corrected the primary summary to the same four cells at both targets. The 40% losses from the released scores are 0.848 and 0.9725 pp. The eight-condition results are explicitly secondary to that comparison. |
| Schedule | Added progressive-minus-one-shot contrasts at each target and protection level and reported the 40% result in the abstract. Checked the model interval half-widths (about 0.289 pp for contrasts, 0.343 for cell means). |
| Hardware completeness | The 144 planned jobs per batch across five sessions yield 2,160 planned measurements. Retained 216/720 at batch 1, 72/720 at batch 32 and 0/720 at batch 128. Only MobileNet contributes batch-32 data. The coverage table includes every session, even when zero pairs survived. |
| MobileNet | The 45.48% dense mean reproduces. The released constructor retains the default downsampling stem. The paper describes the resulting limitation. A stem change would be a separate experiment. |
| Timing, registration and determinism | Identified the internal protocol freeze and post-release model fit. Documented deterministic settings and the absence of an independent same-seed replay. |
| Root overlap | S4 gives the audited set size for all 13 seeds/architectures and the two VGG digest coincidences. Exact root identities and intersections require the private manifests. Distinct digests do not establish disjoint sets. |
| Other scientific claims | Reproduced the maximum paired losses of 1.91 and 2.10 pp and Pearson r = −0.068625. Added a batch-stratified scatter plot and qualified the interpretation. Added the difference between NetAdapt’s measured platform target and this study’s MAC targets. |
| Presentation | Enabled line numbers; revised keywords, MobileNet wording, seeds per architecture, the results opening and data availability. Separated Figure 1 by architecture and target and moved the Figure 2 legend outside the panels. |
| Files and references | Five highlight bullets already existed and fit within 85 characters. Added a cover letter for author review. Checked titles against publication records and corrected the historical venue for reference 15. Both ORCIDs already appear in CITATION.cff. Retained the cited repository URL. |
| AI disclosure | Moved research implementation and analytic uses into Methods and identified manuscript review in the writing declaration. The authors must verify exact tools, versions where known, use and oversight. |

### Verification and upload

The 15 headline checks passed. Both notebook analyses reproduced the released JSON summaries. All 170 unique sealed IDs match the registry and represent 168 distinct checkpoint digests. The released aggregates support the public analysis. The original training and timing require private inputs and the original environment. The missing batch-128 endpoint remains missing.

Use `paper/neurocomputing-source.zip` for editable LaTeX, `paper/manuscript.pdf` for visual comparison, `paper/supplementary-tables.zip` for S1–S4, and the separate highlights in `paper/`. The cover letter was prepared separately for the corresponding author. The source archive has the class, tables and all three vector figures at its root.

The investigation of pruning schedules and neural architectures fits the journal's stated scope. Elsevier requests a manuscript-preparation AI declaration and a Methods description when AI contributes to research. The authors supplied the 29-page Neurocomputing Guide for Authors dated 4 December 2026. The two-column LaTeX source is permitted. Submit the editable source and the manuscript PDF (p. 14), and supply the three vector PDFs as individual artwork files (pp. 17–18). The corresponding author's email is on the title page. The affiliation includes the [department's published postal address](https://uaeu.ac.ae/en/cit/departments/csse/contacts.shtml). Highlights are encouraged, and all five meet the length limit. A mandatory cover letter or line numbering is not specified in this guide.

Attach the supplementary ZIP with the caption “Tables S1–S4: sealed-test quality metrics, per-class accuracy, paired hardware resources, and protected-root counts.” Under the journal's Option C data policy (p. 20), enter the [versioned results link](https://github.com/AT-14/secure-model-pruning-artifacts/tree/v1.0.0/results). This is the authors' available public deposit. The guide does not name GitHub specifically. If the portal requests an additional data deposit or an explanation for private material, provide it there. Do not supply an invented DOI.

Both authors should approve their editable biographies (up to 100 words each) and supply a separate passport-type photograph each (Vitae, p. 23). The corresponding author should complete Elsevier's declarations tool, select “I have nothing to declare” if accurate, and upload its generated Word file, even with the declaration in the manuscript (p. 9). The submission declaration and final Editorial Manager PDF require author approval. Both authors are affiliated with the Department of Computer Science and Software Engineering at United Arab Emirates University. The corresponding author confirmed that the research received no funding. Confirm author approvals, contributions, competing interests and ORCIDs with the coauthor. If available, release the two per-seed protected-root lists so that readers can verify the control comparison.

[Journal scope](https://shop.elsevier.com/journals/neurocomputing/0925-2312) · [Guide for Authors](https://www.sciencedirect.com/journal/neurocomputing/publish/guide-for-authors) · [Elsevier LaTeX submission help](https://www.elsevier.support/publishing/answer/how-to-submit-a-latex-file-in-editorial-manager) · [AI disclosure policy](https://www.elsevier.com/en-gb/about/policies-and-standards/generative-ai-policies-for-journals) · [Reference 15](https://doi.org/10.1109/CVPR.2017.643)
