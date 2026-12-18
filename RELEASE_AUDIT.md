# Release audit — 18 December 2026

**Repository:** https://github.com/Mouwiya/quality-aware-video-text-curation-jimc  
**Audit reference commit:** `138d0419a1f2e7cff1d6f1179430af012a44ea78` (subsequent audit documentation commits are administrative).  
**GitHub-reported visibility:** **public**. The separate unsigned-browser test was not completed by this audit.

## Verified

- `main` contained 58 tracked files at inventory time: 21 Python scripts, seven final V5 figure PNGs, five main manuscript CSV tables, experiment configuration, MIT `LICENSE`, README and reproducibility/provenance documentation.
- No manuscript DOCX/PDF, third-party video bytes or checkpoint binaries occurred in the tracked file inventory.
- All seven `figures/*.png` Git blob SHA-1 hashes matched the corresponding images extracted from `JIMC-0029-2026-V5.docx` byte-for-byte; no substituted older artwork.
- Main CSV Tables 1–5 were checked against the displayed numerical V5 values. Primary internal T2V R@1 comparison: Quality 24.63%, Random 22.80%, mean difference +1.83 pp, descriptive 95% CI [-5.87, 9.54], exact sign-flip p = 0.50. No confirmed quality-selection benefit.
- The updated V5 Data Availability statement references this new JIMC repository.
- Twenty-one tracked Python scripts had previously been scanned for obvious hardcoded tokens, local Windows paths, credential assignments and direct third-party video URLs, with no pattern matches. This is *not* a full security review.
- The raw five experimental split manifests and proprietary media are absent, and the absence is explained in `REPRODUCIBILITY.md` and `provenance/frozen_manifest_audit.md`. Only Alignment-10K and Quality-10K original manifest file hashes have been directly compared with locally supplied copies; the other three are historic provenance inventory values.
- The MIT licence covers original software code only, subject to valid rights. It is not a licence for source data, clips, captions, checkpoints or third-party models.
- The original development repository was not altered.

## Remaining caveats and follow-up

1. Independently open the repository in a signed-out browser to confirm outside access. The authenticated GitHub repository API currently reports `public`.
2. The operator must confirm ownership or rights for each original software file before asserting that it can validly be licensed under MIT. Review any upstream third-party code notices and image attribution/licensing separately.
3. The repository publishes scripts and aggregate evidence **not a complete one-command recreation**: frozen split bytes, media, trained checkpoints and the retrospective prompt-conditioned evaluator are not included.
4. Published figure image identity is byte-verified; independent line-by-line visual editorial assessment of all figures has not been separately documented.
5. No clean-room installation, training, or end-to-end retrieval rerun has been completed for this public snapshot.
6. Article DOI and definitive publication metadata are pending; do not describe the manuscript as published.

**Decision:** Suitable to share *as a publicly accessible code-and-aggregate-evidence companion with explicit reproducibility limitations*, subject to item 2 (ownership/third-party rights) and independent access confirmation. Do not claim complete reproduction from released files alone.
