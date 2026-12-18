# Release checklist (JIMC-0029-2026)

This repository is a curated publication companion; the original development repository is retained separately as a historical reference.

- [x] Record the original repository reference without modifying it.
- [x] Include core preprocessing, selection, training and independent-feature evaluation scripts.
- [x] Include aggregate paired-seed statistics, epoch diagnostics and overlap-sensitivity summaries.
- [x] Explain fixed training conditions and the negative/inconclusive primary result.
- [x] Distinguish original independent-feature retrieval from retrospective prompt-conditioned scoring.
- [x] Include the historic freeze inventory and its SHA-256 references.
- [x] Exclude downloaded videos, caches, checkpoint weights and source dataset archives.
- [ ] Decide whether frozen selection and evaluation manifests may be redistributed; inspect CSV columns for original captions, identifiable URLs or restricted video metadata **before publication**.
- [ ] If permissible, add the exact frozen manifest bytes, and verify their SHA-256 checksums against the historic inventory.
- [ ] If not permissible, document the restricted-input access procedure and maintain the explicit incomplete-replay limitation.
- [ ] Check that all source code and result files are appropriate for public disclosure, and that no local paths, credentials, API tokens or licensing-restricted material are present.
- [ ] Verify that any published manuscript Data Availability link points to this **JIMC** repository.
- [ ] Change this repository's visibility from **private** to **public** no later than publication, then verify access in a signed-out browser.
- [ ] Add the final article DOI and publication metadata to README/CITATION.cff after acceptance.

Do not represent aggregate result inspection as a full end-to-end experiment reproduction. Do not claim source dataset ownership or the release of inaccessible videos.
