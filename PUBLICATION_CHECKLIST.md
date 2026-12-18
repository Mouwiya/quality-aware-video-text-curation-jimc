# Release checklist (JIMC-0029-2026)

This repository is a curated publication companion; the original development repository is retained separately as a historical reference.

- [x] Record the original repository reference without modifying it.
- [x] Include core preprocessing, selection, training and independent-feature evaluation scripts.
- [x] Include aggregate paired-seed statistics, epoch diagnostics and overlap-sensitivity summaries.
- [x] Explain fixed training conditions and the negative/inconclusive primary result.
- [x] Distinguish original independent-feature retrieval from retrospective prompt-conditioned scoring.
- [x] Include the historic freeze inventory and its SHA-256 references.
- [x] Exclude downloaded videos, caches, checkpoint weights and source dataset archives.
- [x] Add V5 Figures 1–4 and Supplementary Figures S1–S3 under `figures/`.
- [x] Add V5-aligned main Tables 1–5 under `results/tables/`.
- [x] Document manifest access restrictions in `provenance/frozen_manifest_audit.md`.
- [ ] Decide whether frozen selection and evaluation manifests may be redistributed; inspect CSV columns for original captions, identifiable URLs or restricted video metadata **before publication**.
- [ ] If permissible, add the exact frozen manifest bytes, and verify their SHA-256 checksums against the historic inventory.
- [x] Document withheld-manifest restrictions and incomplete-replay limitations; add an access-request procedure if one can be supported.
- [x] Perform a basic static scan of 21 committed Python scripts for obvious hardcoded tokens, credentials, personal Windows paths and direct media URLs (no matches). This is not a comprehensive security audit.
- [ ] Complete final manual public-release inspection, including third-party licensing and any unscanned data content.
- [x] Verify all seven uploaded figure PNGs are byte-identical to the V5 figure package (Git blob SHA-1 match).
- [ ] Verify that the final submitted manuscript Data Availability link points to this **JIMC** repository.
- [x] Add an MIT licence for original project software with clear third-party exclusions.
- [ ] Confirm rights to license all contributed code and figures; review any external/copied components before public release.
- [ ] Change this repository's visibility from **private** to **public** no later than publication, then verify access in a signed-out browser.
- [ ] Add the final article DOI and publication metadata to README/CITATION.cff after acceptance.

Do not represent aggregate result inspection as a full end-to-end experiment reproduction. Do not claim source dataset ownership or the release of inaccessible videos.
