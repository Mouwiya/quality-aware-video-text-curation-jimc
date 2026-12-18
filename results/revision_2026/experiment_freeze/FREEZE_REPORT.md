# Experiment evidence freeze — JIMC-0029-2026

Status: **EVIDENCE_COMPLETE_WITH_OPEN_ISSUES**

Git HEAD at generation: \`c50b96fc7d638df48ce145ab333ff2c58d84868c\`

## Main result (pre-specified final epoch 5)

| Metric | Quality − Random paired mean (pp) | 95% t CI (pp) | exact p |
|---|---:|---|---:|
| R@1 | +1.833 | [-5.873, +9.540] | 0.500 |
| R@5 | -0.400 | [-12.811, +12.011] | 1.000 |
| R@10 | -1.800 | [-14.063, +10.463] | 0.500 |

## Validation

- WP1 reported: PASS; freeze validation issues: 0
- Epoch summary rows: 150; duplicate sensitivity summary rows: 30
- Historical manuscript passages flagged for review: 26
- Training records shorter than 3 whitespace words: 3

## Open issues (not solved by the evidence freeze)

- Original full-manuscript reviewer comments must be checked item-by-item before final response.
- Three training records in Random-10K have fewer than three whitespace tokens; verify original filtering implementation, preserve frozen splits.
- Static trainer parity is not frame-level numerical equivalence; original seed42 and fixed-manifest cached three-seed panel must be described separately.
- Matched three training seeds provide low statistical power; no conventional significance established.
- Quality/Alignment pair-quality score is not human-validated.
- Near-duplicate candidate labels provisional; 998-pair post-hoc sensitivity is not an independent benchmark.
- MSR-VTT used a one-caption-per-video internal protocol, not standard multi-caption retrieval.
- Only one model and 10K budget; batch size 4 and absolute pretrained degradation are limitations.
- Manuscript numerical claims, tables and figures require revision and manual sign-off.

Original media and captions are not in this package. Source evidence hashes and paths are in `evidence_inventory.json`.

This freeze is **not** proof that every reviewer comment has been satisfied.
