# JIMC reproducibility companion — fixed-budget video–text curation

Companion repository for the manuscript **“Data Curation for Weakly Supervised Video-Text Retrieval Under a Fixed Training Budget”** (JIMC-0029-2026).

## Published article

**Published on 28 December 2026** in the *Journal of Intelligent Media Computing*, **1**(2), 280–309.

**Official article:** [Journal article details](https://jimc.upm.edu.my/ArticleDetails?id=13)  
**DOI:** [10.47836/jimc.1.2.03](https://doi.org/10.47836/jimc.1.2.03)  
**Author:** Mouwiya S. A. Al-Qaisieh  
**Received:** 15 September 2026 · **Accepted:** 21 December 2026 · **Published:** 28 December 2026

**Published citation:** Al-Qaisieh, M. S. A. (2026). Data Curation for Weakly Supervised Video-Text Retrieval Under a Fixed Training Budget. *Journal of Intelligent Media Computing, 1*(2), 280–309. https://doi.org/10.47836/jimc.1.2.03

This is a **publication-facing, curated snapshot** of scripts and supporting aggregate results. The original development and reviewer-audit repository is retained **unchanged** as a [historical reference](https://github.com/Mouwiya/quality-aware-video-text-curation). It is not a dependency required to understand the contents here, although access to that original private repository may be restricted.

## Research question and scope

Does automated quality-aware selection improve video–text retrieval over uniform random selection when each model is adapted on the same number of examples?

- **Random-10K:** uniform random selection from the same fixed scoring pool.
- **Alignment-10K:** top 10,000 by frozen SigLIP frame–caption alignment.
- **Quality-10K:** top 10,000 by `Q = 0.8 × Alignment + 0.2 × TextQuality`, without component normalisation.
- **Candidate population:** 25,000 technically accessible existing WebVid-derived pairs; 1,000 reserved for internal evaluation; 24,000 scoring candidates.
- **Training:** X-CLIP `microsoft/xclip-base-patch32`; eight frames, 224 × 224, AdamW, learning rate `1e-5`, batch size 4, five epochs, matched optimisation seeds 7, 123 and 2025.

**Source-data acknowledgement:** WebVid, MSR-VTT and the externally hosted videos are third-party resources. This project did not create or own those datasets. No source videos, frames, full raw metadata archive, model checkpoints, credentials or restricted third-party materials are redistributed here.

## Findings (predefined independent-feature evaluation)

Internal text-to-video Recall@1: **Quality-10K 24.63%**, **Random-10K 22.80%**; difference **+1.83 percentage points** (descriptive 95% CI [−5.87, +9.54], exact two-sided matched-seed sign-flip `p = 0.50`). Random-10K performs slightly better at Recall@5 and Recall@10. The evidence does **not** establish a statistically reliable quality-aware selection advantage.

Pretrained X-CLIP originally achieved **36.70%** internal Recall@1 under independent-feature scoring; a retrospective reproduction returned **36.50%**. The cause of this two-query difference is not established. Prompt-conditioned scoring yields different pretrained and adapted rankings and is a *retrospective* protocol check, not an interchangeable primary result.

External MSR-VTT testing uses a fixed 1,000-video, **one-designated-caption-per-video** manifest of incompletely verified caption-selection provenance. These results should not be equated with every published MSR-VTT protocol; cross-dataset semantic overlap has not been systematically ruled out.

## Contents

- `scripts/` — selected source-code implementations for preparation, scoring, split building, cached-frame X-CLIP training, retrieval evaluation and diagnostics.
- [`figures/`](figures/) — final V5 Figures 1–4 and supplementary Figures S1–S3 (PNG files).
- [`results/tables/`](results/tables/) — CSV transcriptions of the manuscript's main Tables 1–5.
- `results/revision_2026/` — aggregate numerical evidence and selected diagnostics backing the article.
- [`configs/fixed_budget_jimc.yaml`](configs/fixed_budget_jimc.yaml) — recorded experimental settings.
- `provenance/` — frozen source-file checksums and an explanation of what is and is not reproducible from the public snapshot.
- `requirements.txt` — dependency constraints from the development repository (not a complete version lock).

See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for evaluation assumptions, missing-input caveats and illustrative execution order.

## Software licence and third-party rights

The original research software in this companion repository is released under the [MIT License](LICENSE), to the extent the repository author owns the relevant rights. This licence **does not** apply to third-party WebVid/MSR-VTT materials, video URLs, video contents, pretrained model weights or third-party dependencies, each of which remains subject to its own terms. The provided figures and result summaries document the research; contact the author for uses not clearly covered by the software licence.

## Availability and limitations

Exact replication requires the **frozen split manifests and accessible third-party video content**, which are not automatically available in this snapshot; the recorded SHA-256 values document the original manifests rather than providing their bytes. Available code and aggregate results support inspection of the design and reported statistics, not a guarantee of full end-to-end replay on another machine.

The **original development repository is retained for reference and is not modified by this release**: https://github.com/Mouwiya/quality-aware-video-text-curation

## Citation

Please cite the **published journal article**, rather than the repository or the underlying third-party datasets.

> Al-Qaisieh, M. S. A. (2026). Data Curation for Weakly Supervised Video-Text Retrieval Under a Fixed Training Budget. *Journal of Intelligent Media Computing, 1*(2), 280–309. https://doi.org/10.47836/jimc.1.2.03

**BibTeX**

```bibtex
@article{alqaisieh2026datacuration,
  author  = {Al-Qaisieh, Mouwiya S. A.},
  title   = {Data Curation for Weakly Supervised Video-Text Retrieval Under a Fixed Training Budget},
  journal = {Journal of Intelligent Media Computing},
  year    = {2026},
  volume  = {1},
  number  = {2},
  pages   = {280--309},
  doi     = {10.47836/jimc.1.2.03},
  url     = {https://doi.org/10.47836/jimc.1.2.03}
}
```

GitHub's **Cite this repository** menu uses [CITATION.cff](CITATION.cff), which now points to the published article.
