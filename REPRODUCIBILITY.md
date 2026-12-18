# Reproducibility and evidence scope

## Versioned source and provenance

This is a curated release derived from the [original development repository](https://github.com/Mouwiya/quality-aware-video-text-curation); it does not overwrite or change that repository. Selected scripts are copied with their relative paths preserved. The original freeze inventory is included at `results/revision_2026/experiment_freeze/evidence_inventory.json`. Its hashes refer to the **original frozen files**, not files recreated here.

## Experimental conditions

Random-10K, Alignment-10K and Quality-10K each contained a fixed 10,000 video–text pairs. The scoring pool held 24,000 candidates after a 1,000-pair internal evaluation holdout was taken from 25,000 accessible pairs. All fixed subset manifests were reused across matched optimisation seeds 7, 123 and 2025. X-CLIP `microsoft/xclip-base-patch32` used eight frames per video, 224 × 224 inputs, batch size four, AdamW at 1e-5 and five epochs. The fifth-epoch checkpoints were prespecified for the main comparison.

The selection formula was `Q = 0.8 × Alignment + 0.2 × TextQuality` on original *unnormalised* component scales.

## Two distinct scoring protocols

The primary retrieval protocol ranked independently extracted, L2-normalised video and text embeddings. Retrospective prompt-conditioned scoring used video-specific text representations and does not share the primary scoring scale or ranking. Original pretrained internal text-to-video Recall@1 was 36.70%; a later independent-feature reproduction yielded 36.50%. The cause of the difference was not established. This repository includes the original independent-feature evaluator; it does not claim to contain the entire prompt-conditioned retrospective evaluation implementation.

## Third-party inputs and missing artifacts

Source WebVid-derived metadata, linked videos, frames and MSR-VTT media are not redistributed. The frozen split files `data/splits/{random_10k,alignment_10k,quality_10k,internal_eval_1k,msrvtt_test_1k}.csv` are also **not included** in this initial public-ready snapshot. Their original SHA-256 hashes are recorded in the evidence inventory. Scripts requiring them cannot run end-to-end without the authorised underlying inputs and accessible videos.

The MSR-VTT external evaluation used a fixed 1,000-video, one-designated-caption manifest of incompletely verified upstream caption provenance. Complete cross-dataset near-duplicate/semantic-overlap exclusion has not been demonstrated.

## Practical inspection and rerun

1. Install `requirements.txt` in an isolated Python environment. Supply an appropriate PyTorch/CUDA setup separately; the requirements are **not** a locked original environment.
2. Obtain source metadata and media from their owners under the applicable terms. Use `scripts/audit_metadata.py`, `scripts/check_urls.py`, `scripts/sample_frames.py`, `scripts/score_alignment.py`, `scripts/score_text_quality.py` and `scripts/combine_quality_scores.py` to inspect the original processing logic.
3. To reconstruct the **same experiment**, supply the frozen original manifest bytes and check against the recorded SHA-256 values. Regenerating approximate substitutes does **not** establish equivalence to the original selection.
4. With authorised local video/frame cache inputs, inspect `scripts/train_xclip_cached.py` and `scripts/evaluate_retrieval.py`. The original fifth-epoch checkpoint files are not included.
5. Inspect `results/revision_2026/statistics/` and the other aggregate directories to review the numerical conclusions without training.

Some scripts retain their original local relative-path assumptions. Use available `--help` options for expected CLI inputs and adapt only local paths when necessary.

## Limitations

Three matched optimisation seeds give limited inferential resolution. No human quality annotations, extra budget levels or alternative selector retraining were performed. These results **do not** establish that quality-aware selection improves retrieval. The primary comparison also does not equalise video collection and scoring costs.
