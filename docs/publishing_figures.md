# Publishing the exact V5 figure exports

The manuscript itself is intentionally **not** stored in this repository. Only figure images are intended for publication here, matching the approach used in the author's earlier JIMC reproducibility repository.

## Expected files

```text
results/figures/figure1_pipeline.png
results/figures/figure2_score_distributions.png
results/figures/figure3_subset_selection.png
results/figures/figure4_retrieval_comparison.png
results/figures/figure_S1_training_loss.png
results/figures/figure_S2_epoch_retrieval.png
results/figures/figure_S3_score_sensitivity.png
```

The corresponding figure package is `JIMC-V5-figures-for-GitHub.zip` prepared from the December 2026 manuscript. Do **not** substitute figures from older revisions without checking their labels, data and numbering.

## Windows PowerShell, from the new repository folder

Download the ZIP package to a known local path, then run:

```powershell
Expand-Archive -LiteralPath "C:\\path\\to\\JIMC-V5-figures-for-GitHub.zip" -DestinationPath "." -Force
git add results/figures/*.png
git commit -m "Add exact V5 main and supplementary figure exports"
git push origin main
```

Before committing, confirm the PNGs render and match manuscript captions. Avoid adding the DOCX/PDF manuscript, downloaded videos, frame caches or model checkpoints.
