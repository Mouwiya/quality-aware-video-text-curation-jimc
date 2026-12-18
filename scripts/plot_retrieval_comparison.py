#!/usr/bin/env python3
"""Build Figure 3: text-to-video retrieval comparison.

The figure is generated reproducibly from the compact paper-result CSVs. The
internal panel uses the three-run Random-10K mean and sample standard deviation
for seeds 42, 123, and 2025; the curated models remain their single controlled
runs. The external panel shows the original seed-42 Random-10K checkpoint plus
Alignment-10K and Quality-10K, matching Table 4.

Styling intentionally follows Figure 2: serif typography, restrained blue
palette, black bar edges, light horizontal grid lines, compact legends, and no
embedded overall title (the journal caption provides the figure description).

Outputs:
  paper/figures/figure3_retrieval_comparison.pdf
  paper/figures/figure3_retrieval_comparison.png
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
INTERNAL_CSV = REPO_ROOT / "results" / "tables" / "internal_retrieval_results.csv"
MSRVTT_CSV = REPO_ROOT / "results" / "tables" / "msrvtt_transfer_results.csv"
OUT_DIR = REPO_ROOT / "paper" / "figures"

MODEL_ORDER = ["pretrained_xclip", "random_10k", "alignment_10k", "quality_10k"]
MODEL_LABELS = {
    "pretrained_xclip": "Pretrained",
    "random_10k": "Random-10K",
    "alignment_10k": "Alignment-10K",
    "quality_10k": "Quality-10K",
}

# Robustness-aware internal Random-10K summary over seeds 42, 123, and 2025.
# These values are the sample mean and sample standard deviation reported in
# Table 3 after the repeated-random experiment.
INTERNAL_RANDOM_MEAN = {
    "R@1": 23.47,
    "R@5": 49.00,
    "R@10": 62.13,
}
INTERNAL_RANDOM_SD = {
    "R@1": 2.95,
    "R@5": 3.76,
    "R@10": 3.30,
}

# Match the scientific blue visual language used by Figure 2.
METRIC_COLORS = {
    "R@1": "#1f77b4",
    "R@5": "#6baed6",
    "R@10": "#c6dbef",
}


def load_rows(path: Path) -> dict[str, dict[str, float]]:
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        out = {}
        for r in reader:
            model = r["model"].strip()
            out[model] = {
                "R@1": float(r["t2v_r1"]),
                "R@5": float(r["t2v_r5"]),
                "R@10": float(r["t2v_r10"]),
            }
    return out


def add_panel(
    ax,
    rows: dict[str, dict[str, float]],
    title: str,
    ymax: float,
    internal_random_summary: bool = False,
) -> None:
    models = [m for m in MODEL_ORDER if m in rows]
    labels = [MODEL_LABELS[m] for m in models]
    x = np.arange(len(models), dtype=float)
    width = 0.22
    offsets = [-width, 0.0, width]
    metrics = ["R@1", "R@5", "R@10"]

    for metric, offset in zip(metrics, offsets):
        vals = []
        errs = []
        for model in models:
            if internal_random_summary and model == "random_10k":
                vals.append(INTERNAL_RANDOM_MEAN[metric])
                errs.append(INTERNAL_RANDOM_SD[metric])
            else:
                vals.append(rows[model][metric])
                errs.append(0.0)

        bars = ax.bar(
            x + offset,
            vals,
            width=width,
            label=metric,
            color=METRIC_COLORS[metric],
            edgecolor="black",
            linewidth=0.55,
            yerr=errs if internal_random_summary else None,
            error_kw={
                "ecolor": "black",
                "elinewidth": 0.8,
                "capsize": 2.5,
                "capthick": 0.8,
            },
        )

        for bar, val, err in zip(bars, vals, errs):
            label_y = val + err + ymax * 0.012
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                label_y,
                f"{val:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax.set_title(title, fontsize=10, pad=6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=12, ha="right")
    ax.set_ylabel("Recall (%)")
    ax.set_ylim(0, ymax)
    ax.grid(axis="y", linewidth=0.4, alpha=0.25)
    ax.legend(frameon=False, fontsize=7, loc="upper left")

    for spine in ax.spines.values():
        spine.set_linewidth(0.8)


def main() -> int:
    if not INTERNAL_CSV.is_file():
        raise FileNotFoundError(INTERNAL_CSV)
    if not MSRVTT_CSV.is_file():
        raise FileNotFoundError(MSRVTT_CSV)

    internal = load_rows(INTERNAL_CSV)
    msrvtt = load_rows(MSRVTT_CSV)

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 7,
    })

    # Same compact, publication-oriented scale as Figure 2.
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.35), constrained_layout=True)

    add_panel(
        axes[0],
        internal,
        "(a) Internal evaluation",
        80,
        internal_random_summary=True,
    )
    add_panel(
        axes[1],
        msrvtt,
        "(b) MSR-VTT 1K-A",
        40,
        internal_random_summary=False,
    )

    # Deliberately no figure-level title: JIMC requires the formal caption below
    # the figure, and Figure 2's visual language is preserved through typography,
    # spacing, grid lines, and the restrained blue palette.

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = OUT_DIR / "figure3_retrieval_comparison.pdf"
    png_path = OUT_DIR / "figure3_retrieval_comparison.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=600, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved PDF: {pdf_path}")
    print(f"Saved PNG: {png_path}")
    print(
        "Internal Random-10K plotted as 3-run mean ± sample SD; "
        "MSR-VTT Random-10K remains the original seed-42 checkpoint."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
