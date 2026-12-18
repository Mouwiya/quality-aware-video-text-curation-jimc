#!/usr/bin/env python3
"""Combine alignment and text-quality scores with the fixed project weighting.

Q = 0.8 * Alignment + 0.2 * TextQuality

Alignment is the raw mean cosine similarity produced by score_alignment.py.
TextQuality is the deterministic [0,1] score from score_text_quality.py.
Weights are fixed a priori and must not be tuned on the final evaluation set.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser(description="Combine alignment and text-quality scores.")
    p.add_argument("--pool", type=Path, default=Path("data/splits/scoring_pool_24k.csv"))
    p.add_argument("--alignment", type=Path, default=Path("results/scores/alignment_scores.csv"))
    p.add_argument("--text-quality", type=Path, default=Path("results/scores/text_quality_scores.csv"))
    p.add_argument("--output", type=Path, default=Path("results/scores/quality_scores.csv"))
    p.add_argument("--summary", type=Path, default=Path("results/scores/quality_summary.json"))
    p.add_argument("--alignment-weight", type=float, default=0.8)
    p.add_argument("--text-weight", type=float, default=0.2)
    return p.parse_args()


def load_by_id(path: Path):
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        return {r["videoid"]: r for r in csv.DictReader(f)}


def main():
    a = parse_args()
    try:
        for p in (a.pool, a.alignment, a.text_quality):
            if not p.is_file():
                raise FileNotFoundError(f"Input not found: {p}")
        if abs((a.alignment_weight + a.text_weight) - 1.0) > 1e-9:
            raise ValueError("Weights must sum to 1.0")

        with a.pool.open("r", newline="", encoding="utf-8-sig") as f:
            pool_reader = csv.DictReader(f)
            pool_fields = list(pool_reader.fieldnames or [])
            pool_rows = list(pool_reader)
        align = load_by_id(a.alignment)
        text = load_by_id(a.text_quality)

        missing_align = [r["videoid"] for r in pool_rows if r["videoid"] not in align]
        missing_text = [r["videoid"] for r in pool_rows if r["videoid"] not in text]
        if missing_align or missing_text:
            raise RuntimeError(
                f"Incomplete scores: missing alignment={len(missing_align)}, missing text={len(missing_text)}"
            )

        out_rows = []
        for row in pool_rows:
            vid = row["videoid"]
            av = float(align[vid]["alignment"])
            tv = float(text[vid]["text_quality"])
            q = a.alignment_weight * av + a.text_weight * tv
            out = dict(row)
            out.update({
                "alignment": f"{av:.8f}",
                "text_quality": f"{tv:.8f}",
                "quality_score": f"{q:.8f}",
            })
            out_rows.append(out)

        fields = pool_fields + ["alignment", "text_quality", "quality_score"]
        a.output.parent.mkdir(parents=True, exist_ok=True)
        with a.output.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader(); w.writerows(out_rows)

        qs = [float(r["quality_score"]) for r in out_rows]
        summary = {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "pool": str(a.pool), "alignment": str(a.alignment), "text_quality": str(a.text_quality),
            "output": str(a.output), "rows": len(out_rows),
            "alignment_weight": a.alignment_weight, "text_weight": a.text_weight,
            "formula": "Q = 0.8 * Alignment + 0.2 * TextQuality",
            "alignment_scale": "raw mean cosine similarity",
            "text_quality_scale": "[0,1] deterministic heuristic",
            "quality_min": min(qs) if qs else None,
            "quality_max": max(qs) if qs else None,
        }
        a.summary.parent.mkdir(parents=True, exist_ok=True)
        a.summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        print(f"Combined scores: {len(out_rows):,}")
        if qs:
            print(f"Quality min/max: {min(qs):.6f} / {max(qs):.6f}")
        print(f"Output: {a.output}")
        return 0
    except Exception as e:
        print(f"ERROR: {type(e).__name__}: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
