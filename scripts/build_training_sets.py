#!/usr/bin/env python3
"""Build the three controlled 10K training manifests from the 24K scoring pool.

Sets:
- Random-10K: uniform random sample, seed 42 by default
- Alignment-10K: top 10K by alignment score
- Quality-10K: top 10K by fixed combined quality score

All sets are drawn only from scoring_pool_24k.csv, which excludes internal_eval_1k.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser(description="Build controlled 10K training sets.")
    p.add_argument("--scores", type=Path, default=Path("results/scores/quality_scores.csv"))
    p.add_argument("--eval", type=Path, default=Path("data/splits/internal_eval_1k.csv"))
    p.add_argument("--size", type=int, default=10000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=Path, default=Path("data/splits"))
    p.add_argument("--summary", type=Path, default=Path("results/splits/training_sets_summary.json"))
    return p.parse_args()


def read_csv(path: Path):
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        r = csv.DictReader(f)
        return list(r.fieldnames or []), list(r)


def write_csv(path: Path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)


def main():
    a = parse_args()
    try:
        if not a.scores.is_file() or not a.eval.is_file():
            raise FileNotFoundError("Score or evaluation manifest missing")
        fields, rows = read_csv(a.scores)
        _, eval_rows = read_csv(a.eval)
        required = {"videoid", "alignment", "quality_score"}
        missing = required - set(fields)
        if missing:
            raise ValueError("Scores file missing: " + ", ".join(sorted(missing)))
        if a.size < 1 or a.size > len(rows):
            raise ValueError("--size must be between 1 and number of scored rows")

        ids = [r["videoid"] for r in rows]
        if len(ids) != len(set(ids)):
            raise RuntimeError("Duplicate videoid values in score pool")
        eval_ids = {r["videoid"] for r in eval_rows}
        if eval_ids & set(ids):
            raise RuntimeError("Evaluation overlap detected in scoring pool")

        rng = random.Random(a.seed)
        random_indices = rng.sample(range(len(rows)), a.size)
        random_rows = [rows[i] for i in random_indices]
        alignment_rows = sorted(rows, key=lambda r: (-float(r["alignment"]), r["videoid"]))[:a.size]
        quality_rows = sorted(rows, key=lambda r: (-float(r["quality_score"]), r["videoid"]))[:a.size]

        random_path = a.output_dir / "random_10k.csv"
        alignment_path = a.output_dir / "alignment_10k.csv"
        quality_path = a.output_dir / "quality_10k.csv"
        write_csv(random_path, fields, random_rows)
        write_csv(alignment_path, fields, alignment_rows)
        write_csv(quality_path, fields, quality_rows)

        rid = {r["videoid"] for r in random_rows}
        aid = {r["videoid"] for r in alignment_rows}
        qid = {r["videoid"] for r in quality_rows}
        if any(eval_ids & s for s in (rid, aid, qid)):
            raise RuntimeError("Internal evaluation overlap detected")

        summary = {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "source": str(a.scores), "seed": a.seed, "set_size": a.size,
            "source_pool_size": len(rows), "evaluation_size": len(eval_rows),
            "random_10k": str(random_path), "alignment_10k": str(alignment_path),
            "quality_10k": str(quality_path), "evaluation_overlap_count": 0,
            "random_alignment_overlap": len(rid & aid),
            "random_quality_overlap": len(rid & qid),
            "alignment_quality_overlap": len(aid & qid),
            "selection_rules": {
                "random": "uniform random sample with fixed seed",
                "alignment": "top score by raw mean frame-caption cosine alignment",
                "quality": "top fixed Q = 0.8*Alignment + 0.2*TextQuality",
            },
        }
        a.summary.parent.mkdir(parents=True, exist_ok=True)
        a.summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        print(f"Source pool: {len(rows):,}")
        print(f"Random-10K: {len(random_rows):,}")
        print(f"Alignment-10K: {len(alignment_rows):,}")
        print(f"Quality-10K: {len(quality_rows):,}")
        print("Evaluation overlap: 0")
        print(f"Alignment/Quality overlap: {len(aid & qid):,}")
        print(f"Summary: {a.summary}")
        return 0
    except Exception as e:
        print(f"ERROR: {type(e).__name__}: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
