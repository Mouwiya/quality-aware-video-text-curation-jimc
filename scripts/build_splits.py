#!/usr/bin/env python3
"""Build the fixed internal evaluation split before quality scoring.

This first-stage split builder reserves an evaluation set uniformly at random from the
frozen usable candidate pool. Selection is independent of any alignment/quality score.
The remaining rows form the pool that may later be ranked for 10K training sets.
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
    p = argparse.ArgumentParser(description="Freeze deterministic internal evaluation split.")
    p.add_argument("--input", type=Path, default=Path("data/splits/candidate_pool_25k.csv"))
    p.add_argument("--eval-size", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval-output", type=Path, default=Path("data/splits/internal_eval_1k.csv"))
    p.add_argument("--pool-output", type=Path, default=Path("data/splits/scoring_pool_24k.csv"))
    p.add_argument("--summary", type=Path, default=Path("results/splits/eval_split_summary.json"))
    return p.parse_args()


def write_csv(path: Path, fieldnames, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader(); w.writerows(rows)


def main():
    a = parse_args()
    try:
        if not a.input.is_file():
            raise FileNotFoundError(f"Input not found: {a.input}")
        with a.input.open("r", newline="", encoding="utf-8-sig") as f:
            r = csv.DictReader(f); fields = list(r.fieldnames or []); rows = list(r)
        if not rows or "videoid" not in fields:
            raise ValueError("Input must contain rows and a videoid column")
        if not 1 <= a.eval_size < len(rows):
            raise ValueError("--eval-size must be between 1 and N-1")

        rng = random.Random(a.seed)
        eval_idx = set(rng.sample(range(len(rows)), a.eval_size))
        eval_rows = [row for i, row in enumerate(rows) if i in eval_idx]
        pool_rows = [row for i, row in enumerate(rows) if i not in eval_idx]

        eval_ids = {r["videoid"] for r in eval_rows}
        pool_ids = {r["videoid"] for r in pool_rows}
        if eval_ids & pool_ids:
            raise RuntimeError("Evaluation/training-pool overlap detected")

        write_csv(a.eval_output, fields, eval_rows)
        write_csv(a.pool_output, fields, pool_rows)
        a.summary.parent.mkdir(parents=True, exist_ok=True)
        summary = {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "input": str(a.input), "seed": a.seed, "candidate_pool_size": len(rows),
            "evaluation_size": len(eval_rows), "scoring_pool_size": len(pool_rows),
            "overlap_count": 0,
            "selection_rule": "uniform random sample from frozen candidate pool before quality scoring",
            "evaluation_output": str(a.eval_output), "scoring_pool_output": str(a.pool_output),
        }
        a.summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Candidate pool: {len(rows):,}")
        print(f"Internal evaluation: {len(eval_rows):,}")
        print(f"Scoring/training source pool: {len(pool_rows):,}")
        print("Overlap: 0")
        print(f"Seed: {a.seed}")
        return 0
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr); return 1

if __name__ == "__main__":
    raise SystemExit(main())
