#!/usr/bin/env python3
"""Compute a lightweight, deterministic caption text-quality score in [0, 1].

The score is intentionally transparent and model-free. It starts at 1.0 and
subtracts bounded penalties for characteristics associated with weak metadata:
- extremely short captions
- repeated words
- URLs / filename-like strings
- metadata-like identifiers
- excessive stock-footage terminology

This is not a language-quality model and is not tuned on the final evaluation set.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Dict, List

URL_RE = re.compile(r"(?:https?://|www\.|\b\w+\.(?:com|net|org|io|co|tv)\b)", re.I)
FILENAME_RE = re.compile(r"\b[^\s]+\.(?:mp4|mov|avi|mkv|webm|m4v|jpg|jpeg|png|gif)\b", re.I)
TOKEN_RE = re.compile(r"[A-Za-z0-9']+")
METADATA_RE = re.compile(
    r"\b(?:img|dsc|vid|video|clip|take|scene|sequence|untitled|export|final|render|"
    r"mov|mp4|file)[_\- ]?\d*\b",
    re.I,
)
STOCK_TERMS = (
    "stock footage", "stock video", "royalty free", "royalty-free", "shutterstock",
    "videohive", "pond5", "getty images", "istock", "adobe stock", "4k stock",
    "hd stock", "footage background", "stock animation",
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Score caption text quality deterministically.")
    p.add_argument("--input", type=Path, default=Path("data/splits/scoring_pool_24k.csv"))
    p.add_argument("--output", type=Path, default=Path("results/scores/text_quality_scores.csv"))
    p.add_argument("--summary", type=Path, default=Path("results/scores/text_quality_summary.json"))
    return p.parse_args()


def words(text: str) -> List[str]:
    return [x.lower() for x in TOKEN_RE.findall(text)]


def score_caption(text: str) -> Dict[str, float | int | str]:
    caption = (text or "").strip()
    toks = words(caption)
    n = len(toks)

    # Extremely short captions: metadata filtering already enforces >=3 words,
    # so this only differentiates the shortest surviving examples.
    if n <= 3:
        short_penalty = 0.35
    elif n == 4:
        short_penalty = 0.20
    elif n == 5:
        short_penalty = 0.10
    else:
        short_penalty = 0.0

    if n:
        counts = Counter(toks)
        repeated_excess = sum(max(0, c - 1) for c in counts.values()) / n
    else:
        repeated_excess = 1.0
    repetition_penalty = min(0.30, repeated_excess * 0.60)

    has_url = bool(URL_RE.search(caption))
    has_filename = bool(FILENAME_RE.search(caption))
    url_filename_penalty = min(0.40, (0.30 if has_url else 0.0) + (0.25 if has_filename else 0.0))

    metadata_hits = len(METADATA_RE.findall(caption))
    digit_heavy = bool(toks) and sum(any(ch.isdigit() for ch in t) for t in toks) / len(toks) >= 0.50
    metadata_penalty = min(0.30, metadata_hits * 0.12 + (0.15 if digit_heavy else 0.0))

    lower = caption.lower()
    stock_hits = sum(term in lower for term in STOCK_TERMS)
    stock_penalty = min(0.30, stock_hits * 0.15)

    total_penalty = short_penalty + repetition_penalty + url_filename_penalty + metadata_penalty + stock_penalty
    score = max(0.0, min(1.0, 1.0 - total_penalty))

    return {
        "text_quality": score,
        "word_count": n,
        "short_penalty": short_penalty,
        "repetition_penalty": repetition_penalty,
        "url_filename_penalty": url_filename_penalty,
        "metadata_penalty": metadata_penalty,
        "stock_penalty": stock_penalty,
        "has_url": int(has_url),
        "has_filename": int(has_filename),
        "metadata_hits": metadata_hits,
        "stock_hits": stock_hits,
    }


def main() -> int:
    a = parse_args()
    try:
        if not a.input.is_file():
            raise FileNotFoundError(f"Input not found: {a.input}")
        with a.input.open("r", newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            fields = list(reader.fieldnames or [])
            if "videoid" not in fields or "name" not in fields:
                raise ValueError("Input must contain videoid and name columns")
            rows = list(reader)

        out_fields = [
            "videoid", "text_quality", "word_count", "short_penalty",
            "repetition_penalty", "url_filename_penalty", "metadata_penalty",
            "stock_penalty", "has_url", "has_filename", "metadata_hits", "stock_hits",
        ]
        scored = []
        for row in rows:
            s = score_caption(row.get("name", ""))
            scored.append({"videoid": row["videoid"], **s})

        a.output.parent.mkdir(parents=True, exist_ok=True)
        with a.output.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=out_fields)
            w.writeheader(); w.writerows(scored)

        values = [float(r["text_quality"]) for r in scored]
        summary = {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "input": str(a.input), "output": str(a.output), "rows": len(scored),
            "mean_text_quality": mean(values) if values else None,
            "min_text_quality": min(values) if values else None,
            "max_text_quality": max(values) if values else None,
            "scoring_rule": "1 minus bounded penalties for short/repetitive captions, URLs/filenames, metadata-like text, and stock-footage terminology",
            "range": [0.0, 1.0],
        }
        a.summary.parent.mkdir(parents=True, exist_ok=True)
        a.summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        print(f"Scored captions: {len(scored):,}")
        if values:
            print(f"Text quality mean/min/max: {mean(values):.4f} / {min(values):.4f} / {max(values):.4f}")
        print(f"Output: {a.output}")
        return 0
    except Exception as e:
        print(f"ERROR: {type(e).__name__}: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
