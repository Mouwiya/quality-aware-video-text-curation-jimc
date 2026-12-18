#!/usr/bin/env python3
"""Prepare the MSR-VTT 1K-A external evaluation manifest from local files.

Expected inputs:
- msrvtt_test_1k.json from the MSR-VTT Hugging Face mirror
- extracted MSR-VTT videos (e.g. MSRVTT_Videos.zip contents)

This script does not download the dataset. It validates the standard 1K-A metadata,
locates each video recursively under --videos-root, and writes a manifest compatible
with scripts/evaluate_retrieval.py (videoid, name, local_video_path).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser(description="Prepare MSR-VTT 1K-A evaluation manifest.")
    p.add_argument("--json", type=Path, required=True, help="Path to msrvtt_test_1k.json")
    p.add_argument("--videos-root", type=Path, required=True, help="Root containing extracted MSR-VTT videos")
    p.add_argument("--output", type=Path, default=Path("data/splits/msrvtt_test_1k.csv"))
    p.add_argument("--summary", type=Path, default=Path("results/msrvtt/prepare_summary.json"))
    p.add_argument("--allow-missing", action="store_true", help="Write only found videos instead of failing")
    return p.parse_args()


def main():
    a = parse_args()
    try:
        if not a.json.is_file():
            raise FileNotFoundError(f"Metadata JSON not found: {a.json}")
        if not a.videos_root.is_dir():
            raise FileNotFoundError(f"Videos root not found: {a.videos_root}")

        rows = json.loads(a.json.read_text(encoding="utf-8"))
        if not isinstance(rows, list) or not rows:
            raise ValueError("Expected a non-empty JSON list")

        required = {"video_id", "video", "caption"}
        for i, row in enumerate(rows):
            missing = required - set(row)
            if missing:
                raise ValueError(f"Row {i} missing fields: {sorted(missing)}")

        # Resolve by exact filename first; recurse once and build a case-insensitive map.
        video_map = {}
        for p in a.videos_root.rglob("*"):
            if p.is_file():
                video_map.setdefault(p.name.lower(), p)

        manifest = []
        missing_files = []
        duplicate_ids = set()
        seen_ids = set()
        for row in rows:
            vid = str(row["video_id"]).strip()
            if vid in seen_ids:
                duplicate_ids.add(vid)
                continue
            seen_ids.add(vid)
            filename = str(row["video"]).strip()
            path = video_map.get(filename.lower())
            if path is None:
                missing_files.append(filename)
                if not a.allow_missing:
                    continue
            else:
                manifest.append({
                    "videoid": vid,
                    "name": str(row["caption"]).strip(),
                    "local_video_path": str(path),
                    "source": "MSR-VTT",
                })

        if duplicate_ids:
            raise ValueError(f"Duplicate video ids in test metadata: {len(duplicate_ids)}")
        if missing_files and not a.allow_missing:
            sample = ", ".join(missing_files[:10])
            raise RuntimeError(
                f"Missing {len(missing_files):,}/{len(rows):,} test videos under {a.videos_root}. "
                f"Examples: {sample}. Re-run with --allow-missing only for diagnostics; "
                "paper evaluation should use the complete 1K-A set."
            )
        if len(rows) != 1000:
            print(f"WARNING: metadata contains {len(rows):,} rows, expected 1,000 for 1K-A", file=sys.stderr)

        a.output.parent.mkdir(parents=True, exist_ok=True)
        with a.output.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["videoid", "name", "local_video_path", "source"])
            w.writeheader(); w.writerows(manifest)

        a.summary.parent.mkdir(parents=True, exist_ok=True)
        summary = {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "metadata_json": str(a.json),
            "videos_root": str(a.videos_root),
            "metadata_rows": len(rows),
            "manifest_rows": len(manifest),
            "missing_videos": len(missing_files),
            "expected_protocol": "MSR-VTT 1K-A",
            "output": str(a.output),
        }
        a.summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        print(f"MSR-VTT metadata rows: {len(rows):,}")
        print(f"Resolved videos: {len(manifest):,}")
        print(f"Missing videos: {len(missing_files):,}")
        print(f"Output: {a.output}")
        return 0
    except Exception as e:
        print(f"ERROR: {type(e).__name__}: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
