#!/usr/bin/env python3
"""Freeze the first N fully usable candidates in deterministic sample order.

A usable candidate must have:
1) a finalized local video file, and
2) a complete frame directory containing the expected uniformly sampled frames.

This script is intended after extending the URL-accessible candidate list beyond the
nominal pool size. Technical failures (download/decode) are excluded and replaced by
later candidates from the same deterministic seeded ordering.

The source metadata and hosted videos are external resources; this project does not
own WebVid or the underlying media.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

VIDEO_EXTENSIONS = (".mp4", ".webm", ".mov", ".mkv", ".avi", ".m4v")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Freeze a deterministic usable candidate pool.")
    p.add_argument("--input", required=True, type=Path, help="Extended accessible_candidates.csv")
    p.add_argument("--videos-dir", type=Path, default=Path("data/videos/candidates"))
    p.add_argument("--frames-dir", type=Path, default=Path("data/frames/candidates"))
    p.add_argument("--target", type=int, default=25000)
    p.add_argument("--frames-per-video", type=int, default=4)
    p.add_argument("--output", type=Path, default=Path("data/splits/candidate_pool_25k.csv"))
    p.add_argument("--exclusions", type=Path, default=Path("results/candidate_pool/exclusions.csv"))
    p.add_argument("--summary", type=Path, default=Path("results/candidate_pool/summary.json"))
    return p.parse_args()


def safe_id(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    return cleaned[:180] or "unknown"


def find_video(videos_dir: Path, videoid: str) -> Optional[Path]:
    stem = safe_id(videoid)
    for ext in VIDEO_EXTENSIONS:
        p = videos_dir / f"{stem}{ext}"
        if p.is_file() and p.stat().st_size > 0:
            return p
    return None


def frame_set_ok(frames_dir: Path, videoid: str, n: int) -> bool:
    d = frames_dir / safe_id(videoid)
    if not d.is_dir():
        return False
    return all((d / f"frame_{i:02d}.jpg").is_file() and (d / f"frame_{i:02d}.jpg").stat().st_size > 0 for i in range(n))


def main() -> int:
    args = parse_args()
    try:
        if not args.input.is_file():
            raise FileNotFoundError(f"Input CSV not found: {args.input}")
        if not args.videos_dir.is_dir():
            raise FileNotFoundError(f"Videos directory not found: {args.videos_dir}")
        if not args.frames_dir.is_dir():
            raise FileNotFoundError(f"Frames directory not found: {args.frames_dir}")
        if args.target < 1 or args.frames_per_video < 1:
            raise ValueError("--target and --frames-per-video must be >= 1")

        selected: List[Dict[str, str]] = []
        excluded: List[Dict[str, str]] = []
        scanned = 0

        with args.input.open("r", newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            fieldnames = list(reader.fieldnames or [])
            if "videoid" not in fieldnames:
                raise ValueError("Input CSV must contain videoid")

            for row in reader:
                scanned += 1
                videoid = (row.get("videoid") or "").strip()
                video_path = find_video(args.videos_dir, videoid)
                frames_ok = frame_set_ok(args.frames_dir, videoid, args.frames_per_video)

                if video_path is None:
                    excluded.append({
                        "sample_rank": row.get("sample_rank", ""),
                        "videoid": videoid,
                        "reason": "missing_local_video",
                    })
                    continue
                if not frames_ok:
                    excluded.append({
                        "sample_rank": row.get("sample_rank", ""),
                        "videoid": videoid,
                        "reason": "decode_or_frame_failure",
                    })
                    continue

                out = dict(row)
                out["local_video_path"] = str(video_path)
                out["frame_dir"] = str(args.frames_dir / safe_id(videoid))
                selected.append(out)
                if len(selected) >= args.target:
                    break

        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.exclusions.parent.mkdir(parents=True, exist_ok=True)
        args.summary.parent.mkdir(parents=True, exist_ok=True)

        if selected:
            output_fields = list(selected[0].keys())
            with args.output.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=output_fields)
                w.writeheader()
                w.writerows(selected)

        with args.exclusions.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["sample_rank", "videoid", "reason"])
            w.writeheader()
            w.writerows(excluded)

        summary = {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "input": str(args.input),
            "target": args.target,
            "frames_per_video": args.frames_per_video,
            "rows_scanned_until_target_or_eof": scanned,
            "selected": len(selected),
            "excluded_before_freeze": len(excluded),
            "exclusion_reasons": {
                "missing_local_video": sum(x["reason"] == "missing_local_video" for x in excluded),
                "decode_or_frame_failure": sum(x["reason"] == "decode_or_frame_failure" for x in excluded),
            },
            "target_reached": len(selected) == args.target,
            "output": str(args.output),
            "exclusions": str(args.exclusions),
            "selection_rule": "first usable candidates in deterministic sample_rank order",
        }
        args.summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        print(f"Scanned: {scanned:,}")
        print(f"Selected usable pairs: {len(selected):,}/{args.target:,}")
        print(f"Technical exclusions before freeze: {len(excluded):,}")
        print(f"Output: {args.output}")

        if len(selected) < args.target:
            print("WARNING: target not reached; add/download/decode more reserve candidates.", file=sys.stderr)
            return 2
        return 0
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
