#!/usr/bin/env python3
"""Extract uniformly spaced frames from finalized candidate videos.

Designed to run while candidate downloads are still in progress:
- ignores .part files and other unfinished downloads
- processes only finalized video files already present locally
- extracts exactly N uniformly spaced frames per decodable video
- writes frames atomically through a temporary directory
- skips videos whose complete frame set already exists
- logs successes/failures and writes a run summary
- safe to rerun as more videos finish downloading

This stage validates local media decodability. Downloaded videos remain external
resources; this project does not own WebVid or the hosted media.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import cv2

VIDEO_EXTENSIONS = {".mp4", ".webm", ".mov", ".mkv", ".avi", ".m4v"}


@dataclass
class FrameResult:
    videoid: str
    video_path: str
    ok: bool
    skipped_existing: bool
    frame_dir: str
    frames_written: int
    frame_count_reported: int
    fps: float
    width: int
    height: int
    duration_seconds: Optional[float]
    error: str


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Extract uniformly spaced frames from downloaded candidate videos.")
    p.add_argument("--videos-dir", type=Path, default=Path("data/videos/candidates"))
    p.add_argument("--output-dir", type=Path, default=Path("data/frames/candidates"))
    p.add_argument("--frames-per-video", type=int, default=4)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--jpeg-quality", type=int, default=92)
    p.add_argument("--limit", type=int, default=0, help="0 = all finalized videos currently present")
    p.add_argument("--log", type=Path, default=Path("results/frame_sampling/frame_sampling_log.csv"))
    p.add_argument("--summary", type=Path, default=Path("results/frame_sampling/frame_sampling_summary.json"))
    return p.parse_args()


def validate_args(a: argparse.Namespace) -> None:
    if not a.videos_dir.is_dir():
        raise FileNotFoundError(f"Videos directory does not exist: {a.videos_dir}")
    if a.frames_per_video < 1:
        raise ValueError("--frames-per-video must be >= 1")
    if a.workers < 1:
        raise ValueError("--workers must be >= 1")
    if not 1 <= a.jpeg_quality <= 100:
        raise ValueError("--jpeg-quality must be between 1 and 100")
    if a.limit < 0:
        raise ValueError("--limit must be >= 0")


def list_finalized_videos(videos_dir: Path, limit: int) -> List[Path]:
    files = [
        p for p in videos_dir.iterdir()
        if p.is_file()
        and p.suffix.lower() in VIDEO_EXTENSIONS
        and not p.name.lower().endswith(".part")
    ]
    files.sort(key=lambda p: p.name)
    return files[:limit] if limit else files


def complete_frame_set(frame_dir: Path, n: int) -> bool:
    if not frame_dir.is_dir():
        return False
    expected = [frame_dir / f"frame_{i:02d}.jpg" for i in range(n)]
    return all(p.is_file() and p.stat().st_size > 0 for p in expected)


def uniform_indices(frame_count: int, n: int) -> List[int]:
    if frame_count <= 0:
        return []
    if n == 1:
        return [max(0, (frame_count - 1) // 2)]
    # Avoid first/last-frame edge artifacts by sampling interior positions.
    return [
        min(frame_count - 1, max(0, int(round((i + 1) * frame_count / (n + 1) - 1))))
        for i in range(n)
    ]


def extract_one(video_path: Path, output_dir: Path, n: int, jpeg_quality: int) -> FrameResult:
    videoid = video_path.stem
    frame_dir = output_dir / videoid

    if complete_frame_set(frame_dir, n):
        return FrameResult(videoid, str(video_path), True, True, str(frame_dir), n, 0, 0.0, 0, 0, None, "")

    tmp_dir = output_dir / f".{videoid}.tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        shutil.rmtree(tmp_dir, ignore_errors=True)
        return FrameResult(videoid, str(video_path), False, False, str(frame_dir), 0, 0, 0.0, 0, 0, None,
                           "VideoCapture could not open file")

    try:
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        duration = (frame_count / fps) if frame_count > 0 and fps > 0 else None

        indices = uniform_indices(frame_count, n)
        if len(indices) != n:
            raise RuntimeError(f"invalid frame count reported by decoder: {frame_count}")

        written = 0
        for i, frame_idx in enumerate(indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = cap.read()
            if not ok or frame is None or frame.size == 0:
                raise RuntimeError(f"failed to decode frame {frame_idx}")
            out_path = tmp_dir / f"frame_{i:02d}.jpg"
            ok = cv2.imwrite(str(out_path), frame, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
            if not ok or not out_path.is_file() or out_path.stat().st_size == 0:
                raise RuntimeError(f"failed to write {out_path.name}")
            written += 1

        if written != n:
            raise RuntimeError(f"wrote {written}/{n} frames")

        if frame_dir.exists():
            shutil.rmtree(frame_dir)
        os.replace(tmp_dir, frame_dir)

        return FrameResult(videoid, str(video_path), True, False, str(frame_dir), written,
                           frame_count, fps, width, height, duration, "")
    except Exception as exc:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        return FrameResult(videoid, str(video_path), False, False, str(frame_dir), 0,
                           int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0),
                           float(cap.get(cv2.CAP_PROP_FPS) or 0.0),
                           int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0),
                           int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0), None,
                           f"{type(exc).__name__}: {exc}")
    finally:
        cap.release()


def append_log(path: Path, results: Iterable[FrameResult]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0
    fields = [
        "run_utc", "videoid", "video_path", "ok", "skipped_existing", "frame_dir",
        "frames_written", "frame_count_reported", "fps", "width", "height",
        "duration_seconds", "error"
    ]
    now = datetime.now(timezone.utc).isoformat()
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if not exists:
            w.writeheader()
        for r in results:
            w.writerow({
                "run_utc": now,
                "videoid": r.videoid,
                "video_path": r.video_path,
                "ok": int(r.ok),
                "skipped_existing": int(r.skipped_existing),
                "frame_dir": r.frame_dir,
                "frames_written": r.frames_written,
                "frame_count_reported": r.frame_count_reported,
                "fps": f"{r.fps:.6f}",
                "width": r.width,
                "height": r.height,
                "duration_seconds": "" if r.duration_seconds is None else f"{r.duration_seconds:.6f}",
                "error": r.error,
            })


def main() -> int:
    args = parse_args()
    try:
        validate_args(args)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        args.summary.parent.mkdir(parents=True, exist_ok=True)

        videos = list_finalized_videos(args.videos_dir, args.limit)
        if not videos:
            print("No finalized videos found. Rerun later as downloads complete.")
            return 0

        started = time.time()
        results: List[FrameResult] = []
        worker = lambda p: extract_one(p, args.output_dir, args.frames_per_video, args.jpeg_quality)

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for i, result in enumerate(pool.map(worker, videos), start=1):
                results.append(result)
                if i % 100 == 0 or i == len(videos):
                    ok = sum(r.ok for r in results)
                    skipped = sum(r.skipped_existing for r in results)
                    failed = i - ok
                    print(
                        f"Processed {i:,}/{len(videos):,} | valid {ok:,} | failed {failed:,} | skipped {skipped:,}",
                        flush=True,
                    )

        append_log(args.log, results)
        valid = sum(r.ok for r in results)
        failed = len(results) - valid
        skipped = sum(r.skipped_existing for r in results)
        newly_extracted = sum(r.ok and not r.skipped_existing for r in results)

        summary: Dict[str, object] = {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "videos_dir": str(args.videos_dir),
            "output_dir": str(args.output_dir),
            "frames_per_video": args.frames_per_video,
            "videos_seen_this_run": len(videos),
            "valid": valid,
            "failed": failed,
            "skipped_existing": skipped,
            "newly_extracted": newly_extracted,
            "workers": args.workers,
            "jpeg_quality": args.jpeg_quality,
            "elapsed_seconds": time.time() - started,
            "log": str(args.log),
            "notes": [
                "Only finalized local video files are processed; .part files are ignored.",
                "Rerunning is safe: videos with all expected frames are skipped.",
                "Decode failures should be retried/replaced before freezing the final candidate pool.",
            ],
        }
        args.summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        print(f"Valid frame sets: {valid:,}/{len(videos):,}")
        print(f"Newly extracted: {newly_extracted:,}")
        print(f"Skipped existing: {skipped:,}")
        print(f"Decode failures: {failed:,}")
        print(f"Summary: {args.summary}")
        return 0 if failed == 0 else 2

    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
