#!/usr/bin/env python3
"""Resumably download accessible candidate videos.

Designed for unreliable connections:
- deterministic input order from accessible_candidates.csv
- atomic .part -> final-file promotion
- HTTP Range resume when supported
- bounded retries with exponential backoff
- skip already completed files on rerun
- append-only download log plus run summary

Downloaded media remain local and are excluded from Git. The source videos are
external resources; this project does not own WebVid or the hosted media.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional
from urllib.parse import urlparse

import requests


USER_AGENT = "quality-aware-video-text-curation/0.1"
EXTENSIONS = {".mp4", ".webm", ".mov", ".mkv", ".avi", ".m4v"}
CONTENT_TYPE_EXT = {
    "video/mp4": ".mp4",
    "video/webm": ".webm",
    "video/quicktime": ".mov",
    "video/x-matroska": ".mkv",
    "video/x-msvideo": ".avi",
}


@dataclass
class Candidate:
    rank: str
    videoid: str
    url: str
    caption: str


@dataclass
class DownloadResult:
    candidate: Candidate
    ok: bool
    path: str
    bytes_written: int
    status_code: Optional[int]
    content_type: str
    attempts: int
    resumed: bool
    skipped_existing: bool
    error: str


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Resumably download candidate videos.")
    p.add_argument("--input", required=True, type=Path, help="accessible_candidates.csv")
    p.add_argument("--output-dir", type=Path, default=Path("data/videos/candidates"))
    p.add_argument("--log", type=Path, default=Path("results/downloads/download_log.csv"))
    p.add_argument("--summary", type=Path, default=Path("results/downloads/download_summary.json"))
    p.add_argument("--limit", type=int, default=0, help="0 = all input rows")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--timeout", type=float, default=60.0)
    p.add_argument("--retries", type=int, default=5)
    p.add_argument("--chunk-size", type=int, default=1024 * 1024)
    p.add_argument("--min-bytes", type=int, default=4096)
    return p.parse_args()


def validate_args(a: argparse.Namespace) -> None:
    if not a.input.is_file():
        raise FileNotFoundError(f"Input CSV does not exist: {a.input}")
    if a.limit < 0 or a.workers < 1 or a.retries < 1 or a.timeout <= 0 or a.chunk_size < 1024:
        raise ValueError("Invalid limit/workers/retries/timeout/chunk-size argument")


def safe_id(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    return cleaned[:180] or "unknown"


def extension_from_url(url: str) -> str:
    suffix = Path(urlparse(url).path).suffix.lower()
    return suffix if suffix in EXTENSIONS else ".mp4"


def load_candidates(path: Path, limit: int) -> List[Candidate]:
    items: List[Candidate] = []
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        required = {"videoid", "contentUrl"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError("Input CSV missing column(s): " + ", ".join(sorted(missing)))
        for row in reader:
            items.append(Candidate(
                rank=row.get("sample_rank", ""),
                videoid=row["videoid"].strip(),
                url=(row.get("final_url") or row["contentUrl"]).strip(),
                caption=row.get("name", ""),
            ))
            if limit and len(items) >= limit:
                break
    return items


def parse_total_size(response: requests.Response, existing: int) -> Optional[int]:
    content_range = response.headers.get("Content-Range", "")
    m = re.search(r"/(\d+)$", content_range)
    if m:
        return int(m.group(1))
    length = response.headers.get("Content-Length")
    if length and length.isdigit():
        n = int(length)
        return existing + n if response.status_code == 206 else n
    return None


def download_one(c: Candidate, output_dir: Path, timeout: float, retries: int,
                 chunk_size: int, min_bytes: int) -> DownloadResult:
    ext = extension_from_url(c.url)
    final_path = output_dir / f"{safe_id(c.videoid)}{ext}"
    part_path = final_path.with_suffix(final_path.suffix + ".part")

    if final_path.is_file() and final_path.stat().st_size >= min_bytes:
        return DownloadResult(c, True, str(final_path), final_path.stat().st_size,
                              None, "", 0, False, True, "")

    last_error = ""
    last_status: Optional[int] = None
    last_type = ""
    resumed_any = False

    for attempt in range(1, retries + 1):
        existing = part_path.stat().st_size if part_path.exists() else 0
        headers = {"User-Agent": USER_AGENT, "Accept": "*/*"}
        if existing > 0:
            headers["Range"] = f"bytes={existing}-"

        try:
            with requests.get(c.url, headers=headers, stream=True, timeout=(15, timeout), allow_redirects=True) as r:
                last_status = r.status_code
                last_type = r.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
                if r.status_code not in (200, 206):
                    raise requests.HTTPError(f"HTTP {r.status_code}")

                if existing > 0 and r.status_code == 206:
                    mode = "ab"
                    resumed_any = True
                else:
                    mode = "wb"
                    existing = 0

                expected_total = parse_total_size(r, existing)
                with part_path.open(mode) as out:
                    for chunk in r.iter_content(chunk_size=chunk_size):
                        if chunk:
                            out.write(chunk)
                    out.flush()
                    os.fsync(out.fileno())

            size = part_path.stat().st_size
            if size < min_bytes:
                raise IOError(f"downloaded file too small: {size} bytes")
            if expected_total is not None and size != expected_total:
                raise IOError(f"incomplete download: {size}/{expected_total} bytes")

            os.replace(part_path, final_path)
            return DownloadResult(c, True, str(final_path), size, last_status,
                                  last_type, attempt, resumed_any, False, "")

        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt < retries:
                time.sleep(min(2 ** (attempt - 1), 16))

    size = part_path.stat().st_size if part_path.exists() else 0
    return DownloadResult(c, False, str(part_path), size, last_status,
                          last_type, retries, resumed_any, False, last_error)


def append_log(path: Path, results: Iterable[DownloadResult]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0
    fields = ["run_utc", "sample_rank", "videoid", "url", "ok", "path", "bytes",
              "status_code", "content_type", "attempts", "resumed", "skipped_existing", "error"]
    now = datetime.now(timezone.utc).isoformat()
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if not exists:
            w.writeheader()
        for r in results:
            w.writerow({
                "run_utc": now,
                "sample_rank": r.candidate.rank,
                "videoid": r.candidate.videoid,
                "url": r.candidate.url,
                "ok": int(r.ok),
                "path": r.path,
                "bytes": r.bytes_written,
                "status_code": "" if r.status_code is None else r.status_code,
                "content_type": r.content_type,
                "attempts": r.attempts,
                "resumed": int(r.resumed),
                "skipped_existing": int(r.skipped_existing),
                "error": r.error,
            })


def main() -> int:
    args = parse_args()
    try:
        validate_args(args)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        candidates = load_candidates(args.input, args.limit)
        started = time.time()

        worker = lambda c: download_one(c, args.output_dir, args.timeout, args.retries,
                                        args.chunk_size, args.min_bytes)
        results: List[DownloadResult] = []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for i, result in enumerate(pool.map(worker, candidates), start=1):
                results.append(result)
                if i % 25 == 0 or i == len(candidates):
                    ok = sum(r.ok for r in results)
                    print(f"Processed {i:,}/{len(candidates):,} | complete {ok:,} | failed {i-ok:,}", flush=True)

        append_log(args.log, results)
        complete = sum(r.ok for r in results)
        failed = len(results) - complete
        total_bytes = sum(r.bytes_written for r in results if r.ok)
        summary: Dict[str, object] = {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "input": str(args.input),
            "requested": len(candidates),
            "complete": complete,
            "failed": failed,
            "completion_rate": complete / len(candidates) if candidates else 0.0,
            "bytes_complete": total_bytes,
            "average_bytes_complete": total_bytes / complete if complete else 0,
            "skipped_existing": sum(r.skipped_existing for r in results),
            "resumed": sum(r.resumed for r in results),
            "workers": args.workers,
            "timeout_seconds": args.timeout,
            "retries": args.retries,
            "elapsed_seconds": time.time() - started,
            "output_dir": str(args.output_dir),
            "download_log": str(args.log),
        }
        args.summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        print(f"Complete: {complete:,}/{len(candidates):,}")
        print(f"Failed: {failed:,}")
        if complete:
            print(f"Downloaded: {total_bytes / (1024**3):.2f} GiB")
            print(f"Average completed file: {total_bytes / complete / (1024**2):.2f} MiB")
        print(f"Summary: {args.summary}")
        return 0 if failed == 0 else 2
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
