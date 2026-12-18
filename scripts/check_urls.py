#!/usr/bin/env python3
"""Build a deterministic pool of accessible WebVid-style video-text pairs.

This stage intentionally checks only a sampled subset of metadata records. It does
not download complete videos. Each URL is probed with a small HTTP byte-range GET
request and every attempt is logged for reproducibility and link-decay analysis.

Expected metadata fields:
    videoid, contentUrl, duration, page_dir, name

Default objective:
    stop after finding 25,000 accessible, metadata-valid, deduplicated pairs.

Outputs:
    accessible_candidates.csv
    url_check_attempts.csv
    url_check_summary.json

This project does not create or own WebVid or the underlying hosted videos.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import duckdb
import requests


EXPECTED_COLUMNS = ("videoid", "contentUrl", "duration", "page_dir", "name")
DEFAULT_MIN_DURATION = 3.0
DEFAULT_MAX_DURATION = 60.0
DEFAULT_MIN_CAPTION_WORDS = 3
DEFAULT_TARGET_ACCESSIBLE = 25_000
DEFAULT_MAX_ATTEMPTS = 100_000
DEFAULT_WORKERS = 32
DEFAULT_TIMEOUT = 10.0
DEFAULT_BATCH_SIZE = 512
DEFAULT_SEED = 42
RANGE_BYTES = "bytes=0-1023"
USER_AGENT = "quality-aware-video-text-curation/0.1 (metadata accessibility research)"


@dataclass(frozen=True)
class Candidate:
    sample_rank: int
    videoid: str
    content_url: str
    duration: str
    duration_seconds: float
    page_dir: str
    caption: str


@dataclass(frozen=True)
class ProbeResult:
    candidate: Candidate
    accessible: bool
    status_code: int | None
    content_type: str
    content_length: str
    final_url: str
    elapsed_ms: int
    error: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Deterministically sample metadata-valid WebVid-style pairs and probe "
            "video URL accessibility without downloading full videos."
        )
    )
    parser.add_argument(
        "--input",
        required=True,
        help=(
            "Metadata file or glob pattern, e.g. "
            '"data/metadata/webvid10m/data/train/partitions/*.csv".'
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/url_checks"),
        help="Output directory (default: results/url_checks).",
    )
    parser.add_argument(
        "--target-accessible",
        type=int,
        default=DEFAULT_TARGET_ACCESSIBLE,
        help=f"Stop after this many accessible pairs (default: {DEFAULT_TARGET_ACCESSIBLE:,}).",
    )
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=DEFAULT_MAX_ATTEMPTS,
        help=f"Maximum URLs to probe (default: {DEFAULT_MAX_ATTEMPTS:,}).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help=f"Concurrent HTTP workers (default: {DEFAULT_WORKERS}).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT,
        help=f"Per-request connect/read timeout in seconds (default: {DEFAULT_TIMEOUT:g}).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Candidates processed per HTTP batch (default: {DEFAULT_BATCH_SIZE}).",
    )
    parser.add_argument("--min-duration", type=float, default=DEFAULT_MIN_DURATION)
    parser.add_argument("--max-duration", type=float, default=DEFAULT_MAX_DURATION)
    parser.add_argument("--min-caption-words", type=int, default=DEFAULT_MIN_CAPTION_WORDS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.target_accessible < 1:
        raise ValueError("--target-accessible must be >= 1")
    if args.max_attempts < args.target_accessible:
        raise ValueError("--max-attempts must be >= --target-accessible")
    if args.workers < 1:
        raise ValueError("--workers must be >= 1")
    if args.timeout <= 0:
        raise ValueError("--timeout must be > 0")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be >= 1")
    if args.min_duration < 0:
        raise ValueError("--min-duration must be >= 0")
    if args.max_duration <= args.min_duration:
        raise ValueError("--max-duration must be greater than --min-duration")
    if args.min_caption_words < 1:
        raise ValueError("--min-caption-words must be >= 1")


def resolve_inputs(pattern: str) -> List[Path]:
    matches = sorted(Path(p) for p in glob.glob(pattern))
    if not matches:
        path = Path(pattern)
        if path.exists() and path.is_file():
            matches = [path]
    if not matches:
        raise FileNotFoundError(f"No metadata files matched: {pattern}")
    return matches


def sql_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def reader_sql(pattern: str, matches: Sequence[Path]) -> str:
    suffix = matches[0].name.lower()
    resolved_pattern = str(Path(pattern).resolve()) if "*" not in pattern and "?" not in pattern else str(Path(pattern).parent.resolve() / Path(pattern).name)
    quoted = sql_literal(resolved_pattern.replace("\\", "/"))

    if suffix.endswith((".csv", ".csv.gz")):
        return (
            f"read_csv_auto({quoted}, header=true, union_by_name=true, "
            "sample_size=200000, ignore_errors=false, all_varchar=true)"
        )
    if suffix.endswith((".tsv", ".tsv.gz")):
        return (
            f"read_csv_auto({quoted}, delim='\\t', header=true, union_by_name=true, "
            "sample_size=200000, ignore_errors=false, all_varchar=true)"
        )
    if suffix.endswith(".parquet"):
        return f"read_parquet({quoted}, union_by_name=true)"
    raise ValueError("URL checking currently supports CSV/TSV (optionally .gz) and Parquet metadata.")


def duration_seconds_sql(column: str = "duration") -> str:
    """Parse numeric seconds or common ISO-8601 PT#H#M#S WebVid durations."""
    text = f"trim(CAST({column} AS VARCHAR))"
    return f"""
    CASE
        WHEN try_cast({text} AS DOUBLE) IS NOT NULL THEN try_cast({text} AS DOUBLE)
        WHEN regexp_matches(upper({text}), '^PT(?:[0-9]+(?:\\.[0-9]+)?H)?(?:[0-9]+(?:\\.[0-9]+)?M)?(?:[0-9]+(?:\\.[0-9]+)?S)?$')
        THEN
            COALESCE(try_cast(NULLIF(regexp_extract(upper({text}), '([0-9]+(?:\\.[0-9]+)?)H', 1), '') AS DOUBLE), 0.0) * 3600.0
          + COALESCE(try_cast(NULLIF(regexp_extract(upper({text}), '([0-9]+(?:\\.[0-9]+)?)M', 1), '') AS DOUBLE), 0.0) * 60.0
          + COALESCE(try_cast(NULLIF(regexp_extract(upper({text}), '([0-9]+(?:\\.[0-9]+)?)S', 1), '') AS DOUBLE), 0.0)
        ELSE NULL
    END
    """


def create_candidate_query(args: argparse.Namespace) -> str:
    duration_expr = duration_seconds_sql()
    return f"""
    WITH normalized AS (
        SELECT
            trim(CAST(videoid AS VARCHAR)) AS videoid,
            trim(CAST(contentUrl AS VARCHAR)) AS content_url,
            trim(CAST(duration AS VARCHAR)) AS duration,
            {duration_expr} AS duration_seconds,
            trim(CAST(page_dir AS VARCHAR)) AS page_dir,
            trim(CAST(name AS VARCHAR)) AS caption
        FROM raw_metadata
    ), valid AS (
        SELECT *
        FROM normalized
        WHERE videoid <> ''
          AND content_url <> ''
          AND regexp_matches(content_url, '^https?://[^[:space:]]+$')
          AND duration_seconds BETWEEN {args.min_duration} AND {args.max_duration}
          AND caption <> ''
          AND array_length(regexp_split_to_array(caption, '\\s+')) >= {args.min_caption_words}
    ), dedup AS (
        SELECT *
        FROM valid
        QUALIFY
            row_number() OVER (
                PARTITION BY videoid
                ORDER BY md5(videoid || '|' || content_url || '|' || caption)
            ) = 1
            AND row_number() OVER (
                PARTITION BY content_url
                ORDER BY md5(videoid || '|' || content_url || '|' || caption)
            ) = 1
            AND row_number() OVER (
                PARTITION BY caption
                ORDER BY md5(videoid || '|' || content_url || '|' || caption)
            ) = 1
    )
    SELECT
        row_number() OVER (
            ORDER BY md5(CAST({args.seed} AS VARCHAR) || '|' || videoid || '|' || content_url), videoid
        ) AS sample_rank,
        videoid,
        content_url,
        duration,
        duration_seconds,
        page_dir,
        caption
    FROM dedup
    ORDER BY sample_rank
    LIMIT {args.max_attempts}
    """


def candidate_from_row(row: Sequence[Any]) -> Candidate:
    return Candidate(
        sample_rank=int(row[0]),
        videoid=str(row[1]),
        content_url=str(row[2]),
        duration=str(row[3]),
        duration_seconds=float(row[4]),
        page_dir=str(row[5]),
        caption=str(row[6]),
    )


def probe(candidate: Candidate, timeout: float) -> ProbeResult:
    headers = {
        "Range": RANGE_BYTES,
        "User-Agent": USER_AGENT,
        "Accept": "video/*,application/octet-stream,*/*;q=0.1",
    }
    started = time.perf_counter()
    try:
        with requests.get(
            candidate.content_url,
            headers=headers,
            stream=True,
            timeout=(timeout, timeout),
            allow_redirects=True,
        ) as response:
            elapsed_ms = int((time.perf_counter() - started) * 1000)
            content_type = response.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
            content_length = response.headers.get("Content-Length", "")
            final_url = response.url

            success_status = response.status_code in (200, 206)
            obviously_non_video = content_type.startswith("text/") or content_type in {
                "application/json",
                "application/xml",
                "text/html",
            }
            accessible = success_status and not obviously_non_video

            # Read at most one byte so the server actually begins the response body,
            # while still avoiding a complete video download if Range is ignored.
            if accessible:
                try:
                    next(response.iter_content(chunk_size=1), b"")
                except requests.RequestException as exc:
                    accessible = False
                    return ProbeResult(
                        candidate, False, response.status_code, content_type,
                        content_length, final_url, elapsed_ms,
                        f"body_read:{type(exc).__name__}: {exc}",
                    )

            error = "" if accessible else (
                f"http_{response.status_code}"
                if not success_status
                else f"rejected_content_type:{content_type or 'unknown'}"
            )
            return ProbeResult(
                candidate, accessible, response.status_code, content_type,
                content_length, final_url, elapsed_ms, error,
            )
    except requests.RequestException as exc:
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        return ProbeResult(
            candidate, False, None, "", "", "", elapsed_ms,
            f"{type(exc).__name__}: {exc}",
        )


def write_headers(attempts_writer: csv.DictWriter, accessible_writer: csv.DictWriter) -> None:
    attempts_writer.writeheader()
    accessible_writer.writeheader()


def result_row(result: ProbeResult) -> Dict[str, Any]:
    c = result.candidate
    return {
        "sample_rank": c.sample_rank,
        "videoid": c.videoid,
        "contentUrl": c.content_url,
        "duration": c.duration,
        "duration_seconds": c.duration_seconds,
        "page_dir": c.page_dir,
        "name": c.caption,
        "accessible": int(result.accessible),
        "status_code": "" if result.status_code is None else result.status_code,
        "content_type": result.content_type,
        "content_length": result.content_length,
        "final_url": result.final_url,
        "elapsed_ms": result.elapsed_ms,
        "error": result.error,
    }


def main() -> int:
    args = parse_args()
    try:
        validate_args(args)
        matches = resolve_inputs(args.input)
        args.output_dir.mkdir(parents=True, exist_ok=True)

        con = duckdb.connect(database=":memory:")
        con.execute("SET preserve_insertion_order = false")
        con.execute(f"CREATE VIEW raw_metadata AS SELECT * FROM {reader_sql(args.input, matches)}")

        available = [row[0] for row in con.execute("DESCRIBE raw_metadata").fetchall()]
        missing = [column for column in EXPECTED_COLUMNS if column not in available]
        if missing:
            raise ValueError("Metadata is missing required field(s): " + ", ".join(missing))

        query = create_candidate_query(args)
        cursor = con.execute(query)

        attempts_path = args.output_dir / "url_check_attempts.csv"
        accessible_path = args.output_dir / "accessible_candidates.csv"
        summary_path = args.output_dir / "url_check_summary.json"

        fieldnames = [
            "sample_rank", "videoid", "contentUrl", "duration", "duration_seconds",
            "page_dir", "name", "accessible", "status_code", "content_type",
            "content_length", "final_url", "elapsed_ms", "error",
        ]
        accessible_fields = [
            "sample_rank", "videoid", "contentUrl", "duration", "duration_seconds",
            "page_dir", "name", "status_code", "content_type", "content_length",
            "final_url", "elapsed_ms",
        ]

        attempted = 0
        accessible_count = 0
        status_counts: Dict[str, int] = {}
        error_type_counts: Dict[str, int] = {}
        started = time.time()

        with attempts_path.open("w", newline="", encoding="utf-8") as attempts_handle, \
             accessible_path.open("w", newline="", encoding="utf-8") as accessible_handle, \
             ThreadPoolExecutor(max_workers=args.workers) as executor:

            attempts_writer = csv.DictWriter(attempts_handle, fieldnames=fieldnames)
            accessible_writer = csv.DictWriter(accessible_handle, fieldnames=accessible_fields)
            write_headers(attempts_writer, accessible_writer)

            while accessible_count < args.target_accessible:
                rows = cursor.fetchmany(args.batch_size)
                if not rows:
                    break
                candidates = [candidate_from_row(row) for row in rows]
                results = list(executor.map(lambda c: probe(c, args.timeout), candidates))

                for result in results:
                    attempted += 1
                    row = result_row(result)
                    attempts_writer.writerow(row)

                    status_key = "none" if result.status_code is None else str(result.status_code)
                    status_counts[status_key] = status_counts.get(status_key, 0) + 1

                    if result.error:
                        error_key = result.error.split(":", 1)[0]
                        error_type_counts[error_key] = error_type_counts.get(error_key, 0) + 1

                    if result.accessible and accessible_count < args.target_accessible:
                        accessible_count += 1
                        accessible_writer.writerow({key: row[key] for key in accessible_fields})

                attempts_handle.flush()
                accessible_handle.flush()
                print(
                    f"Checked {attempted:,} | accessible {accessible_count:,}/{args.target_accessible:,} "
                    f"({accessible_count / attempted:.1%})",
                    flush=True,
                )

        elapsed_seconds = time.time() - started
        summary = {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "input_pattern": args.input,
            "matched_files": len(matches),
            "seed": args.seed,
            "filters": {
                "min_duration_seconds": args.min_duration,
                "max_duration_seconds": args.max_duration,
                "min_caption_words": args.min_caption_words,
                "deduplicate_videoid": True,
                "deduplicate_url": True,
                "deduplicate_exact_caption": True,
            },
            "probe": {
                "method": "GET",
                "range_header": RANGE_BYTES,
                "timeout_seconds": args.timeout,
                "workers": args.workers,
                "batch_size": args.batch_size,
                "accepted_status_codes": [200, 206],
                "reject_obvious_non_video_content_types": True,
                "full_videos_downloaded": False,
            },
            "target_accessible": args.target_accessible,
            "max_attempts": args.max_attempts,
            "attempted": attempted,
            "accessible": accessible_count,
            "accessibility_rate": (accessible_count / attempted) if attempted else 0.0,
            "target_reached": accessible_count >= args.target_accessible,
            "elapsed_seconds": elapsed_seconds,
            "status_counts": dict(sorted(status_counts.items())),
            "error_type_counts": dict(sorted(error_type_counts.items())),
            "outputs": {
                "accessible_candidates": str(accessible_path),
                "attempt_log": str(attempts_path),
            },
            "notes": [
                "HTTP accessibility is time-dependent and should be treated as a dated measurement.",
                "A successful byte-range probe does not guarantee later full-video decoding succeeds.",
                "The source metadata and hosted videos are external resources; this project does not own WebVid.",
            ],
        }
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        print(f"Matched files: {len(matches):,}")
        print(f"Attempted URLs: {attempted:,}")
        print(f"Accessible candidates: {accessible_count:,}")
        print(f"Accessibility rate: {(accessible_count / attempted if attempted else 0):.1%}")
        print(f"Outputs: {args.output_dir}")

        if accessible_count < args.target_accessible:
            print(
                "WARNING: target accessible count was not reached; increase --max-attempts or inspect failures.",
                file=sys.stderr,
            )
            return 2
        return 0

    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
