#!/usr/bin/env python3
"""Audit a WebVid-10M-style metadata backup without downloading videos.

Designed for the partitioned WebVid metadata backup. DuckDB reads the CSV files
in place, so no manual merge and no pandas materialization are required.

Expected fields: videoid, contentUrl, duration, page_dir, name

This project does not create or own WebVid or the underlying hosted videos.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import duckdb

EXPECTED_COLUMNS = ("videoid", "contentUrl", "duration", "page_dir", "name")
DEFAULT_MIN_DURATION = 3.0
DEFAULT_MAX_DURATION = 60.0
DEFAULT_MIN_CAPTION_WORDS = 3


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit WebVid-style metadata with DuckDB; no videos are downloaded or probed."
    )
    parser.add_argument(
        "--input",
        required=True,
        help=(
            "Metadata file or glob, e.g. "
            "data/metadata/webvid10m/data/train/partitions/*.csv"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/metadata_audit"),
    )
    parser.add_argument("--min-duration", type=float, default=DEFAULT_MIN_DURATION)
    parser.add_argument("--max-duration", type=float, default=DEFAULT_MAX_DURATION)
    parser.add_argument("--min-caption-words", type=int, default=DEFAULT_MIN_CAPTION_WORDS)
    parser.add_argument("--sample-size", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def sql_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def normalize_input_spec(spec: str) -> tuple[str, list[str]]:
    absolute = os.path.abspath(spec).replace("\\", "/")
    matches = sorted(glob.glob(absolute))
    if not matches:
        raise FileNotFoundError(f"No metadata files matched: {spec}")
    return absolute, matches


def validate_args(args: argparse.Namespace) -> tuple[str, list[str]]:
    if args.min_duration < 0:
        raise ValueError("--min-duration must be >= 0")
    if args.max_duration <= args.min_duration:
        raise ValueError("--max-duration must be greater than --min-duration")
    if args.min_caption_words < 1:
        raise ValueError("--min-caption-words must be >= 1")
    if args.sample_size < 0:
        raise ValueError("--sample-size must be >= 0")
    return normalize_input_spec(args.input)


def reader_sql(input_pattern: str, first_match: str) -> str:
    lower = first_match.lower()
    quoted = sql_literal(input_pattern)
    if lower.endswith((".csv", ".csv.gz")):
        return (
            f"read_csv_auto({quoted}, header=true, union_by_name=true, "
            "all_varchar=true, ignore_errors=false)"
        )
    if lower.endswith((".tsv", ".tsv.gz")):
        return (
            f"read_csv_auto({quoted}, delim='\\t', header=true, union_by_name=true, "
            "all_varchar=true, ignore_errors=false)"
        )
    if lower.endswith(".parquet"):
        return f"read_parquet({quoted}, union_by_name=true)"
    if lower.endswith((".jsonl", ".ndjson")):
        return f"read_json_auto({quoted}, format='newline_delimited', union_by_name=true)"
    if lower.endswith(".json"):
        return f"read_json_auto({quoted}, union_by_name=true)"
    raise ValueError("Unsupported metadata format")


def duration_seconds_sql(column: str = "duration") -> str:
    text = f"trim(CAST({column} AS VARCHAR))"
    return f"""
    COALESCE(
        try_cast({column} AS DOUBLE),
        CASE
            WHEN regexp_matches({text}, '^PT(?:(\\d+(?:\\.\\d+)?)H)?(?:(\\d+(?:\\.\\d+)?)M)?(?:(\\d+(?:\\.\\d+)?)S)?$')
            THEN
                COALESCE(try_cast(NULLIF(regexp_extract({text}, '^PT(?:(\\d+(?:\\.\\d+)?)H)?', 1), '') AS DOUBLE), 0) * 3600
              + COALESCE(try_cast(NULLIF(regexp_extract({text}, '^PT(?:\\d+(?:\\.\\d+)?H)?(?:(\\d+(?:\\.\\d+)?)M)?', 1), '') AS DOUBLE), 0) * 60
              + COALESCE(try_cast(NULLIF(regexp_extract({text}, '(\\d+(?:\\.\\d+)?)S$', 1), '') AS DOUBLE), 0)
            ELSE NULL
        END
    )
    """


def fetch_dict(con: duckdb.DuckDBPyConnection, query: str) -> dict[str, Any]:
    cur = con.execute(query)
    names = [d[0] for d in cur.description]
    row = cur.fetchone()
    return dict(zip(names, row)) if row else {}


def scalar_metrics(con: duckdb.DuckDBPyConnection, args: argparse.Namespace) -> dict[str, Any]:
    return fetch_dict(con, f"""
        SELECT
            COUNT(*) AS total_rows,
            COUNT(*) FILTER (WHERE videoid IS NULL OR trim(videoid) = '') AS missing_videoid,
            COUNT(*) FILTER (WHERE contentUrl IS NULL OR trim(contentUrl) = '') AS missing_url,
            COUNT(*) FILTER (WHERE duration IS NULL OR trim(duration) = '') AS missing_duration,
            COUNT(*) FILTER (WHERE duration IS NOT NULL AND trim(duration) <> '' AND duration_seconds IS NULL) AS invalid_duration,
            COUNT(*) FILTER (WHERE page_dir IS NULL OR trim(page_dir) = '') AS missing_page_dir,
            COUNT(*) FILTER (WHERE name IS NULL OR trim(name) = '') AS missing_caption,
            COUNT(*) FILTER (
                WHERE contentUrl IS NOT NULL AND trim(contentUrl) <> ''
                  AND NOT regexp_matches(trim(contentUrl), '^https?://[^[:space:]]+$')
            ) AS malformed_url,
            COUNT(*) FILTER (WHERE duration_seconds < {args.min_duration}) AS duration_below_min,
            COUNT(*) FILTER (WHERE duration_seconds > {args.max_duration}) AS duration_above_max,
            COUNT(*) FILTER (WHERE duration_seconds BETWEEN {args.min_duration} AND {args.max_duration}) AS duration_in_range,
            COUNT(*) FILTER (
                WHERE name IS NOT NULL AND trim(name) <> ''
                  AND array_length(regexp_split_to_array(trim(name), '\\s+')) < {args.min_caption_words}
            ) AS caption_too_short,
            COUNT(*) FILTER (WHERE videoid IS NOT NULL AND trim(videoid) <> '')
              - COUNT(DISTINCT trim(videoid)) FILTER (WHERE videoid IS NOT NULL AND trim(videoid) <> '')
              AS duplicate_videoid_excess_rows,
            COUNT(*) FILTER (WHERE contentUrl IS NOT NULL AND trim(contentUrl) <> '')
              - COUNT(DISTINCT trim(contentUrl)) FILTER (WHERE contentUrl IS NOT NULL AND trim(contentUrl) <> '')
              AS duplicate_url_excess_rows,
            COUNT(*) FILTER (WHERE name IS NOT NULL AND trim(name) <> '')
              - COUNT(DISTINCT trim(name)) FILTER (WHERE name IS NOT NULL AND trim(name) <> '')
              AS duplicate_caption_excess_rows
        FROM metadata
    """)


def duration_stats(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    return fetch_dict(con, """
        SELECT
            COUNT(duration_seconds) AS parsed_count,
            MIN(duration_seconds) AS min,
            quantile_cont(duration_seconds, 0.25) AS p25,
            quantile_cont(duration_seconds, 0.50) AS median,
            AVG(duration_seconds) AS mean,
            quantile_cont(duration_seconds, 0.75) AS p75,
            quantile_cont(duration_seconds, 0.95) AS p95,
            MAX(duration_seconds) AS max
        FROM metadata
        WHERE duration_seconds IS NOT NULL
    """)


def duplicate_group_counts(con: duckdb.DuckDBPyConnection) -> dict[str, int]:
    result = {}
    for key, col in (
        ("duplicate_videoid_groups", "videoid"),
        ("duplicate_url_groups", "contentUrl"),
        ("duplicate_caption_groups", "name"),
    ):
        result[key] = int(con.execute(f"""
            SELECT COUNT(*) FROM (
                SELECT trim({col}) AS value
                FROM metadata
                WHERE {col} IS NOT NULL AND trim({col}) <> ''
                GROUP BY value HAVING COUNT(*) > 1
            )
        """).fetchone()[0])
    return result


def valid_pair_count(con: duckdb.DuckDBPyConnection, args: argparse.Namespace) -> int:
    return int(con.execute(f"""
        SELECT COUNT(*) FROM metadata
        WHERE videoid IS NOT NULL AND trim(videoid) <> ''
          AND contentUrl IS NOT NULL AND trim(contentUrl) <> ''
          AND regexp_matches(trim(contentUrl), '^https?://[^[:space:]]+$')
          AND duration_seconds BETWEEN {args.min_duration} AND {args.max_duration}
          AND name IS NOT NULL AND trim(name) <> ''
          AND array_length(regexp_split_to_array(trim(name), '\\s+')) >= {args.min_caption_words}
    """).fetchone()[0])


def sample_problem_rows(con: duckdb.DuckDBPyConnection, args: argparse.Namespace) -> list[dict[str, Any]]:
    if args.sample_size == 0:
        return []
    cur = con.execute(f"""
        SELECT videoid, contentUrl, duration, duration_seconds, page_dir, name,
            concat_ws(';',
                CASE WHEN videoid IS NULL OR trim(videoid) = '' THEN 'missing_videoid' END,
                CASE WHEN contentUrl IS NULL OR trim(contentUrl) = '' THEN 'missing_url' END,
                CASE WHEN contentUrl IS NOT NULL AND trim(contentUrl) <> '' AND NOT regexp_matches(trim(contentUrl), '^https?://[^[:space:]]+$') THEN 'malformed_url' END,
                CASE WHEN duration IS NULL OR trim(duration) = '' THEN 'missing_duration' END,
                CASE WHEN duration IS NOT NULL AND trim(duration) <> '' AND duration_seconds IS NULL THEN 'invalid_duration' END,
                CASE WHEN duration_seconds IS NOT NULL AND duration_seconds NOT BETWEEN {args.min_duration} AND {args.max_duration} THEN 'duration_out_of_range' END,
                CASE WHEN name IS NULL OR trim(name) = '' THEN 'missing_caption' END,
                CASE WHEN name IS NOT NULL AND trim(name) <> '' AND array_length(regexp_split_to_array(trim(name), '\\s+')) < {args.min_caption_words} THEN 'caption_too_short' END
            ) AS issues
        FROM metadata
        WHERE videoid IS NULL OR trim(videoid) = ''
           OR contentUrl IS NULL OR trim(contentUrl) = ''
           OR (contentUrl IS NOT NULL AND trim(contentUrl) <> '' AND NOT regexp_matches(trim(contentUrl), '^https?://[^[:space:]]+$'))
           OR duration_seconds IS NULL
           OR duration_seconds NOT BETWEEN {args.min_duration} AND {args.max_duration}
           OR name IS NULL OR trim(name) = ''
           OR (name IS NOT NULL AND trim(name) <> '' AND array_length(regexp_split_to_array(trim(name), '\\s+')) < {args.min_caption_words})
        LIMIT {args.sample_size}
    """)
    names = [d[0] for d in cur.description]
    return [dict(zip(names, row)) for row in cur.fetchall()]


def write_duplicate_csvs(con: duckdb.DuckDBPyConnection, output_dir: Path) -> None:
    for col, filename in (
        ("videoid", "duplicate_videoids.csv"),
        ("contentUrl", "duplicate_urls.csv"),
        ("name", "duplicate_captions.csv"),
    ):
        target = sql_literal(str((output_dir / filename).resolve()))
        con.execute(f"""
            COPY (
                SELECT trim({col}) AS value, COUNT(*) AS occurrences
                FROM metadata
                WHERE {col} IS NOT NULL AND trim({col}) <> ''
                GROUP BY value HAVING COUNT(*) > 1
                ORDER BY occurrences DESC, value
            ) TO {target} (HEADER, DELIMITER ',')
        """)


def write_metrics_csv(path: Path, sections: Mapping[str, Mapping[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["section", "metric", "value"])
        for section, metrics in sections.items():
            for metric, value in metrics.items():
                writer.writerow([section, metric, value])


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def main() -> int:
    args = parse_args()
    try:
        input_pattern, matches = validate_args(args)
        args.output_dir.mkdir(parents=True, exist_ok=True)

        con = duckdb.connect(database=":memory:")
        con.execute("SET preserve_insertion_order = false")
        con.execute(f"CREATE VIEW raw_metadata AS SELECT * FROM {reader_sql(input_pattern, matches[0])}")

        available = [row[0] for row in con.execute("DESCRIBE raw_metadata").fetchall()]
        missing = [c for c in EXPECTED_COLUMNS if c not in available]
        if missing:
            raise ValueError("Metadata is missing required field(s): " + ", ".join(missing))

        duration_expr = duration_seconds_sql("duration")
        con.execute(f"""
            CREATE VIEW metadata AS
            SELECT
                CAST(videoid AS VARCHAR) AS videoid,
                CAST(contentUrl AS VARCHAR) AS contentUrl,
                CAST(duration AS VARCHAR) AS duration,
                CAST(page_dir AS VARCHAR) AS page_dir,
                CAST(name AS VARCHAR) AS name,
                {duration_expr} AS duration_seconds
            FROM raw_metadata
        """)

        metrics = scalar_metrics(con, args)
        d_stats = duration_stats(con)
        dup_groups = duplicate_group_counts(con)
        valid_count = valid_pair_count(con, args)
        samples = sample_problem_rows(con, args)
        write_duplicate_csvs(con, args.output_dir)

        sections = {
            "rows": metrics,
            "duration_seconds": d_stats,
            "duplicate_groups": dup_groups,
            "eligibility": {"basic_filter_eligible_rows_before_dedup": valid_count},
        }
        write_metrics_csv(args.output_dir / "audit_metrics.csv", sections)

        summary = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "input": args.input,
            "matched_files": len(matches),
            "first_file": matches[0],
            "last_file": matches[-1],
            "seed": args.seed,
            "filters": {
                "min_duration_seconds": args.min_duration,
                "max_duration_seconds": args.max_duration,
                "min_caption_words": args.min_caption_words,
            },
            "duration_parsing": "numeric seconds or ISO-8601 PT[H]H[M]M[S]S",
            "metrics": sections,
            "sample_problem_rows": samples,
            "notes": [
                "URL syntax is checked; remote accessibility is not tested here.",
                "Duplicate counts are exact within the supplied metadata files.",
                "The project does not create or own WebVid or the hosted videos.",
            ],
        }
        with (args.output_dir / "audit_summary.json").open("w", encoding="utf-8") as f:
            json.dump(json_safe(summary), f, indent=2, ensure_ascii=False)

        print(f"Matched files: {len(matches):,}")
        print(f"Rows: {int(metrics['total_rows']):,}")
        print(f"Parsed durations: {int(d_stats['parsed_count']):,}")
        print(f"Basic-filter eligible rows before dedup: {valid_count:,}")
        print(f"Outputs: {args.output_dir}")
        return 0
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
