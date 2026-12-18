#!/usr/bin/env python3
"""Build/verify a lossless eight-frame cache for existing frozen manifests.

Uses the exact sample_video implementation from train_xclip.py. Cached files are
derived local artifacts; NEVER commit them or downloaded videos to Git.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from train_xclip import ManifestDataset, sample_video


def cache_key(row):
    identity = str(row["videoid"]) + "\0" + str(Path(row["local_video_path"]).resolve())
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def cache_path(root, row):
    key = cache_key(row)
    return Path(root) / key[:2] / (key + ".npz")


def source_stamp(path):
    st = Path(path).stat()
    return {"source_size": int(st.st_size), "source_mtime_ns": int(st.st_mtime_ns)}


def load_cached(root, row, nframes):
    path = cache_path(root, row)
    if not path.is_file():
        raise FileNotFoundError(f"missing cached video: {path}")
    stamp = source_stamp(row["local_video_path"])
    with np.load(path, allow_pickle=False) as data:
        if int(data["num_frames"]) != nframes:
            raise ValueError(f"frame count changed: {path}")
        if int(data["source_size"]) != stamp["source_size"] or int(data["source_mtime_ns"]) != stamp["source_mtime_ns"]:
            raise ValueError(f"source video changed since caching: {path}")
        frames = [data[f"frame_{i}"] for i in range(nframes)]
    if any(f.dtype != np.uint8 or f.ndim != 3 or f.shape[2] != 3 for f in frames):
        raise ValueError(f"invalid RGB cache: {path}")
    return frames


def build_one(root, row, nframes, verify=False):
    path = cache_path(root, row)
    if path.exists():
        try:
            cached = load_cached(root, row, nframes)
            if verify:
                fresh = sample_video(row["local_video_path"], nframes)
                if not all(np.array_equal(a, b) for a, b in zip(cached, fresh)):
                    raise ValueError(f"cached pixels differ from source: {path}")
            return "existing"
        except (OSError, ValueError, KeyError, EOFError):
            # Rebuild invalid/incomplete cache files atomically.
            pass
    fresh = sample_video(row["local_video_path"], nframes)
    stamp = source_stamp(row["local_video_path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    try:
        with tmp.open("wb") as stream:
            np.savez_compressed(
                stream,
                **{f"frame_{i}": f for i, f in enumerate(fresh)},
                num_frames=np.array(nframes, dtype=np.int32),
                source_size=np.array(stamp["source_size"], dtype=np.int64),
                source_mtime_ns=np.array(stamp["source_mtime_ns"], dtype=np.int64),
            )
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    loaded = load_cached(root, row, nframes)
    if not all(np.array_equal(a, b) for a, b in zip(loaded, fresh)):
        raise RuntimeError(f"cache roundtrip failed: {path}")
    return "created"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--cache-root", type=Path, default=Path("data/frame_cache_8"))
    p.add_argument("--num-frames", type=int, default=8)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--verify", action="store_true", help="redecode and compare every cached video (expensive)")
    args = p.parse_args()
    if args.num_frames < 1 or args.limit < 0:
        p.error("num-frames must be positive and limit nonnegative")
    rows = ManifestDataset(args.input, args.limit).rows
    tally = {"created": 0, "existing": 0, "failed": 0}
    for index, row in enumerate(rows, 1):
        try:
            status = build_one(args.cache_root, row, args.num_frames, verify=args.verify)
            tally[status] += 1
        except Exception as exc:
            tally["failed"] += 1
            print(f"FAILED {index} videoid={row['videoid']}: {type(exc).__name__}: {exc}", flush=True)
        if index % 100 == 0 or index == len(rows):
            print(f"{index}/{len(rows)} {json.dumps(tally)}", flush=True)
    return 1 if tally["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
