#!/usr/bin/env python3
"""Score video-text alignment from four sampled frames with a frozen SigLIP model.

Alignment(v,t) = mean cosine similarity between the caption embedding and the
four frame embeddings. Results are appended batch-by-batch so interrupted runs
can resume safely.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModel, AutoProcessor


def parse_args():
    p = argparse.ArgumentParser(description="Score frame-caption alignment with frozen SigLIP.")
    p.add_argument("--input", type=Path, default=Path("data/splits/scoring_pool_24k.csv"))
    p.add_argument("--output", type=Path, default=Path("results/scores/alignment_scores.csv"))
    p.add_argument("--summary", type=Path, default=Path("results/scores/alignment_summary.json"))
    p.add_argument("--model", default="google/siglip-base-patch16-224")
    p.add_argument("--frames-per-video", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=8, help="Videos per batch; 8 videos = 32 images")
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument("--limit", type=int, default=0)
    return p.parse_args()


def choose_device(requested: str) -> str:
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
    return requested


def load_rows(path: Path, limit: int):
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        r = csv.DictReader(f); fields = list(r.fieldnames or []); rows = list(r)
    required = {"videoid", "name", "frame_dir"}
    missing = required - set(fields)
    if missing:
        raise ValueError("Input missing column(s): " + ", ".join(sorted(missing)))
    return rows[:limit] if limit else rows


def existing_ids(path: Path) -> set[str]:
    if not path.is_file() or path.stat().st_size == 0:
        return set()
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        return {row["videoid"] for row in csv.DictReader(f) if row.get("videoid")}


def frame_paths(row: Dict[str, str], n: int) -> List[Path]:
    d = Path(row["frame_dir"])
    paths = [d / f"frame_{i:02d}.jpg" for i in range(n)]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing frames for {row['videoid']}: {missing[0]}")
    return paths


def main():
    a = parse_args()
    try:
        if not a.input.is_file():
            raise FileNotFoundError(f"Input not found: {a.input}")
        if a.batch_size < 1 or a.frames_per_video < 1:
            raise ValueError("batch size and frames-per-video must be >= 1")

        device = choose_device(a.device)
        rows = load_rows(a.input, a.limit)
        done = existing_ids(a.output)
        pending = [r for r in rows if r["videoid"] not in done]
        print(f"Input rows: {len(rows):,} | already scored: {len(done):,} | pending: {len(pending):,}")
        print(f"Device: {device}")
        if device == "cuda":
            print(f"GPU: {torch.cuda.get_device_name(0)}")

        processor = AutoProcessor.from_pretrained(a.model)
        model = AutoModel.from_pretrained(a.model).to(device).eval()
        for p in model.parameters(): p.requires_grad_(False)

        a.output.parent.mkdir(parents=True, exist_ok=True)
        exists = a.output.is_file() and a.output.stat().st_size > 0
        fields = ["videoid", "alignment", "frame_0_cos", "frame_1_cos", "frame_2_cos", "frame_3_cos", "model"]
        started = time.time(); newly = 0

        with a.output.open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            if not exists: w.writeheader()
            for start in range(0, len(pending), a.batch_size):
                batch = pending[start:start+a.batch_size]
                images, captions = [], []
                for row in batch:
                    ps = frame_paths(row, a.frames_per_video)
                    images.extend([Image.open(p).convert("RGB") for p in ps])
                    captions.append(row["name"])

                image_inputs = processor(images=images, return_tensors="pt")
                text_inputs = processor(text=captions, padding="max_length", truncation=True, return_tensors="pt")
                image_inputs = {k: v.to(device) for k, v in image_inputs.items()}
                text_inputs = {k: v.to(device) for k, v in text_inputs.items()}

                amp = device == "cuda"
                with torch.inference_mode(), torch.autocast(device_type=device, dtype=torch.float16, enabled=amp):
                    image_feat = model.get_image_features(**image_inputs)
                    text_feat = model.get_text_features(**text_inputs)
                image_feat = F.normalize(image_feat.float(), dim=-1).view(len(batch), a.frames_per_video, -1)
                text_feat = F.normalize(text_feat.float(), dim=-1)
                sims = (image_feat * text_feat[:, None, :]).sum(dim=-1).cpu()

                for row, values in zip(batch, sims):
                    vals = values.tolist()
                    out = {"videoid": row["videoid"], "alignment": sum(vals)/len(vals), "model": a.model}
                    for i in range(4): out[f"frame_{i}_cos"] = vals[i] if i < len(vals) else ""
                    w.writerow(out)
                f.flush(); newly += len(batch)
                print(f"Scored {newly:,}/{len(pending):,} new pairs", flush=True)

        total_done = len(existing_ids(a.output))
        a.summary.parent.mkdir(parents=True, exist_ok=True)
        summary = {
            "created_at_utc": datetime.now(timezone.utc).isoformat(), "input": str(a.input),
            "output": str(a.output), "model": a.model, "device": device,
            "frames_per_video": a.frames_per_video, "batch_size_videos": a.batch_size,
            "rows_in_input": len(rows), "newly_scored": newly, "total_scored": total_done,
            "elapsed_seconds": time.time()-started,
            "alignment_definition": "mean cosine similarity of caption embedding with four frame embeddings",
        }
        a.summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Total scored: {total_done:,}/{len(rows):,}")
        print(f"Output: {a.output}")
        return 0 if total_done >= len(rows) else 2
    except Exception as e:
        print(f"ERROR: {type(e).__name__}: {e}", file=sys.stderr); return 1

if __name__ == "__main__":
    raise SystemExit(main())
