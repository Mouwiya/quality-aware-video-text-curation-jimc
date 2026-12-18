#!/usr/bin/env python3
"""Evaluate X-CLIP text-to-video and video-to-text retrieval on a fixed split."""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from transformers import XCLIPModel, XCLIPProcessor


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate retrieval with X-CLIP.")
    p.add_argument("--input", type=Path, default=Path("data/splits/internal_eval_1k.csv"))
    p.add_argument("--model", default="microsoft/xclip-base-patch32", help="HF model id or local checkpoint")
    p.add_argument("--run-name", required=True)
    p.add_argument("--output-dir", type=Path, default=Path("results/evaluation"))
    p.add_argument("--num-frames", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument("--limit", type=int, default=0)
    return p.parse_args()


def choose_device(x):
    if x == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if x == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    return x


def sample_video(path: str, n: int) -> List[np.ndarray]:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {path}")
    try:
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if count <= 0:
            raise RuntimeError(f"invalid frame count: {path}")
        idxs = np.linspace(0, max(0, count - 1), n).round().astype(int)
        frames = []
        for idx in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if not ok or frame is None:
                raise RuntimeError(f"decode failed: {path}")
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        return frames
    finally:
        cap.release()


def load_rows(path: Path, limit: int):
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        r = csv.DictReader(f)
        rows = list(r)
        fields = set(r.fieldnames or [])
    required = {"videoid", "name", "local_video_path"}
    missing = required - fields
    if missing:
        raise ValueError("input missing: " + ", ".join(sorted(missing)))
    return rows[:limit] if limit else rows


def preprocess_batch(processor: XCLIPProcessor, texts: List[str], videos: List[List[np.ndarray]]) -> Dict[str, torch.Tensor]:
    text_inputs = processor.tokenizer(
        texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
    )
    video_inputs = processor.image_processor(
        videos,
        return_tensors="pt",
    )
    return {**text_inputs, **video_inputs}


def metrics(sim: torch.Tensor) -> Dict[str, float]:
    # sim[q, target], ground truth is diagonal.
    n = sim.shape[0]
    order = torch.argsort(sim, dim=1, descending=True)
    gt = torch.arange(n, device=sim.device)[:, None]
    ranks = (order == gt).nonzero(as_tuple=False)[:, 1] + 1
    ranks_f = ranks.float()
    return {
        "R@1": float((ranks <= 1).float().mean() * 100),
        "R@5": float((ranks <= 5).float().mean() * 100),
        "R@10": float((ranks <= 10).float().mean() * 100),
        "MedianRank": float(ranks_f.median()),
        "MeanRank": float(ranks_f.mean()),
    }


def main():
    a = parse_args()
    try:
        if not a.input.is_file():
            raise FileNotFoundError(a.input)
        rows = load_rows(a.input, a.limit)
        if not rows:
            raise ValueError("empty evaluation set")
        device = choose_device(a.device)
        print(f"Rows: {len(rows):,} | device: {device}")
        if device == "cuda":
            print(f"GPU: {torch.cuda.get_device_name(0)}")

        processor = XCLIPProcessor.from_pretrained(a.model)
        model = XCLIPModel.from_pretrained(a.model).to(device).eval()
        for p in model.parameters():
            p.requires_grad_(False)

        all_video, all_text = [], []
        started = time.time()
        for start in range(0, len(rows), a.batch_size):
            batch = rows[start:start + a.batch_size]
            videos = [sample_video(r["local_video_path"], a.num_frames) for r in batch]
            texts = [r["name"] for r in batch]
            inputs = preprocess_batch(processor, texts, videos)
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.inference_mode(), torch.autocast(
                device_type=device,
                dtype=torch.float16,
                enabled=(device == "cuda"),
            ):
                v = model.get_video_features(pixel_values=inputs["pixel_values"])
                t = model.get_text_features(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs.get("attention_mask"),
                )
            all_video.append(F.normalize(v.float(), dim=-1).cpu())
            all_text.append(F.normalize(t.float(), dim=-1).cpu())
            done = min(start + len(batch), len(rows))
            if done % 100 == 0 or done == len(rows):
                print(f"Embedded {done:,}/{len(rows):,}", flush=True)

        video = torch.cat(all_video, dim=0)
        text = torch.cat(all_text, dim=0)
        sim_t2v = text @ video.T
        sim_v2t = video @ text.T
        t2v = metrics(sim_t2v)
        v2t = metrics(sim_v2t)

        out = {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "run_name": a.run_name,
            "model": a.model,
            "input": str(a.input),
            "pairs": len(rows),
            "num_frames": a.num_frames,
            "batch_size": a.batch_size,
            "device": device,
            "text_to_video": t2v,
            "video_to_text": v2t,
            "elapsed_seconds": time.time() - started,
        }
        a.output_dir.mkdir(parents=True, exist_ok=True)
        out_path = a.output_dir / f"{a.run_name}.json"
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print("Text-to-video:", json.dumps(t2v))
        print("Video-to-text:", json.dumps(v2t))
        print(f"Output: {out_path}")
        return 0
    except Exception as e:
        print(f"ERROR: {type(e).__name__}: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
