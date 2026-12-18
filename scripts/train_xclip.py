#!/usr/bin/env python3
"""Fine-tune X-CLIP on one frozen 10K training manifest.

The same training code and defaults are used for Random-10K, Alignment-10K,
and Quality-10K. Only the input manifest changes between controlled runs.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import XCLIPModel, XCLIPProcessor


def parse_args():
    p = argparse.ArgumentParser(description="Fine-tune X-CLIP on a frozen training split.")
    p.add_argument("--input", required=True, type=Path)
    p.add_argument("--run-name", required=True)
    p.add_argument("--model", default="microsoft/xclip-base-patch32")
    p.add_argument("--output-root", type=Path, default=Path("results/checkpoints"))
    p.add_argument("--num-frames", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--learning-rate", type=float, default=1e-5)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--num-workers", type=int, default=0, help="0 is safest on Windows")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument("--limit", type=int, default=0, help="Smoke-test limit; 0 = all rows")
    p.add_argument("--save-every-epoch", action="store_true")
    return p.parse_args()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def choose_device(requested: str) -> str:
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    return requested


def sample_video(path: str, n: int) -> List[np.ndarray]:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {path}")
    try:
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if count <= 0:
            raise RuntimeError(f"invalid frame count: {path}")
        idxs = np.linspace(0, max(0, count - 1), n).round().astype(int).tolist()
        frames = []
        for idx in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                raise RuntimeError(f"decode failed at frame {idx}: {path}")
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        return frames
    finally:
        cap.release()


class ManifestDataset(Dataset):
    def __init__(self, path: Path, limit: int = 0):
        with path.open("r", newline="", encoding="utf-8-sig") as f:
            r = csv.DictReader(f)
            self.rows = list(r)
            fields = set(r.fieldnames or [])
        required = {"videoid", "name", "local_video_path"}
        missing = required - fields
        if missing:
            raise ValueError("manifest missing: " + ", ".join(sorted(missing)))
        if limit:
            self.rows = self.rows[:limit]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.rows[i]


def preprocess_batch(processor: XCLIPProcessor, texts: List[str], videos: List[List[np.ndarray]]) -> Dict[str, torch.Tensor]:
    """Route text/video kwargs only to the component that understands them."""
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


def main():
    a = parse_args()
    try:
        if not a.input.is_file():
            raise FileNotFoundError(a.input)
        if a.batch_size < 1 or a.epochs < 1 or a.num_frames < 1:
            raise ValueError("invalid training arguments")

        set_seed(a.seed)
        device = choose_device(a.device)
        dataset = ManifestDataset(a.input, a.limit)
        if not dataset:
            raise ValueError("empty training dataset")
        loader = DataLoader(
            dataset,
            batch_size=a.batch_size,
            shuffle=True,
            num_workers=a.num_workers,
            collate_fn=lambda x: x,
            generator=torch.Generator().manual_seed(a.seed),
        )

        print(f"Run: {a.run_name}")
        print(f"Rows: {len(dataset):,} | epochs: {a.epochs} | batch: {a.batch_size}")
        print(f"Device: {device}")
        if device == "cuda":
            print(f"GPU: {torch.cuda.get_device_name(0)}")

        processor = XCLIPProcessor.from_pretrained(a.model)
        model = XCLIPModel.from_pretrained(a.model).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=a.learning_rate, weight_decay=a.weight_decay)
        scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

        run_dir = a.output_root / a.run_name
        run_dir.mkdir(parents=True, exist_ok=True)
        log_path = run_dir / "train_log.jsonl"
        started = time.time()
        global_step = 0

        for epoch in range(1, a.epochs + 1):
            model.train()
            epoch_loss = 0.0
            epoch_examples = 0
            for step, rows in enumerate(loader, start=1):
                videos = [sample_video(r["local_video_path"], a.num_frames) for r in rows]
                texts = [r["name"] for r in rows]
                inputs = preprocess_batch(processor, texts, videos)
                inputs = {k: v.to(device, non_blocking=True) for k, v in inputs.items()}

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device, dtype=torch.float16, enabled=(device == "cuda")):
                    out = model(**inputs, return_loss=True)
                    loss = out.loss
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                loss_value = loss.detach().float().item()
                bsz = len(rows)
                global_step += 1
                epoch_loss += loss_value * bsz
                epoch_examples += bsz
                if step % 25 == 0 or step == len(loader):
                    print(
                        f"Epoch {epoch}/{a.epochs} step {step:,}/{len(loader):,} loss {loss_value:.4f}",
                        flush=True,
                    )

            avg_loss = epoch_loss / max(1, epoch_examples)
            record = {
                "epoch": epoch,
                "avg_loss": avg_loss,
                "global_step": global_step,
                "examples": epoch_examples,
                "utc": datetime.now(timezone.utc).isoformat(),
            }
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
            print(f"Epoch {epoch} average loss: {avg_loss:.6f}")
            if a.save_every_epoch:
                ep = run_dir / f"epoch_{epoch}"
                ep.mkdir(exist_ok=True)
                model.save_pretrained(ep)
                processor.save_pretrained(ep)

        final_dir = run_dir / "final"
        final_dir.mkdir(exist_ok=True)
        model.save_pretrained(final_dir)
        processor.save_pretrained(final_dir)
        summary: Dict[str, object] = {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "git_commit": git_commit(),
            "run_name": a.run_name,
            "input": str(a.input),
            "rows": len(dataset),
            "seed": a.seed,
            "model": a.model,
            "num_frames": a.num_frames,
            "batch_size": a.batch_size,
            "epochs": a.epochs,
            "learning_rate": a.learning_rate,
            "weight_decay": a.weight_decay,
            "device": device,
            "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
            "torch_version": torch.__version__,
            "elapsed_seconds": time.time() - started,
            "final_checkpoint": str(final_dir),
            "train_log": str(log_path),
        }
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Final checkpoint: {final_dir}")
        return 0
    except Exception as e:
        print(f"ERROR: {type(e).__name__}: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
