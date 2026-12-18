#!/usr/bin/env python3
"""X-CLIP training from losslessly cached frames, preserving baseline settings.

Epoch checkpoints contain the full optimiser/scaler and random states.
Resume is at EPOCH boundaries only. Always use a new run name for test runs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import XCLIPModel, XCLIPProcessor

from cache_video_frames import load_cached
from train_xclip import (
    ManifestDataset, choose_device, git_commit, preprocess_batch, set_seed,
)


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def save_state(path, epoch, model, optimiser, scaler, loader_gen, global_step, manifest_sha, args):
    state = {
        "epoch": epoch, "global_step": global_step,
        "optimizer": optimiser.state_dict(),
        "scaler": scaler.state_dict(),
        "loader_generator": loader_gen.get_state(),
        "python_rng": random.getstate(),
        "numpy_rng": np.random.get_state(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "manifest_sha256": manifest_sha,
        "configuration": {k: getattr(args, k) for k in
            ("seed", "model", "num_frames", "batch_size", "learning_rate", "weight_decay")},
    }
    tmp = path.with_name(path.name + ".tmp")
    try:
        torch.save(state, tmp)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--run-name", required=True)
    p.add_argument("--cache-root", type=Path, default=Path("data/frame_cache_8"))
    p.add_argument("--output-root", type=Path, default=Path("results/checkpoints"))
    p.add_argument("--model", default="microsoft/xclip-base-patch32")
    p.add_argument("--num-frames", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--learning-rate", type=float, default=1e-5)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--save-every-epoch", action="store_true")
    p.add_argument("--resume", action="store_true", help="resume from last completed epoch in same run")
    args = p.parse_args()
    if args.batch_size < 1 or args.epochs < 1 or args.num_frames < 1 or args.limit < 0:
        p.error("invalid training parameters")
    if not args.input.is_file():
        p.error("manifest does not exist")
    dataset = ManifestDataset(args.input, args.limit)
    if not len(dataset):
        p.error("empty manifest")
    manifest_sha = sha256_file(args.input)
    run_dir = args.output_root / args.run_name
    state_path = run_dir / "training_state.pt"
    if args.resume:
        if not state_path.is_file():
            p.error("no training_state.pt exists; cannot resume")
    elif run_dir.exists():
        p.error(f"run directory already exists; choose another name: {run_dir}")

    print(f"Preflight cache: {len(dataset)} videos", flush=True)
    for index, row in enumerate(dataset.rows, 1):
        # Fail before allocating GPU or creating run folder if any cache is missing.
        load_cached(args.cache_root, row, args.num_frames)
        if index % 1000 == 0:
            print(f"Cache checked {index}/{len(dataset)}", flush=True)

    set_seed(args.seed)
    device = choose_device(args.device)
    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        num_workers=0, collate_fn=lambda rows: rows, generator=generator)
    processor = XCLIPProcessor.from_pretrained(args.model)
    model = XCLIPModel.from_pretrained(args.model).to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))
    run_dir.mkdir(parents=True, exist_ok=True)
    start_epoch, global_step = 1, 0
    if args.resume:
        # Only load a training_state.pt created locally by this trusted script.
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        expected = {k: getattr(args, k) for k in
                    ("seed", "model", "num_frames", "batch_size", "learning_rate", "weight_decay")}
        if state["manifest_sha256"] != manifest_sha or state["configuration"] != expected:
            raise RuntimeError("resume arguments or manifest do not match checkpoint")
        ep_dir = run_dir / f"epoch_{state['epoch']}"
        if not (ep_dir / "model.safetensors").is_file():
            raise RuntimeError("resume model snapshot missing")
        model = XCLIPModel.from_pretrained(ep_dir).to(device)
        optimiser = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
        optimiser.load_state_dict(state["optimizer"])
        # Explicitly move optimiser tensors for cross-device checkpoint compatibility.
        for entry in optimiser.state.values():
            for k, v in entry.items():
                if isinstance(v, torch.Tensor):
                    entry[k] = v.to(device)
        scaler.load_state_dict(state["scaler"])
        generator.set_state(state["loader_generator"])
        random.setstate(state["python_rng"])
        np.random.set_state(state["numpy_rng"])
        torch.set_rng_state(state["torch_rng"])
        if device == "cuda" and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        start_epoch = int(state["epoch"]) + 1
        global_step = int(state["global_step"])
    print(f"Run {args.run_name}: start_epoch={start_epoch}, rows={len(dataset)}, device={device}", flush=True)
    started = time.time()
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        total, examples = 0.0, 0
        for step, rows in enumerate(loader, 1):
            videos = [load_cached(args.cache_root, row, args.num_frames) for row in rows]
            inputs = preprocess_batch(processor, [r["name"] for r in rows], videos)
            inputs = {k: v.to(device, non_blocking=True) for k, v in inputs.items()}
            optimiser.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=(device == "cuda")):
                loss = model(**inputs, return_loss=True).loss
            scaler.scale(loss).backward()
            scaler.step(optimiser)
            scaler.update()
            batch_size = len(rows)
            total += loss.detach().float().item() * batch_size
            examples += batch_size
            global_step += 1
            if step % 25 == 0 or step == len(loader):
                print(f"Epoch {epoch}/{args.epochs} step {step}/{len(loader)} loss {loss.item():.4f}", flush=True)
        avg_loss = total / max(examples, 1)
        ep_dir = run_dir / f"epoch_{epoch}"
        ep_dir.mkdir(exist_ok=True)
        model.save_pretrained(ep_dir)
        processor.save_pretrained(ep_dir)
        save_state(state_path, epoch, model, optimiser, scaler, generator, global_step, manifest_sha, args)
        with (run_dir / "train_log.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({"epoch": epoch, "avg_loss": avg_loss,
                "global_step": global_step, "examples": examples,
                "utc": datetime.now(timezone.utc).isoformat()}) + "\n")
        print(f"Epoch {epoch} avg_loss={avg_loss:.6f}, checkpoint complete", flush=True)
        if not args.save_every_epoch and epoch > 1:
            old = run_dir / f"epoch_{epoch-1}"
            # Retain all snapshots until an explicit separate retention decision.
    if start_epoch <= args.epochs:
        final_dir = run_dir / "final"
        final_dir.mkdir(exist_ok=True)
        model.save_pretrained(final_dir)
        processor.save_pretrained(final_dir)
    else:
        final_dir = run_dir / "final"
        if not final_dir.exists():
            model.save_pretrained(final_dir)
            processor.save_pretrained(final_dir)
    summary = {"run_name": args.run_name, "git_commit": git_commit(),
        "manifest_sha256": manifest_sha, "seed": args.seed,
        "rows": len(dataset), "batch_size": args.batch_size, "num_frames": args.num_frames,
        "epochs": args.epochs, "model": args.model,
        "learning_rate": args.learning_rate, "weight_decay": args.weight_decay,
        "device": device, "torch_version": torch.__version__,
        "elapsed_seconds_this_invocation": time.time() - started, "final_checkpoint": str(final_dir)}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Final checkpoint: {final_dir}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrupted. Only completed-epoch snapshots are resumable.", file=sys.stderr)
        raise SystemExit(130)
