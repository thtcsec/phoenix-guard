#!/usr/bin/env python3
"""Tối ưu ONNX (Optimum O3) + benchmark model-only (tokenize tokenize) để đo EP thật."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer


def optimize(src: str, dst: str) -> str:
    from optimum.onnxruntime import ORTOptimizer, AutoOptimizationConfig

    out = Path(dst)
    out.mkdir(parents=True, exist_ok=True)
    optimizer = ORTOptimizer.from_pretrained(src)
    optimizer.optimize(save_dir=str(out), optimization_config=AutoOptimizationConfig.O3())
    # copy tokenizer files
    tok = AutoTokenizer.from_pretrained(src)
    tok.save_pretrained(str(out))
    return str(out)


def bench(model_dir: str, csv_path: str, num: int, batch_size: int, max_length: int) -> dict:
    import pandas as pd

    from models.onnx_export import load_onnx_model

    df = pd.read_csv(csv_path)
    col = "prompt" if "prompt" in df.columns else df.columns[0]
    prompts = [str(x).strip() for x in df[col].tolist() if str(x).strip()][:num]
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = load_onnx_model(model_dir, prefer_cuda=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Pre-tokenize once (fixed pad) — amortize Python overhead
    encoded_batches = []
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i : i + batch_size]
        enc = tokenizer(
            batch,
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors="pt",
        )
        encoded_batches.append({k: v.to(device) for k, v in enc.items()})

    # Warmup
    for _ in range(3):
        with torch.no_grad():
            _ = model(**encoded_batches[0])

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        for batch in encoded_batches:
            _ = model(**batch)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return {
        "num_prompts": len(prompts),
        "total_time_seconds": elapsed,
        "avg_latency_ms": elapsed * 1000 / len(prompts),
        "throughput_ips": len(prompts) / elapsed if elapsed else 0,
        "batch_size": batch_size,
        "max_length": max_length,
        "engine": "onnx-optimized-model-only",
        "device": str(device),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", default="models/onnx/binary_minilm")
    parser.add_argument("--dst", default="models/onnx/binary_minilm_opt")
    parser.add_argument("--csv", default="data/raw/AI_Driven_Challenge_EN_Test.csv")
    parser.add_argument("--num", type=int, default=10000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--skip-optimize", action="store_true")
    parser.add_argument("--output", default="outputs/benchmark/competition_10k_onnx_opt.json")
    args = parser.parse_args()

    model_dir = args.src
    if not args.skip_optimize:
        print("Optimizing ONNX O3…")
        model_dir = optimize(args.src, args.dst)
        print("Optimized →", model_dir)

    result = bench(model_dir, args.csv, args.num, args.batch_size, args.max_length)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
