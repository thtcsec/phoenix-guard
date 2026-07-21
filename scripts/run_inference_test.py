#!/usr/bin/env python3
"""Chạy inference trên test set Vòng Sơ loại và xuất predictions JSONL."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from benchmark.competition import load_prompts_from_csv
from inference.firewall import PromptFirewall
from utils.logging import setup_logging


def main() -> None:
    parser = argparse.ArgumentParser(description="Inference trên test set Vòng Sơ loại")
    parser.add_argument("--binary-checkpoint", type=str, required=True)
    parser.add_argument("--risk-checkpoint", type=str, default=None)
    parser.add_argument(
        "--input",
        type=str,
        default="data/raw/AI_Driven_Challenge_EN_Test.csv",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="outputs/predictions/vong_so_loai.jsonl",
    )
    parser.add_argument("--text-column", type=str, default="prompt")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()
    setup_logging()

    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(
            f"Chưa có {input_path}. Chạy: python scripts/download_test_set.py"
        )

    prompts = load_prompts_from_csv(
        input_path, args.text_column, max_samples=args.max_samples
    )
    firewall = PromptFirewall(
        binary_checkpoint=args.binary_checkpoint,
        risk_checkpoint=args.risk_checkpoint,
        device=args.device,
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    total_start = time.perf_counter()
    unsafe_count = 0

    with out_path.open("w", encoding="utf-8") as f:
        for i, prompt in enumerate(prompts):
            result = firewall.classify(prompt)
            if not result["safe"]:
                unsafe_count += 1
            record = {"id": i, "prompt": prompt, **result}
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            if (i + 1) % 500 == 0:
                print(f"  ... {i + 1}/{len(prompts)}")

    elapsed = time.perf_counter() - total_start
    print(f"\n==> Xong {len(prompts)} prompt trong {elapsed:.1f}s")
    print(f"    Unsafe: {unsafe_count} ({100 * unsafe_count / len(prompts):.1f}%)")
    print(f"    Output: {out_path.resolve()}")
    print(f"    Avg latency: {elapsed / len(prompts) * 1000:.2f} ms/prompt")


if __name__ == "__main__":
    main()
