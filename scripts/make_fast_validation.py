#!/usr/bin/env python3
"""Tạo validation subset nhanh (stratified) để train model lớn kịp hạn."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/processed/validation.jsonl")
    parser.add_argument("--output", default="data/processed/validation_fast.jsonl")
    parser.add_argument("--n", type=int, default=6000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows = [json.loads(line) for line in Path(args.input).read_text(encoding="utf-8").splitlines() if line.strip()]
    rng = random.Random(args.seed)
    by_label: dict[int, list] = {0: [], 1: []}
    for row in rows:
        by_label[int(row["binary_label"])].append(row)

    n0 = min(len(by_label[0]), args.n // 2)
    n1 = min(len(by_label[1]), args.n - n0)
    sampled = rng.sample(by_label[0], n0) + rng.sample(by_label[1], n1)
    rng.shuffle(sampled)

    out = Path(args.output)
    with out.open("w", encoding="utf-8") as f:
        for row in sampled:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Wrote {len(sampled)} → {out} (safe={n0}, unsafe={n1})")


if __name__ == "__main__":
    main()
