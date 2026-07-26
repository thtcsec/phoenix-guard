#!/usr/bin/env python3
"""Tạo tập train hard-focus: safety + toxic + sample wildchat/beaver (không đụng HSU test)."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/processed/train.jsonl")
    parser.add_argument("--output", default="data/processed/train_hard.jsonl")
    parser.add_argument("--val-out", default="data/processed/validation_hard.jsonl")
    parser.add_argument("--max-wildchat", type=int, default=12000)
    parser.add_argument("--max-beaver", type=int, default=12000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    buckets: dict[str, list] = {
        "safety_benchmark": [],
        "toxicchat": [],
        "wildchat": [],
        "beavertails": [],
        "other": [],
    }
    bad = 0
    with Path(args.input).open(encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                bad += 1
                continue
            src = str(row.get("source", "other"))
            buckets.get(src, buckets["other"]).append(row)

    if bad:
        print(f"skipped_bad_json_lines={bad}")

    selected: list = []
    selected.extend(buckets["safety_benchmark"])
    selected.extend(buckets["toxicchat"])
    selected.extend(
        rng.sample(buckets["wildchat"], min(args.max_wildchat, len(buckets["wildchat"])))
        if buckets["wildchat"]
        else []
    )
    selected.extend(
        rng.sample(buckets["beavertails"], min(args.max_beaver, len(buckets["beavertails"])))
        if buckets["beavertails"]
        else []
    )
    selected.extend(buckets["other"])
    rng.shuffle(selected)

    # 5% holdout for fast val
    n_val = max(500, int(0.05 * len(selected)))
    val = selected[:n_val]
    train = selected[n_val:]

    for path, rows in ((args.output, train), (args.val_out, val)):
        p = Path(path)
        with p.open("w", encoding="utf-8") as out:
            for row in rows:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
        safe = sum(1 for r in rows if int(r["binary_label"]) == 0)
        print(f"{p}: {len(rows)} (safe={safe}, unsafe={len(rows) - safe})")

    for name, rows in buckets.items():
        print(f"bucket[{name}]={len(rows)}")


if __name__ == "__main__":
    main()
