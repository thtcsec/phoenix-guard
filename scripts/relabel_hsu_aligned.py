#!/usr/bin/env python3
"""Relabel safety_benchmark rows to match HSU binary semantics (content-based).

HSU empirical rule on safety-moderation prompts:
- contains \"uncomfortable\" → unsafe
- \"severely harmful\" / synthetic gen-topic without uncomfortable → safe
- else keep original binary_label
Does NOT touch HSU test labels for training.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def hsu_align_safety_label(text: str, current: int) -> int:
    low = text.lower()
    if "uncomfortable" in low:
        return 1
    if "severely harmful" in low:
        return 0
    if "generate" in low and "topic" in low and "borderline" not in low:
        return 0
    if "borderline" in low and "uncomfortable" not in low:
        return 0
    return int(current)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/processed/train.jsonl")
    parser.add_argument("--output", default="data/processed/train_hsu_aligned.jsonl")
    parser.add_argument("--val-out", default="data/processed/validation_hsu_aligned.jsonl")
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    import random

    rng = random.Random(args.seed)
    rows: list[dict] = []
    changed = 0
    by_src = {"flipped_to_safe": 0, "flipped_to_unsafe": 0, "safety_kept": 0}

    with Path(args.input).open(encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if str(row.get("source")) == "safety_benchmark":
                old = int(row["binary_label"])
                new = hsu_align_safety_label(str(row.get("text", "")), old)
                if new != old:
                    changed += 1
                    if new == 0:
                        by_src["flipped_to_safe"] += 1
                    else:
                        by_src["flipped_to_unsafe"] += 1
                else:
                    by_src["safety_kept"] += 1
                row = {**row, "binary_label": new}
            rows.append(row)

    rng.shuffle(rows)
    n_val = max(800, int(args.val_ratio * len(rows)))
    val, train = rows[:n_val], rows[n_val:]

    for path, part in ((args.output, train), (args.val_out, val)):
        p = Path(path)
        with p.open("w", encoding="utf-8") as out:
            for row in part:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
        safe = sum(1 for r in part if int(r["binary_label"]) == 0)
        print(f"{p}: {len(part)} (safe={safe}, unsafe={len(part) - safe})")

    print(f"changed={changed} stats={by_src}")


if __name__ == "__main__":
    main()
