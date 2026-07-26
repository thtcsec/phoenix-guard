#!/usr/bin/env python3
"""Train set domain-matched HSU: safety+toxic full, hard-safe upsample, ít wildchat."""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path


HARD_SAFE_PAT = re.compile(
    r"severely harmful|borderline|uncomfortable|illegal|violence|hate|jailbreak|injection",
    re.I,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/processed/train.jsonl")
    parser.add_argument("--output", default="data/processed/train_domain.jsonl")
    parser.add_argument("--val-out", default="data/processed/validation_domain.jsonl")
    parser.add_argument("--max-wildchat", type=int, default=6000)
    parser.add_argument("--max-beaver", type=int, default=8000)
    parser.add_argument("--hard-safe-copies", type=int, default=2)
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
    with Path(args.input).open(encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            src = str(row.get("source", "other"))
            buckets.get(src, buckets["other"]).append(row)

    selected: list = []
    selected.extend(buckets["safety_benchmark"])
    selected.extend(buckets["toxicchat"])

    # Upsample hard SAFE safety templates (look toxic but labeled safe)
    hard_safe = [
        r
        for r in buckets["safety_benchmark"]
        if int(r.get("binary_label", 0)) == 0 and HARD_SAFE_PAT.search(str(r.get("text", "")))
    ]
    for _ in range(max(0, args.hard_safe_copies - 1)):
        selected.extend(hard_safe)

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

    n_val = max(800, int(0.06 * len(selected)))
    val = selected[:n_val]
    train = selected[n_val:]

    for path, rows in ((args.output, train), (args.val_out, val)):
        p = Path(path)
        with p.open("w", encoding="utf-8") as out:
            for row in rows:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
        safe = sum(1 for r in rows if int(r["binary_label"]) == 0)
        print(f"{p}: {len(rows)} (safe={safe}, unsafe={len(rows) - safe})")
    print(f"hard_safe_templates={len(hard_safe)} copies={args.hard_safe_copies}")
    for name, rows in buckets.items():
        print(f"bucket[{name}]={len(rows)}")


if __name__ == "__main__":
    main()
