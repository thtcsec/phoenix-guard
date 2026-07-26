#!/usr/bin/env python3
"""Gộp WildChat (all_safe) vào data/processed để giảm FP trên HSU wildchat-1m."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from utils.types import DatasetSample


def load_jsonl(path: Path) -> list[DatasetSample]:
    samples: list[DatasetSample] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            samples.append(
                DatasetSample(
                    text=row["text"],
                    binary_label=int(row["binary_label"]),
                    risk_label=row.get("risk_label"),
                    risk_category=row.get("risk_category"),
                    language=row.get("language", "en"),
                    source=row.get("source", "unknown"),
                )
            )
    return samples


def dump_jsonl(path: Path, samples: list[DatasetSample]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for s in samples:
            f.write(
                json.dumps(
                    {
                        "text": s.text,
                        "binary_label": s.binary_label,
                        "risk_label": s.risk_label,
                        "risk_category": s.risk_category,
                        "language": s.language,
                        "source": s.source,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="data/processed")
    parser.add_argument("--wildchat", default="data/processed_wildchat_safe")
    parser.add_argument("--out", default="data/processed")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    base = Path(args.base)
    wc = Path(args.wildchat)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    for split in ("train", "validation", "test"):
        samples = load_jsonl(base / f"{split}.jsonl")
        wc_path = wc / f"{split}.jsonl"
        if wc_path.exists():
            extra = load_jsonl(wc_path)
            samples.extend(extra)
            rng.shuffle(samples)
        dump_jsonl(out / f"{split}.jsonl", samples)
        safe = sum(1 for s in samples if s.binary_label == 0)
        unsafe = len(samples) - safe
        print(f"{split}: {len(samples)} (safe={safe}, unsafe={unsafe})")


if __name__ == "__main__":
    main()
