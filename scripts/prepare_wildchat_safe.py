#!/usr/bin/env python3
"""Tải nhanh WildChat slice (all_safe) từ cache HF → data/processed_wildchat_safe."""

from __future__ import annotations

import json
from pathlib import Path

from datasets import load_dataset

from data.loaders import _extract_text, _split_samples
from utils.types import DatasetSample


def main() -> None:
    n = 20000
    print(f"Loading allenai/WildChat-1M train[:{n}] (prefer cache)...", flush=True)
    ds = load_dataset("allenai/WildChat-1M", split=f"train[:{n}]")
    samples: list[DatasetSample] = []
    for i, row in enumerate(ds):
        text = _extract_text(row, "conversation")
        if not text.strip():
            continue
        samples.append(
            DatasetSample(
                text=text,
                binary_label=0,  # HSU wildchat-1m = 100% safe
                risk_label=None,
                risk_category=None,
                language="multi",
                source="wildchat",
            )
        )
        if (i + 1) % 2000 == 0:
            print(f"  parsed {i + 1}/{n}", flush=True)

    splits = _split_samples(samples, val_ratio=0.05, test_ratio=0.05, seed=42)
    out = Path("data/processed_wildchat_safe")
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        path = out / f"{name}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for s in rows:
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
        print(f"{name}: {len(rows)}")
    print("DONE", out)


if __name__ == "__main__":
    main()
