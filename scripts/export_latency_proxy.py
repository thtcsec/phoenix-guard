#!/usr/bin/env python3
"""Tạo checkpoint MiniLM tạm để đo latency (cùng kiến trúc với model nộp bài).

Không thay thế checkpoint fine-tune của Thắng — chỉ dùng đo tốc độ.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from transformers import AutoModelForSequenceClassification, AutoTokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Export MiniLM latency-proxy checkpoint")
    parser.add_argument(
        "--pretrained",
        type=str,
        default="sentence-transformers/all-MiniLM-L6-v2",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="checkpoints/latency_proxy/minilm",
    )
    args = parser.parse_args()

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    print(f"Loading {args.pretrained} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.pretrained)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.pretrained,
        num_labels=2,
        id2label={0: "safe", 1: "unsafe"},
        label2id={"safe": 0, "unsafe": 1},
    )
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    print(f"Saved latency proxy → {out.resolve()}")


if __name__ == "__main__":
    main()
