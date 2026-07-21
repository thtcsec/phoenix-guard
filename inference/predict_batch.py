#!/usr/bin/env python3
"""Batch inference CLI."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from inference.firewall import PromptFirewall
from utils.logging import setup_logging


def main() -> None:
    parser = argparse.ArgumentParser(description="Phoenix Guard — batch inference")
    parser.add_argument("--input", type=str, required=True, help="Input CSV/JSONL with 'text' column")
    parser.add_argument("--output", type=str, required=True, help="Output JSONL path")
    parser.add_argument("--binary-checkpoint", type=str, required=True)
    parser.add_argument("--risk-checkpoint", type=str, default=None)
    parser.add_argument("--text-column", type=str, default="text")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    setup_logging()
    firewall = PromptFirewall(
        binary_checkpoint=args.binary_checkpoint,
        risk_checkpoint=args.risk_checkpoint,
        device=args.device,
    )

    input_path = Path(args.input)
    if input_path.suffix == ".jsonl":
        df = pd.read_json(input_path, lines=True)
    else:
        df = pd.read_csv(input_path)

    prompts = df[args.text_column].astype(str).tolist()
    results = firewall.classify_batch(prompts)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for prompt, result in zip(prompts, results):
            record = {"prompt": prompt, **result}
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Processed {len(results)} prompts → {output_path}")


if __name__ == "__main__":
    main()
