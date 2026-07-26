#!/usr/bin/env python3
"""Single-prompt inference CLI."""

from __future__ import annotations

import argparse
import json
import sys

from inference.firewall import PromptFirewall
from utils.logging import setup_logging


def main() -> None:
    parser = argparse.ArgumentParser(description="Phoenix Guard — single prompt inference")
    parser.add_argument("prompt", type=str, help="Prompt text to classify")
    parser.add_argument(
        "--binary-checkpoint",
        type=str,
        required=True,
        help="Path to binary classifier checkpoint",
    )
    parser.add_argument(
        "--risk-checkpoint",
        type=str,
        default=None,
        help="Path to risk classifier checkpoint",
    )
    parser.add_argument(
        "--binary-stage2-checkpoint",
        type=str,
        default=None,
        help="Path to Stage 2 binary classifier checkpoint",
    )
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--stage1-threshold", type=float, default=0.3)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--fp16", action="store_true", default=True)
    parser.add_argument("--output", type=str, default=None, help="Save JSON to file")
    args = parser.parse_args()

    setup_logging()
    firewall = PromptFirewall(
        binary_checkpoint=args.binary_checkpoint,
        binary_stage2_checkpoint=args.binary_stage2_checkpoint,
        risk_checkpoint=args.risk_checkpoint,
        binary_threshold=args.threshold,
        binary_stage1_threshold=args.stage1_threshold,
        device=args.device,
        use_fp16=args.fp16,
    )

    result = firewall.classify(args.prompt)
    output = json.dumps(result, indent=2)

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(output)
    else:
        print(output)


if __name__ == "__main__":
    main()
