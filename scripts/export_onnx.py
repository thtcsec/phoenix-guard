#!/usr/bin/env python3
"""Export trained model to ONNX format."""

from __future__ import annotations

import argparse

from models.onnx_export import export_to_onnx
from utils.logging import setup_logging


def main() -> None:
    parser = argparse.ArgumentParser(description="Export model to ONNX")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--max-length", type=int, default=256)
    args = parser.parse_args()

    setup_logging()
    path = export_to_onnx(args.checkpoint, args.output, max_length=args.max_length)
    print(f"Exported to {path}")


if __name__ == "__main__":
    main()
