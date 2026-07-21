#!/usr/bin/env python3
"""Benchmark CLI for Phoenix Guard inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from benchmark.runner import BenchmarkRunner
from inference.pipeline import InferencePipeline, PipelineConfig
from utils.logging import get_logger, setup_logging

logger = get_logger("benchmark.cli")


def main() -> None:
    parser = argparse.ArgumentParser(description="Phoenix Guard — inference benchmark")
    parser.add_argument("--binary-checkpoint", type=str, required=True)
    parser.add_argument("--risk-checkpoint", type=str, default=None)
    parser.add_argument("--batch-sizes", type=str, default="1,8,32")
    parser.add_argument("--num-samples", type=int, default=100)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--fp16", action="store_true", default=True)
    parser.add_argument("--torch-compile", action="store_true", default=False)
    parser.add_argument("--output", type=str, default="outputs/benchmark/results.json")
    args = parser.parse_args()

    setup_logging()

    config = PipelineConfig(
        binary_checkpoint=args.binary_checkpoint,
        risk_checkpoint=args.risk_checkpoint,
        device=args.device,
        use_fp16=args.fp16,
        use_torch_compile=args.torch_compile,
    )
    pipeline = InferencePipeline(config)
    runner = BenchmarkRunner(pipeline)

    batch_sizes = [int(x) for x in args.batch_sizes.split(",")]
    results = runner.run_all_batch_sizes(batch_sizes, args.num_samples)

    output = {
        "config": {
            "binary_checkpoint": args.binary_checkpoint,
            "risk_checkpoint": args.risk_checkpoint,
            "device": args.device,
            "fp16": args.fp16,
            "torch_compile": args.torch_compile,
        },
        "results": [r.to_dict() for r in results],
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    logger.info("Benchmark results saved to %s", out_path)

    from rich.console import Console
    from rich.table import Table

    console = Console()
    table = Table(title="Phoenix Guard Benchmark")
    table.add_column("Batch Size")
    table.add_column("Avg (ms)")
    table.add_column("P95 (ms)")
    table.add_column("Throughput (ips)")
    table.add_column("Memory (MB)")

    for r in results:
        table.add_row(
            str(r.batch_size),
            f"{r.avg_latency_ms:.2f}",
            f"{r.p95_latency_ms:.2f}",
            f"{r.throughput_ips:.1f}",
            f"{r.memory_mb:.1f}",
        )
    console.print(table)


if __name__ == "__main__":
    main()
