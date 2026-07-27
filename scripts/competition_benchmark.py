#!/usr/bin/env python3
"""Benchmark latency 10.000 prompt — báo cáo Vòng Sơ loại HSU."""

from __future__ import annotations

import argparse
import platform
from pathlib import Path

from benchmark.competition import COMPETITION_NUM_PROMPTS, CompetitionBenchmarkRunner
from inference.pipeline import InferencePipeline, PipelineConfig
from utils.logging import get_logger, setup_logging

logger = get_logger("scripts.competition_benchmark")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark 10k prompt theo format cuộc thi HSU AI-Driven Challenge 2026"
    )
    parser.add_argument("--binary-checkpoint", type=str, required=True)
    parser.add_argument("--risk-checkpoint", type=str, default=None)
    parser.add_argument(
        "--input",
        type=str,
        default="data/raw/AI_Driven_Challenge_EN_Test.csv",
        help="CSV test set BTC",
    )
    parser.add_argument(
        "--num-prompts",
        type=int,
        default=COMPETITION_NUM_PROMPTS,
        help="Số prompt benchmark (BTC: 10.000)",
    )
    parser.add_argument("--text-column", type=str, default="prompt")
    parser.add_argument(
        "--binary-only",
        action="store_true",
        help="Chỉ chạy binary classifier (đo latency nhanh hơn)",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--fp16", action="store_true", default=True)
    parser.add_argument(
        "--use-onnx",
        action="store_true",
        help="Chạy inference bằng ONNX Runtime (CUDA EP nếu có)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="outputs/benchmark/competition_10k.json",
    )
    args = parser.parse_args()
    setup_logging()

    config = PipelineConfig(
        binary_checkpoint=args.binary_checkpoint,
        risk_checkpoint=args.risk_checkpoint,
        device=args.device,
        use_fp16=args.fp16,
        use_onnx=args.use_onnx,
        enable_risk_classifier=not args.binary_only and args.risk_checkpoint is not None,
    )
    pipeline = InferencePipeline(config)
    runner = CompetitionBenchmarkRunner(pipeline)

    result = runner.run_from_csv(
        args.input,
        num_prompts=args.num_prompts,
        text_column=args.text_column,
        binary_only=args.binary_only,
        batch_size=args.batch_size,
    )
    result.hardware_note = (
        f"{platform.processor()} | {platform.system()} | "
        f"device={result.device} | batch_size={result.batch_size} | "
        f"onnx={args.use_onnx}"
    )
    if args.use_onnx:
        result.note = (result.note + " | ONNX Runtime").strip(" |")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    runner.save(result, out)

    print("\n" + "=" * 50)
    print("  KẾT QUẢ BENCHMARK VÒNG SƠ LOẠI")
    print("=" * 50)
    print(f"  Số prompt      : {result.num_prompts:,}")
    print(f"  Batch size     : {result.batch_size}")
    print(f"  Tổng thời gian : {result.total_time_seconds:.2f} giây")
    print(f"  Latency TB     : {result.avg_latency_ms:.2f} ms/prompt")
    print(f"  P95 latency    : {result.p95_latency_ms:.2f} ms")
    print(f"  Throughput     : {result.throughput_ips:.1f} prompt/giây")
    print(f"  Memory peak    : {result.memory_mb:.1f} MB")
    print(f"  Device         : {result.device}")
    print(f"  Saved          : {out.resolve()}")
    print("=" * 50)


if __name__ == "__main__":
    main()
