#!/usr/bin/env python3
"""Tạo báo cáo Vòng Sơ loại từ kết quả evaluate + benchmark."""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

from utils.io import load_json
from utils.logging import setup_logging


def fill_report(
    template_path: Path,
    eval_metrics: dict | None,
    benchmark: dict | None,
    output_path: Path,
) -> str:
    content = template_path.read_text(encoding="utf-8")

    if eval_metrics:
        content = content.replace("F1 Macro** | `____`", f"F1 Macro** | **{eval_metrics.get('f1_macro', 'N/A'):.4f}**")
        content = content.replace("Accuracy | `____`", f"Accuracy | {eval_metrics.get('accuracy', 0):.4f}")
        content = content.replace("Precision | `____`", f"Precision | {eval_metrics.get('precision', 0):.4f}")
        content = content.replace("Recall | `____`", f"Recall | {eval_metrics.get('recall', 0):.4f}")
        content = content.replace("F1 Micro | `____`", f"F1 Micro | {eval_metrics.get('f1_micro', 0):.4f}")

    if benchmark:
        content = content.replace("**Tổng thời gian** | `____` giây", f"**Tổng thời gian** | **{benchmark.get('total_time_seconds', 0):.2f}** giây")
        content = content.replace("**Latency trung bình** | `____` ms/prompt", f"**Latency trung bình** | **{benchmark.get('avg_latency_ms', 0):.2f}** ms/prompt")
        content = content.replace("**P95 latency** | `____` ms", f"**P95 latency** | **{benchmark.get('p95_latency_ms', 0):.2f}** ms")
        content = content.replace("**Throughput** | `____` prompt/giây", f"**Throughput** | **{benchmark.get('throughput_ips', 0):.1f}** prompt/giây")

    content = content.replace("27/07/2026", f"27/07/2026 (cập nhật {date.today().isoformat()})")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(content, encoding="utf-8")
    return str(output_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Điền số liệu vào báo cáo Vòng Sơ loại")
    parser.add_argument(
        "--eval-json",
        type=str,
        default="outputs/eval/binary_metrics.json",
    )
    parser.add_argument(
        "--benchmark-json",
        type=str,
        default="outputs/benchmark/competition_10k.json",
    )
    parser.add_argument(
        "--template",
        type=str,
        default="docs/bao_cao_vong_so_loai.md",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="outputs/bao_cao_vong_so_loai.md",
    )
    args = parser.parse_args()
    setup_logging()

    eval_metrics = None
    benchmark = None

    eval_path = Path(args.eval_json)
    if eval_path.exists():
        eval_metrics = load_json(eval_path)

    bench_path = Path(args.benchmark_json)
    if bench_path.exists():
        benchmark = load_json(bench_path)

    out = fill_report(
        Path(args.template),
        eval_metrics,
        benchmark,
        Path(args.output),
    )
    print(f"Báo cáo đã tạo: {out}")
    if not eval_metrics:
        print("  ⚠ Chưa có F1 — chờ Thắng chạy evaluate")
    if not benchmark:
        print("  ⚠ Chưa có benchmark — chạy competition_benchmark.py sau khi có checkpoint")


if __name__ == "__main__":
    main()
