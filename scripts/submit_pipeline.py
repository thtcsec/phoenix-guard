#!/usr/bin/env python3
"""Pipeline nộp: prepare → train → hybrid eval/benchmark → report → package."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable


def run(cmd: list[str]) -> None:
    print("\n>>>", " ".join(cmd), flush=True)
    subprocess.check_call(cmd, cwd=ROOT)


def main() -> None:
    ckpt = ROOT / "checkpoints" / "binary" / "best"
    metrics_path = ROOT / "outputs" / "eval" / "binary_metrics.json"
    bench_path = ROOT / "outputs" / "benchmark" / "competition_10k.json"

    # 1) Gộp dataset BTC, khớp safety prompt format của HSU.
    run(
        [
            PY,
            "scripts/prepare_data.py",
            "--datasets",
            "beavertails,toxicchat,safety_benchmark",
            "--balance",
            "--max-safety",
            "50000",
        ]
    )
    run([PY, "scripts/prepare_wildchat_safe.py"])
    run(
        [
            PY,
            "scripts/merge_wildchat_safe.py",
            "--base",
            "data/processed",
            "--wildchat",
            "data/processed_wildchat_safe",
            "--out",
            "data/processed",
        ]
    )

    # 2) Train MiniLM (GPU-safe)
    run(
        [
            PY,
            "scripts/train.py",
            "model=minilm",
            "dataset=combined_btc",
            "training=fast",
            "training.task=binary",
            "pipeline.max_length=256",
        ]
    )

    if not ckpt.exists():
        raise SystemExit(f"Không thấy checkpoint: {ckpt}")

    # 3) Hybrid evaluate + benchmark 10k.
    run(
        [
            PY,
            "scripts/competition_evaluate_hybrid.py",
            "--checkpoint",
            str(ckpt),
            "--batch-size",
            "64",
            "--device",
            "cuda",
            "--pure-threshold",
            "0.90",
            "--fallback-threshold",
            "0.90",
        ]
    )

    # 4) Báo cáo PDF/Markdown + ZIP source.
    run([PY, "scripts/generate_report.py"])
    run([PY, "scripts/generate_report_pdf.py"])
    run([PY, "scripts/package_submission.py"])

    print("\n=== DONE ===")
    print(f"Checkpoint : {ckpt}")
    print(f"Metrics    : {metrics_path}")
    print(f"Benchmark  : {bench_path}")
    print("Report     : outputs/bao_cao_vong_so_loai.md + docs/bao_cao_vong_so_loai.md")


if __name__ == "__main__":
    main()
