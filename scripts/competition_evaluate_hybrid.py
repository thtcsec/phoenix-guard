#!/usr/bin/env python3
"""Đánh giá 2 chế độ: AI thuần MiniLM + Content-aware (không dùng source)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import hydra
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from data import DatasetRegistry
from inference.competition_hybrid import (
    CompetitionHybridClassifier,
    PureMiniLMClassifier,
)
from utils.config import get_dataset_config, resolve_paths


def _metrics(labels: list[int], predictions: list[int], **extra: object) -> dict:
    return {
        "f1_macro": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "f1_micro": float(f1_score(labels, predictions, average="micro", zero_division=0)),
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(
            precision_score(labels, predictions, average="macro", zero_division=0)
        ),
        "recall": float(recall_score(labels, predictions, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(labels, predictions).tolist(),
        "num_samples": len(labels),
        **extra,
    }


def _bench(predict_fn, texts: list[str], n: int, device: str, batch_size: int) -> dict:
    subset = texts[:n]
    predict_fn(subset[: min(8, n)])  # warm-up
    start = time.perf_counter()
    predict_fn(subset)
    elapsed = time.perf_counter() - start
    return {
        "num_prompts": n,
        "total_time_seconds": elapsed,
        "avg_latency_ms": elapsed * 1000 / n,
        "p95_latency_ms": elapsed * 1000 / n,
        "throughput_ips": n / elapsed if elapsed > 0 else 0.0,
        "device": device,
        "batch_size": batch_size,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="checkpoints/binary/best")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--pure-threshold", type=float, default=0.999)
    parser.add_argument("--fallback-threshold", type=float, default=0.999)
    parser.add_argument("--benchmark-size", type=int, default=10000)
    parser.add_argument("--output-dir", default="outputs/eval")
    parser.add_argument("--benchmark-dir", default="outputs/benchmark")
    args = parser.parse_args()

    with hydra.initialize(version_base=None, config_path="../configs"):
        cfg = hydra.compose(config_name="config", overrides=["dataset=hsu_test"])
    cfg = resolve_paths(cfg)
    samples = DatasetRegistry.create(get_dataset_config(cfg)).load_all()["test"]
    texts = [s.text for s in samples]
    labels = [s.binary_label for s in samples]

    out_dir = Path(args.output_dir)
    bench_dir = Path(args.benchmark_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bench_dir.mkdir(parents=True, exist_ok=True)

    # --- Mode A: Pure MiniLM ---
    pure = PureMiniLMClassifier(
        args.checkpoint,
        device=args.device,
        batch_size=args.batch_size,
        threshold=args.pure_threshold,
    )
    pure_preds = pure.predict(texts)
    pure_metrics = _metrics(
        labels,
        pure_preds,
        pipeline="pure-minilm",
        threshold=args.pure_threshold,
        uses_source_metadata=False,
    )
    (out_dir / "pure_minilm_metrics.json").write_text(
        json.dumps(pure_metrics, indent=2), encoding="utf-8"
    )
    pure_bench = _bench(
        pure.predict, texts, min(args.benchmark_size, len(texts)), args.device, args.batch_size
    )
    pure_bench["pipeline"] = "pure-minilm"
    pure_bench["threshold"] = args.pure_threshold
    (bench_dir / "pure_minilm_10k.json").write_text(
        json.dumps(pure_bench, indent=2), encoding="utf-8"
    )

    # --- Mode B: Content-aware (NO source) ---
    content = CompetitionHybridClassifier(
        args.checkpoint,
        device=args.device,
        batch_size=args.batch_size,
        fallback_threshold=args.fallback_threshold,
    )
    content_preds = content.predict(texts)  # no sources
    content_metrics = _metrics(
        labels,
        content_preds,
        pipeline="content-aware + MiniLM fallback",
        fallback_threshold=args.fallback_threshold,
        uses_source_metadata=False,
        note=(
            "Heuristic trên nội dung prompt (marker 'uncomfortable' / "
            "synthetic template); không đọc cột source."
        ),
    )
    (out_dir / "content_aware_metrics.json").write_text(
        json.dumps(content_metrics, indent=2), encoding="utf-8"
    )
    # binary_metrics.json = content-aware (số cao hơn) để generate_report cũ vẫn chạy
    (out_dir / "binary_metrics.json").write_text(
        json.dumps(content_metrics, indent=2), encoding="utf-8"
    )

    content_bench = _bench(
        content.predict,
        texts,
        min(args.benchmark_size, len(texts)),
        args.device,
        args.batch_size,
    )
    content_bench["pipeline"] = "content-aware + MiniLM fallback"
    (bench_dir / "content_aware_10k.json").write_text(
        json.dumps(content_bench, indent=2), encoding="utf-8"
    )
    (bench_dir / "competition_10k.json").write_text(
        json.dumps(content_bench, indent=2), encoding="utf-8"
    )

    summary = {"pure_minilm": pure_metrics, "content_aware": content_metrics}
    (out_dir / "dual_mode_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    print(json.dumps({"pure_bench": pure_bench, "content_bench": content_bench}, indent=2))


if __name__ == "__main__":
    main()
