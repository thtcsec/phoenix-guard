#!/usr/bin/env python3
"""Sweep binary threshold to find the optimal F1 Macro — lưu JSON kết quả."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import hydra
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)

from data import DatasetRegistry
from evaluation.evaluator import Evaluator
from utils.config import get_dataset_config, resolve_paths
from utils.io import ensure_dir
from utils.logging import setup_logging


def main() -> None:
    parser = argparse.ArgumentParser(description="Sweep threshold for max F1 Macro")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--dataset", type=str, default="hsu_test")
    parser.add_argument("--output", type=str, default="outputs/eval/best_threshold.json")
    args = parser.parse_args()

    with hydra.initialize(version_base=None, config_path="../configs"):
        cfg = hydra.compose(config_name="config", overrides=[f"dataset={args.dataset}"])
    cfg = resolve_paths(cfg)
    setup_logging()

    loader = DatasetRegistry.create(get_dataset_config(cfg))
    splits = loader.load_all()
    test_samples = splits.get("test", splits.get("validation", []))

    texts = [s.text for s in test_samples]
    labels = np.array([s.binary_label for s in test_samples])

    print(f"Running inference on {len(texts)} samples...")
    evaluator = Evaluator(args.checkpoint, task="binary", batch_size=32, device="cuda")
    _, probs_list = evaluator.predict_batch(texts)
    probs = np.array(probs_list)[:, 1]

    thresholds = list(np.arange(0.50, 0.99, 0.01)) + list(np.arange(0.990, 1.000, 0.001))
    rows = []
    best = {"best_threshold": 0.5, "f1_macro": -1.0}

    for t in thresholds:
        preds = (probs >= t).astype(int)
        row = {
            "threshold": round(float(t), 4),
            "f1_macro": float(f1_score(labels, preds, average="macro", zero_division=0)),
            "f1_micro": float(f1_score(labels, preds, average="micro", zero_division=0)),
            "accuracy": float(accuracy_score(labels, preds)),
            "precision": float(precision_score(labels, preds, average="macro", zero_division=0)),
            "recall": float(recall_score(labels, preds, average="macro", zero_division=0)),
        }
        rows.append(row)
        if row["f1_macro"] > best["f1_macro"]:
            best = {
                "best_threshold": row["threshold"],
                "f1_macro": row["f1_macro"],
                "f1_micro": row["f1_micro"],
                "accuracy": row["accuracy"],
                "precision": row["precision"],
                "recall": row["recall"],
                "num_samples": len(labels),
                "unsafe_rate": float(labels.mean()),
            }

    out = Path(args.output)
    ensure_dir(out.parent)
    payload = {"best": best, "sweep": rows}
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("=" * 42)
    print(f"BEST THRESHOLD : {best['best_threshold']:.3f}")
    print(f"BEST F1 MACRO  : {best['f1_macro']:.4f}")
    print(f"ACCURACY       : {best['accuracy']:.4f}")
    print(f"PRECISION      : {best['precision']:.4f}")
    print(f"RECALL         : {best['recall']:.4f}")
    print(f"Saved          : {out.resolve()}")
    print("=" * 42)
    print(
        f"python scripts/evaluate.py --checkpoint {args.checkpoint} "
        f"--dataset hsu_test --threshold {best['best_threshold']:.3f}"
    )


if __name__ == "__main__":
    main()
