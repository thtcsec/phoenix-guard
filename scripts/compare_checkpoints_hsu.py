#!/usr/bin/env python3
"""So sánh nhiều checkpoint trên HSU: sweep threshold + chọn F1 Macro tốt nhất (đo thật)."""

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


def sweep(probs: np.ndarray, labels: np.ndarray) -> dict:
    thresholds = list(np.arange(0.50, 0.99, 0.01)) + list(np.arange(0.990, 1.000, 0.001))
    best: dict = {"best_threshold": 0.5, "f1_macro": -1.0}
    rows = []
    for t in thresholds:
        preds = (probs >= t).astype(int)
        row = {
            "threshold": round(float(t), 4),
            "f1_macro": float(f1_score(labels, preds, average="macro", zero_division=0)),
            "accuracy": float(accuracy_score(labels, preds)),
            "precision": float(precision_score(labels, preds, average="macro", zero_division=0)),
            "recall": float(recall_score(labels, preds, average="macro", zero_division=0)),
        }
        rows.append(row)
        if row["f1_macro"] > best["f1_macro"]:
            best = {**row, "best_threshold": row["threshold"]}
    return {"best": best, "sweep": rows}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoints",
        nargs="+",
        required=True,
        help="Danh sách checkpoint dirs",
    )
    parser.add_argument("--names", nargs="+", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output", default="outputs/eval/model_compare.json")
    args = parser.parse_args()

    names = args.names or [Path(p).parent.name + "/" + Path(p).name for p in args.checkpoints]
    if len(names) != len(args.checkpoints):
        raise SystemExit("--names phải cùng số lượng --checkpoints")

    with hydra.initialize(version_base=None, config_path="../configs"):
        cfg = hydra.compose(config_name="config", overrides=["dataset=hsu_test"])
    cfg = resolve_paths(cfg)
    samples = DatasetRegistry.create(get_dataset_config(cfg)).load_all()["test"]
    texts = [s.text for s in samples]
    labels = np.array([s.binary_label for s in samples])

    results = []
    all_probs = []
    for name, ckpt in zip(names, args.checkpoints, strict=True):
        print(f"\n=== Evaluating {name} @ {ckpt} ===", flush=True)
        ev = Evaluator(ckpt, task="binary", batch_size=args.batch_size, device=args.device)
        _, probs_list = ev.predict_batch(texts)
        probs = np.array(probs_list)[:, 1]
        all_probs.append(probs)
        payload = sweep(probs, labels)
        payload["name"] = name
        payload["checkpoint"] = ckpt
        results.append(payload)
        print("BEST", payload["best"], flush=True)
        out_i = Path("outputs/eval") / f"best_threshold_{name.replace('/', '_')}.json"
        out_i.parent.mkdir(parents=True, exist_ok=True)
        out_i.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Ensemble average nếu ≥2 models
    if len(all_probs) >= 2:
        ens = np.mean(np.stack(all_probs, axis=0), axis=0)
        payload = sweep(ens, labels)
        payload["name"] = "ensemble_mean"
        payload["checkpoint"] = "+".join(args.checkpoints)
        results.append(payload)
        print("\n=== ENSEMBLE ===", payload["best"], flush=True)

    ranking = sorted(results, key=lambda r: r["best"]["f1_macro"], reverse=True)
    summary = {
        "ranking": [
            {"name": r["name"], **r["best"]} for r in ranking
        ]
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nRANKING")
    for row in summary["ranking"]:
        print(row)


if __name__ == "__main__":
    main()
