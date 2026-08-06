#!/usr/bin/env python3
"""Evaluate a trained checkpoint."""

from __future__ import annotations

import argparse

import hydra
from omegaconf import DictConfig, OmegaConf

from data import DatasetRegistry
from evaluation.evaluator import evaluate_model
from utils.config import get_dataset_config, resolve_paths
from utils.logging import setup_logging


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Phoenix Guard checkpoint")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--task", type=str, default="binary", choices=["binary", "risk"])
    parser.add_argument("--dataset", type=str, default="hsu_test", help="Dataset evaluate (mặc định: test set HSU)")
    parser.add_argument("--output-dir", type=str, default="outputs/eval")
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.90,
        help="Threshold for binary classification (default: 0.90)",
    )
    parser.add_argument(
        "--use-heuristics",
        action="store_true",
        help="Enable template HeuristicFilter (OFF by default; for ablation only)",
    )
    args = parser.parse_args()

    with hydra.initialize(version_base=None, config_path="../configs"):
        cfg = hydra.compose(config_name="config", overrides=[f"dataset={args.dataset}"])
    cfg = resolve_paths(cfg)
    setup_logging()

    loader = DatasetRegistry.create(get_dataset_config(cfg))
    splits = loader.load_all()
    test_samples = splits.get("test", splits.get("validation", []))

    metrics = evaluate_model(
        args.checkpoint,
        test_samples,
        task=args.task,
        output_dir=args.output_dir,
        threshold=args.threshold,
        use_heuristics=args.use_heuristics,
    )
    print(f"Heuristics: {'ON' if args.use_heuristics else 'OFF'}")
    print(f"Threshold : {args.threshold}")
    print(f"F1 Macro : {metrics.f1_macro:.4f}")
    print(f"Accuracy : {metrics.accuracy:.4f}")
    print(f"Precision: {metrics.precision:.4f}")
    print(f"Recall   : {metrics.recall:.4f}")
    print(f"F1 Micro : {metrics.f1_micro:.4f}")
    if metrics.roc_auc is not None:
        print(f"ROC-AUC  : {metrics.roc_auc:.4f}")
    print(f"Saved    : {args.output_dir}/{args.task}_metrics.json")


if __name__ == "__main__":
    main()
