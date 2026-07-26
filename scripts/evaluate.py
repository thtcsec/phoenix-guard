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
    parser.add_argument("--threshold", type=float, default=None, help="Custom threshold for binary classification")
    parser.add_argument("--binary-stage2-checkpoint", type=str, default=None, help="Path to Stage 2 checkpoint for Cascade")
    parser.add_argument("--stage1-threshold", type=float, default=0.3, help="Threshold for Stage 1 (Cascade)")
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
        stage2_checkpoint_path=args.binary_stage2_checkpoint,
        stage1_threshold=args.stage1_threshold,
    )
    print(f"F1 Macro: {metrics.f1_macro:.4f}")
    print(f"Accuracy: {metrics.accuracy:.4f}")


if __name__ == "__main__":
    main()
