#!/usr/bin/env python3
"""Evaluate a trained checkpoint."""

from __future__ import annotations

import argparse

import hydra
from omegaconf import DictConfig, OmegaConf

from data import DatasetRegistry
from evaluation.evaluator import evaluate_model
from utils.config import resolve_paths
from utils.logging import setup_logging


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Phoenix Guard checkpoint")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--task", type=str, default="binary", choices=["binary", "risk"])
    parser.add_argument("--dataset", type=str, default="beavertails")
    parser.add_argument("--output-dir", type=str, default="outputs/eval")
    args = parser.parse_args()

    with hydra.initialize(version_base=None, config_path="../configs"):
        cfg = hydra.compose(config_name="config", overrides=[f"dataset={args.dataset}"])
    cfg = resolve_paths(cfg)
    setup_logging()

    loader = DatasetRegistry.create(OmegaConf.to_container(cfg.dataset, resolve=True))
    splits = loader.load_all()
    test_samples = splits.get("test", splits.get("validation", []))

    metrics = evaluate_model(args.checkpoint, test_samples, task=args.task, output_dir=args.output_dir)
    print(f"F1 Macro: {metrics.f1_macro:.4f}")
    print(f"Accuracy: {metrics.accuracy:.4f}")


if __name__ == "__main__":
    main()
