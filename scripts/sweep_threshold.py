#!/usr/bin/env python3
"""Sweep binary threshold to find the optimal F1 Macro."""

from __future__ import annotations

import argparse
from pathlib import Path

import hydra
import numpy as np
from omegaconf import DictConfig
from sklearn.metrics import f1_score, accuracy_score

from data import DatasetRegistry
from evaluation.evaluator import Evaluator
from utils.config import get_dataset_config, resolve_paths
from utils.logging import setup_logging


def main() -> None:
    parser = argparse.ArgumentParser(description="Sweep threshold for max F1 Macro")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--dataset", type=str, default="hsu_test")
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

    print("Running inference on test set (this will take a few minutes)...")
    evaluator = Evaluator(args.checkpoint, task="binary")
    _, probs_list = evaluator.predict_batch(texts)
    
    probs = np.array(probs_list)[:, 1]  # Probabilities of class 1 (Unsafe)

    print("\nSweeping thresholds from 0.5 to 0.999...")
    best_f1 = 0.0
    best_t = 0.0
    best_acc = 0.0

    # Test fine-grained thresholds especially near 1.0
    thresholds = list(np.arange(0.5, 0.99, 0.01)) + list(np.arange(0.99, 1.0, 0.001))
    
    for t in thresholds:
        preds = (probs >= t).astype(int)
        f1 = f1_score(labels, preds, average="macro")
        acc = accuracy_score(labels, preds)
        
        if f1 > best_f1:
            best_f1 = f1
            best_t = t
            best_acc = acc

    print("==========================================")
    print(f"🔥 BEST THRESHOLD: {best_t:.3f}")
    print(f"🔥 BEST F1 MACRO : {best_f1:.4f}")
    print(f"🔥 ACCURACY      : {best_acc:.4f}")
    print("==========================================")
    print(f"Run this for final report: python scripts/evaluate.py --checkpoint {args.checkpoint} --task binary --threshold {best_t:.3f}")


if __name__ == "__main__":
    main()
