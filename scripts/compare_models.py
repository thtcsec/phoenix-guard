#!/usr/bin/env python3
"""Compare multiple model architectures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import hydra
from omegaconf import OmegaConf

from data import DatasetRegistry
from evaluation.evaluator import evaluate_model
from utils.config import resolve_paths
from utils.logging import setup_logging


MODELS = ["phobert_base", "minilm", "xlm_roberta"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark model architectures")
    parser.add_argument("--dataset", type=str, default="beavertails")
    parser.add_argument("--checkpoints-dir", type=str, default="checkpoints")
    parser.add_argument("--output", type=str, default="outputs/benchmark/model_comparison.json")
    args = parser.parse_args()

    setup_logging()
    results = {}

    with hydra.initialize(version_base=None, config_path="../configs"):
        for model_name in MODELS:
            cfg = hydra.compose(
                config_name="config",
                overrides=[f"model={model_name}", f"dataset={args.dataset}"],
            )
            cfg = resolve_paths(cfg)
            loader = DatasetRegistry.create(OmegaConf.to_container(cfg.dataset, resolve=True))
            splits = loader.load_all()
            test_samples = splits.get("test", splits.get("validation", []))

            ckpt = Path(args.checkpoints_dir) / "binary" / "best"
            if not ckpt.exists():
                print(f"Skipping {model_name}: checkpoint not found at {ckpt}")
                continue

            metrics = evaluate_model(str(ckpt), test_samples, task="binary")
            results[model_name] = metrics.to_dict()
            print(f"{model_name}: F1={metrics.f1_macro:.4f}, Acc={metrics.accuracy:.4f}")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {out}")


if __name__ == "__main__":
    main()
