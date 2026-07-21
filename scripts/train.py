#!/usr/bin/env python3
"""Train Phoenix Guard models with Hydra configuration."""

from __future__ import annotations

import hydra
from omegaconf import DictConfig, OmegaConf

from data import DatasetRegistry
from training.trainer import train_model
from utils.config import resolve_paths
from utils.logging import setup_logging
from utils.seed import set_seed


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    setup_logging(cfg.logging.level, cfg.logging.use_rich)
    cfg = resolve_paths(cfg)
    set_seed(cfg.project.seed)

    loader = DatasetRegistry.create(OmegaConf.to_container(cfg.dataset, resolve=True))
    splits = loader.load_all()

    task = cfg.training.task
    tasks = ["binary", "risk"] if task == "both" else [task]

    for t in tasks:
        if t == "risk":
            train_samples = [s for s in splits["train"] if s.binary_label == 1]
            eval_samples = [s for s in splits.get("validation", splits.get("test", [])) if s.binary_label == 1]
        else:
            train_samples = splits["train"]
            eval_samples = splits.get("validation", splits.get("test", []))

        if not train_samples or not eval_samples:
            continue

        result = train_model(cfg, train_samples, eval_samples, task=t)
        print(f"[{t}] Training complete → {result.checkpoint_path}")
        print(f"[{t}] Metrics: {result.metrics}")


if __name__ == "__main__":
    main()
