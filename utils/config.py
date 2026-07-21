"""Configuration loading utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf


def load_config(config_path: str | Path) -> DictConfig:
    """Load a YAML config file into an OmegaConf DictConfig."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    return OmegaConf.load(path)


def merge_configs(*configs: DictConfig) -> DictConfig:
    """Merge multiple OmegaConf configs (later overrides earlier)."""
    merged = OmegaConf.create({})
    for cfg in configs:
        merged = OmegaConf.merge(merged, cfg)
    return merged


def resolve_paths(cfg: DictConfig) -> DictConfig:
    """Resolve relative paths against project root."""
    root = Path(cfg.paths.root).resolve()
    cfg.paths.root = str(root)
    cfg.paths.data_dir = str(root / "data")
    cfg.paths.raw_data_dir = str(root / "data" / "raw")
    cfg.paths.processed_data_dir = str(root / "data" / "processed")
    cfg.paths.checkpoint_dir = str(root / "checkpoints")
    cfg.paths.output_dir = str(root / "outputs")
    cfg.paths.log_dir = str(root / "runs")
    return cfg


def config_to_dict(cfg: DictConfig) -> dict[str, Any]:
    """Convert OmegaConf to plain dict."""
    return OmegaConf.to_container(cfg, resolve=True)  # type: ignore[return-value]


def get_dataset_config(cfg: DictConfig) -> dict[str, Any]:
    """Resolve dataset config with project paths for loaders."""
    merged = OmegaConf.merge(
        {"paths": cfg.paths, "project_root": cfg.paths.root},
        cfg.dataset,
    )
    return OmegaConf.to_container(merged, resolve=True)  # type: ignore[return-value]
