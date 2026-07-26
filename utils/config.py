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


def _resolve_path(value: str | Path, root: Path) -> str:
    path = Path(str(value))
    if path.is_absolute():
        return str(path.resolve())
    return str((root / path).resolve())


def resolve_paths(cfg: DictConfig) -> DictConfig:
    """Resolve relative paths against project root (honors Hydra overrides)."""
    root = Path(cfg.paths.root).resolve()
    cfg.paths.root = str(root)
    cfg.paths.data_dir = _resolve_path(cfg.paths.get("data_dir", "data"), root)
    cfg.paths.raw_data_dir = _resolve_path(cfg.paths.get("raw_data_dir", "data/raw"), root)
    cfg.paths.processed_data_dir = _resolve_path(
        cfg.paths.get("processed_data_dir", "data/processed"), root
    )
    cfg.paths.checkpoint_dir = _resolve_path(
        cfg.paths.get("checkpoint_dir", "checkpoints"), root
    )
    cfg.paths.output_dir = _resolve_path(cfg.paths.get("output_dir", "outputs"), root)
    cfg.paths.log_dir = _resolve_path(cfg.paths.get("log_dir", "runs"), root)
    return cfg


def config_to_dict(cfg: DictConfig) -> dict[str, Any]:
    """Convert OmegaConf to plain dict."""
    return OmegaConf.to_container(cfg, resolve=True)  # type: ignore[return-value]


def get_dataset_config(cfg: DictConfig) -> dict[str, Any]:
    """Resolve dataset config with project paths for loaders."""
    dataset_cfg = OmegaConf.to_container(cfg.dataset, resolve=True)
    dataset_cfg["project_root"] = cfg.paths.root
    return dataset_cfg
