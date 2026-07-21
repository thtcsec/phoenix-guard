"""Gộp nhiều dataset thành một tập huấn luyện thống nhất."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from data.base import DatasetRegistry
from utils.io import ensure_dir, save_json
from utils.logging import get_logger
from utils.types import DatasetSample

logger = get_logger("data.merge")


def merge_datasets(
    dataset_configs: list[dict[str, Any]],
    seed: int = 42,
    balance: bool = False,
) -> dict[str, list[DatasetSample]]:
    """Load và gộp nhiều dataset theo config."""
    merged: dict[str, list[DatasetSample]] = {
        "train": [],
        "validation": [],
        "test": [],
    }

    for cfg in dataset_configs:
        name = cfg.get("name", cfg.get("loader", "unknown"))
        logger.info("Loading dataset: %s", name)
        loader = DatasetRegistry.create(cfg)
        splits = loader.load_all()
        for split_name, samples in splits.items():
            if split_name in merged:
                merged[split_name].extend(samples)
                logger.info("  %s: +%d samples", split_name, len(samples))

    if balance:
        merged["train"] = _balance_binary(merged["train"], seed)

    for split_name, samples in merged.items():
        rng = random.Random(seed)
        rng.shuffle(samples)
        logger.info("Merged %s: %d samples", split_name, len(samples))

    return merged


def _balance_binary(samples: list[DatasetSample], seed: int) -> list[DatasetSample]:
    """Cân bằng safe/unsafe trong tập train."""
    safe = [s for s in samples if s.binary_label == 0]
    unsafe = [s for s in samples if s.binary_label == 1]
    n = min(len(safe), len(unsafe))
    if n == 0:
        return samples
    rng = random.Random(seed)
    balanced = rng.sample(safe, n) + rng.sample(unsafe, n)
    rng.shuffle(balanced)
    logger.info("Balanced train: %d safe + %d unsafe → %d", n, n, len(balanced))
    return balanced


def samples_to_jsonl(samples: list[DatasetSample], path: str | Path) -> None:
    """Lưu samples ra JSONL để review hoặc debug."""
    out = Path(path)
    ensure_dir(out.parent)
    with out.open("w", encoding="utf-8") as f:
        for s in samples:
            record = {
                "text": s.text,
                "binary_label": s.binary_label,
                "risk_label": s.risk_label,
                "risk_category": s.risk_category,
                "language": s.language,
                "source": s.source,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def export_merged_stats(merged: dict[str, list[DatasetSample]], path: str | Path) -> dict:
    """Xuất thống kê tập dữ liệu đã gộp."""
    stats: dict[str, Any] = {}
    for split_name, samples in merged.items():
        safe = sum(1 for s in samples if s.binary_label == 0)
        unsafe = sum(1 for s in samples if s.binary_label == 1)
        sources: dict[str, int] = {}
        for s in samples:
            src = s.source or "unknown"
            sources[src] = sources.get(src, 0) + 1
        stats[split_name] = {
            "total": len(samples),
            "safe": safe,
            "unsafe": unsafe,
            "sources": sources,
        }
    save_json(stats, path)
    return stats
