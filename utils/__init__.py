"""Shared utilities for Phoenix Guard."""

from utils.config import load_config, resolve_paths
from utils.logging import get_logger, setup_logging
from utils.types import (
    BenchmarkResult,
    ClassificationResult,
    DatasetSample,
    EvaluationMetrics,
    RiskCategory,
)

__all__ = [
    "BenchmarkResult",
    "ClassificationResult",
    "DatasetSample",
    "EvaluationMetrics",
    "RiskCategory",
    "get_device",
    "get_logger",
    "get_memory_usage_mb",
    "load_config",
    "resolve_paths",
    "set_seed",
    "setup_logging",
]


def __getattr__(name: str):
    """Lazy import for optional/heavy dependencies."""
    if name == "set_seed":
        from utils.seed import set_seed

        return set_seed
    if name in ("get_device", "get_memory_usage_mb"):
        from utils.device import get_device, get_memory_usage_mb

        return get_device if name == "get_device" else get_memory_usage_mb
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
