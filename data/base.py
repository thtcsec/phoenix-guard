"""Base classes and registry for dataset loaders."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, ClassVar

from utils.types import DatasetSample, RiskCategory


class BaseDatasetLoader(ABC):
    """Abstract base for all dataset loaders.

    Subclass this to add new datasets. Register via DatasetRegistry.register().
    """

    name: ClassVar[str] = "base"

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.risk_labels = RiskCategory.label_list()
        self.risk_mapping = config.get("risk_mapping", {})

    @abstractmethod
    def load_split(self, split: str) -> list[DatasetSample]:
        """Load a specific split and return normalized samples."""

    def load_all(self) -> dict[str, list[DatasetSample]]:
        """Load train/validation/test splits defined in config."""
        splits_cfg = self.config.get("split", {})
        result: dict[str, list[DatasetSample]] = {}
        for role, split_name in splits_cfg.items():
            if split_name:
                result[role] = self.load_split(split_name)
        return result

    def _map_risk(self, raw_category: str | None) -> tuple[int | None, str | None]:
        """Map raw dataset category to standardized risk label."""
        if raw_category is None:
            return None, None
        normalized = str(raw_category).strip().lower().replace(" ", "_").replace("-", "_")
        mapped = self.risk_mapping.get(normalized, raw_category)
        category = RiskCategory.from_string(str(mapped))
        return RiskCategory.to_id(category.value), category.value

    def _truncate_samples(self, samples: list[DatasetSample]) -> list[DatasetSample]:
        max_samples = self.config.get("max_samples")
        if max_samples is not None and max_samples > 0:
            return samples[:max_samples]
        return samples


class DatasetRegistry:
    """Registry pattern for pluggable dataset loaders."""

    _loaders: ClassVar[dict[str, type[BaseDatasetLoader]]] = {}

    @classmethod
    def register(cls, name: str):
        """Decorator to register a dataset loader class."""

        def wrapper(loader_cls: type[BaseDatasetLoader]) -> type[BaseDatasetLoader]:
            cls._loaders[name] = loader_cls
            loader_cls.name = name
            return loader_cls

        return wrapper

    @classmethod
    def get(cls, name: str) -> type[BaseDatasetLoader]:
        if name not in cls._loaders:
            available = ", ".join(sorted(cls._loaders))
            raise KeyError(f"Unknown dataset loader '{name}'. Available: {available}")
        return cls._loaders[name]

    @classmethod
    def create(cls, config: dict[str, Any]) -> BaseDatasetLoader:
        loader_name = config.get("loader", config.get("name", "base"))
        loader_cls = cls.get(loader_name)
        return loader_cls(config)

    @classmethod
    def list_loaders(cls) -> list[str]:
        return sorted(cls._loaders.keys())
