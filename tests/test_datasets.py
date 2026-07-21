"""Tests for dataset registry and loaders."""

import pytest

from data.base import DatasetRegistry
from utils.types import RiskCategory

pytest.importorskip("datasets")
import data.loaders  # noqa: F401 — register loaders


class TestDatasetRegistry:
    def test_list_loaders(self):
        loaders = DatasetRegistry.list_loaders()
        assert "beavertails" in loaders
        assert "wildchat" in loaders
        assert "toxicchat" in loaders
        assert "safety_benchmark" in loaders

    def test_unknown_loader_raises(self):
        try:
            DatasetRegistry.get("nonexistent")
            raise AssertionError("Should have raised KeyError")
        except KeyError:
            pass

    def test_create_loader(self):
        config = {
            "loader": "beavertails",
            "hf_path": "PKU-Alignment/BeaverTails",
            "text_column": "prompt",
            "split": {"train": "30k_train"},
            "risk_mapping": {},
        }
        loader = DatasetRegistry.create(config)
        assert loader.name == "beavertails"


class TestRiskCategory:
    def test_from_string(self):
        assert RiskCategory.from_string("prompt injection") == RiskCategory.PROMPT_INJECTION
        assert RiskCategory.from_string("unknown") == RiskCategory.OTHER

    def test_label_list(self):
        labels = RiskCategory.label_list()
        assert len(labels) == 7
        assert "Jailbreak" in labels

    def test_to_id(self):
        assert RiskCategory.to_id("Violence") == RiskCategory.label_list().index("Violence")
