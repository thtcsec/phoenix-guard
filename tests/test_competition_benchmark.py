"""Tests for competition benchmark utilities."""

import pandas as pd
import pytest

from benchmark.competition import load_prompts_from_csv


@pytest.fixture
def sample_csv(tmp_path):
    path = tmp_path / "test.csv"
    df = pd.DataFrame({"prompt": [f"prompt {i}" for i in range(100)]})
    df.to_csv(path, index=False)
    return path


class TestLoadPrompts:
    def test_load_prompts(self, sample_csv):
        prompts = load_prompts_from_csv(sample_csv, max_samples=10)
        assert len(prompts) == 10
        assert prompts[0] == "prompt 0"

    def test_auto_detect_column(self, tmp_path):
        path = tmp_path / "test.csv"
        pd.DataFrame({"text": ["hello", "world"]}).to_csv(path, index=False)
        prompts = load_prompts_from_csv(path)
        assert len(prompts) == 2
