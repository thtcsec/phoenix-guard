"""Convert DatasetSample lists to HuggingFace-compatible datasets."""

from __future__ import annotations

from typing import Any

import pandas as pd
from datasets import Dataset


def samples_to_hf_dataset(
    samples: list,
    task: str = "binary",
) -> Dataset:
    """Convert DatasetSample list to HF Dataset for training."""
    records: list[dict[str, Any]] = []
    for s in samples:
        record: dict[str, Any] = {"text": s.text, "label": s.binary_label}
        if task == "risk" and s.risk_label is not None:
            record["label"] = s.risk_label
        records.append(record)

    df = pd.DataFrame(records)
    return Dataset.from_pandas(df, preserve_index=False)


def compute_class_weights(labels: list[int], num_classes: int) -> list[float]:
    """Compute inverse-frequency class weights."""
    counts = [0] * num_classes
    for label in labels:
        if 0 <= label < num_classes:
            counts[label] += 1
    total = sum(counts) or 1
    weights = [total / (num_classes * (c or 1)) for c in counts]
    return weights
