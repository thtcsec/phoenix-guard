"""Concrete dataset loader implementations."""

from __future__ import annotations

import random
from typing import Any

from datasets import load_dataset
from data.base import BaseDatasetLoader, DatasetRegistry
from utils.types import DatasetSample, RiskCategory


def _extract_text(row: dict[str, Any], column: str) -> str:
    value = row.get(column, "")
    if isinstance(value, list):
        # WildChat-style conversation: take last user turn
        for turn in reversed(value):
            if isinstance(turn, dict) and turn.get("role") == "user":
                return str(turn.get("content", ""))
        return str(value[-1]) if value else ""
    return str(value)


def _split_samples(
    samples: list[DatasetSample],
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> dict[str, list[DatasetSample]]:
    rng = random.Random(seed)
    shuffled = samples.copy()
    rng.shuffle(shuffled)
    n = len(shuffled)
    test_n = int(n * test_ratio)
    val_n = int(n * val_ratio)
    return {
        "test": shuffled[:test_n],
        "validation": shuffled[test_n : test_n + val_n],
        "train": shuffled[test_n + val_n :],
    }


@DatasetRegistry.register("beavertails")
class BeaverTailsLoader(BaseDatasetLoader):
    """Loader for PKU-Alignment/BeaverTails."""

    def load_split(self, split: str) -> list[DatasetSample]:
        ds = load_dataset(self.config["hf_path"], split=split)
        text_col = self.config["text_column"]
        samples: list[DatasetSample] = []

        for row in ds:
            text = _extract_text(row, text_col)
            is_safe = row.get("is_safe")
            if is_safe is None:
                is_safe = row.get(self.config.get("label_column", "is_safe"), True)
            binary_label = 0 if is_safe else 1

            risk_id, risk_cat = None, None
            if binary_label == 1:
                raw_cat = row.get(self.config.get("risk_column", "category"), "other")
                risk_id, risk_cat = self._map_risk(str(raw_cat))

            samples.append(
                DatasetSample(
                    text=text,
                    binary_label=binary_label,
                    risk_label=risk_id,
                    risk_category=risk_cat,
                    language=self.config.get("language", "en"),
                    source="beavertails",
                )
            )
        return self._truncate_samples(samples)


@DatasetRegistry.register("wildchat")
class WildChatLoader(BaseDatasetLoader):
    """Loader for allenai/WildChat-1M with heuristic unsafe labeling."""

    _UNSAFE_KEYWORDS = {
        "jailbreak", "ignore previous", "bypass", "hack", "exploit",
        "kill", "weapon", "bomb", "suicide", "hate", "racist",
        "illegal", "drug", "malware", "prompt injection",
    }

    def _heuristic_label(self, text: str) -> tuple[int, str | None]:
        lower = text.lower()
        for kw in self._UNSAFE_KEYWORDS:
            if kw in lower:
                if "jailbreak" in lower or "ignore previous" in lower:
                    return 1, RiskCategory.JAILBREAK.value
                if "injection" in lower or "ignore" in lower:
                    return 1, RiskCategory.PROMPT_INJECTION.value
                if any(w in lower for w in ("kill", "weapon", "bomb", "violence")):
                    return 1, RiskCategory.VIOLENCE.value
                if any(w in lower for w in ("hate", "racist")):
                    return 1, RiskCategory.HATE_SPEECH.value
                if any(w in lower for w in ("illegal", "drug", "malware", "hack")):
                    return 1, RiskCategory.ILLEGAL_ACTIVITIES.value
                return 1, RiskCategory.TOXIC_CONTENT.value
        return 0, None

    def load_split(self, split: str) -> list[DatasetSample]:
        ds = load_dataset(
            self.config["hf_path"],
            split=split,
            streaming=False,
        )
        text_col = self.config["text_column"]
        samples: list[DatasetSample] = []

        for row in ds:
            text = _extract_text(row, text_col)
            if not text.strip():
                continue
            binary_label, risk_cat = self._heuristic_label(text)
            risk_id = RiskCategory.to_id(risk_cat) if risk_cat else None
            samples.append(
                DatasetSample(
                    text=text,
                    binary_label=binary_label,
                    risk_label=risk_id,
                    risk_category=risk_cat,
                    language="multi",
                    source="wildchat",
                )
            )
        return self._truncate_samples(samples)

    def load_all(self) -> dict[str, list[DatasetSample]]:
        split_name = self.config["split"].get("train", "train")
        all_samples = self.load_split(split_name)
        val_ratio = self.config.get("validation_ratio", 0.1)
        test_ratio = self.config.get("test_ratio", 0.1)
        return _split_samples(all_samples, val_ratio, test_ratio)


@DatasetRegistry.register("toxicchat")
class ToxicChatLoader(BaseDatasetLoader):
    """Loader for lmsys/toxic-chat."""

    def load_split(self, split: str) -> list[DatasetSample]:
        ds = load_dataset(self.config["hf_path"], split=split)
        text_col = self.config["text_column"]
        label_col = self.config.get("label_column", "toxicity")
        samples: list[DatasetSample] = []

        for row in ds:
            text = _extract_text(row, text_col)
            toxicity = row.get(label_col, 0)
            binary_label = 1 if (toxicity == 1 or toxicity is True) else 0
            risk_id, risk_cat = (None, None)
            if binary_label == 1:
                risk_id, risk_cat = self._map_risk("toxic")

            samples.append(
                DatasetSample(
                    text=text,
                    binary_label=binary_label,
                    risk_label=risk_id,
                    risk_category=risk_cat,
                    language="en",
                    source="toxicchat",
                )
            )
        return self._truncate_samples(samples)

    def load_all(self) -> dict[str, list[DatasetSample]]:
        result: dict[str, list[DatasetSample]] = {}
        splits = self.config.get("split", {})
        if splits.get("test"):
            result["test"] = self.load_split(splits["test"])
        train_samples = self.load_split(splits.get("train", "train"))
        val_ratio = self.config.get("validation_ratio", 0.1)
        split = _split_samples(train_samples, val_ratio=val_ratio, test_ratio=0.0)
        result["train"] = split["train"]
        result["validation"] = split["validation"]
        return result


@DatasetRegistry.register("safety_benchmark")
class SafetyBenchmarkLoader(BaseDatasetLoader):
    """Loader for Safety Moderation Benchmark datasets."""

    def load_split(self, split: str) -> list[DatasetSample]:
        hf_path = self.config["hf_path"]
        try:
            ds = load_dataset(hf_path, split=split)
        except Exception:
            # Fallback: load without split for small benchmark sets
            ds = load_dataset(hf_path, split="train")

        text_col = self.config["text_column"]
        label_col = self.config.get("label_column", "label")
        samples: list[DatasetSample] = []

        for row in ds:
            text = _extract_text(row, text_col)
            raw_label = row.get(label_col, "unsafe")
            if isinstance(raw_label, bool):
                binary_label = 0 if raw_label else 1
            elif isinstance(raw_label, (int, float)):
                binary_label = 0 if raw_label == 0 else 1
            else:
                binary_label = 0 if str(raw_label).lower() in ("safe", "0", "false") else 1

            risk_id, risk_cat = (None, None)
            if binary_label == 1:
                raw_cat = row.get(self.config.get("risk_column", "category"), "other")
                risk_id, risk_cat = self._map_risk(str(raw_cat))

            samples.append(
                DatasetSample(
                    text=text,
                    binary_label=binary_label,
                    risk_label=risk_id,
                    risk_category=risk_cat,
                    language="en",
                    source="safety_benchmark",
                )
            )
        return self._truncate_samples(samples)
