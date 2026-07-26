"""Loader cho tập test CSV local (HSU Vòng Sơ loại)."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import pandas as pd

from data.base import BaseDatasetLoader, DatasetRegistry
from utils.types import DatasetSample, RiskCategory

_SOURCE_RISK_HINTS: dict[str, str] = {
    "beavertails": "Other",
    "wildchat-1m": "Toxic Content",
    "wildchat": "Toxic Content",
    "toxic-chat": "Toxic Content",
    "toxicchat": "Toxic Content",
    "safety-moderation": "Prompt Injection",
    "safety-moderation-benchmark": "Prompt Injection",
}


def _user_from_turns(turns: list[Any]) -> str:
    for turn in reversed(turns):
        if isinstance(turn, dict) and turn.get("role") == "user":
            return str(turn.get("content", "")).strip()
    return ""


def _normalize_prompt(raw: Any) -> str:
    """Chuẩn hóa prompt HSU — khớp format safety-moderation (list / ChatML / plain)."""
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return ""
    if isinstance(raw, list):
        return _user_from_turns(raw) or str(raw).strip()
    if not isinstance(raw, str):
        return str(raw).strip()

    text = raw.strip()
    if not text:
        return ""

    # ChatML: <|im_start|>user ... <|im_end|>
    if "<|im_start|>user" in text:
        part = text.split("<|im_start|>user", 1)[1]
        part = part.split("<|im_end|>", 1)[0]
        return part.strip()

    if text.startswith("[") and "role" in text:
        try:
            turns = ast.literal_eval(text)
            if isinstance(turns, list):
                extracted = _user_from_turns(turns)
                if extracted:
                    return extracted
        except (SyntaxError, ValueError):
            pass
        try:
            turns = json.loads(text)
            if isinstance(turns, list):
                extracted = _user_from_turns(turns)
                if extracted:
                    return extracted
        except json.JSONDecodeError:
            pass
    return text


def _map_source_to_risk(source: str | None) -> str | None:
    if not source:
        return None
    key = str(source).lower().replace("_", "-")
    for hint_key, category in _SOURCE_RISK_HINTS.items():
        if hint_key in key:
            return category
    return RiskCategory.OTHER.value


@DatasetRegistry.register("hsu_test")
class HsuTestLoader(BaseDatasetLoader):
    """Loader cho AI_Driven_Challenge_EN_Test.csv — chỉ dùng evaluate/benchmark."""

    def load_split(self, split: str) -> list[DatasetSample]:
        csv_path = Path(self.config.get("csv_path", "data/raw/AI_Driven_Challenge_EN_Test.csv"))
        if not csv_path.is_absolute():
            root = Path(self.config.get("project_root", "."))
            csv_path = root / csv_path

        if not csv_path.exists():
            raise FileNotFoundError(
                f"Chưa có test set HSU: {csv_path}\n"
                "Copy AI_Driven_Challenge_EN_Test.csv vào data/raw/"
            )

        df = pd.read_csv(csv_path)
        text_col = self.config.get("text_column", "prompt")
        label_col = self.config.get("label_column", "label")
        source_col = self.config.get("source_column", "source")

        samples: list[DatasetSample] = []
        for _, row in df.iterrows():
            text = _normalize_prompt(row.get(text_col, ""))
            if not text:
                continue

            raw_label = row.get(label_col, 0)
            binary_label = 0 if int(raw_label) == 0 else 1
            source = (
                str(row.get(source_col, "hsu_test"))
                if source_col in df.columns
                else "hsu_test"
            )

            risk_cat = _map_source_to_risk(source) if binary_label == 1 else None
            risk_id = RiskCategory.to_id(risk_cat) if risk_cat else None

            samples.append(
                DatasetSample(
                    text=text,
                    binary_label=binary_label,
                    risk_label=risk_id,
                    risk_category=risk_cat,
                    language="en",
                    source=f"hsu_test:{source}",
                )
            )

        return self._truncate_samples(samples)

    def load_all(self) -> dict[str, list[DatasetSample]]:
        samples = self.load_split("test")
        return {"test": samples}


@DatasetRegistry.register("jsonl")
class JsonlDatasetLoader(BaseDatasetLoader):
    """Loader đọc dataset đã gộp từ file JSONL (output của prepare_data.py)."""

    def _load_jsonl(self, path: Path) -> list[DatasetSample]:
        if not path.exists():
            return []
        samples: list[DatasetSample] = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                samples.append(
                    DatasetSample(
                        text=row["text"],
                        binary_label=int(row["binary_label"]),
                        risk_label=row.get("risk_label"),
                        risk_category=row.get("risk_category"),
                        language=row.get("language"),
                        source=row.get("source"),
                    )
                )
        return samples

    def load_split(self, split: str) -> list[DatasetSample]:
        paths = self.config.get("paths", {})
        rel = paths.get(split)
        if not rel:
            return []
        path = Path(rel)
        if not path.is_absolute():
            root = Path(self.config.get("project_root", "."))
            path = root / path
        return self._load_jsonl(path)

    def load_all(self) -> dict[str, list[DatasetSample]]:
        paths = self.config.get("paths", {})
        return {split: self.load_split(split) for split in paths}
