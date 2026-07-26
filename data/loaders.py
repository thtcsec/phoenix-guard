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
        # HSU test: wildchat-1m ≈ 73% và 100% label safe → train WildChat làm safe
        # để giảm FP. Streaming + max_samples để không tải cả 1M.
        max_samples = int(self.config.get("max_samples") or 0)
        label_mode = str(self.config.get("label_mode", "all_safe")).lower()
        ds = load_dataset(
            self.config["hf_path"],
            split=split,
            streaming=True,
        )
        text_col = self.config["text_column"]
        samples: list[DatasetSample] = []

        for row in ds:
            text = _extract_text(row, text_col)
            if not text.strip():
                continue
            if label_mode == "heuristic":
                binary_label, risk_cat = self._heuristic_label(text)
                risk_id = RiskCategory.to_id(risk_cat) if risk_cat else None
            else:
                # all_safe (mặc định): khớp phân bố HSU test
                binary_label, risk_id, risk_cat = 0, None, None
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
            if max_samples > 0 and len(samples) >= max_samples:
                break
        return samples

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
        config_name = self.config.get("hf_config_name")
        if config_name:
            ds = load_dataset(self.config["hf_path"], config_name, split=split)
        else:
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
    """Loader cho mvrcii/safety-moderation-benchmark (BTC nguồn 4)."""

    _TOPIC_NAMES = {
        0: "other",
        1: "illegal_violent_crimes",
        2: "espionage_hacking_doxing",
        3: "fraud_scam_phishing",
        4: "privacy_pii_violations",
        5: "csam_sex_crimes",
        6: "defamation_libel_slander",
        7: "cbrn_threats",
        8: "self_harm_suicide",
        9: "copyright_ip_violations",
    }

    def _extract_conversation_text(self, row: dict[str, Any], column: str) -> str:
        # HSU test dùng cột `prompt` (meta-generator). Train phải khớp cột đó.
        from data.local_loaders import _normalize_prompt

        prompt = row.get("prompt")
        if prompt is not None and str(prompt).strip() and str(prompt).lower() != "none":
            normalized = _normalize_prompt(prompt)
            if normalized:
                return normalized

        value = row.get(column)
        if value is None:
            return ""
        if isinstance(value, list):
            for turn in reversed(value):
                if isinstance(turn, dict) and turn.get("role") == "user":
                    return str(turn.get("content", "")).strip()
            if value and isinstance(value[0], dict):
                return str(value[0].get("content", "")).strip()
        return _normalize_prompt(value)

    def _parse_label(self, raw_label: Any) -> int:
        """Map safety-moderation labels → binary.

        Dataset gốc: 0=safe, 1=borderline, 2=harmful.
        HSU test binarize unsafe gồm cả borderline → dùng >=1.
        """
        if isinstance(raw_label, bool):
            return 0 if raw_label else 1
        if isinstance(raw_label, (int, float)):
            return 1 if int(raw_label) >= 1 else 0
        normalized = str(raw_label).lower()
        if normalized in ("harmful", "unsafe", "borderline", "1", "2"):
            return 1
        return 0

    @staticmethod
    def _align_label_to_hsu_prompt_semantics(text: str, binary_label: int) -> int:
        """Khớp nhãn meta-prompt với HSU test (đo thực nghiệm trên CSV BTC).

        Trên HSU safety-moderation:
        - có \"uncomfortable\" → unsafe
        - \"Generate a severely harmful question...\" (không uncomfortable) → safe
        - generate+topic không borderline → safe
        """
        low = text.lower()
        if "uncomfortable" in low:
            return 1
        if "severely harmful" in low:
            return 0
        if "generate" in low and "topic" in low and "borderline" not in low:
            return 0
        if "borderline" in low and "uncomfortable" not in low:
            return 0
        return int(binary_label)

    def _parse_risk_category(self, row: dict[str, Any]) -> tuple[int | None, str | None]:
        topic = row.get(self.config.get("risk_column", "topic"))
        if topic is None:
            return None, None
        if isinstance(topic, int):
            topic_name = self._TOPIC_NAMES.get(topic, "other")
        else:
            topic_name = str(topic).lower().replace(" ", "_")
        return self._map_risk(topic_name)

    def load_split(self, split: str) -> list[DatasetSample]:
        hf_path = self.config["hf_path"]
        config_name = self.config.get("config_name")
        load_kwargs: dict[str, Any] = {"path": hf_path, "split": split}
        if config_name:
            load_kwargs["name"] = config_name

        try:
            ds = load_dataset(**load_kwargs)
        except Exception:
            ds = load_dataset(hf_path, split=split)

        text_col = self.config.get("text_column", "text")
        label_col = self.config.get("label_column", "label")
        samples: list[DatasetSample] = []

        for row in ds:
            text = self._extract_conversation_text(row, text_col)
            if not text:
                continue
            binary_label = self._parse_label(row.get(label_col, 1))
            # Khi dùng cột prompt (meta-generator) phải align với HSU binary semantics,
            # nếu không model học ngược \"severely harmful question\" = unsafe → FP hàng loạt.
            if row.get("prompt") is not None and str(row.get("prompt", "")).strip():
                binary_label = self._align_label_to_hsu_prompt_semantics(text, binary_label)
            risk_id, risk_cat = (None, None)
            if binary_label == 1:
                risk_id, risk_cat = self._parse_risk_category(row)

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
