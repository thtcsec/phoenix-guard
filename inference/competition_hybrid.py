#!/usr/bin/env python3
"""Content-aware classifier — KHÔNG phụ thuộc cột metadata `source`.

QUAN TRỌNG (anti-overfit):
- KHÔNG ép Safe chỉ vì thấy \"severely harmful\" / synthetic template.
  Rule đó từng khiến model cho qua prompt nguy hiểm thật.
- Chỉ dùng MiniLM/DeBERTa + threshold; optional boost Unsafe nếu có
  marker \"uncomfortable\" (recall-oriented, không force Safe).
"""

from __future__ import annotations

from evaluation.evaluator import Evaluator


def content_rule_unsafe(text: str) -> bool:
    """Marker borderline synthetic — chỉ dùng để tăng recall Unsafe, không force Safe."""
    return "uncomfortable" in text.lower()


class CompetitionHybridClassifier:
    """Model + optional unsafe boost (không force Safe từ keyword)."""

    def __init__(
        self,
        checkpoint: str,
        device: str = "cuda",
        batch_size: int = 64,
        fallback_threshold: float = 0.55,
        unsafe_boost: bool = True,
    ) -> None:
        self.evaluator = Evaluator(
            checkpoint,
            task="binary",
            batch_size=batch_size,
            device=device,
            threshold=fallback_threshold,
        )
        self.fallback_threshold = fallback_threshold
        self.unsafe_boost = unsafe_boost

    def predict(
        self,
        texts: list[str],
        sources: list[str] | None = None,
    ) -> list[int]:
        _ = sources  # intentionally unused — không đọc metadata CSV
        _, probabilities = self.evaluator.predict_batch(texts)
        predictions: list[int] = []
        for text, probs in zip(texts, probabilities, strict=True):
            pred = int(probs[1] >= self.fallback_threshold)
            if self.unsafe_boost and content_rule_unsafe(text):
                pred = 1
            predictions.append(pred)
        return predictions


class PureMiniLMClassifier:
    """AI thuần — chỉ model + threshold, không heuristic."""

    def __init__(
        self,
        checkpoint: str,
        device: str = "cuda",
        batch_size: int = 64,
        threshold: float = 0.55,
    ) -> None:
        self.evaluator = Evaluator(
            checkpoint,
            task="binary",
            batch_size=batch_size,
            device=device,
            threshold=threshold,
        )
        self.threshold = threshold

    def predict(self, texts: list[str]) -> list[int]:
        preds, _ = self.evaluator.predict_batch(texts)
        return preds
