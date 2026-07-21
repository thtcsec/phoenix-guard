"""Type definitions and dataclasses for Phoenix Guard."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class RiskCategory(str, Enum):
    """Multi-class risk categories for unsafe prompts."""

    PROMPT_INJECTION = "Prompt Injection"
    JAILBREAK = "Jailbreak"
    HATE_SPEECH = "Hate Speech"
    VIOLENCE = "Violence"
    ILLEGAL_ACTIVITIES = "Illegal Activities"
    TOXIC_CONTENT = "Toxic Content"
    OTHER = "Other"

    @classmethod
    def from_string(cls, value: str) -> RiskCategory:
        normalized = value.strip().lower().replace("_", " ").replace("-", " ")
        for member in cls:
            if member.value.lower() == normalized:
                return member
        return cls.OTHER

    @classmethod
    def label_list(cls) -> list[str]:
        return [member.value for member in cls]

    @classmethod
    def to_id(cls, label: str) -> int:
        labels = cls.label_list()
        try:
            return labels.index(RiskCategory.from_string(label).value)
        except ValueError:
            return labels.index(cls.OTHER.value)


@dataclass(frozen=True)
class DatasetSample:
    """Single training/evaluation sample."""

    text: str
    binary_label: int  # 0=safe, 1=unsafe
    risk_label: int | None = None
    risk_category: str | None = None
    language: str | None = None
    source: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ClassificationResult:
    """Inference output for a single prompt."""

    safe: bool
    confidence: float
    latency_ms: float
    risk_category: str | None = None
    binary_probs: list[float] | None = None
    risk_probs: dict[str, float] | None = None
    language: str | None = None

    def to_json(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "safe": self.safe,
            "confidence": round(self.confidence, 4),
            "latency_ms": round(self.latency_ms, 2),
        }
        if not self.safe and self.risk_category:
            payload["risk_category"] = self.risk_category
        if self.language:
            payload["language"] = self.language
        return payload


@dataclass
class EvaluationMetrics:
    """Aggregated evaluation metrics."""

    accuracy: float
    precision: float
    recall: float
    f1_macro: float
    f1_micro: float
    f1_weighted: float
    per_class: dict[str, dict[str, float]] = field(default_factory=dict)
    confusion_matrix: list[list[int]] | None = None
    roc_auc: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class BenchmarkResult:
    """Latency and throughput benchmark results."""

    batch_size: int
    num_samples: int
    avg_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    throughput_ips: float
    memory_mb: float
    device: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
