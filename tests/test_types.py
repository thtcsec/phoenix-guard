"""Tests for type definitions."""

from utils.types import ClassificationResult, RiskCategory


class TestClassificationResult:
    def test_safe_json(self):
        result = ClassificationResult(safe=True, confidence=0.95, latency_ms=5.2)
        json_out = result.to_json()
        assert json_out["safe"] is True
        assert "risk_category" not in json_out

    def test_unsafe_json(self):
        result = ClassificationResult(
            safe=False,
            confidence=0.98,
            latency_ms=6.0,
            risk_category="Prompt Injection",
        )
        json_out = result.to_json()
        assert json_out["safe"] is False
        assert json_out["risk_category"] == "Prompt Injection"
        assert json_out["latency_ms"] == 6.0
