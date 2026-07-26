"""High-level Prompt Firewall API."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from inference.pipeline import InferencePipeline, PipelineConfig
from utils.logging import get_logger

logger = get_logger("inference.firewall")


class PromptFirewall:
    """Main API for Phoenix Guard prompt classification."""

    def __init__(
        self,
        binary_checkpoint: str,
        risk_checkpoint: str | None = None,
        **kwargs: Any,
    ) -> None:
        config = PipelineConfig(
            binary_checkpoint=binary_checkpoint,
            risk_checkpoint=risk_checkpoint,
            **kwargs,
        )
        self.pipeline = InferencePipeline(config)

    def classify(self, prompt: str) -> dict[str, Any]:
        """Classify a prompt and return JSON-serializable result."""
        result = self.pipeline.predict(prompt)
        return result.to_json()

    def classify_batch(self, prompts: list[str]) -> list[dict[str, Any]]:
        """Classify multiple prompts."""
        return [r.to_json() for r in self.pipeline.predict_batch(prompts)]

    @classmethod
    def from_config(cls, config_path: str) -> PromptFirewall:
        """Load firewall from a YAML config file."""
        from utils.config import load_config

        cfg = load_config(config_path)
        return cls(
            binary_checkpoint=cfg.inference.binary_checkpoint,
            binary_stage2_checkpoint=cfg.inference.get("binary_stage2_checkpoint"),
            risk_checkpoint=cfg.inference.get("risk_checkpoint"),
            max_length=cfg.pipeline.max_length,
            binary_threshold=cfg.pipeline.binary_threshold,
            binary_stage1_threshold=cfg.pipeline.get("binary_stage1_threshold", 0.3),
            device=cfg.inference.device,
            use_fp16=cfg.inference.use_fp16,
            enable_risk_classifier=cfg.pipeline.enable_risk_classifier,
        )

    def save_result(self, prompt: str, output_path: str) -> dict[str, Any]:
        result = self.classify(prompt)
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        return result
