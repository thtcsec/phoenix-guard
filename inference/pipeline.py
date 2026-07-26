"""Two-stage inference pipeline: binary → risk classification."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import torch

from models.factory import ModelFactory
from preprocessing.pipeline import PreprocessingPipeline
from utils.device import get_device
from utils.logging import get_logger
from utils.types import ClassificationResult, RiskCategory

logger = get_logger("inference.pipeline")


@dataclass
class PipelineConfig:
    """Inference pipeline configuration."""

    binary_checkpoint: str
    binary_stage2_checkpoint: str | None = None
    risk_checkpoint: str | None = None
    max_length: int = 256
    binary_threshold: float = 0.5
    binary_stage1_threshold: float = 0.3
    device: str = "auto"
    use_fp16: bool = True
    use_torch_compile: bool = False
    use_onnx: bool = False
    enable_risk_classifier: bool = True
    language: str = "auto"


class InferencePipeline:
    """Production inference pipeline for prompt classification."""

    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        self.device = get_device(config.device)
        self.preprocessor = PreprocessingPipeline(language=config.language)
        self.risk_labels = RiskCategory.label_list()

        self._load_models()

    def _load_models(self) -> None:
        if self.config.use_onnx:
            from models.onnx_export import load_onnx_model

            self.binary_model = load_onnx_model(self.config.binary_checkpoint)
            self.binary_stage2_model = (
                load_onnx_model(self.config.binary_stage2_checkpoint)
                if self.config.binary_stage2_checkpoint
                else None
            )
            self.risk_model = (
                load_onnx_model(self.config.risk_checkpoint)
                if self.config.risk_checkpoint and self.config.enable_risk_classifier
                else None
            )
            from transformers import AutoTokenizer

            self.binary_tokenizer = AutoTokenizer.from_pretrained(self.config.binary_checkpoint)
            self.binary_stage2_tokenizer = (
                AutoTokenizer.from_pretrained(self.config.binary_stage2_checkpoint)
                if self.binary_stage2_model
                else None
            )
            self.risk_tokenizer = (
                AutoTokenizer.from_pretrained(self.config.risk_checkpoint)
                if self.risk_model
                else None
            )
        else:
            self.binary_model, self.binary_tokenizer = ModelFactory.load_from_checkpoint(
                self.config.binary_checkpoint, str(self.device)
            )
            if self.config.binary_stage2_checkpoint:
                self.binary_stage2_model, self.binary_stage2_tokenizer = ModelFactory.load_from_checkpoint(
                    self.config.binary_stage2_checkpoint, str(self.device)
                )
            else:
                self.binary_stage2_model, self.binary_stage2_tokenizer = None, None

            if self.config.enable_risk_classifier and self.config.risk_checkpoint:
                self.risk_model, self.risk_tokenizer = ModelFactory.load_from_checkpoint(
                    self.config.risk_checkpoint, str(self.device)
                )
            else:
                self.risk_model, self.risk_tokenizer = None, None

            if self.config.use_fp16 and self.device.type == "cuda":
                self.binary_model.half()
                if self.binary_stage2_model:
                    self.binary_stage2_model.half()
                if self.risk_model:
                    self.risk_model.half()

            if self.config.use_torch_compile and hasattr(torch, "compile"):
                self.binary_model = torch.compile(self.binary_model)
                if self.binary_stage2_model:
                    self.binary_stage2_model = torch.compile(self.binary_stage2_model)
                if self.risk_model:
                    self.risk_model = torch.compile(self.risk_model)

    def _infer_single_model(
        self,
        text: str,
        model: Any,
        tokenizer: Any,
    ) -> list[float]:
        encoded = tokenizer(
            text,
            truncation=True,
            padding=True,
            max_length=self.config.max_length,
            return_tensors="pt",
        )
        encoded = {k: v.to(self.device) for k, v in encoded.items()}

        if self.config.use_fp16 and self.device.type == "cuda" and not self.config.use_onnx:
            encoded = {
                k: v.half() if v.dtype == torch.float32 else v for k, v in encoded.items()
            }

        with torch.no_grad():
            outputs = model(**encoded)
            logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]
            probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()[0]
        return probs.tolist()

    def predict(self, prompt: str) -> ClassificationResult:
        """Classify a single prompt through the full pipeline."""
        start = time.perf_counter()

        preprocessed = self.preprocessor.process(prompt)
        text = preprocessed.cleaned

        binary_probs = self._infer_single_model(
            text, self.binary_model, self.binary_tokenizer
        )
        unsafe_prob = binary_probs[1] if len(binary_probs) > 1 else 1.0 - binary_probs[0]
        
        if self.config.binary_stage2_checkpoint:
            is_safe = unsafe_prob < self.config.binary_stage1_threshold
            if not is_safe:
                # Suspected unsafe by Stage 1, run Stage 2 for verification
                binary_probs = self._infer_single_model(
                    text, self.binary_stage2_model, self.binary_stage2_tokenizer
                )
                unsafe_prob = binary_probs[1] if len(binary_probs) > 1 else 1.0 - binary_probs[0]
                is_safe = unsafe_prob < self.config.binary_threshold
        else:
            is_safe = unsafe_prob < self.config.binary_threshold

        result = ClassificationResult(
            safe=is_safe,
            confidence=max(binary_probs) if is_safe else unsafe_prob,
            latency_ms=0.0,
            binary_probs=binary_probs,
            language=preprocessed.language.language,
        )

        if not is_safe and self.risk_model and self.risk_tokenizer:
            risk_probs_list = self._infer_single_model(
                text, self.risk_model, self.risk_tokenizer
            )
            risk_idx = int(max(range(len(risk_probs_list)), key=lambda i: risk_probs_list[i]))
            result.risk_category = self.risk_labels[risk_idx]
            result.confidence = risk_probs_list[risk_idx]
            result.risk_probs = {
                label: round(p, 4) for label, p in zip(self.risk_labels, risk_probs_list)
            }

        result.latency_ms = (time.perf_counter() - start) * 1000
        return result

    def predict_batch(self, prompts: list[str]) -> list[ClassificationResult]:
        """Classify a batch of prompts."""
        return [self.predict(p) for p in prompts]
