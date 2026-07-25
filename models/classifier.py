"""Transformer-based classifier with optional LoRA support."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer


class PhoenixGuardClassifier(nn.Module):
    """Wrapper around a HuggingFace sequence classification model."""

    def __init__(
        self,
        model_name: str,
        num_labels: int,
        dropout: float = 0.1,
        id2label: dict[int, str] | None = None,
        label2id: dict[str, int] | None = None,
    ) -> None:
        super().__init__()
        config_kwargs: dict[str, Any] = {"num_labels": num_labels}
        if id2label:
            config_kwargs["id2label"] = id2label
            config_kwargs["label2id"] = label2id

        self.config = AutoConfig.from_pretrained(model_name, **config_kwargs)
        self.config.hidden_dropout_prob = dropout
        self.backbone = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            config=self.config,
        )
        self.num_labels = num_labels

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> Any:
        return self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            **kwargs,
        )

    def predict_proba(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return softmax probabilities."""
        self.eval()
        with torch.no_grad():
            outputs = self.forward(input_ids, attention_mask)
            return torch.softmax(outputs.logits, dim=-1)

    def save_pretrained(self, path: str) -> None:
        self.backbone.save_pretrained(path)
        self.config.save_pretrained(path)

    @classmethod
    def from_pretrained(cls, path: str) -> PhoenixGuardClassifier:
        config = AutoConfig.from_pretrained(path)
        instance = cls.__new__(cls)
        nn.Module.__init__(instance)
        instance.config = config
        instance.backbone = AutoModelForSequenceClassification.from_pretrained(path)
        instance.num_labels = config.num_labels
        return instance


def build_classifier(
    model_name: str,
    num_labels: int,
    task: str = "binary",
    dropout: float = 0.1,
    risk_labels: list[str] | None = None,
) -> tuple[PhoenixGuardClassifier, Any]:
    """Build classifier and tokenizer."""
    id2label: dict[int, str] | None = None
    label2id: dict[str, int] | None = None

    if task == "binary":
        id2label = {0: "safe", 1: "unsafe"}
        label2id = {"safe": 0, "unsafe": 1}
    elif task == "risk" and risk_labels:
        id2label = {i: label for i, label in enumerate(risk_labels)}
        label2id = {label: i for i, label in enumerate(risk_labels)}

    model = PhoenixGuardClassifier(
        model_name=model_name,
        num_labels=num_labels,
        dropout=dropout,
        id2label=id2label,
        label2id=label2id,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    return model, tokenizer
