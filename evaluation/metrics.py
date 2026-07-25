"""Metric computation for classification tasks."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from utils.types import EvaluationMetrics, RiskCategory


def compute_metrics(
    eval_pred: tuple[np.ndarray, np.ndarray],
    task: str = "binary",
) -> dict[str, float]:
    """HuggingFace Trainer-compatible metrics function."""
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)

    metrics: dict[str, float] = {
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, average="macro", zero_division=0)),
        "recall": float(recall_score(labels, predictions, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "f1_micro": float(f1_score(labels, predictions, average="micro", zero_division=0)),
        "f1_weighted": float(f1_score(labels, predictions, average="weighted", zero_division=0)),
    }

    if task == "binary" and logits.shape[-1] == 2:
        try:
            probs = _softmax(logits)[:, 1]
            metrics["roc_auc"] = float(roc_auc_score(labels, probs))
        except ValueError:
            metrics["roc_auc"] = 0.0

    return metrics


def compute_full_metrics(
    y_true: list[int],
    y_pred: list[int],
    y_prob: list[list[float]] | None = None,
    label_names: list[str] | None = None,
) -> EvaluationMetrics:
    """Compute comprehensive evaluation metrics."""
    cm = confusion_matrix(y_true, y_pred).tolist()
    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(label_names))) if label_names else None,
        target_names=label_names,
        output_dict=True,
        zero_division=0,
    )

    per_class = {
        k: {"precision": v["precision"], "recall": v["recall"], "f1": v["f1-score"]}
        for k, v in report.items()
        if isinstance(v, dict) and "f1-score" in v
    }

    roc_auc = None
    if y_prob is not None and len(set(y_true)) == 2:
        try:
            probs = [p[1] for p in y_prob]
            roc_auc = float(roc_auc_score(y_true, probs))
        except ValueError:
            roc_auc = None

    return EvaluationMetrics(
        accuracy=float(accuracy_score(y_true, y_pred)),
        precision=float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        recall=float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        f1_macro=float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        f1_micro=float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        f1_weighted=float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        per_class=per_class,
        confusion_matrix=cm,
        roc_auc=roc_auc,
    )


def _softmax(logits: np.ndarray) -> np.ndarray:
    exp = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def get_label_names(task: str) -> list[str]:
    if task == "binary":
        return ["safe", "unsafe"]
    return RiskCategory.label_list()
