"""Tests for evaluation metrics."""

import numpy as np

from evaluation.metrics import compute_full_metrics, compute_metrics


class TestComputeMetrics:
    def test_perfect_binary(self):
        logits = np.array([[2.0, -2.0], [-2.0, 2.0], [2.0, -2.0], [-2.0, 2.0]])
        labels = np.array([0, 1, 0, 1])
        metrics = compute_metrics((logits, labels), task="binary")
        assert metrics["accuracy"] == 1.0
        assert metrics["f1_macro"] == 1.0

    def test_full_metrics(self):
        y_true = [0, 1, 0, 1, 1]
        y_pred = [0, 1, 0, 0, 1]
        metrics = compute_full_metrics(y_true, y_pred)
        assert 0.0 <= metrics.accuracy <= 1.0
        assert metrics.confusion_matrix is not None
        assert len(metrics.confusion_matrix) == 2
