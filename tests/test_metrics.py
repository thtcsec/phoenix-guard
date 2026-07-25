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

    def test_hsu_colab_results(self):
        """Verify that the math exactly matches the Colab JSON output from the user."""
        import math
        
        # Build y_true and y_pred to perfectly reconstruct the confusion matrix:
        # [ [TN=45658, FP=15628],
        #   [FN=1898,  TP=1553] ]
        y_true = [0] * 45658 + [0] * 15628 + [1] * 1898 + [1] * 1553
        y_pred = [0] * 45658 + [1] * 15628 + [0] * 1898 + [1] * 1553
        
        metrics = compute_full_metrics(y_true, y_pred)
        
        # Check if the confusion matrix matches
        assert metrics.confusion_matrix == [[45658, 15628], [1898, 1553]]
        
        # Check if all metrics match the machine-generated JSON up to 9 decimal places
        assert math.isclose(metrics.accuracy, 0.7292738310394364, rel_tol=1e-9)
        assert math.isclose(metrics.f1_macro, 0.49476022331148695, rel_tol=1e-9)
        assert math.isclose(metrics.precision, 0.5252398528716452, rel_tol=1e-9)
        assert math.isclose(metrics.recall, 0.5975066731841125, rel_tol=1e-9)
        assert math.isclose(metrics.f1_micro, 0.7292738310394364, rel_tol=1e-9)

