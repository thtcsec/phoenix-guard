"""Evaluation metrics and reporting."""

from evaluation.metrics import compute_metrics

__all__ = ["Evaluator", "compute_metrics", "evaluate_model"]


def __getattr__(name: str):
    if name in ("Evaluator", "evaluate_model"):
        from evaluation.evaluator import Evaluator, evaluate_model

        return Evaluator if name == "Evaluator" else evaluate_model
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
