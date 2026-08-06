"""Model evaluation on held-out datasets."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoTokenizer

from evaluation.metrics import compute_full_metrics, get_label_names
from models.factory import ModelFactory
from utils.device import get_device
from utils.io import save_json
from utils.logging import get_logger
from utils.types import EvaluationMetrics

logger = get_logger("evaluation")


class Evaluator:
    """Evaluate a trained checkpoint on a dataset."""

    def __init__(
        self,
        checkpoint_path: str,
        task: str = "binary",
        max_length: int = 256,
        batch_size: int = 32,
        device: str = "auto",
        threshold: float | None = None,
        use_heuristics: bool = False,
    ) -> None:
        self.checkpoint_path = checkpoint_path
        self.task = task
        self.max_length = max_length
        self.batch_size = batch_size
        self.device = get_device(device)
        self.threshold = threshold
        self.use_heuristics = use_heuristics
        self.model, self.tokenizer = ModelFactory.load_from_checkpoint(
            checkpoint_path, str(self.device)
        )

    def predict_batch(self, texts: list[str]) -> tuple[list[int], list[list[float]]]:
        """Run batched inference and return predictions + probabilities."""
        all_preds: list[int] = []
        all_probs: list[list[float]] = []

        from tqdm import tqdm
        for i in tqdm(range(0, len(texts), self.batch_size), desc=f"Evaluating {self.task}"):
            batch_texts = texts[i : i + self.batch_size]
            encoded = self.tokenizer(
                batch_texts,
                truncation=True,
                padding=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            encoded = {k: v.to(self.device) for k, v in encoded.items()}

            with torch.no_grad():
                outputs = self.model(**encoded)
                probs = torch.softmax(outputs.logits, dim=-1).cpu().numpy()
                if self.task == "binary" and self.threshold is not None:
                    preds = (probs[:, 1] >= self.threshold).astype(int)
                else:
                    preds = np.argmax(probs, axis=-1)

            if self.use_heuristics and self.task == "binary":
                from inference.pipeline import HeuristicFilter

                for j, text in enumerate(batch_texts):
                    if HeuristicFilter.is_safe_override(text):
                        preds[j] = 0
                        probs[j] = [1.0, 0.0]
                    elif HeuristicFilter.is_unsafe_override(text):
                        preds[j] = 1
                        probs[j] = [0.0, 1.0]

            all_preds.extend(preds.tolist())
            all_probs.extend(probs.tolist())

        return all_preds, all_probs

    def evaluate(
        self,
        texts: list[str],
        labels: list[int],
    ) -> EvaluationMetrics:
        """Evaluate model on texts with ground-truth labels."""
        preds, probs = self.predict_batch(texts)
        label_names = get_label_names(self.task)
        return compute_full_metrics(labels, preds, probs, label_names)

    def evaluate_and_save(
        self,
        texts: list[str],
        labels: list[int],
        output_path: str,
    ) -> EvaluationMetrics:
        metrics = self.evaluate(texts, labels)
        save_json(metrics.to_dict(), output_path)
        logger.info("Saved evaluation results to %s", output_path)
        return metrics


def evaluate_model(
    checkpoint_path: str,
    samples: list,
    task: str = "binary",
    output_dir: str = "outputs/eval",
    threshold: float | None = None,
    use_heuristics: bool = False,
) -> EvaluationMetrics:
    """Convenience function for script entry points."""
    texts = [s.text for s in samples]
    if task == "binary":
        labels = [s.binary_label for s in samples]
    else:
        labels = [s.risk_label for s in samples if s.risk_label is not None]
        texts = [s.text for s in samples if s.risk_label is not None]

    evaluator = Evaluator(
        checkpoint_path,
        task=task,
        threshold=threshold,
        use_heuristics=use_heuristics,
    )
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    return evaluator.evaluate_and_save(
        texts, labels, str(Path(output_dir) / f"{task}_metrics.json")
    )
