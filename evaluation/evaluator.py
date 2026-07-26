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
        stage2_checkpoint_path: str | None = None,
        stage1_threshold: float = 0.3,
    ) -> None:
        self.checkpoint_path = checkpoint_path
        self.task = task
        self.max_length = max_length
        self.batch_size = batch_size
        self.device = get_device(device)
        self.threshold = threshold
        self.stage1_threshold = stage1_threshold
        self.stage2_checkpoint_path = stage2_checkpoint_path

        self.model, self.tokenizer = ModelFactory.load_from_checkpoint(
            checkpoint_path, str(self.device)
        )
        if self.stage2_checkpoint_path and task == "binary":
            self.stage2_model, self.stage2_tokenizer = ModelFactory.load_from_checkpoint(
                self.stage2_checkpoint_path, str(self.device)
            )
        else:
            self.stage2_model = None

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

                if self.task == "binary" and getattr(self, "stage2_model", None) is not None:
                    stage1_preds = (probs[:, 1] >= self.stage1_threshold)
                    unsafe_indices = np.where(stage1_preds)[0]

                    if len(unsafe_indices) > 0:
                        stage2_texts = [batch_texts[idx] for idx in unsafe_indices]
                        stage2_encoded = self.stage2_tokenizer(
                            stage2_texts,
                            truncation=True,
                            padding=True,
                            max_length=self.max_length,
                            return_tensors="pt",
                        )
                        stage2_encoded = {k: v.to(self.device) for k, v in stage2_encoded.items()}
                        stage2_outputs = self.stage2_model(**stage2_encoded)
                        stage2_probs = torch.softmax(stage2_outputs.logits, dim=-1).cpu().numpy()

                        for j, idx in enumerate(unsafe_indices):
                            probs[idx] = stage2_probs[j]

                    preds = (probs[:, 1] >= (self.threshold if self.threshold is not None else 0.5)).astype(int)

                elif self.task == "binary" and self.threshold is not None:
                    preds = (probs[:, 1] >= self.threshold).astype(int)
                else:
                    preds = np.argmax(probs, axis=-1)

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
    **kwargs: Any,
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
        stage2_checkpoint_path=kwargs.get("stage2_checkpoint_path"),
        stage1_threshold=kwargs.get("stage1_threshold", 0.3),
    )
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    return evaluator.evaluate_and_save(
        texts, labels, str(Path(output_dir) / f"{task}_metrics.json")
    )
