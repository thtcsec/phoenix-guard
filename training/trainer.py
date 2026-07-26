"""HuggingFace Trainer wrapper with early stopping and mixed precision."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

from data.collator import compute_class_weights
from evaluation.metrics import compute_metrics
from models.factory import ModelFactory
from utils.device import clear_memory, get_device
from utils.logging import get_logger
from utils.seed import set_seed

logger = get_logger("training")


@dataclass
class TrainResult:
    """Training run summary."""

    checkpoint_path: str
    metrics: dict[str, float]
    task: str


class PhoenixTrainer:
    """Production training wrapper around HuggingFace Trainer."""

    def __init__(
        self,
        model_config: dict[str, Any],
        training_config: dict[str, Any],
        project_config: dict[str, Any],
        paths: dict[str, str],
    ) -> None:
        self.model_config = model_config
        self.training_config = training_config
        self.project_config = project_config
        self.paths = paths
        self.device = get_device("auto")

    def _build_training_args(self, output_dir: str, task: str) -> TrainingArguments:
        tc = self.training_config
        report_to = tc.get("report_to", "tensorboard")
        if report_to == "none":
            report_to_list: list[str] = []
        elif report_to == "wandb":
            report_to_list = ["wandb"]
        else:
            report_to_list = ["tensorboard"]

        kwargs: dict[str, Any] = {
            "output_dir": output_dir,
            "num_train_epochs": tc.get("epochs", 5),
            "per_device_train_batch_size": tc.get("batch_size", 8),
            "per_device_eval_batch_size": tc.get("eval_batch_size", 16),
            "gradient_accumulation_steps": tc.get("gradient_accumulation_steps", 4),
            "learning_rate": tc.get("learning_rate", 2e-5),
            "weight_decay": tc.get("weight_decay", 0.01),
            "warmup_ratio": tc.get("warmup_ratio", 0.1),
            "max_grad_norm": tc.get("max_grad_norm", 1.0),
            "fp16": tc.get("fp16", True) and torch.cuda.is_available(),
            "bf16": tc.get("bf16", False),
            "dataloader_num_workers": tc.get("dataloader_num_workers", 2),
            "eval_strategy": tc.get("eval_strategy", "epoch"),
            "save_strategy": tc.get("save_strategy", "epoch"),
            "load_best_model_at_end": tc.get("load_best_model_at_end", True),
            "metric_for_best_model": tc.get("metric_for_best_model", "f1_macro"),
            "greater_is_better": tc.get("greater_is_better", True),
            "save_total_limit": tc.get("save_total_limit", 3),
            "logging_steps": tc.get("logging_steps", 50),
            "report_to": report_to_list,
            "logging_dir": str(Path(self.paths["log_dir"]) / task),
            "seed": self.project_config.get("seed", 42),
            "remove_unused_columns": True,
        }
        if tc.get("save_steps"):
            kwargs["save_steps"] = int(tc["save_steps"])
        if tc.get("eval_steps"):
            kwargs["eval_steps"] = int(tc["eval_steps"])
        if tc.get("gradient_checkpointing"):
            kwargs["gradient_checkpointing"] = True
        return TrainingArguments(**kwargs)

    def _tokenize_dataset(
        self,
        dataset: Dataset,
        tokenizer: AutoTokenizer,
        max_length: int,
    ) -> Dataset:
        def tokenize_fn(batch: dict[str, Any]) -> dict[str, Any]:
            return tokenizer(
                batch["text"],
                truncation=True,
                padding="max_length",
                max_length=max_length,
            )

        return dataset.map(tokenize_fn, batched=True)

    def train(
        self,
        train_dataset: Dataset,
        eval_dataset: Dataset,
        task: str = "binary",
    ) -> TrainResult:
        """Run full training loop for binary or risk classification."""
        set_seed(self.project_config.get("seed", 42))
        max_length = self.model_config.get("max_length", 256)

        model, tokenizer = ModelFactory.create(self.model_config, task=task)
        model.to(self.device)

        train_ds = self._tokenize_dataset(train_dataset, tokenizer, max_length)
        eval_ds = self._tokenize_dataset(eval_dataset, tokenizer, max_length)

        output_dir = str(Path(self.paths["checkpoint_dir"]) / task)
        training_args = self._build_training_args(output_dir, task)

        callbacks = []
        es_cfg = self.training_config.get("early_stopping", {})
        if es_cfg.get("enabled", True):
            callbacks.append(
                EarlyStoppingCallback(
                    early_stopping_patience=es_cfg.get("patience", 3),
                    early_stopping_threshold=es_cfg.get("threshold", 0.001),
                )
            )

        num_labels = 2 if task == "binary" else self.model_config.get("num_labels_risk", 7)
        labels = train_dataset["label"]
        class_weights = None
        if self.training_config.get("class_weights") == "auto":
            weights = compute_class_weights(labels, num_labels)
            class_weights = torch.tensor(weights, dtype=torch.float32).to(self.device)
            logger.info("Using class weights: %s", weights)

        trainer_kwargs: dict[str, Any] = {
            "model": model.backbone,
            "args": training_args,
            "train_dataset": train_ds,
            "eval_dataset": eval_ds,
            "processing_class": tokenizer,
            "compute_metrics": lambda p: compute_metrics(p, task=task),
            "callbacks": callbacks,
        }

        if class_weights is not None:
            from torch import nn

            class WeightedTrainer(Trainer):
                def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
                    labels_tensor = inputs.pop("labels")
                    outputs = model(**inputs)
                    loss_fn = nn.CrossEntropyLoss(weight=class_weights)
                    loss = loss_fn(outputs.logits, labels_tensor)
                    return (loss, outputs) if return_outputs else loss

            trainer = WeightedTrainer(**trainer_kwargs)
        else:
            trainer = Trainer(**trainer_kwargs)

        logger.info("Starting training: task=%s, device=%s", task, self.device)
        train_result = trainer.train()
        metrics = trainer.evaluate()

        best_path = str(Path(output_dir) / "best")
        trainer.save_model(best_path)
        tokenizer.save_pretrained(best_path)

        logger.info("Training complete. Metrics: %s", metrics)
        clear_memory()

        return TrainResult(
            checkpoint_path=best_path,
            metrics=metrics,
            task=task,
        )


def train_model(
    cfg: Any,
    train_samples: list,
    eval_samples: list,
    task: str = "binary",
) -> TrainResult:
    """Convenience function for Hydra entry points."""
    from data.collator import samples_to_hf_dataset
    from utils.config import config_to_dict

    config_dict = config_to_dict(cfg)
    trainer = PhoenixTrainer(
        model_config=config_dict["model"],
        training_config=config_dict["training"],
        project_config=config_dict["project"],
        paths=config_dict["paths"],
    )
    train_ds = samples_to_hf_dataset(train_samples, task=task)
    eval_ds = samples_to_hf_dataset(eval_samples, task=task)
    return trainer.train(train_ds, eval_ds, task=task)
