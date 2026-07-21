"""Model factory with LoRA support."""

from __future__ import annotations

from typing import Any

from models.classifier import PhoenixGuardClassifier, build_classifier
from utils.logging import get_logger

logger = get_logger("models.factory")


class ModelFactory:
    """Create models from Hydra/OmegaConf config."""

    @staticmethod
    def create(
        config: dict[str, Any],
        task: str = "binary",
    ) -> tuple[PhoenixGuardClassifier, Any]:
        model_type = config.get("type", "transformer")
        pretrained = config["pretrained"]
        dropout = config.get("dropout", 0.1)
        risk_labels = config.get("risk_labels", [])

        if task == "binary":
            num_labels = config.get("num_labels_binary", 2)
        else:
            num_labels = config.get("num_labels_risk", len(risk_labels))

        model, tokenizer = build_classifier(
            model_name=pretrained,
            num_labels=num_labels,
            task=task,
            dropout=dropout,
            risk_labels=risk_labels if task == "risk" else None,
        )

        if model_type == "lora":
            model = ModelFactory._apply_lora(model, config.get("lora", {}))

        if config.get("freeze_backbone", False) and model_type != "lora":
            for param in model.backbone.base_model.parameters():
                param.requires_grad = False

        return model, tokenizer

    @staticmethod
    def _apply_lora(model: PhoenixGuardClassifier, lora_config: dict[str, Any]) -> PhoenixGuardClassifier:
        try:
            from peft import LoraConfig, TaskType, get_peft_model

            peft_config = LoraConfig(
                r=lora_config.get("r", 16),
                lora_alpha=lora_config.get("lora_alpha", 32),
                lora_dropout=lora_config.get("lora_dropout", 0.05),
                target_modules=lora_config.get("target_modules", ["q_proj", "v_proj"]),
                bias=lora_config.get("bias", "none"),
                task_type=TaskType.SEQ_CLS,
            )
            model.backbone = get_peft_model(model.backbone, peft_config)
            logger.info("Applied LoRA adapters to %s", lora_config.get("target_modules"))
        except ImportError:
            logger.warning("peft not installed — skipping LoRA")
        return model

    @staticmethod
    def load_from_checkpoint(
        checkpoint_path: str,
        device: str = "cpu",
    ) -> tuple[PhoenixGuardClassifier, Any]:
        from transformers import AutoTokenizer

        model = PhoenixGuardClassifier.from_pretrained(checkpoint_path)
        tokenizer = AutoTokenizer.from_pretrained(checkpoint_path)
        model.to(device)
        model.eval()
        return model, tokenizer
