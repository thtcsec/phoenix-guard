"""ONNX export and optimization utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from utils.logging import get_logger

logger = get_logger("models.onnx")


def export_to_onnx(
    model_path: str,
    output_path: str,
    max_length: int = 256,
    opset: int = 14,
) -> str:
    """Export a HuggingFace model to ONNX format."""
    try:
        from optimum.onnxruntime import ORTModelForSequenceClassification

        ort_model = ORTModelForSequenceClassification.from_pretrained(
            model_path,
            export=True,
        )
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        ort_model.save_pretrained(str(out))
        logger.info("Exported ONNX model to %s", out)
        return str(out)
    except ImportError as e:
        raise ImportError("Install optimum[onnxruntime] for ONNX export") from e


def load_onnx_model(model_path: str) -> Any:
    """Load an ONNX Runtime model for inference."""
    from optimum.onnxruntime import ORTModelForSequenceClassification

    return ORTModelForSequenceClassification.from_pretrained(model_path)
