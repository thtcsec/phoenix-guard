"""ONNX export and optimization utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from utils.logging import get_logger

logger = get_logger("models.onnx")


def _pick_provider(prefer_cuda: bool = True) -> str:
    try:
        import onnxruntime as ort

        available = ort.get_available_providers()
    except Exception:
        available = ["CPUExecutionProvider"]
    if prefer_cuda and "CUDAExecutionProvider" in available:
        return "CUDAExecutionProvider"
    return "CPUExecutionProvider"


def export_to_onnx(
    model_path: str,
    output_path: str,
    max_length: int = 256,
    opset: int = 14,
) -> str:
    """Export a HuggingFace sequence-classification checkpoint to ONNX (Optimum)."""
    _ = max_length, opset
    try:
        from optimum.onnxruntime import ORTModelForSequenceClassification
        from transformers import AutoTokenizer
    except ImportError as e:
        raise ImportError("Install optimum[onnxruntime] / onnxruntime-gpu for ONNX export") from e

    provider = _pick_provider(prefer_cuda=True)
    logger.info("Exporting ONNX with provider=%s from %s", provider, model_path)
    ort_model = ORTModelForSequenceClassification.from_pretrained(
        model_path,
        export=True,
        provider=provider,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    out = Path(output_path)
    out.mkdir(parents=True, exist_ok=True)
    ort_model.save_pretrained(str(out))
    tokenizer.save_pretrained(str(out))
    # Record which provider was intended
    (out / "phoenix_onnx_meta.json").write_text(
        f'{{"provider": "{provider}", "source_checkpoint": "{model_path}"}}\n',
        encoding="utf-8",
    )
    logger.info("Exported ONNX model to %s", out)
    return str(out)


def load_onnx_model(model_path: str, prefer_cuda: bool = True) -> Any:
    """Load an ONNX Runtime model for inference (CUDA EP nếu có)."""
    from optimum.onnxruntime import ORTModelForSequenceClassification

    provider = _pick_provider(prefer_cuda=prefer_cuda)
    logger.info("Loading ONNX model %s with provider=%s", model_path, provider)
    path = Path(model_path)
    kwargs: dict[str, Any] = {"provider": provider}
    # Optimum O3 thường ghi model_optimized.onnx
    if (path / "model_optimized.onnx").exists() and not (path / "model.onnx").exists():
        kwargs["file_name"] = "model_optimized.onnx"
    return ORTModelForSequenceClassification.from_pretrained(model_path, **kwargs)
