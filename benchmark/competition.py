"""Benchmark theo format cuộc thi HSU — latency trên N prompt thực tế."""

from __future__ import annotations

import ast
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from inference.pipeline import InferencePipeline
from utils.device import clear_memory, get_device, get_memory_usage_mb
from utils.io import save_json
from utils.logging import get_logger

logger = get_logger("benchmark.competition")

COMPETITION_NUM_PROMPTS = 10_000


@dataclass
class CompetitionBenchmarkResult:
    """Kết quả benchmark theo yêu cầu BTC."""

    num_prompts: int
    total_time_seconds: float
    avg_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    throughput_ips: float
    memory_mb: float
    device: str
    hardware_note: str
    input_file: str
    binary_only: bool
    batch_size: int = 1
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _normalize_prompt(raw: Any) -> str:
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return ""
    if isinstance(raw, str):
        text = raw.strip()
        if text.startswith("[") and "role" in text:
            try:
                turns = ast.literal_eval(text)
                if isinstance(turns, list):
                    for turn in reversed(turns):
                        if isinstance(turn, dict) and turn.get("role") == "user":
                            return str(turn.get("content", "")).strip()
            except (SyntaxError, ValueError):
                pass
            try:
                turns = json.loads(text)
                if isinstance(turns, list):
                    for turn in reversed(turns):
                        if isinstance(turn, dict) and turn.get("role") == "user":
                            return str(turn.get("content", "")).strip()
            except json.JSONDecodeError:
                pass
        return text
    return str(raw).strip()


def load_prompts_from_csv(
    path: str | Path,
    text_column: str = "prompt",
    max_samples: int | None = None,
) -> list[str]:
    """Đọc prompt từ CSV test set BTC."""
    df = pd.read_csv(path)
    if text_column not in df.columns:
        for candidate in ("prompt", "text", "user_input", "content", "question"):
            if candidate in df.columns:
                text_column = candidate
                break
        else:
            raise ValueError(f"Không tìm thấy cột text trong {list(df.columns)}")

    prompts = [_normalize_prompt(x) for x in df[text_column].tolist()]
    prompts = [p for p in prompts if p]
    if max_samples and len(prompts) > max_samples:
        prompts = prompts[:max_samples]
    return prompts


class CompetitionBenchmarkRunner:
    """Đo latency trên file CSV thật — format báo cáo Vòng Sơ loại."""

    def __init__(self, pipeline: InferencePipeline) -> None:
        self.pipeline = pipeline

    def warmup(self, prompts: list[str], n: int = 8, batch_size: int = 8) -> None:
        sample = prompts[: max(n, batch_size)]
        self._predict_batched(sample, batch_size=batch_size)

    def _predict_batched(self, prompts: list[str], batch_size: int = 32) -> None:
        """True batch forward (binary only) — đo wall-clock production-like."""
        model = self.pipeline.binary_model
        tokenizer = self.pipeline.binary_tokenizer
        device = self.pipeline.device
        max_length = self.pipeline.config.max_length
        if hasattr(model, "eval"):
            model.eval()

        for i in range(0, len(prompts), batch_size):
            batch = prompts[i : i + batch_size]
            cleaned = [self.pipeline.preprocessor.process(p).cleaned for p in batch]
            encoded = tokenizer(
                cleaned,
                truncation=True,
                padding=True,
                max_length=max_length,
                return_tensors="pt",
            )
            # ONNX CUDA EP + Optimum: keep tensors on CUDA when available
            encoded = {k: v.to(device) for k, v in encoded.items()}
            with torch.no_grad():
                _ = model(**encoded)

    def run(
        self,
        prompts: list[str],
        binary_only: bool = True,
        warmup: int = 8,
        batch_size: int = 32,
    ) -> CompetitionBenchmarkResult:
        """Chạy inference theo batch, đo tổng wall-clock time."""
        clear_memory()
        self.warmup(prompts, warmup, batch_size=min(batch_size, 8))

        batch_latencies: list[float] = []
        total_start = time.perf_counter()

        for i in tqdm(range(0, len(prompts), batch_size), desc="Benchmark"):
            batch = prompts[i : i + batch_size]
            start = time.perf_counter()
            self._predict_batched(batch, batch_size=len(batch))
            elapsed_ms = (time.perf_counter() - start) * 1000
            per_item = elapsed_ms / len(batch)
            batch_latencies.extend([per_item] * len(batch))

        total_time = time.perf_counter() - total_start
        arr = np.array(batch_latencies)
        device = str(get_device("auto"))

        return CompetitionBenchmarkResult(
            num_prompts=len(prompts),
            total_time_seconds=round(total_time, 3),
            avg_latency_ms=round(float(np.mean(arr)), 3),
            p50_latency_ms=round(float(np.percentile(arr, 50)), 3),
            p95_latency_ms=round(float(np.percentile(arr, 95)), 3),
            p99_latency_ms=round(float(np.percentile(arr, 99)), 3),
            throughput_ips=round(len(prompts) / total_time, 2) if total_time > 0 else 0.0,
            memory_mb=round(get_memory_usage_mb(), 1),
            device=device,
            hardware_note="Measured locally — update if GPU CUDA available",
            input_file="",
            binary_only=binary_only,
            batch_size=batch_size,
            note="MiniLM binary-only, batched inference; latency proxy if using untrained head",
        )

    def run_from_csv(
        self,
        csv_path: str | Path,
        num_prompts: int = COMPETITION_NUM_PROMPTS,
        text_column: str = "prompt",
        binary_only: bool = True,
        batch_size: int = 32,
    ) -> CompetitionBenchmarkResult:
        path = Path(csv_path)
        if not path.exists():
            raise FileNotFoundError(
                f"Chưa có test set: {path}\n"
                "Chạy: python scripts/download_test_set.py"
            )
        prompts = load_prompts_from_csv(path, text_column, max_samples=num_prompts)
        logger.info("Benchmark %d prompts from %s (batch_size=%d)", len(prompts), path, batch_size)
        result = self.run(prompts, binary_only=binary_only, batch_size=batch_size)
        result.input_file = str(path)
        return result

    def save(self, result: CompetitionBenchmarkResult, output_path: str | Path) -> None:
        save_json(result.to_dict(), output_path)
        logger.info("Saved competition benchmark → %s", output_path)
