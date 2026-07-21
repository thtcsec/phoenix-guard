"""Benchmark theo format cuộc thi HSU — latency trên N prompt thực tế."""

from __future__ import annotations

import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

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

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_prompts_from_csv(
    path: str | Path,
    text_column: str = "prompt",
    max_samples: int | None = None,
) -> list[str]:
    """Đọc prompt từ CSV test set BTC."""
    df = pd.read_csv(path)
    # Tự detect cột text phổ biến
    if text_column not in df.columns:
        for candidate in ("prompt", "text", "user_input", "content", "question"):
            if candidate in df.columns:
                text_column = candidate
                break
        else:
            raise ValueError(f"Không tìm thấy cột text trong {list(df.columns)}")

    prompts = df[text_column].astype(str).tolist()
    if max_samples and len(prompts) > max_samples:
        prompts = prompts[:max_samples]
    return prompts


class CompetitionBenchmarkRunner:
    """Đo latency trên file CSV thật — format báo cáo Vòng Sơ loại."""

    def __init__(self, pipeline: InferencePipeline) -> None:
        self.pipeline = pipeline

    def warmup(self, prompts: list[str], n: int = 10) -> None:
        for p in prompts[:n]:
            self.pipeline.predict(p)

    def run(
        self,
        prompts: list[str],
        binary_only: bool = False,
        warmup: int = 10,
    ) -> CompetitionBenchmarkResult:
        """Chạy inference tuần tự trên toàn bộ prompt, đo tổng thời gian."""
        clear_memory()
        self.warmup(prompts, warmup)

        # Tạm tắt risk classifier nếu chỉ benchmark binary (nhanh hơn)
        original_risk = self.pipeline.risk_model
        if binary_only:
            self.pipeline.risk_model = None
            self.pipeline.risk_tokenizer = None

        latencies: list[float] = []
        total_start = time.perf_counter()

        for prompt in prompts:
            start = time.perf_counter()
            self.pipeline.predict(prompt)
            latencies.append((time.perf_counter() - start) * 1000)

        total_time = time.perf_counter() - total_start

        if binary_only:
            self.pipeline.risk_model = original_risk

        arr = np.array(latencies)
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
            hardware_note="RTX 4050 Laptop 6GB / i7-13620H / 16GB RAM",
            input_file="",
            binary_only=binary_only,
        )

    def run_from_csv(
        self,
        csv_path: str | Path,
        num_prompts: int = COMPETITION_NUM_PROMPTS,
        text_column: str = "prompt",
        binary_only: bool = False,
    ) -> CompetitionBenchmarkResult:
        path = Path(csv_path)
        if not path.exists():
            raise FileNotFoundError(
                f"Chưa có test set: {path}\n"
                "Chạy: python scripts/download_test_set.py"
            )
        prompts = load_prompts_from_csv(path, text_column, max_samples=num_prompts)
        logger.info("Benchmark %d prompts from %s", len(prompts), path)
        result = self.run(prompts, binary_only=binary_only)
        result.input_file = str(path)
        return result

    def save(self, result: CompetitionBenchmarkResult, output_path: str | Path) -> None:
        save_json(result.to_dict(), output_path)
        logger.info("Saved competition benchmark → %s", output_path)
