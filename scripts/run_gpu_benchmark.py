#!/usr/bin/env python3
"""Chạy benchmark 10k trên GPU với cấu hình an toàn cho RTX 4050 6GB."""

from __future__ import annotations

import gc
import os
import subprocess
import sys
from pathlib import Path


def main() -> None:
    # Giới hạn VRAM ~75% để không đụng OOM khi laptop còn UI/Cursor
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    root = Path(__file__).resolve().parent.parent
    python = sys.executable
    ckpt = root / "checkpoints" / "latency_proxy" / "minilm"
    if not (ckpt / "config.json").exists():
        print("Chưa có latency proxy — đang export MiniLM...")
        subprocess.check_call(
            [python, str(root / "scripts" / "export_latency_proxy.py"), "--output", str(ckpt)],
            cwd=root,
        )

    # Smoke: xác nhận CUDA trước khi chạy dài
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("CUDA không khả dụng. Cài torch cu124 vào .venv trước.")

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    torch.cuda.empty_cache()
    gc.collect()

    # batch 16 + FP16: an toàn cho 6GB (MiniLM rất nhỏ, dư headroom)
    cmd = [
        python,
        str(root / "scripts" / "competition_benchmark.py"),
        "--binary-checkpoint",
        str(ckpt),
        "--binary-only",
        "--num-prompts",
        "10000",
        "--batch-size",
        "16",
        "--device",
        "cuda",
        "--fp16",
        "--output",
        str(root / "outputs" / "benchmark" / "competition_10k.json"),
    ]
    print("Running:", " ".join(cmd))
    subprocess.check_call(cmd, cwd=root)


if __name__ == "__main__":
    main()
