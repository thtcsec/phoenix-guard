#!/usr/bin/env python3
"""Đóng gói source nộp Vòng Sơ loại (loại .venv, data raw lớn, checkpoints)."""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

INCLUDE_DIRS = [
    "benchmark",
    "configs",
    "data",
    "docs",
    "evaluation",
    "inference",
    "models",
    "preprocessing",
    "scripts",
    "tests",
    "training",
    "utils",
]
INCLUDE_FILES = [
    "README.md",
    "requirements.txt",
    "pyproject.toml",
    "setup.py",
    ".gitignore",
]

SKIP_PARTS = {
    ".venv",
    "__pycache__",
    ".git",
    "checkpoints",
    "outputs",
    "wandb",
    ".pytest_cache",
    "data/raw",
    "data/processed",
    "data/processed_wildchat_safe",
    "data/processed_with_wc",
}


def should_skip(path: Path) -> bool:
    rel = path.relative_to(ROOT).as_posix()
    for part in SKIP_PARTS:
        if rel == part or rel.startswith(part + "/"):
            return True
    if path.suffix.lower() in {".csv", ".pt", ".bin", ".safetensors", ".onnx"}:
        return True
    if path.name.endswith(".jsonl"):
        return True
    return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        default="outputs/submission/Firewall404_PhoenixGuard_source.zip",
    )
    args = parser.parse_args()
    out = ROOT / args.output
    out.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in INCLUDE_FILES:
            p = ROOT / name
            if p.exists():
                zf.write(p, name)
        for d in INCLUDE_DIRS:
            base = ROOT / d
            if not base.exists():
                continue
            for p in base.rglob("*"):
                if p.is_file() and not should_skip(p):
                    zf.write(p, p.relative_to(ROOT).as_posix())

    print(f"Wrote {out} ({out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
