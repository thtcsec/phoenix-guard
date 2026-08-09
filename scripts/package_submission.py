#!/usr/bin/env python3
"""Đóng gói source nộp Vòng Bảng (sạch: không .venv / pycache / data lớn / weights)."""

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
    "notebooks",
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
    "IDEA.md",
]

SKIP_DIR_NAMES = {
    ".venv",
    "__pycache__",
    ".git",
    ".pytest_cache",
    ".ruff_cache",
    "checkpoints",
    "outputs",
    "wandb",
    "egg-info",
    ".ipynb_checkpoints",
}
SKIP_PATH_PREFIXES = (
    "data/raw",
    "data/processed",
    "data/processed_wildchat_safe",
    "data/processed_with_wc",
)
SKIP_SUFFIXES = {".csv", ".pt", ".bin", ".safetensors", ".onnx", ".pyc", ".pyo"}
SKIP_NAMES = {
    "Firewall404_PhoenixGuard_source(Thang).zip",
    "prompts.csv",
}


def should_skip(path: Path) -> bool:
    rel = path.relative_to(ROOT).as_posix()
    parts = set(path.parts)
    if parts & SKIP_DIR_NAMES:
        return True
    if any(rel == p or rel.startswith(p + "/") for p in SKIP_PATH_PREFIXES):
        return True
    if path.suffix.lower() in SKIP_SUFFIXES:
        return True
    if path.name.endswith(".jsonl"):
        return True
    if path.name in SKIP_NAMES or "egg-info" in rel:
        return True
    # ZIP cũ / submission rác ở root
    if path.suffix.lower() == ".zip" and path.parent == ROOT:
        return True
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Package Vòng Bảng source zip")
    parser.add_argument(
        "--output",
        default="outputs/submission/Firewall404_PhoenixGuard_source.zip",
    )
    args = parser.parse_args()
    out = ROOT / args.output
    out.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in INCLUDE_FILES:
            p = ROOT / name
            if p.exists() and p.is_file() and not should_skip(p):
                zf.write(p, name)
                count += 1
        for d in INCLUDE_DIRS:
            base = ROOT / d
            if not base.exists():
                continue
            for p in base.rglob("*"):
                if p.is_file() and not should_skip(p):
                    zf.write(p, p.relative_to(ROOT).as_posix())
                    count += 1

    # Always drop a copy of the Vòng Bảng email next to the zip
    email_src = ROOT / "docs" / "EMAIL_VONG_BANG.txt"
    email_dst = out.parent / "EMAIL_VONG_BANG.txt"
    if email_src.exists():
        email_dst.write_text(email_src.read_text(encoding="utf-8"), encoding="utf-8")

    print(f"Wrote {out} ({out.stat().st_size / 1e6:.2f} MB, {count} files)")
    print("Checklist trong zip:")
    print("  - docs/EMAIL_VONG_BANG.txt")
    print("  - docs/bao_cao_vong_bang.md")
    print("  - docs/HUONG_DAN_VONG_BANG.md")
    print("  - docs/IDEA_Tu.md")
    print("  - notebooks/PhoenixGuard_VongBang_Colab.ipynb")
    print("Nhớ: upload checkpoint riêng (Drive/HF) — không nằm trong zip.")
    print("Nhớ: điền latency Colab vào EMAIL + bao_cao trước khi gửi fit@hoasen.edu.vn")


if __name__ == "__main__":
    main()
