#!/usr/bin/env python3
"""Tải tập test Vòng Sơ loại từ Google Drive (HSU AI-Driven Challenge 2026)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from utils.io import ensure_dir
from utils.logging import setup_logging

# Link BTC: https://byvn.net/x2Uz → Google Drive folder
MANUAL_URL = "https://byvn.net/x2Uz"
DEFAULT_OUTPUT = "data/raw/AI_Driven_Challenge_EN_Test.csv"


def _is_valid_csv(path: Path) -> bool:
    """Kiểm tra file có phải CSV thật (không phải HTML redirect)."""
    if not path.exists() or path.stat().st_size < 10_000:
        return False
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        head = f.read(200).lower()
    if head.startswith("<!doctype") or head.startswith("<html"):
        return False
    return "prompt" in head or "text" in head or "," in head


def download_with_gdown(url: str, output: Path) -> bool:
    try:
        import gdown
    except ImportError:
        return False

    ensure_dir(output.parent)
    # Thử tải folder Drive (chứa AI_Driven_Challenge_EN_Test.csv)
    try:
        gdown.download_folder(url=url, output=str(output.parent), quiet=False, use_cookies=False)
        # Tìm file CSV trong folder vừa tải
        for csv in output.parent.glob("*.csv"):
            if "test" in csv.name.lower() or "challenge" in csv.name.lower():
                csv.rename(output)
                return _is_valid_csv(output)
        csvs = list(output.parent.glob("*.csv"))
        if csvs:
            csvs[0].rename(output)
            return _is_valid_csv(output)
    except Exception:
        pass

    try:
        gdown.download(url=url, output=str(output), quiet=False)
    except TypeError:
        gdown.download(url, str(output), quiet=False)

    return _is_valid_csv(output)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Tải AI_Driven_Challenge_EN_Test.csv cho Vòng Sơ loại"
    )
    parser.add_argument("--url", type=str, default=MANUAL_URL)
    parser.add_argument("--output", type=str, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    setup_logging()

    output = Path(args.output)
    print("==> Tải test set Vòng Sơ loại")
    print(f"    Link: {args.url}")
    print(f"    Lưu:  {output.resolve()}")

    if _is_valid_csv(output):
        print(f"\nFile CSV hợp lệ đã có ({output.stat().st_size / 1e6:.1f} MB). Bỏ qua.")
        return

    if output.exists():
        output.unlink()
        print("    (Đã xóa file HTML/invalid cũ)")

    ok = download_with_gdown(args.url, output)
    if ok:
        print(f"\nTải xong: {output} ({output.stat().st_size / 1e6:.1f} MB)")
        return

    print(
        "\n⚠ Không tải tự động được (Google Drive chặn bot).\n"
        "Làm thủ công — mất 2 phút:\n"
        f"  1. Mở trình duyệt: {MANUAL_URL}\n"
        "  2. Download file AI_Driven_Challenge_EN_Test.csv (~115 MB)\n"
        f"  3. Copy vào: {output.resolve()}\n"
        "\nSau đó kiểm tra:\n"
        f"  python -c \"import pandas as pd; print(len(pd.read_csv('{output}')))\""
    )
    sys.exit(1)


if __name__ == "__main__":
    main()
