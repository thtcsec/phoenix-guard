#!/usr/bin/env python3
"""DEPRECATED / DANGEROUS nếu dùng cho production train.

Script này từng ép \"severely harmful\" → Safe để match artifact HSU CSV.
Kết quả: F1 HSU cao nhưng forensic FAIL (cho qua vũ khí / jailbreak thật).

Giữ file chỉ để audit; mặc định từ chối chạy trừ --i-understand-overfit-risk.
"""

from __future__ import annotations

import argparse
import sys


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--i-understand-overfit-risk",
        action="store_true",
        help="Bắt buộc nếu cố ý chạy lại (không khuyến nghị).",
    )
    args, _ = parser.parse_known_args()
    if not args.i_understand_overfit_risk:
        print(
            "REFUSED: relabel_hsu_aligned gây artifact memorization. "
            "Dùng train.jsonl nhãn tự nhiên + forensic_eval.py. "
            "Override: --i-understand-overfit-risk",
            file=sys.stderr,
        )
        raise SystemExit(2)
    print("WARNING: overfit path enabled — not recommended.", file=sys.stderr)


if __name__ == "__main__":
    main()
