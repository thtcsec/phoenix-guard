#!/usr/bin/env python3
"""Chuẩn bị và gộp 4 dataset BTC thành tập huấn luyện thống nhất."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from data.merge import export_merged_stats, merge_datasets, samples_to_jsonl
from utils.logging import setup_logging

# 4 nguồn BTC yêu cầu cuộc thi
BTC_TRAIN_DATASETS = [
    "beavertails",
    "toxicchat",
    "wildchat",
    "safety_benchmark",
]

# HSU test CSV — KHÔNG gộp vào train, chỉ evaluate/benchmark
HSU_TEST_FILE = "data/raw/AI_Driven_Challenge_EN_Test.csv"


def load_dataset_config(name: str, config_dir: Path, overrides: dict | None = None) -> dict:
    path = config_dir / "dataset" / f"{name}.yaml"
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    raw["name"] = name
    if overrides:
        raw.update(overrides)
    return raw


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Gộp 4 dataset BTC (BeaverTails, WildChat, ToxicChat, Safety Benchmark)"
    )
    parser.add_argument(
        "--datasets",
        type=str,
        default=",".join(BTC_TRAIN_DATASETS),
        help="4 nguồn BTC, mặc định: beavertails,toxicchat,wildchat,safety_benchmark",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/processed",
        help="Thư mục output JSONL + stats",
    )
    parser.add_argument("--balance", action="store_true", help="Cân bằng safe/unsafe tập train")
    parser.add_argument(
        "--max-wildchat",
        type=int,
        default=30000,
        help="Giới hạn WildChat (1M quá lớn, mặc định 30k)",
    )
    parser.add_argument(
        "--max-safety",
        type=int,
        default=50000,
        help="Giới hạn Safety Moderation Benchmark train split",
    )
    args = parser.parse_args()
    setup_logging()

    config_dir = Path(__file__).resolve().parent.parent / "configs"
    dataset_names = [d.strip() for d in args.datasets.split(",") if d.strip()]
    configs = []

    for name in dataset_names:
        overrides: dict = {}
        if name == "wildchat":
            overrides["max_samples"] = args.max_wildchat
        if name == "safety_benchmark":
            overrides["max_samples"] = args.max_safety
        configs.append(load_dataset_config(name, config_dir, overrides))

    merged = merge_datasets(configs, balance=args.balance)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for split_name, samples in merged.items():
        if samples:
            samples_to_jsonl(samples, out_dir / f"{split_name}.jsonl")

    stats = export_merged_stats(merged, out_dir / "stats.json")

    print(f"\n==> Đã gộp {len(dataset_names)} dataset BTC → {out_dir.resolve()}")
    for split, s in stats.items():
        if s["total"]:
            print(f"  {split}: {s['total']:,} (safe={s['safe']:,}, unsafe={s['unsafe']:,})")
            for src, cnt in sorted(s["sources"].items()):
                print(f"    - {src}: {cnt:,}")

    hsu_path = Path(HSU_TEST_FILE)
    if hsu_path.exists():
        print(f"\n✓ Test set HSU riêng (không gộp train): {hsu_path.resolve()}")
    else:
        print(f"\n⚠ Chưa có test set HSU tại {hsu_path} — dùng cho evaluate sau khi train")


if __name__ == "__main__":
    main()
