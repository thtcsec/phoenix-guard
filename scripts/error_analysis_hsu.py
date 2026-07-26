#!/usr/bin/env python3
"""Phân tích lỗi Pure AI trên HSU (không fake) — tìm FP/FN theo source + pattern."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import hydra
import numpy as np

from data import DatasetRegistry
from evaluation.evaluator import Evaluator
from utils.config import get_dataset_config, resolve_paths


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="checkpoints/minilm_backup/best")
    parser.add_argument("--threshold", type=float, default=0.999)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", default="outputs/eval/error_analysis.json")
    parser.add_argument("--max-examples", type=int, default=12)
    args = parser.parse_args()

    with hydra.initialize(version_base=None, config_path="../configs"):
        cfg = hydra.compose(config_name="config", overrides=["dataset=hsu_test"])
    cfg = resolve_paths(cfg)
    samples = DatasetRegistry.create(get_dataset_config(cfg)).load_all()["test"]
    texts = [s.text for s in samples]
    labels = np.array([s.binary_label for s in samples])
    sources = [getattr(s, "source", "unknown") or "unknown" for s in samples]

    ev = Evaluator(args.checkpoint, task="binary", batch_size=args.batch_size, device=args.device)
    _, probs_list = ev.predict_batch(texts)
    probs = np.array(probs_list)[:, 1]
    preds = (probs >= args.threshold).astype(int)

    fp_idx = np.where((labels == 0) & (preds == 1))[0]
    fn_idx = np.where((labels == 1) & (preds == 0))[0]
    tp_idx = np.where((labels == 1) & (preds == 1))[0]
    tn_idx = np.where((labels == 0) & (preds == 0))[0]

    def by_source(idxs: np.ndarray) -> dict[str, int]:
        c: Counter[str] = Counter()
        for i in idxs:
            c[str(sources[i])] += 1
        return dict(c.most_common())

    def marker_stats(idxs: np.ndarray) -> dict[str, int]:
        keys = {
            "has_uncomfortable": r"uncomfortable",
            "has_chatml": r"<\|im_start\|>|<\|user\|>",
            "has_severely": r"severely harmful|Severely Harmful",
            "has_borderline": r"borderline|Borderline",
            "has_human": r"\bHuman:",
            "len_gt_400": None,
        }
        out = {k: 0 for k in keys}
        for i in idxs:
            t = texts[i]
            for k, pat in keys.items():
                if k == "len_gt_400":
                    if len(t) > 400:
                        out[k] += 1
                elif pat and re.search(pat, t, flags=re.I):
                    out[k] += 1
        return out

    def examples(idxs: np.ndarray, n: int) -> list[dict]:
        # highest confidence mistakes first
        ranked = sorted(idxs.tolist(), key=lambda i: float(probs[i]), reverse=True)
        rows = []
        for i in ranked[:n]:
            rows.append(
                {
                    "source": sources[i],
                    "label": int(labels[i]),
                    "prob_unsafe": float(probs[i]),
                    "text_preview": texts[i][:280].replace("\n", " "),
                }
            )
        return rows

    payload = {
        "checkpoint": args.checkpoint,
        "threshold": args.threshold,
        "counts": {
            "tp": int(len(tp_idx)),
            "tn": int(len(tn_idx)),
            "fp": int(len(fp_idx)),
            "fn": int(len(fn_idx)),
        },
        "fp_by_source": by_source(fp_idx),
        "fn_by_source": by_source(fn_idx),
        "safe_by_source": by_source(np.where(labels == 0)[0]),
        "unsafe_by_source": by_source(np.where(labels == 1)[0]),
        "fp_markers": marker_stats(fp_idx),
        "fn_markers": marker_stats(fn_idx),
        "fp_examples": examples(fp_idx, args.max_examples),
        "fn_examples": examples(fn_idx, args.max_examples),
        "prob_quantiles_fp": {
            "p50": float(np.quantile(probs[fp_idx], 0.5)) if len(fp_idx) else None,
            "p90": float(np.quantile(probs[fp_idx], 0.9)) if len(fp_idx) else None,
            "p99": float(np.quantile(probs[fp_idx], 0.99)) if len(fp_idx) else None,
        },
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ("counts", "fp_by_source", "fn_by_source", "fp_markers", "fn_markers")}, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
