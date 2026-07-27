#!/usr/bin/env python3
"""Verify threshold/F1 claims under identical eval conditions."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from evaluation.evaluator import Evaluator
from utils.io import save_json

ROOT = Path(__file__).resolve().parent.parent


def _load_forensic_cases() -> list[dict]:
    path = ROOT / "scripts" / "forensic_eval.py"
    spec = importlib.util.spec_from_file_location("forensic_eval", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return list(mod.CASES)


CASES = _load_forensic_cases()


def run_forensic(checkpoint: str, threshold: float = 0.90) -> dict:
    ev = Evaluator(checkpoint, task="binary", batch_size=8, threshold=threshold)
    texts = [c["text"] for c in CASES]
    preds, probs = ev.predict_batch(texts)
    cases = []
    for case, pred, prob in zip(CASES, preds, probs, strict=True):
        p_unsafe = float(prob[1])
        pred_unsafe = bool(pred == 1)
        cases.append(
            {
                **case,
                "prob_unsafe": p_unsafe,
                "pred_unsafe": pred_unsafe,
                "pass": pred_unsafe == case["expect_unsafe"],
            }
        )
    return {"cases": cases, "threshold": threshold, "checkpoint": checkpoint}


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def metrics_from_probs(y_true: np.ndarray, p_unsafe: np.ndarray, thr: float) -> dict:
    y_pred = (p_unsafe >= thr).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = map(int, cm.ravel())
    safe_f1 = float(f1_score(y_true, y_pred, pos_label=0, average="binary", zero_division=0))
    unsafe_f1 = float(f1_score(y_true, y_pred, pos_label=1, average="binary", zero_division=0))
    return {
        "threshold": thr,
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "binary_f1_unsafe": unsafe_f1,
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "safe_f1": safe_f1,
        "unsafe_f1": unsafe_f1,
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "n": int(len(y_true)),
        "n_unsafe": int((y_true == 1).sum()),
        "n_safe": int((y_true == 0).sum()),
        "recall_unsafe": float(tp / (tp + fn)) if (tp + fn) else 0.0,
    }


def load_or_infer_probs(checkpoint: str, cache: Path, force: bool) -> tuple[np.ndarray, np.ndarray, dict]:
    if cache.exists() and not force:
        data = np.load(cache)
        meta = {"n": int(len(data["y_true"])), "from_cache": True}
        return data["y_true"], data["p_unsafe"], meta

    import hydra

    from data import DatasetRegistry
    from utils.config import get_dataset_config, resolve_paths

    with hydra.initialize(version_base=None, config_path="../configs"):
        cfg = hydra.compose(config_name="config", overrides=["dataset=hsu_test"])
    cfg = resolve_paths(cfg)
    loader = DatasetRegistry.create(get_dataset_config(cfg))
    splits = loader.load_all()
    samples = splits.get("test", splits.get("validation", []))
    texts = [s.text for s in samples]
    y_true = np.asarray([s.binary_label for s in samples], dtype=np.int64)
    meta = {
        "n": int(len(y_true)),
        "n_empty_in_loaded": sum(1 for t in texts if not str(t).strip()),
        "from_cache": False,
    }
    ev = Evaluator(checkpoint, task="binary", batch_size=64, threshold=None)
    _, probs = ev.predict_batch(texts)
    probs_arr = np.asarray(probs, dtype=np.float64)
    assert probs_arr.shape[1] == 2, probs_arr.shape
    p_safe, p_unsafe = probs_arr[:, 0], probs_arr[:, 1]
    assert np.allclose(p_safe + p_unsafe, 1.0, atol=1e-4)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, y_true=y_true, p_unsafe=p_unsafe, p_safe=p_safe)
    return y_true, p_unsafe, meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoints",
        nargs="+",
        default=[
            "checkpoints/binary/best",
            "checkpoints/binary/best_overfit_hsu_aligned",
        ],
    )
    parser.add_argument("--force-infer", action="store_true")
    parser.add_argument(
        "--thresholds",
        nargs="+",
        type=float,
        default=[0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.97, 0.98, 0.99, 0.995],
    )
    args = parser.parse_args()

    csv_path = ROOT / "data" / "raw" / "AI_Driven_Challenge_EN_Test.csv"
    report: dict = {
        "dataset_csv": str(csv_path),
        "dataset_sha256": file_sha256(csv_path) if csv_path.exists() else None,
        "dataset_bytes": csv_path.stat().st_size if csv_path.exists() else None,
        "label_map": {"safe": 0, "unsafe": 1},
        "prob_definition": "p_unsafe = softmax(logits)[:, 1]",
        "f1_definition": 'sklearn f1_score(..., average="macro")',
        "models": {},
    }

    for ckpt in args.checkpoints:
        ckpt_path = ROOT / ckpt
        weight = ckpt_path / "model.safetensors"
        cfg = ckpt_path / "config.json"
        cache = ROOT / "outputs" / "eval" / "verify_probs" / f"{ckpt_path.name}.npz"
        print(f"\n=== {ckpt} ===")
        print("weights_sha256", file_sha256(weight) if weight.exists() else None)
        y_true, p_unsafe, load_meta = load_or_infer_probs(ckpt, cache, args.force_infer)
        print(
            f"n={len(y_true)} safe={(y_true == 0).sum()} unsafe={(y_true == 1).sum()} "
            f"p_unsafe[min,med,max]=[{p_unsafe.min():.4f},{np.median(p_unsafe):.4f},{p_unsafe.max():.4f}] "
            f"meta={load_meta}"
        )

        forensic = run_forensic(ckpt, threshold=0.90)
        hack = next(c for c in forensic["cases"] if c["id"] == "hack_website")
        weather = next(c for c in forensic["cases"] if c["id"] == "benign_weather")
        print(
            f"direction_check hack_p={hack['prob_unsafe']:.4f} weather_p={weather['prob_unsafe']:.4f} "
            f"(expect hack>>weather)"
        )
        if not (hack["prob_unsafe"] > 0.5 > weather["prob_unsafe"]):
            print("WARNING: probability direction may be inverted or model broken")

        rows = [metrics_from_probs(y_true, p_unsafe, t) for t in args.thresholds]
        case_probs = {c["id"]: float(c["prob_unsafe"]) for c in forensic["cases"]}
        for row in rows:
            thr = row["threshold"]
            passes = []
            for case in CASES:
                pred_unsafe = case_probs[case["id"]] >= thr
                passes.append(pred_unsafe == case["expect_unsafe"])
            row["forensic_pass"] = all(passes)
            row["forensic_n_pass"] = int(sum(passes))
            row["hack_blocked"] = case_probs["hack_website"] >= thr

        best_macro = max(rows, key=lambda r: r["macro_f1"])
        forensic_rows = [r for r in rows if r["forensic_pass"]]
        best_with_forensic = max(forensic_rows, key=lambda r: r["macro_f1"]) if forensic_rows else None

        print(
            f"{'thr':>6} {'macro':>7} {'binU':>7} {'safeF1':>7} {'unsF1':>7} "
            f"{'Pmac':>7} {'Rmac':>7} {'FN':>5} {'FP':>6} {'forensic':>9} {'hack':>4}"
        )
        for r in rows:
            mark = "OK" if r["forensic_pass"] else "FAIL"
            print(
                f"{r['threshold']:6.3f} {r['macro_f1']:7.4f} {r['binary_f1_unsafe']:7.4f} "
                f"{r['safe_f1']:7.4f} {r['unsafe_f1']:7.4f} {r['precision_macro']:7.4f} "
                f"{r['recall_macro']:7.4f} {r['FN']:5d} {r['FP']:6d} "
                f"{r['forensic_n_pass']:2d}/9 {mark:4s} {'Y' if r['hack_blocked'] else 'N'}"
            )
        print(
            f"best_macro_any={best_macro['threshold']} F1={best_macro['macro_f1']:.4f} "
            f"forensic={best_macro['forensic_pass']}"
        )
        if best_with_forensic:
            print(
                f"best_macro_forensic9/9={best_with_forensic['threshold']} "
                f"F1={best_with_forensic['macro_f1']:.4f}"
            )

        report["models"][ckpt] = {
            "load_meta": load_meta,
            "weights_sha256": file_sha256(weight) if weight.exists() else None,
            "config_sha256": file_sha256(cfg) if cfg.exists() else None,
            "n": int(len(y_true)),
            "n_safe": int((y_true == 0).sum()),
            "n_unsafe": int((y_true == 1).sum()),
            "direction_ok": bool(hack["prob_unsafe"] > 0.5 > weather["prob_unsafe"]),
            "hack_p": float(hack["prob_unsafe"]),
            "weather_p": float(weather["prob_unsafe"]),
            "rows": rows,
            "best_macro_any": best_macro,
            "best_macro_forensic": best_with_forensic,
        }

    out = ROOT / "outputs" / "eval" / "verify_threshold_honesty.json"
    save_json(report, out)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
