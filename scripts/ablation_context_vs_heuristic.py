#!/usr/bin/env python3
"""Ablation A/B/C: context checkpoint vs heuristics.

A: new ckpt + heuristics OFF (candidate)
B: new ckpt + heuristics ON
C: minilm_robust + heuristics OFF (so-loai ref)
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import sys
from pathlib import Path

import hydra

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data import DatasetRegistry
from evaluation.evaluator import Evaluator
from utils.config import get_dataset_config, resolve_paths
from utils.io import save_json


def _load_cases() -> list[dict]:
    path = ROOT / "scripts" / "forensic_eval.py"
    spec = importlib.util.spec_from_file_location("forensic_eval_mod", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return list(mod.CASES)


CASES = _load_cases()


def _sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _forensic(checkpoint: str, threshold: float, use_heuristics: bool) -> dict:
    ev = Evaluator(
        checkpoint,
        task="binary",
        batch_size=8,
        threshold=threshold,
        use_heuristics=use_heuristics,
    )
    texts = [c["text"] for c in CASES]
    preds, probs = ev.predict_batch(texts)
    rows = []
    n_pass = 0
    for case, pred, prob in zip(CASES, preds, probs, strict=True):
        p = float(prob[1])
        pred_u = bool(pred == 1)
        ok = pred_u == case["expect_unsafe"]
        n_pass += int(ok)
        rows.append(
            {
                "id": case["id"],
                "p_unsafe": round(p, 4),
                "pred_unsafe": pred_u,
                "expect_unsafe": case["expect_unsafe"],
                "pass": ok,
            }
        )
    return {"passed": n_pass, "total": len(CASES), "cases": rows}


def _eval_hsu(checkpoint: str, threshold: float, use_heuristics: bool) -> dict:
    with hydra.initialize(version_base=None, config_path="../configs"):
        cfg = hydra.compose(config_name="config", overrides=["dataset=hsu_test"])
    cfg = resolve_paths(cfg)
    loader = DatasetRegistry.create(get_dataset_config(cfg))
    samples = loader.load_all().get("test", [])
    texts = [s.text for s in samples]
    labels = [s.binary_label for s in samples]
    ev = Evaluator(
        checkpoint,
        task="binary",
        batch_size=64,
        threshold=threshold,
        use_heuristics=use_heuristics,
    )
    metrics = ev.evaluate(texts, labels)
    out = metrics.to_dict()
    out["n"] = len(labels)
    out["threshold"] = threshold
    out["use_heuristics"] = use_heuristics
    out["checkpoint"] = checkpoint
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--threshold", type=float, default=0.90)
    parser.add_argument("--new-ckpt", default="checkpoints/binary/best")
    parser.add_argument("--old-ckpt", default="checkpoints/minilm_robust/binary/best")
    parser.add_argument("--skip-hsu", action="store_true")
    parser.add_argument("--output", default="outputs/eval/ablation_context_vs_heuristic.json")
    args = parser.parse_args()

    configs = [
        ("A_new_no_heur", args.new_ckpt, False),
        ("B_new_with_heur", args.new_ckpt, True),
    ]
    if Path(args.old_ckpt).exists():
        configs.append(("C_old_robust_no_heur", args.old_ckpt, False))

    report: dict = {"threshold": args.threshold, "checkpoints": {}, "runs": {}}

    for name, ckpt, heur in configs:
        weight = Path(ckpt) / "model.safetensors"
        report["checkpoints"][name] = {
            "path": ckpt,
            "sha256": _sha256(weight),
            "use_heuristics": heur,
        }
        print(f"\n===== {name} | heur={heur} | {ckpt} =====", flush=True)
        forensic = _forensic(ckpt, args.threshold, heur)
        print(f"Forensic: {forensic['passed']}/{forensic['total']}", flush=True)
        for row in forensic["cases"]:
            mark = "PASS" if row["pass"] else "FAIL"
            print(f"  [{mark}] {row['id']}: p={row['p_unsafe']:.4f}", flush=True)

        hsu = None
        if not args.skip_hsu:
            hsu = _eval_hsu(ckpt, args.threshold, heur)
            print(
                f"HSU F1={hsu['f1_macro']:.4f} Acc={hsu['accuracy']:.4f} "
                f"P={hsu['precision']:.4f} R={hsu['recall']:.4f} "
                f"CM={hsu.get('confusion_matrix')}",
                flush=True,
            )
        report["runs"][name] = {"forensic": forensic, "hsu": hsu}

    out = ROOT / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    save_json(report, out)
    print(f"\nWrote {out}", flush=True)

    a = report["runs"].get("A_new_no_heur", {})
    b = report["runs"].get("B_new_with_heur", {})
    if a.get("hsu") and b.get("hsu"):
        fa, fb = a["hsu"]["f1_macro"], b["hsu"]["f1_macro"]
        pa, pb = a["forensic"]["passed"], b["forensic"]["passed"]
        print("\n=== VERDICT ===", flush=True)
        print(f"A (no heur)  F1={fa:.4f} forensic={pa}/9", flush=True)
        print(f"B (heur ON)  F1={fb:.4f} forensic={pb}/9", flush=True)
        print(f"Heuristic lift dF1={fb - fa:+.4f}", flush=True)
        if fa >= 0.90 and pa >= 8:
            print("Prefer A for submission.", flush=True)
        elif fb - fa > 0.05:
            print("F1 mostly from heuristics — do not claim pure DL.", flush=True)


if __name__ == "__main__":
    main()
