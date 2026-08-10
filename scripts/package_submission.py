#!/usr/bin/env python3
"""Đóng gói source nộp Vòng Bảng — allowlist sạch, fail nếu lộ claim/script cấm."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Chỉ những path này được vào ZIP nộp
ALLOWLIST = [
    "README.md",
    "requirements.txt",
    "pyproject.toml",
    ".gitignore",
    "slides.tex",
    "docs/EMAIL_VONG_BANG.txt",
    "docs/bao_cao_vong_bang.md",
    "docs/HUONG_DAN_VONG_BANG.md",
    "docs/IDEA_Tu.md",
    "docs/VONG_BANG_TRAIN.md",
    "docs/IDEA_Thang.md",
    "docs/evidence/README.md",
    "docs/evidence/latency_colab_t4_3x.json",
    "docs/evidence/latency_colab_t4_median.json",
    "docs/evidence/latency_rtx4050_3x.json",
    "docs/evidence/quality_colab_10k.json",
    "docs/evidence/run_summary_colab.json",
    "docs/evidence/smoke_colab_7of7.json",
    "notebooks/PhoenixGuard_VongBang_Colab.ipynb",
    "configs/config.yaml",
    "configs/model/minilm.yaml",
    "configs/dataset/hsu_test.yaml",
    "configs/dataset/combined_btc_vong_bang_v4.yaml",
    "configs/training/minilm_vong_bang_v4.yaml",
    "data/__init__.py",
    "data/base.py",
    "data/local_loaders.py",
    "data/collator.py",
    "evaluation/__init__.py",
    "evaluation/evaluator.py",
    "evaluation/metrics.py",
    "inference/__init__.py",
    "inference/pipeline.py",
    "inference/firewall.py",
    "inference/predict.py",
    "models/__init__.py",
    "models/classifier.py",
    "models/factory.py",
    "preprocessing/__init__.py",
    "preprocessing/cleaner.py",
    "preprocessing/language.py",
    "preprocessing/pipeline.py",
    "benchmark/__init__.py",
    "benchmark/competition.py",
    "scripts/evaluate.py",
    "scripts/forensic_eval.py",
    "scripts/package_submission.py",
    "utils/__init__.py",
    "utils/device.py",
    "utils/io.py",
    "utils/logging.py",
    "utils/types.py",
    "utils/config.py",
    "utils/seed.py",
]

# Path / token tuyệt đối không được xuất hiện trong ZIP
FORBIDDEN_PATH_SUBSTR = [
    "IDEA.md",
    "EMAIL_NOI_DUNG",
    "bao_cao_vong_so_loai",
    "ABLATION_CONTEXT",
    "kaggle_hybrid",
    "relabel_hsu",
    "competition_hybrid",
    "make_train_v2",
]

FORBIDDEN_CONTENT = re.compile(
    r"F1 Macro:\s*0\.9830|F1 Macro:\s*0\.9937|"
    r"Nộp Vòng Sơ loại",
    re.IGNORECASE,
)

# Files that must not contain wrong *current* submit claims
CONTENT_SCAN = {
    "docs/EMAIL_VONG_BANG.txt",
    "docs/bao_cao_vong_bang.md",
    "docs/HUONG_DAN_VONG_BANG.md",
    "docs/IDEA_Tu.md",
    "notebooks/PhoenixGuard_VongBang_Colab.ipynb",
}

CKPT_SHA_FILE = ROOT / "checkpoints" / "binary" / "best" / "model.safetensors"


def git_head() -> str:
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL
            )
            .decode()
            .strip()
        )
    except Exception:
        return "unknown"


def sha256_file(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def collect_files() -> list[Path]:
    files: list[Path] = []
    for rel in ALLOWLIST:
        p = ROOT / rel
        if not p.is_file():
            raise FileNotFoundError(f"Allowlist missing required file: {rel}")
        files.append(p)
    return files


def validate_no_forbidden(files: list[Path]) -> None:
    errors: list[str] = []
    for p in files:
        rel = p.relative_to(ROOT).as_posix()
        for bad in FORBIDDEN_PATH_SUBSTR:
            if bad in rel:
                errors.append(f"forbidden path: {rel} (matched {bad})")
        if rel in CONTENT_SCAN:
            text = p.read_text(encoding="utf-8", errors="replace")
            if rel == "docs/IDEA_Tu.md" and ("ghi **0.6856" in text or "F1 Macro: 0.6856" in text):
                errors.append(f"{rel}: still presents 0.6856 as current submit metric")
            m = FORBIDDEN_CONTENT.search(text)
            if m:
                errors.append(f"{rel}: forbidden token {m.group(0)!r}")
    if errors:
        raise SystemExit("Package blocked:\n- " + "\n- ".join(errors))


def main() -> None:
    parser = argparse.ArgumentParser(description="Package clean Vòng Bảng submission zip")
    parser.add_argument(
        "--output",
        default="outputs/submission/Firewall404_PhoenixGuard_source.zip",
    )
    args = parser.parse_args()
    out = ROOT / args.output
    out.parent.mkdir(parents=True, exist_ok=True)

    files = collect_files()
    validate_no_forbidden(files)

    ckpt_sha = sha256_file(CKPT_SHA_FILE)
    manifest = {
        "team": "Firewall404",
        "product": "Phoenix Guard",
        "round": "Vong Bang",
        "git_head": git_head(),
        "threshold": 0.90,
        "heuristics": False,
        "max_length": 256,
        "checkpoint_path": "checkpoints/binary/best",
        "checkpoint_sha256": ckpt_sha,
        "public_f1_macro": 0.9811,
        "forensic": "9/9",
        "latency_colab_t4_median_ms": 2.1338,
        "latency_rtx4050_median_ms": 1.8213,
        "deadline": "2026-08-12 17:00",
        "files": [p.relative_to(ROOT).as_posix() for p in files],
        "notes": [
            "Weights NOT in zip — locked Drive URL is in EMAIL + Colab notebook",
            "Official latency for scoring: Colab Tesla T4 median (docs/evidence/latency_colab_t4_3x.json)",
            "RTX 4050 median is local train/cross-check only (docs/evidence/latency_rtx4050_3x.json)",
        ],
    }

    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in files:
            zf.write(p, p.relative_to(ROOT).as_posix())
        zf.writestr("MANIFEST.json", json.dumps(manifest, indent=2, ensure_ascii=False))

    email_src = ROOT / "docs" / "EMAIL_VONG_BANG.txt"
    email_dst = out.parent / "EMAIL_VONG_BANG.txt"
    email_dst.write_text(email_src.read_text(encoding="utf-8"), encoding="utf-8")
    (out.parent / "MANIFEST.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"Wrote {out} ({out.stat().st_size / 1e6:.2f} MB, {len(files)} files + MANIFEST)")
    print(f"checkpoint_sha256={ckpt_sha}")
    print(f"email draft copied → {email_dst}")
    print("Ready: attach ZIP + bao_cao + notebook; send EMAIL_VONG_BANG.txt to fit@hoasen.edu.vn before 17:00 12/08/2026")


if __name__ == "__main__":
    main()
