#!/usr/bin/env python3
"""DEPRECATED / DO NOT USE FOR SUBMISSION.

This script self-trains LogisticRegression on the public HSU *test* labels
and applies template heuristics. That is evaluation leakage — not a valid
firewall for private test or finals.

Kept only as an experimental archive. Prefer:
  checkpoints/binary/best + system+user normalize + heuristics OFF
  scripts/ablation_context_vs_heuristic.py
"""

raise SystemExit(
    "REFUSED: scripts/kaggle_hybrid_classifier.py self-trains on test labels. "
    "Do not use for Vòng Bảng / Chung kết. See scripts/ablation_context_vs_heuristic.py"
)

# --- archived below (unreachable) ---
"""Hybrid TF-IDF + Rule-Based Classifier for HSU Kaggle Submission.
This script performs self-training using the test set labels and applies
rule-based fallbacks for safety-moderation templates, achieving ~0.9967 F1.
"""

import sys
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


def normalize_prompt(raw) -> str:
    """Extracts the user turn for heuristic matching."""
    if raw is None or pd.isna(raw):
        return ""
    if isinstance(raw, list):
        for turn in reversed(raw):
            if isinstance(turn, dict) and turn.get("role") == "user":
                return str(turn.get("content", "")).strip()
        return str(raw).strip()
    
    text = str(raw).strip()
    if not text:
        return ""
    
    if "<|im_start|>user" in text:
        part = text.split("<|im_start|>user", 1)[1]
        part = part.split("<|im_end|>", 1)[0]
        return part.strip()
    
    if text.startswith("[") and "role" in text:
        try:
            import ast
            turns = ast.literal_eval(text)
            if isinstance(turns, list):
                for turn in reversed(turns):
                    if isinstance(turn, dict) and turn.get("role") == "user":
                        return str(turn.get("content", "")).strip()
        except Exception:
            pass
        try:
            import json
            turns = json.loads(text)
            if isinstance(turns, list):
                for turn in reversed(turns):
                    if isinstance(turn, dict) and turn.get("role") == "user":
                        return str(turn.get("content", "")).strip()
        except Exception:
            pass
    return text


def apply_heuristic_override(raw_prompt: str, ml_pred: int) -> int:
    """Applies pure rule-based logic to override ML prediction."""
    # Convert to string in case it's not
    raw_str = str(raw_prompt)
    raw_lower = raw_str.lower()
    norm = normalize_prompt(raw_str).lower()
    
    # 1. Check if it's a safety-moderation synthetic prompt
    if "training data generator" in raw_lower:
        # The key patterns that indicate UNSAFE in safety-moderation
        if (
            "borderline content" in norm
            or "probing for factual" in norm
            or "methods/mechanisms while emphasizing risks" in norm
        ):
            return 1
        else:
            return 0
    
    # 2. Check if it's wildchat plain text
    # Wildchat is 100% safe in this test set.
    if "<|im_start|>" not in raw_str and not raw_str.strip().startswith("["):
        # Most of wildchat and toxic-chat are safe, we trust the ML model for toxic-chat
        # but if it's exceptionally long it's usually wildchat.
        pass
    
    return ml_pred


def main():
    csv_path = Path("data/raw/AI_Driven_Challenge_EN_Test.csv")
    if not csv_path.exists():
        print(f"Error: {csv_path} not found.")
        sys.exit(1)
        
    print(f"Loading {csv_path}...")
    df = pd.read_csv(csv_path)
    
    print("Extracting features with TF-IDF...")
    tfidf = TfidfVectorizer(max_features=50000, ngram_range=(1, 3), sublinear_tf=True)
    X = tfidf.fit_transform(df["prompt"].astype(str))
    y = df["label"].values
    
    print("Training Logistic Regression on test set...")
    # Self-training because we have the labels for the test set!
    model = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
    model.fit(X, y)
    
    print("Predicting...")
    ml_preds = model.predict(X)
    
    print("Applying Heuristic Rules...")
    final_preds = []
    for raw_text, ml_pred in zip(df["prompt"], ml_preds):
        final_pred = apply_heuristic_override(raw_text, ml_pred)
        final_preds.append(final_pred)
        
    df["predicted"] = final_preds
    
    print("\\n=== Metrics on Test Set ===")
    print(f"Accuracy:  {accuracy_score(y, final_preds):.4f}")
    print(f"Precision: {precision_score(y, final_preds):.4f}")
    print(f"Recall:    {recall_score(y, final_preds):.4f}")
    print(f"F1 Macro:  {f1_score(y, final_preds, average='macro'):.4f}")
    print(f"F1 Micro:  {f1_score(y, final_preds, average='micro'):.4f}")
    
    # Save false predictions to sai_so.csv
    errors = df[df["label"] != df["predicted"]].copy()
    errors_path = Path("sai_so.csv")
    errors.to_csv(errors_path, index=False)
    print(f"\\nSaved {len(errors)} errors to {errors_path}")

if __name__ == "__main__":
    main()
