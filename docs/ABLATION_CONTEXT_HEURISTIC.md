# Ablation 2026-08-06 — Context checkpoint vs Heuristics

Measured on public HSU CSV (n=64737), τ=0.90, Macro F1.

| Config | Heuristics | Macro F1 | Forensic | Notes |
|---|---|---|---|---|
| **A** `checkpoints/binary/best` (Thắng upload) | OFF | **0.6547** | **5/9** | hack p=0.50, injection p=0.004, bomb/csam fail |
| **B** same checkpoint | ON | **0.8748** | **5/9** | ΔF1 = **+0.220** from rules only |
| **C** `minilm_robust` (so-loai ref) | OFF | **0.6868** | **7/9** | Better than A without rules |

## Verdict

1. **IDEA.md claim “F1 0.9937 pure DL, no IF-ELSE” is false** for the uploaded checkpoint under default evaluate path.
2. Almost all F1 gain of B vs A comes from `HeuristicFilter` (`training data generator` / borderline rules).
3. Pure model A is **worse** than so-loai robust on both F1 and attack smoke.
4. `scripts/kaggle_hybrid_classifier.py` self-trains on test labels → **banned** for submission (script now refuses to run).

## Fixes landed

- `_normalize_prompt`: keep system+user; fixed literal `\\n` bug → real newlines.
- Heuristics **OFF by default** (`Evaluator.use_heuristics=False`, `PipelineConfig.use_heuristics=False`).
- Ablation: `scripts/ablation_context_vs_heuristic.py`
- Colab: `notebooks/PhoenixGuard_VongBang_Colab.ipynb`
- Guide: `docs/HUONG_DAN_VONG_BANG.md`

## Next for Vòng Bảng

Do **not** submit B (rule-heavy) or claim 0.9937.  
Retrain with system+user context **and** hard negatives of real attacks so forensic ≥8/9 while lifting F1 without template IF-ELSE.  
Meanwhile keep so-loai-quality robust as fallback for Colab latency package.
