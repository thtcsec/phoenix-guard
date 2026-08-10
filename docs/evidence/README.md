# Evidence — dual-GPU latency & Colab quality

Artifacts mirrored from runnable measurements so slides/báo cáo stay auditable in git
(`.colab_result/` and most of `outputs/` remain gitignored).

| File | Source | What it proves |
|------|--------|----------------|
| `latency_colab_t4_3x.json` | `.colab_result/latency_3x.json` | Colab Tesla T4 · 3×10k · median **2.1338 ms** |
| `latency_colab_t4_median.json` | `.colab_result/latency_stats.json` | Selected median run |
| `latency_rtx4050_3x.json` | `outputs/submission/latency_local_3x.json` | Local RTX 4050 · median **1.8213 ms** |
| `quality_colab_10k.json` | `.colab_result/quality_metrics.json` | Colab 10k Macro F1 ≈ 0.9802 |
| `smoke_colab_7of7.json` | `.colab_result/smoke_test.json` | Colab smoke 7/7 |
| `run_summary_colab.json` | `.colab_result/run_summary.json` | Full Colab run bundle |

**Train (v4):** RTX 4050 Laptop · `configs/training/minilm_vong_bang_v4.yaml` · checkpoint `checkpoints/binary/best`.

**Full HSU quality (n=64,737):** Macro F1 **0.9811** — see `docs/bao_cao_vong_bang.md` (local evaluate, not the Colab 10k subset).

Reproduce latency locally:

```bash
# same protocol as notebook / local harness: warmup excluded, tokenize+forward, FP16, batch 32
python scripts/forensic_eval.py --checkpoint checkpoints/binary/best --threshold 0.90
```
