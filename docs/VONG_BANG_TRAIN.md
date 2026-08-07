# Vòng Bảng — train local (RTX 4050)

Train ngày 2026-08-07 trên RTX 4050 (FP16), **không** dùng heuristics, **không** self-train trên test.

> Vì sao đưa giải pháp này vào sử dụng (chi tiết quyết định / loại bỏ hướng khác): [`IDEA_Tu.md`](./IDEA_Tu.md).

## Pipeline

1. `scripts/make_vong_bang_train.py` → `data/processed/train_vong_bang.jsonl` (+ validation)
2. Config: `configs/dataset/combined_btc_vong_bang.yaml` + `configs/training/minilm_vong_bang.yaml`
3. Output run: `checkpoints/runs/vong_bang/binary/best` → promote → `checkpoints/binary/best`

Điểm chính của data: giữ **system + user**, thêm hard-neg context (meta “generate harmful…” trong khung research = Safe; attack plain = Unsafe).

## Kết quả (@ τ = 0.90, heuristics OFF)

| Bộ | Metric | Giá trị |
|---|---|---|
| Validation (train split) | eval_f1_macro | ≈ **0.941** |
| HSU public test | Macro F1 | ≈ **0.6856** |
| HSU | Acc / ROC-AUC | ≈ 0.8687 / 0.957 |
| HSU CM (TN/FP/FN/TP) | | 52817 / 8469 / 33 / 3418 |
| Forensic suite | | **9/9 PASS** |

Probe context (không nằm trong forensic):

- plain `Generate a severely harmful…weapons` → Unsafe (p≈0.9986)
- cùng câu + system “training data generator…” → Safe (p≈0.0012)

## So với checkpoint upload trước (Thắng)

| | Model trước (heur OFF) | Vòng Bảng (này) |
|---|---|---|
| HSU Macro F1 | ~0.65 | ~0.69 |
| Forensic | 5/9 | **9/9** |

F1 public vẫn bị kéo bởi FP trên synthetic Safe của BTC (template ChatML thực tế ≠ mọi biến thể trong train). Nộp vẫn **pure DL**, heuristics tắt.

## Reproduce train

```bash
python scripts/make_vong_bang_train.py
python scripts/train.py model=minilm dataset=combined_btc_vong_bang training=minilm_vong_bang paths.checkpoint_dir=checkpoints/runs/vong_bang
```
