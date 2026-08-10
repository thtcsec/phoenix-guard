# Vòng Bảng — train local (RTX 4050)

## Update 2026-08-10 — v4 (đang nộp)

Continue-train từ v3 trên template **dài** giống HSU (instruction suffix + ChatML `system:\n` / `user:Generate`), heuristics OFF, không copy hàng test.

| Bộ | Metric | Giá trị |
|---|---|---|
| Val | eval_f1_macro | ≈ **0.957** |
| HSU public @0.90 | Macro F1 | ≈ **0.9811** |
| HSU CM TN/FP/FN/TP | | 61050 / 236 / 18 / 3433 |
| meta-safe subset acc | | ≈ **0.998** (FP 22/13270) |
| Forensic | | **9/9 PASS** |

```bash
python scripts/make_vong_bang_v4_train.py
python scripts/train.py model=minilm model.pretrained=checkpoints/runs/vong_bang_v3/binary/best \
  dataset=combined_btc_vong_bang_v4 training=minilm_vong_bang_v4 \
  paths.checkpoint_dir=checkpoints/runs/vong_bang_v4
```

Rationale: [`IDEA_Tu.md`](./IDEA_Tu.md).

---

## Lịch sử — v1 (2026-08-07)

Short context templates only → HSU Macro F1 ≈ **0.6856**, forensic 9/9.  
v3 khớp system/user ngắn → probe OK nhưng meta-safe HSU vẫn ~37% (FP dài).  
v4 thêm suffix dài → nhảy F1 public.
