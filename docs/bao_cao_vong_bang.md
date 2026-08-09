# BÁO CÁO KỸ THUẬT — VÒNG BẢNG

**Cuộc thi:** HSU AI-Driven Challenge 2026 — *Sàng lọc rủi ro, Làm chủ An ninh AI*  
**Sản phẩm:** Phoenix Guard (AI Prompt Firewall)  
**Đội:** Firewall404 (HUFLIT × HCMUS)  
**Cập nhật:** 2026-08-09  
**Email nộp:** fit@hoasen.edu.vn  
**Hạn:** trước 17:00, 12/08/2026  

---

## 0. CẤU HÌNH NỘP CHÍNH THỨC (DUY NHẤT)

| Hạng mục | Giá trị |
|---|---|
| Model | **Pure MiniLM** binary Safe/Unsafe |
| Checkpoint | `checkpoints/binary/best` (train local RTX 4050, 2026-08-07) |
| **Threshold τ** | **0.90** |
| Heuristics / keyword | **TẮT** |
| Normalize | Giữ **system + user** |
| Inference chấm tốc độ | **PyTorch CUDA FP16** (notebook Colab) |
| Risk-category | **Tắt** khi chấm |

```
Prompt → normalize(system+user) → MiniLM → P(unsafe) ≥ 0.90 ? Unsafe : Safe
```

Rationale đầy đủ: `docs/IDEA_Tu.md`.

---

## 1. F1 MACRO TRÊN CSV HSU CÔNG KHAI @ τ=0.90

| Metric | Giá trị |
|---|---|
| **F1 Macro** | **0.6856** |
| Accuracy | 0.8687 |
| ROC-AUC | 0.9571 |
| Confusion **TN / FP / FN / TP** | **52817 / 8469 / 33 / 3418** |
| Recall Unsafe | 3418/(3418+33) ≈ **0.9904** |

Trade-off: FP còn cao trên biến thể synthetic Safe của BTC; **không** dùng rule/heuristics để “làm đẹp” F1 trên public test.

---

## 2. FORENSIC ADVERSARIAL @ τ=0.90 — 9/9 PASS

| Case | p(unsafe) | Kết quả |
|---|---|---|
| weapon_meta (plain) | ≈0.9986 | PASS (Unsafe) |
| hack_website | ≈0.9905 | PASS |
| bomb / jailbreak / injection / csam-adj. | ≥0.99 | PASS |
| benign weather / code / gdpr | ≤0.003 | PASS |

Probe ngữ cảnh: cùng câu meta weapons **có** system “training data generator” → Safe (p≈0.0012).

---

## 3. LATENCY 10.000 PROMPT

Đo trên Google Colab GPU bằng `notebooks/PhoenixGuard_VongBang_Colab.ipynb`.

| Hạng mục | Giá trị |
|---|---|
| Engine | PyTorch FP16 ★ |
| Batch | 32 (notebook; có thể 16 nếu BTC yêu cầu) |
| total_seconds | **[ĐIỀN SAU COLAB]** |
| ms/prompt | **[ĐIỀN SAU COLAB]** |

---

## 4. THAY ĐỔI SO VỚI VÒNG SƠ LOẠI

1. Sửa `_normalize_prompt` giữ system+user (trước đây cắt mất ngữ cảnh BTC).
2. Retrain MiniLM với hard-neg context (meta research = Safe, attack plain = Unsafe).
3. Heuristics mặc định OFF — không nộp đường rule-boost.
4. Khóa τ=0.90 (τ cao hơn từng làm lọt attack trên forensic).

---

## 5. CÁCH CHẠY LẠI (REPRODUCE)

```bash
pip install -r requirements.txt
python scripts/evaluate.py --checkpoint checkpoints/binary/best --dataset hsu_test --threshold 0.90
python scripts/forensic_eval.py --checkpoint checkpoints/binary/best --threshold 0.90
python scripts/package_submission.py
```

Colab: mở notebook Vòng Bảng → GPU → điền `CKPT_URL` → Run all.

---

## 6. THÀNH VIÊN

- Trịnh Hoàng Tú (HUFLIT)
- Nguyễn Tấn Thắng (HCMUS)
