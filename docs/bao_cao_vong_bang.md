# BÁO CÁO KỸ THUẬT — VÒNG BẢNG

**Cuộc thi:** HSU AI-Driven Challenge 2026 — *Sàng lọc rủi ro, Làm chủ An ninh AI*  
**Sản phẩm:** Phoenix Guard (AI Prompt Firewall)  
**Đội:** Firewall404 (HUFLIT × HCMUS)  
**Cập nhật:** 2026-08-10  
**Email nộp:** fit@hoasen.edu.vn  
**Hạn:** trước 17:00, 12/08/2026  

---

## 0. CẤU HÌNH NỘP CHÍNH THỨC (DUY NHẤT)

| Hạng mục | Giá trị |
|---|---|
| Model | **Pure MiniLM** binary Safe/Unsafe |
| Checkpoint | `checkpoints/binary/best` (train local RTX 4050 **v4**, 2026-08-10) |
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
| **F1 Macro** | **0.9811** |
| Accuracy | 0.9961 |
| ROC-AUC | 0.9996 |
| Confusion **TN / FP / FN / TP** | **61050 / 236 / 18 / 3433** |
| Recall Unsafe | 3433/(3433+18) ≈ **0.9948** |

Train v4: long HSU-like instruction suffixes + ChatML normalize quirks; continue từ v3; heuristics OFF; không copy hàng test.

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

### 3.1. Số nộp chính — Google Colab Tesla T4

Đo bằng `notebooks/PhoenixGuard_VongBang_Colab.ipynb`.  
Checkpoint Drive: https://drive.google.com/file/d/1L28FywenJGDnkuF80bom8jUUZZXpYNwP/view?usp=sharing  

| Hạng mục | Giá trị |
|---|---|
| Engine | PyTorch CUDA **FP16** ★ |
| GPU | Tesla T4 |
| Batch / max_length | 32 / 256 |
| Runs (seconds) | 21.4848 / 20.3540 / 21.3377 |
| **Median total_seconds** | **21.3377** |
| **Median ms/prompt** | **2.1338** |
| Median throughput | **468.65 ips** |
| Protocol | warmup excluded; tokenize+forward included; model-load excluded |
| Heuristics | OFF |

### 3.2. Đối chiếu — RTX 4050 local (3 runs, median)

| Run | total_seconds | ms/prompt |
|---|---|---|
| 1 | 19.2482 | 1.9248 |
| 2 | 17.0073 | 1.7007 |
| 3 | 18.2130 | 1.8213 |
| **Median** | **18.213** | **1.8213** |

Nguồn Colab: `docs/evidence/latency_colab_t4_3x.json` (mirror of `.colab_result/latency_3x.json`); nguồn local: `docs/evidence/latency_rtx4050_3x.json` (mirror of `outputs/submission/latency_local_3x.json`). Số Colab vẫn là số báo cáo chính (gần môi trường giám khảo hơn).

Smoke Colab: **7/7**. F1 full ~64.7k local: **0.9811**. Forensic: **9/9**.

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

Colab: mở notebook Vòng Bảng → GPU → Run all. `CKPT_URL` đã khóa sẵn; notebook đo 3×10k và chọn median.

---

## 6. THÀNH VIÊN

- Trịnh Hoàng Tú (HUFLIT)
- Nguyễn Tấn Thắng (HCMUS)
