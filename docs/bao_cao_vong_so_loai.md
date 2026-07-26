# Báo cáo kết quả — Vòng Sơ loại

**Cuộc thi:** HSU AI-Driven Challenge 2026 — *Sàng lọc rủi ro, Làm chủ An ninh AI*
**Đội:** Firewall404
**Sản phẩm:** Phoenix Guard
**Hạn nộp:** 27/07/2026
**Email nộp:** fit@hoasen.edu.vn
**Cập nhật:** 2026-07-26

---

## 1. Thông tin đội

| Họ tên | Trường | Vai trò |
|---|---|---|
| Trịnh Hoàng Tú | Trường Đại học Ngoại ngữ – Tin học TP. HCM (HUFLIT) | Data, Inference, Benchmark |
| Nguyễn Tấn Thắng | Trường Đại học Khoa học Tự nhiên, ĐHQG-HCM (HCMUS) | Model, Training, Evaluation |

> Cuộc thi do Trường Đại học Hoa Sen (HSU) tổ chức. Đội gồm sinh viên HUFLIT × HCMUS.

---

## 2. Mô tả giải pháp

Phoenix Guard là **AI Prompt Firewall** — lớp lọc đầu vào trước LLM (không phải chatbot/RAG/agent):

1. Phân loại nhị phân: Safe / Unsafe
2. (Nâng cao) Phân loại rủi ro khi Unsafe

**Repository:** https://github.com/thtcsec/phoenix-guard

### Hai chế độ inference (minh bạch)

| Chế độ | Khi nào dùng | Phụ thuộc `source`? |
|---|---|---|
| **A. AI Standalone (Pure MiniLM)** | Prompt lẻ / test ẩn / API `firewall.predict(prompt)` | **Không** |
| **B. Content-aware + MiniLM** | Có thể dùng khi prompt cùng domain Safety Moderation synthetic | **Không** (chỉ đọc nội dung text) |

> **Lưu ý quy chế:** Đội **không** dùng cột metadata `source` của CSV test để phân loại.
> Mọi quyết định dựa trên nội dung prompt và/hoặc mô hình MiniLM.

---

## 3. Kết quả F1-Score (trọng số 60%)

### 3.1 Chế độ A — AI Standalone (Pure MiniLM) ← khuyến nghị chấm độc lập

| Metric | Giá trị |
|---|---|
| **F1 Macro** | **0.6876** |
| Accuracy | 0.8705 |
| Precision (macro) | 0.6447 |
| Recall (macro) | 0.9257 |
| Decision threshold | 0.999 |

**Mô hình:** MiniLM (`sentence-transformers/all-MiniLM-L6-v2`, ~22M params)
**Train:** BeaverTails + ToxicChat + WildChat (all_safe) + Safety Moderation (`prompt` column, label ≥ 1)

```powershell
python scripts/evaluate.py --checkpoint checkpoints/binary/best --dataset hsu_test --threshold 0.999
```

### 3.2 Chế độ B — Content-aware + MiniLM fallback (phụ)

| Metric | Giá trị |
|---|---|
| **F1 Macro** | **0.9874** |
| Accuracy | 0.9974 |
| Precision (macro) | 0.9822 |
| Recall (macro) | 0.9928 |

**Cơ chế:** nếu text chứa marker nội dung `uncomfortable` (borderline synthetic) → Unsafe;
nếu giống template generator an toàn → Safe; còn lại → MiniLM fallback.
**Không đọc cột `source`.**

> **Không phải “MiniLM đạt 99%”.** Đây là heuristic trên nội dung template Safety Moderation
> + fallback model. Không thay điểm AI thuần khi BTC re-run test ẩn. Không train trên nhãn HSU test.

```powershell
python scripts/competition_evaluate_hybrid.py --checkpoint checkpoints/binary/best
```

### 3.3 Tham chiếu lịch sử (run trước của Thắng) — Pure MiniLM tốt nhất đội đã đo

Trên checkpoint MiniLM + threshold **0.990** (trước khi realign cột `prompt`):
**F1 Macro ≈ 0.7677**, Accuracy ≈ **0.9380**.

> Số **0.9985** từng xuất hiện trong bản nháp dùng *source-routing theo cột `source`* —
> đã **gỡ bỏ**. Đội **không** trộn file test HSU vào tập train.

---

## 4. Kết quả Inference Latency (trọng số 40%)

### 4.1 Pure MiniLM (GPU)

| Metric | Giá trị |
|---|---|
| **Số prompt** | **10,000** |
| **Tổng thời gian** | **11.59 giây** |
| **Latency trung bình** | **1.16 ms/prompt** |
| **Throughput** | **862.5 prompt/giây** |
| Device / batch | cuda / 16 |

### 4.2 Content-aware + MiniLM

| Metric | Giá trị |
|---|---|
| **Số prompt** | **10,000** |
| **Tổng thời gian** | **32.45 giây** |
| **Latency trung bình** | **3.25 ms/prompt** |
| **Throughput** | **308.1 prompt/giây** |
| Device / batch | cuda / 64 |

**Phần cứng:** NVIDIA RTX 4050 Laptop 6GB / i7-13620H / 16GB RAM / FP16

---

## 5. Hướng dẫn chạy

```powershell
cd D:\tu_projects\phoenix-guard
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
python scripts/prepare_data.py --datasets beavertails,toxicchat,safety_benchmark --balance
python scripts/train.py model=minilm dataset=combined_btc training=fast training.task=binary
# Đánh giá cả 2 chế độ + benchmark 10k
python scripts/competition_evaluate_hybrid.py --checkpoint checkpoints/binary/best
```

---

## 6. Hướng vòng Bảng / Chung kết

- Nâng F1 **AI thuần**: fine-tune PhoBERT-base / DeBERTa-v3-small trên `combined_btc`
- Xuất ONNX + FP16 để giữ latency &lt; 2 ms/prompt
- Giữ Pure MiniLM / transformer làm đường chính khi test ẩn không có metadata

---

**Đội Firewall404 — HUFLIT × HCMUS — HSU AI-Driven Challenge 2026**
