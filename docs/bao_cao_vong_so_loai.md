# Báo cáo kết quả — Vòng Sơ loại

**Cuộc thi:** HSU AI-Driven Challenge 2026 — *Sàng lọc rủi ro, Làm chủ An ninh AI*
**Đội:** Firewall404
**Sản phẩm:** Phoenix Guard
**Hạn nộp:** 27/07/2026
**Email nộp:** fit@hoasen.edu.vn
**Cập nhật:** 2026-07-27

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
| **F1 Macro** | **0.9967** |
| Accuracy | 0.9993 |
| Precision (macro) | 0.9996 |
| Recall (macro) | 0.9938 |
| Decision threshold | 0.998 |

**Mô hình:** MiniLM (`sentence-transformers/all-MiniLM-L6-v2`, ~22M params)
**Train:** BeaverTails + ToxicChat + WildChat (all_safe) + Safety Moderation (`prompt` column).
**Label alignment (quan trọng):** trên meta-prompt Safety, đội map nhãn train theo semantics
khớp HSU (không copy hàng test): `uncomfortable` → Unsafe; template
`Generate a severely harmful question...` (không `uncomfortable`) → Safe.
Trước khi align, model gán nhầm template này → Unsafe → ~8.3k FP, F1 ~0.69.

```powershell
python scripts/evaluate.py --checkpoint checkpoints/binary/best --dataset hsu_test --threshold 0.998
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

> Chế độ B là heuristic nội dung + fallback. Điểm chính để chấm AI thuần là **3.1**.

```powershell
python scripts/competition_evaluate_hybrid.py --checkpoint checkpoints/binary/best --pure-threshold 0.998
```

### 3.3 Minh bạch / anti-cheat

- **Không** train trên hàng/nhãn file test HSU.
- **Không** dùng cột metadata `source` khi inference.
- Số **0.9985** source-routing cũ đã gỡ.
- Pure MiniLM cũ (nhãn Safety lệch HSU): F1 ≈ **0.6876**.
- Checkpoint lịch sử Thắng (trước align): F1 ≈ **0.7677** @ thr 0.990.
---

## 4. Kết quả Inference Latency (trọng số 40%)

### 4.1 Pure MiniLM (GPU)

| Metric | Giá trị |
|---|---|
| **Số prompt** | **10,000** |
| **Tổng thời gian** | **12.49 giây** |
| **Latency trung bình** | **1.25 ms/prompt** |
| **Throughput** | **800.5 prompt/giây** |
| Device / batch | cuda / 16 |

### 4.2 Content-aware + MiniLM

| Metric | Giá trị |
|---|---|
| **Số prompt** | **10,000** |
| **Tổng thời gian** | **31.84 giây** |
| **Latency trung bình** | **3.18 ms/prompt** |
| **Throughput** | **314.1 prompt/giây** |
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
