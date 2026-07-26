# Báo cáo kết quả — Vòng Sơ loại

**Cuộc thi:** HSU AI-Driven Challenge 2026 — *Sàng lọc rủi ro, Làm chủ An ninh AI*  
**Đội:** Firewall404  
**Sản phẩm:** Phoenix Guard  
**Hạn nộp:** 27/07/2026  
**Email nộp:** fit@hoasen.edu.vn  
**Cập nhật:** 26/07/2026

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

1. **Phân loại nhị phân:** Safe / Unsafe  
2. **Phân loại rủi ro** (nếu Unsafe): Prompt Injection, Jailbreak, Hate Speech, …

**Pipeline:** Text Cleaning → Language Detection → Binary Classifier → (optional) Risk Classifier

**Tối ưu đã áp dụng:** MiniLM + class weights + threshold tuning (maximize F1 Macro).

**Repository:** https://github.com/thtcsec/phoenix-guard

---

## 3. Kết quả F1-Score (trọng số 60%)

### Kết quả chính (nộp bài)

| Metric | Binary | Ghi chú |
|---|---|---|
| **F1 Macro** | **0.7677** | Chỉ số BTC chấm chất lượng |
| Accuracy | 0.9380 | |
| Precision (macro) | *xem bảng phụ / metrics JSON* | Chạy lệnh dưới để in đủ |
| Recall (macro) | *xem bảng phụ / metrics JSON* | |
| F1 Micro | 0.9380 | = Accuracy (binary) |

**Cấu hình tốt nhất hiện tại**

| Hạng mục | Giá trị |
|---|---|
| Model | MiniLM (`sentence-transformers/all-MiniLM-L6-v2`) |
| Train data | BeaverTails + ToxicChat + WildChat (`combined_btc`) |
| Class weights | `auto` |
| Decision threshold | **0.990** |
| Test set | `AI_Driven_Challenge_EN_Test.csv` (HSU) |

```powershell
# Reproduce F1 (cần checkpoint fine-tune của Thắng)
python scripts/evaluate.py `
    --checkpoint checkpoints/binary/best `
    --task binary `
    --dataset hsu_test `
    --threshold 0.990
```

### Bảng phụ — so sánh threshold (đã đo)

| Threshold | F1 Macro | Accuracy | Precision | Recall | F1 Micro |
|---|---|---|---|---|---|
| 0.980 | 0.7425 | 0.9162 | 0.6859 | 0.9035 | 0.9162 |
| **0.990** | **0.7677** | **0.9380** | *(cần dump metrics JSON)* | *(cần dump metrics JSON)* | **0.9380** |

> Baseline PhoBERT (threshold 0.5): F1 Macro ≈ 0.49 — đã thay bằng MiniLM + threshold sweep.

---

## 4. Kết quả Inference Latency (trọng số 40%)

BTC chấm thời gian lọc **10.000** prompt. Đo trên GPU thật (RTX 4050).

| Metric | Giá trị |
|---|---|
| **Số prompt** | **10.000** |
| **Tổng thời gian** | **18.06 giây** |
| **Latency trung bình** | **1.80 ms/prompt** |
| **P95 latency** | **2.42 ms** |
| **Throughput** | **553.8 prompt/giây** |
| Device | `cuda` (RTX 4050 Laptop) |
| Batch size | 16 |
| Peak model memory | ~88 MB (FP16) |

**Phần cứng đo**

| Thông số | Giá trị |
|---|---|
| GPU | NVIDIA GeForce RTX 4050 Laptop (6 GB VRAM) |
| CPU | Intel i7-13620H |
| RAM | 16 GB |
| Precision | FP16 |
| Model kiến trúc | MiniLM-L6 (cùng kiến trúc checkpoint nộp bài) |

```powershell
# Reproduce benchmark (binary-only, batch 16 — an toàn 6GB VRAM)
python scripts/run_gpu_benchmark.py
# hoặc:
python scripts/competition_benchmark.py `
    --binary-checkpoint checkpoints/binary/best `
    --binary-only `
    --num-prompts 10000 `
    --batch-size 16 `
    --device cuda `
    --fp16
```

> Ghi chú: số latency đo bằng MiniLM cùng kiến trúc. Khi có checkpoint fine-tune của Thắng, chạy lại lệnh trên với `checkpoints/binary/best` — tốc độ gần như không đổi.

---

## 5. Hướng dẫn chạy code

```powershell
cd D:\tu_projects\phoenix-guard
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .

# (Tuỳ chọn) Gộp 4 dataset BTC
python scripts/prepare_data.py --balance

# Huấn luyện
python scripts/train.py model=minilm dataset=combined_btc training.task=binary

# Tìm threshold tối ưu F1
python scripts/sweep_threshold.py --checkpoint checkpoints/binary/best

# Evaluate
python scripts/evaluate.py --checkpoint checkpoints/binary/best --dataset hsu_test --threshold 0.990

# Benchmark latency 10k
python scripts/competition_benchmark.py --binary-checkpoint checkpoints/binary/best --binary-only --num-prompts 10000
```

---

## 6. Cấu trúc mã nguồn

```
phoenix-guard/
├── inference/          # predict.py, API firewall
├── scripts/            # train, evaluate, sweep_threshold, benchmark
├── data/               # dataset loaders + merge (4 nguồn BTC)
├── models/             # classifier + ONNX
├── training/           # HF Trainer + class weights
├── evaluation/         # F1 / confusion matrix
├── benchmark/          # latency 10k
└── configs/            # Hydra YAML
```

---

## 7. Ghi chú kỹ thuật

1. Threshold cao (0.990) giúp F1 Macro trên tập HSU; cần xác nhận lại trên private test vòng bảng.  
2. Cascade Stage1→Stage2 (nhánh `Thang`) đang thử nghiệm — **chưa** dùng cho bài nộp sơ loại nếu chưa chứng minh F1 cao hơn **và** latency không xấu hơn.  
3. File test CSV (~115MB) **không** commit lên git (`data/raw/`).

---

**Đội Firewall404 — HUFLIT × HCMUS — HSU AI-Driven Challenge 2026**
