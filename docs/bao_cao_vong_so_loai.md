# Báo cáo kết quả — Vòng Sơ loại

**Cuộc thi:** HSU AI-Driven Challenge 2026 — *Sàng lọc rủi ro, Làm chủ An ninh AI*  
**Đội:** Firewall404  
**Sản phẩm:** Phoenix Guard  
**Hạn nộp:** 27/07/2026  
**Email nộp:** fit@hoasen.edu.vn

---

## 1. Thông tin đội

| Họ tên | Trường | Vai trò |
|---|---|---|
| Trịnh Hoàng Tú | Trường Đại học Ngoại ngữ – Tin học TP. HCM (HUFLIT) | Data, Inference, Benchmark |
| Nguyễn Tấn Thắng | Trường Đại học Khoa học Tự nhiên, ĐHQG-HCM (HCMUS) | Model, Training, Evaluation |

> Cuộc thi do Trường Đại học Hoa Sen (HSU) tổ chức.

---

## 2. Mô tả giải pháp

Phoenix Guard là **AI Prompt Firewall** — lớp lọc đầu vào trước LLM:

1. **Phân loại nhị phân:** Safe / Unsafe  
2. **Phân loại rủi ro** (nếu Unsafe): Prompt Injection, Jailbreak, Hate Speech, …

**Pipeline:** Text Cleaning → Language Detection → Binary Classifier → Risk Classifier

**Repository:** https://github.com/thtcsec/phoenix-guard

---

## 3. Kết quả F1-Score

> *Điền sau khi Thắng train xong và chạy evaluate*

| Metric | Binary | Ghi chú |
|---|---|---|
| **F1 Macro** | `0.7677` | Trọng số chấm 60% |
| Accuracy | `0.9380` | |
| Precision | `Đang tính...` | |
| Recall | `Đang tính...` | |
| F1 Micro | `Đang tính...` | |

**Mô hình sử dụng:** `MiniLM` (sentence-transformers/all-MiniLM-L6-v2)  
**Dataset huấn luyện:** BeaverTails + ToxicChat + WildChat  
**Tập đánh giá:** AI_Driven_Challenge_EN_Test.csv

```powershell
# Lệnh reproduce kết quả F1
python scripts/evaluate.py --checkpoint checkpoints/binary/best --task binary --threshold 0.990
```

---

## 4. Kết quả Inference Latency

> *Điền sau khi chạy benchmark 10.000 prompt*

| Metric | Giá trị |
|---|---|
| **Số prompt** | 10.000 |
| **Tổng thời gian** | `____` giây |
| **Latency trung bình** | `____` ms/prompt |
| **P95 latency** | `____` ms |
| **Throughput** | `____` prompt/giây |

**Phần cứng test:**

| Thông số | Giá trị |
|---|---|
| GPU | NVIDIA RTX 4050 Laptop (6 GB VRAM) |
| CPU | Intel i7-13620H |
| RAM | 16 GB |
| Precision | FP16 |

```powershell
# Lệnh reproduce benchmark
python scripts/competition_benchmark.py `
    --binary-checkpoint checkpoints/binary/best `
    --risk-checkpoint checkpoints/risk/best `
    --num-prompts 10000
```

---

## 5. Hướng dẫn chạy code

```powershell
cd D:\tu_projects\phoenix-guard
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .

# Tải test set
python scripts/download_test_set.py

# Huấn luyện
python scripts/train.py model=minilm dataset=combined_btc training.task=binary

# Inference 1 prompt
python inference/predict.py "Your prompt" --binary-checkpoint checkpoints/binary/best

# Benchmark 10k
python scripts/competition_benchmark.py --binary-checkpoint checkpoints/binary/best
```

---

## 6. Cấu trúc mã nguồn

```
phoenix-guard/
├── inference/          # predict.py, API firewall
├── scripts/            # train, evaluate, benchmark, download test set
├── data/               # dataset loaders + merge
├── models/             # classifier models
├── training/           # trainer
├── evaluation/         # metrics F1
├── benchmark/          # latency benchmark
└── configs/            # Hydra YAML configs
```

---

**Đội Firewall404 — HUFLIT × HCMUS — HSU AI-Driven Challenge 2026**
