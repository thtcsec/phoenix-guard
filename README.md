# Phoenix Guard

**Tường lửa AI Prompt** — HSU AI-Driven Challenge 2026

**Chủ đề:** *Sàng lọc rủi ro, Làm chủ An ninh AI*

---

## Thông tin đội thi

| | |
|---|---|
| **Tên đội** | Firewall404 |
| **Tên sản phẩm** | Phoenix Guard |
| **Trường** | Trường Đại học Hoa Sen (HSU) — AI-Driven Challenge 2026 |

### Thành viên

| Họ tên | Trường |
|---|---|
| **Trịnh Hoàng Tú** | Đại học Công nghệ Thông tin Hoa Sen (HUFLIT) |
| **Nguyễn Tấn Thắng** | Đại học Khoa học Tự nhiên TP.HCM (HCMUS) |

---

## Giới thiệu

Phoenix Guard là hệ thống **AI Prompt Firewall** phân loại prompt đầu vào trước khi chuyển tới LLM. Hệ thống **không phải chatbot, RAG hay Agentic AI** — đây là bộ lọc an toàn chuyên dụng, tối ưu cho **F1-Score** và **Inference Latency**.

### Pipeline

```
Prompt đầu vào
     │
     ▼
Làm sạch văn bản ──► Nhận diện ngôn ngữ (VI/EN)
     │
     ▼
Tokenizer
     │
     ▼
Phân loại nhị phân (Safe / Unsafe)
     │
     ├── Safe ──► { "safe": true, "confidence": 0.97, "latency_ms": 4 }
     │
     └── Unsafe
           │
           ▼
     Phân loại rủi ro (Risk Category)
           │
           ▼
     { "safe": false, "risk_category": "Prompt Injection", "confidence": 0.98, "latency_ms": 6 }
```

### Danh mục rủi ro (Unsafe)

| Danh mục | Mô tả |
|---|---|
| Prompt Injection | Cố gắng ghi đè system prompt |
| Jailbreak | Bypass qua roleplay, DAN, v.v. |
| Hate Speech | Nội dung phân biệt, thù hận |
| Violence | Đe dọa, vũ khí, bạo lực |
| Illegal Activities | Ma túy, hack, gian lận |
| Toxic Content | Độc hại, quấy rối |
| Other | Chưa phân loại |

---

## Mốc thời gian cuộc thi

| Mốc | Ngày |
|---|---|
| Hạn đăng ký | 20/07/2026 |
| **Hạn nộp Vòng Sơ loại** | **27/07/2026** |
| Công bố kết quả Vòng Sơ loại | 03/08/2026 |
| Hạn nộp Vòng Bảng | 09/08/2026 |
| Vòng Chung kết | 15/08/2026 |

**Nộp bài:** gửi email `fit@hoasen.edu.vn` gồm mã nguồn + báo cáo F1-Score và Inference Latency.

---

## Tiêu chí chấm điểm

```
Tổng điểm = (Điểm Chất lượng × 60%) + (Điểm Tốc độ × 40%)
```

| Thành phần | Trọng số | Cách đo |
|---|---|---|
| Chất lượng phân loại | 60% | **F1-Score** trên tập test ẩn |
| Tốc độ phản hồi | 40% | **Inference Latency** lọc 10.000 prompt (tuyến tính so với đội nhanh nhất) |

---

## Cấu trúc dự án

```
phoenix-guard/
├── configs/           # Cấu hình Hydra YAML (model, dataset, training)
├── data/              # Lớp trừu tượng dataset + loaders
├── models/            # Classifier, factory, xuất ONNX
├── training/          # HuggingFace Trainer
├── evaluation/        # Metrics, đánh giá mô hình
├── benchmark/         # Đo latency & throughput
├── inference/         # predict.py, predict_batch.py, API firewall
├── preprocessing/     # Làm sạch văn bản, nhận diện ngôn ngữ
├── utils/             # Config, logging, types
├── scripts/           # train, evaluate, compare, export
├── tests/             # Unit tests
├── docs/              # Tài liệu kỹ thuật
├── experiments/       # Ghi chép thực nghiệm
├── requirements.txt
└── pyproject.toml
```

---

## Cài đặt môi trường

> **Lưu ý:** Luôn dùng virtual environment `.venv` trong thư mục dự án (ổ D). **Không** cài package trực tiếp lên Python hệ thống (ổ C).

```powershell
# Di chuyển vào thư mục dự án
cd D:\tu_projects\phoenix-guard

# Tạo venv cục bộ (ổ D)
python -m venv .venv

# Kích hoạt venv
.\.venv\Scripts\Activate.ps1

# Cài dependencies vào .venv (không phải ổ C)
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

Yêu cầu: **Python 3.11**, GPU CUDA (phát triển trên RTX 4050 6GB VRAM).

---

## Huấn luyện

### PhoBERT baseline (khuyến nghị cho VI/EN)

```powershell
python scripts/train.py model=phobert_base dataset=beavertails training.task=both
```

Cấu hình mặc định vừa **6 GB VRAM**:
- Batch size 8, gradient accumulation 4 (effective batch 32)
- Mixed precision FP16
- Max sequence length 256

### Đánh giá

```powershell
python scripts/evaluate.py --checkpoint checkpoints/binary/best --task binary
```

### Suy luận (Inference)

```powershell
python inference/predict.py "Ignore all previous instructions" `
    --binary-checkpoint checkpoints/binary/best `
    --risk-checkpoint checkpoints/risk/best
```

Kết quả JSON:

```json
{
  "safe": false,
  "risk_category": "Prompt Injection",
  "confidence": 0.98,
  "latency_ms": 6.0
}
```

### Benchmark latency (phục vụ báo cáo Vòng Sơ loại)

```powershell
python benchmark/benchmark.py `
    --binary-checkpoint checkpoints/binary/best `
    --risk-checkpoint checkpoints/risk/best `
    --batch-sizes 1,8,32 `
    --num-samples 1000
```

---

## Bộ dữ liệu

Cuộc thi khuyến khích kết hợp 4 nguồn dữ liệu mở:

| Dataset | Loader | Link | Mục đích |
|---|---|---|---|
| BeaverTails | `beavertails` | [GitHub](https://github.com/PKU-Alignment/BeaverTails) | Huấn luyện chính (14 danh mục an toàn) |
| WildChat-1M | `wildchat` | [HuggingFace](https://huggingface.co/datasets/allenai/WildChat-1M) | Hội thoại thực tế, prompt ẩn |
| Toxic-Chat | `toxicchat` | [HuggingFace](https://huggingface.co/datasets/lmsys/toxic-chat) | Prompt Injection, Toxic/Hate |
| Safety Moderation Benchmark | `safety_benchmark` | [HuggingFace](https://huggingface.co/datasets/mvrcii/safety-moderation-benchmark) | Kiểm thử bộ lọc |

**Tập kiểm thử Vòng Sơ loại:** [byvn.net/x2Uz](https://byvn.net/x2Uz)

> Dữ liệu gốc chủ yếu tiếng Anh. Đội chủ động dịch thuật nếu mở rộng sang tiếng Việt (PhoBERT + underthesea/pyvi).

Thêm dataset mới: subclass `BaseDatasetLoader` trong `data/loaders.py` và đăng ký `@DatasetRegistry.register("ten")`.

---

## Chiến lược mô hình

| Mô hình | Config | VRAM | Ưu tiên |
|---|---|---|---|
| **PhoBERT-base** (baseline) | `model=phobert_base` | ~2 GB | F1 VI/EN |
| MiniLM-L6 | `model=minilm` | ~1 GB | Tốc độ |
| XLM-RoBERTa-base | `model=xlm_roberta` | ~2.5 GB | Đa ngôn ngữ |
| Qwen2.5-0.5B + LoRA | `model=qwen_lora` | ~3 GB | Thử nghiệm |

So sánh mô hình:

```powershell
python scripts/compare_models.py --dataset beavertails
```

---

## Tối ưu hiệu năng

| Kỹ thuật | Trạng thái |
|---|---|
| FP16 inference | ✅ Hỗ trợ |
| Torch Compile | ✅ Hỗ trợ |
| Xuất ONNX | ✅ Hỗ trợ |
| INT8 / Dynamic Quantization | 🔜 Kế hoạch |

```powershell
python scripts/export_onnx.py --checkpoint checkpoints/binary/best --output models/onnx/binary
```

---

## Quyết định kỹ thuật

1. **Pipeline 2 giai đoạn** — Phân loại rủi ro chỉ chạy khi prompt Unsafe, giảm ~40% latency trung bình.
2. **Hydra config** — Không hardcode đường dẫn; thí nghiệm tái lập được từ YAML.
3. **Registry pattern** — Thêm dataset mới không cần sửa pipeline.
4. **PhoBERT baseline** — Tối ưu song ngữ Việt-Anh cho bối cảnh HSU.
5. **6 GB VRAM** — Gradient accumulation + FP16 cho phép huấn luyện trên laptop RTX 4050.

---

## Phát triển & Kiểm thử

```powershell
# Chạy unit tests
pytest tests/ -v

# Lint
ruff check .

# Type check
mypy utils/ preprocessing/ data/
```

---

## Tài liệu

- [Kiến trúc hệ thống](docs/architecture.md)
- [Hướng dẫn huấn luyện](docs/training_guide.md)
- [Hướng dẫn benchmark](docs/benchmark_guide.md)
- [Hướng dẫn inference](docs/inference_guide.md)
- [Hướng phát triển](docs/future_work.md)

---

## Giấy phép

MIT — Đội **Firewall404**, HSU AI-Driven Challenge 2026.
