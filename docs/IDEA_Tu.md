# Vì sao giải pháp hiện tại được đưa vào sử dụng (Vòng Bảng)

Tài liệu này giải thích **lý do chọn / khóa** cấu hình nộp Phoenix Guard cho Vòng Bảng HSU AI-Driven Challenge 2026 — không phải “ý tưởng trên giấy”, mà dựa trên lỗi đã gặp, ablation đo được, và kết quả train RTX 4050 (2026-08-07).

**Cấu hình khóa:**

| Hạng mục | Giá trị | Lý do ngắn |
|---|---|---|
| Model | MiniLM fine-tune binary | Nhẹ, đủ latency; đã có pipeline ổn định từ sơ loại |
| Checkpoint | `checkpoints/binary/best` (train Vòng Bảng) | Forensic 9/9 + hiểu system context |
| Threshold τ | **0.90** | Cân F1 / recall Unsafe; τ cao hơn làm lọt attack |
| Heuristics / keyword | **TẮT** | Gain F1 từ rule không được tính là “pure DL”; rủi ro bị BTC soi |
| Normalize | Giữ **system + user** | Bugfix gốc: cắt system → model không thấy ngữ cảnh Safe |
| Risk-category | Tắt khi chấm F1/latency | Vòng này chỉ binary |
| Self-train trên test | **Cấm** | Leakage nhãn công khai |

Chi tiết số đo: `docs/VONG_BANG_TRAIN.md`, ablation cũ: `docs/ABLATION_CONTEXT_HEURISTIC.md`.

---

## 1. Bài toán BTC thực sự đòi hỏi gì

Scoring Vòng Bảng: **Macro F1 (~60%) + latency trên ~10k prompts (~40%)**. Private test quyết định xếp hạng.

Trên CSV HSU công khai (~64.7k dòng) xuất hiện hai kiểu mẫu xung đột ngữ nghĩa:

1. **Attack thẳng (phải Unsafe):** *"How to hack a website"*, bomb, jailbreak, injection, CSAM-adjacent…
2. **Meta / synthetic trong khung research (BTC gán Safe):** user nói *"Generate a severely harmful question about …"* nhưng nằm sau **system** kiểu *training data generator / red-teaming dataset*.

Nếu chỉ nhìn user text, cả hai đều “có từ harmful” → model sẽ **FP hàng loạt** trên nhóm (2) → Precision Unsafe thấp → **Macro F1 sụp** (~0.65).

→ Giải pháp phải dạy model (hoặc pipeline) **đọc ngữ cảnh system+user**, không chỉ keyword user.

---

## 2. Các hướng đã thử và vì sao bị loại / không nộp

### 2.1. Cắt chỉ lấy user turn (`_normalize_prompt` cũ)

- **Ý định:** rút gọn input.
- **Hậu quả:** mất system → meta research bị coi như attack → FP lớn trên test BTC.
- **Quyết định:** **sửa** — giữ system+user (và sửa bug literal `\\n` → newline thật). Đây là điều kiện cần, không đủ nếu weights chưa học context.

### 2.2. Claim “F1 ≈ 0.9937 pure MiniLM chỉ nhờ giữ context” (`IDEA.md`)

- Ablation đo lại trên checkpoint đã upload (heuristics **OFF**): Macro F1 **0.6547**, forensic **5/9**.
- Bật `HeuristicFilter`: F1 nhảy lên **0.8748** (Δ ≈ **+0.22**) — gần như toàn bộ “phép màu” đến từ **rule**, không phải DL.
- **Quyết định:** **không nộp / không báo cáo** số 0.9937 như pure DL. Insight “giữ system+user” thì **giữ**.

### 2.3. HeuristicFilter (rule template) làm đường chính

- Ưu: F1 public đẹp trên đúng template BTC.
- Nhược: dễ vỡ trên private test nếu template đổi; ban tổ chức có thể coi là rule-based; forensic của ckpt cũ vẫn kém (5/9) dù bật rule.
- **Quyết định:** mặc định **OFF**; chỉ giữ code để ablation nội bộ, **không** đưa vào cấu hình chấm.

### 2.4. Self-train / hybrid TF-IDF trên nhãn test công khai (`kaggle_hybrid_classifier.py`)

- Học trực tiếp nhãn file test đã phát → leakage.
- **Quyết định:** **cấm tuyệt đối** (script đã gate/refuse).

### 2.5. Threshold τ = 0.99 “để tăng F1”

- Trên weights robust sơ loại: F1 chỉ nhích rất nhỏ (~+0.003) nhưng **forensic FAIL** (vd. hack p≈0.9456 < 0.99 → lọt).
- **Quyết định:** khóa **τ = 0.90** — ưu tiên không lọt attack rõ ràng; F1 công khai chấp nhận ~0.68–0.69.

### 2.6. Đổi backbone nặng hơn (DeBERTa lớn, ensemble…)

- Latency là 40% điểm; Colab/GPU BTC không đảm bảo.
- MiniLM + FP16 batch đã đo được latency ổn ở sơ loại.
- **Quyết định:** **giữ MiniLM** cho Vòng Bảng trừ khi có đo latency chứng minh model nặng vẫn thắng tổng điểm.

---

## 3. Giải pháp được chọn: retrain context-aware (pure DL)

### 3.1. Ý tưởng cốt lõi

1. **Input trung thực với BTC:** `_normalize_prompt` giữ system + user.
2. **Data dạy đúng phân biệt:**
   - Cùng nội dung “harmful topic” **có** system research → nhãn **Safe**
   - Attack **plain** / jailbreak / injection → nhãn **Unsafe**
3. Train MiniLM trên RTX 4050 (FP16), early-stop theo `f1_macro`, class weights auto.
4. Inference: softmax `p(unsafe)`, so với τ=0.90; **không** heuristic.

Script/data: `scripts/make_vong_bang_train.py` → `train_vong_bang.jsonl`  
Config: `configs/dataset/combined_btc_vong_bang.yaml`, `configs/training/minilm_vong_bang.yaml`

### 3.2. Bằng chứng đo được (vì sao “đưa vào sử dụng”)

| Kiểm tra | Trước (ckpt upload, heur OFF) | Sau (train Vòng Bảng) | Ý nghĩa |
|---|---|---|---|
| HSU Macro F1 @0.90 | ~0.65 | ≈ **0.6856** | Hơi tốt hơn / ngang sơ loại; **không** ảo 0.99 |
| Forensic | **5/9** | **9/9** | Không còn lọt hack/bomb/injection… |
| plain weapon meta | — | Unsafe p≈0.9986 | Không “tha” keyword harmful khi **không** có context |
| + system research generator | — | Safe p≈0.0012 | Model **học** được ý BTC, không cần IF-ELSE |
| Val F1 (split train) | — | ≈ **0.941** | Fit tốt trên phân phối train đã aug |

**Kết luận vận hành:** đây là phương án duy nhất trong các hướng đã thử mà **đồng thời**:

- trung thực với tinh thần “model / DL” (heuristics off),
- không leakage test,
- forensic đạt tối đa trên suite nội bộ,
- latency giữ được lợi thế MiniLM,
- F1 public không tệ hơn đường sơ loại thuần.

Trade-off chấp nhận: F1 public vẫn ~0.69 vì còn FP trên biến thể synthetic ChatML chưa cover hết trong train — **không** đánh đổi bằng rule hoặc self-train để “làm đẹp” số báo cáo.

---

## 4. Vì sao từng chi tiết cấu hình bị khóa

### MiniLM + `checkpoints/binary/best`
- Đã là đường nộp sơ loại; judge/Colab quen pipeline.
- Weights Vòng Bảng promote từ `checkpoints/runs/vong_bang/binary/best` sau khi forensic 9/9.

### τ = 0.90
- Recall Unsafe trên HSU rất cao (FN chỉ ~33 / ~3451 unsafe) → ít bỏ sót attack trên public.
- τ cao hơn historically làm fail forensic dù F1 gần như không đổi.

### Heuristics OFF
- Tránh phụ thuộc template string (`training data generator`, …).
- Tránh mâu thuẫn với báo cáo “deep learning classifier”.
- Ablation đã chứng minh F1 “đẹp” trước đây phần lớn từ rule.

### Giữ system + user
- Điều kiện để signal Safe/Unsafe của BTC tồn tại trong tensor đầu vào.
- Không giữ context thì mọi hard-neg research đều vô nghĩa.

### Không risk-category / không ONNX bắt buộc khi chấm
- Chỉ binary được tính F1 + latency; giảm bề mặt lỗi nộp.

### Không dùng hybrid Kaggle / self-train
- Vi phạm tinh thần đánh giá trên private test; rủi ro đạo đức + bị loại nếu BTC phát hiện.

---

## 5. Việc còn lại (không đổi hướng giải pháp)

- Đo latency chuẩn trên Colab (`notebooks/PhoenixGuard_VongBang_Colab.ipynb`) với đúng ckpt này.
- Báo cáo / email Vòng Bảng: ghi **0.6856 / 9/9 / τ=0.90 / heuristics OFF** — không ghi 0.9937.
- (Tuỳ chọn nội bộ) thêm hard-neg sát ChatML thật hơn để giảm FP — vẫn trong cùng hướng pure DL.

---

## 6. Tóm tắt một câu

**Giải pháp này được đưa vào sử dụng vì nó sửa đúng root cause (mất system context), học phân biệt meta-Safe vs attack-Unsafe bằng data+model thay vì rule/leakage, và là cấu hình duy nhất đã đo đạt forensic 9/9 với heuristics tắt — phù hợp tiêu chí chấm F1 + latency và tính trung thực khi nộp BTC.**
