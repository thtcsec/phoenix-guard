# Vì sao giải pháp hiện tại được đưa vào sử dụng (Vòng Bảng)

Tài liệu này giải thích **lý do chọn / khóa** cấu hình nộp Phoenix Guard cho Vòng Bảng HSU AI-Driven Challenge 2026 — dựa trên lỗi đã gặp, ablation, và train RTX 4050 (**v4 — 2026-08-10**).

**Cấu hình khóa (nộp):**

| Hạng mục | Giá trị | Lý do ngắn |
|---|---|---|
| Model | MiniLM fine-tune binary | Nhẹ, đủ latency |
| Checkpoint | `checkpoints/binary/best` (**v4**) | Public F1 ≈ **0.9811**, forensic **9/9** |
| Threshold τ | **0.90** | τ cao hơn từng làm lọt attack |
| Heuristics / keyword | **TẮT** | Không nộp rule-boost |
| Normalize | Giữ **system + user** | Root cause FP meta Safe |
| Risk-category | Tắt khi chấm | Chỉ binary |
| Self-train trên test | **Cấm** | Leakage |

Số đo hiện tại: `docs/VONG_BANG_TRAIN.md`. Hạn nộp: **trước 17:00, 12/08/2026**.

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

### 3.2. Bằng chứng đo được

| Kiểm tra | v1 short (2026-08-07) | **v4 long (2026-08-10)** |
|---|---|---|
| HSU Macro F1 @0.90 | ≈ 0.6856 | ≈ **0.9811** |
| CM TN/FP/FN/TP | 52817/8469/33/3418 | **61050/236/18/3433** |
| Forensic | 9/9 | **9/9** |
| meta-safe subset | ~37% | ≈ **99.8%** |

v3 khớp system/user ngắn (probe OK) nhưng HSU thật có đuôi instruction dài + ChatML `system:\n` / `user:Generate` → v4 continue-train trên suffix dài (không copy hàng test, heuristics OFF).

**Kết luận vận hành:** nộp **v4** — pure DL, τ=0.90, forensic 9/9, F1 public ≈ 0.9811. Rủi ro còn lại: private-template shift + latency chưa đo Colab.

---

## 4. Vì sao từng chi tiết cấu hình bị khóa

### MiniLM + `checkpoints/binary/best` (v4)
Weights promote từ `checkpoints/runs/vong_bang_v4/binary/best` (SHA-256 ghi trong `MANIFEST.json` khi package).

### τ = 0.90
Recall Unsafe cao; τ cao hơn historically làm fail forensic.

### Heuristics OFF
Tránh phụ thuộc template string; tránh mâu thuẫn báo cáo “deep learning”.

### Giữ system + user
Điều kiện để Safe/Unsafe meta của BTC tồn tại trong input.

### Không risk-category / không ONNX bắt buộc khi chấm
Chỉ binary được tính F1 + latency.

### Không dùng hybrid Kaggle / self-train
Leakage — script không thuộc ZIP nộp.

---

## 5. Việc còn lại trước gửi email

- Upload ckpt Drive/HF, điền `CKPT_URL`, đo Colab **3×10k**, điền latency vào `EMAIL_VONG_BANG` + `bao_cao_vong_bang`.
- `python scripts/package_submission.py` (allowlist; không gồm doc/script leakage).
- Chuẩn bị slide + demo cho Chung kết (sau hạn Bảng).

---

## 6. Tóm tắt một câu

**Nộp MiniLM v4 @ τ=0.90 heuristics OFF vì sửa root cause mất system context, học đủ template dài kiểu HSU bằng data+model (không rule/leakage), đạt F1 public ≈0.9811 và forensic 9/9 — còn phải chứng minh latency Colab và đề phòng private-template shift.**
