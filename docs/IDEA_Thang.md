# IDEA_Thang — Submission checklist (Vòng Bảng)

Phân công hiện tại (cập nhật 2026-08-10):

| Người | Việc |
|---|---|
| **Thắng** | Slide + demo Chung kết |
| **Tú** | 5 bước nộp Vòng Bảng bên dưới (Drive → Colab latency → điền số → ZIP → email) |

Cấu hình khóa không đổi: MiniLM · `checkpoints/binary/best` · τ **0.90** · heuristics **OFF** · F1 ≈ **0.9811** · forensic **9/9** · hạn **17:00 12/08/2026**.

Repo: https://github.com/thtcsec/phoenix-guard (`main`)

---

## 1. Bối cảnh ngắn (để khỏi lệch hướng)

Tú đã khóa đường nộp pure DL. Số F1 ~0.98 đến từ model hiểu **system + user** và template dài kiểu HSU — không phải rule, không phải self-train trên nhãn test.

Việc còn lại quyết định điểm **tốc độ (40%)** và **uy tín hồ sơ**: đo latency Colab, điền số liệu, gửi artifact sạch. ZIP tay cũ / email claim 0.9830 / `IDEA.md` mâu thuẫn — **không được gửi**.

Đóng gói chuẩn:

```bash
git pull origin main
python scripts/package_submission.py
# → outputs/submission/Firewall404_PhoenixGuard_source.zip
# → MANIFEST.json (có SHA-256 checkpoint)
```

---

## 2. Checklist — làm theo thứ tự

### Bước 1 — Đồng bộ code
- `git pull origin main`
- Đọc `docs/EMAIL_VONG_BANG.txt`, `docs/bao_cao_vong_bang.md`, `docs/HUONG_DAN_VONG_BANG.md`
- **Không** dùng `docs/EMAIL_NOI_DUNG.txt`, `IDEA.md`, hay ZIP `Firewall404_PhoenixGuard_source(Thang).zip`

### Bước 2 — Đưa checkpoint lên Drive hoặc Hugging Face
- Upload nguyên folder `checkpoints/binary/best` (có `model.safetensors`, tokenizer, config)
- Quyền: **anyone with link** (hoặc public HF repo)
- Đối chiếu SHA-256 trong `MANIFEST.json`:  
  `0791527F8970DEF05BC9248ACD918DAD644ECFFD3681445BE5FAFA9AC02821D6`
- Copy link → điền vào notebook: biến `CKPT_URL`

### Bước 3 — Đo latency trên Colab (bắt buộc)
Mở `notebooks/PhoenixGuard_VongBang_Colab.ipynb`:

1. Runtime → GPU  
2. Dán `CKPT_URL`, upload CSV test BTC  
3. Run all  
4. Chạy **3 lần** đoạn 10.000 prompt; lấy **median** `total_seconds` và `ms_per_prompt`  
5. Ghi thêm: tên GPU Colab, phiên bản torch/CUDA (cell install đã in)

Không đổi `THRESHOLD`, không bật heuristics, không đổi model.

### Bước 4 — Điền số vào hồ sơ
Cập nhật hai chỗ (cùng một bộ số latency):

- `docs/EMAIL_VONG_BANG.txt` — dòng Latency 10.000 prompt  
- `docs/bao_cao_vong_bang.md` — mục Latency  

Giữ nguyên: F1 **0.9811**, forensic **9/9**, τ **0.90**, heuristics **OFF**.  
Nếu BTC cần PDF: xuất từ `bao_cao_vong_bang.md` (không dùng PDF sơ loại cũ).

### Bước 5 — Đóng gói lại và gửi email
```bash
python scripts/package_submission.py
```

Gửi `fit@hoasen.edu.vn`:

- Tiêu đề / nội dung theo `docs/EMAIL_VONG_BANG.txt` (đã điền latency + `CKPT_URL`)  
- Đính: source ZIP mới, notebook Colab, báo cáo (md/PDF)  
- Kèm: link repo + link checkpoint  

**Hạn: trước 17:00, 12/08/2026.**

---

## 3. Việc tuyệt đối không làm

| Không | Vì sao |
|---|---|
| Bật HeuristicFilter / keyword override | Sai tinh thần pure DL; số F1 “đẹp” kiểu rule dễ bị soi |
| Self-train / hybrid trên nhãn test | Leakage — cấm |
| Đổi τ lên 0.99 “cho chắc” | Từng làm lọt attack trên forensic |
| Gửi ZIP/email cũ (0.9830, sơ loại, IDEA.md) | Tự mâu thuẫn hồ sơ |
| Train / đổi backbone một mình | Dễ phá forensic + lệch cấu hình khóa |
| Cascade 2-stage chưa đo tổng điểm | Không phải đường nộp hiện tại |

---

## 4. Sau khi nộp Vòng Bảng — chuẩn bị Chung kết

BTC đã nhắc các đội chủ động chuẩn bị:

1. Hoàn thiện / tối ưu sản phẩm (nếu còn vòng sau)  
2. **Slide** giới thiệu mô hình, giải pháp, kết quả  
3. **Demo trực tiếp** + sẵn sàng Q&A giám khảo  

Gợi ý nội dung slide (ngắn): bài toán Safe/Unsafe → normalize giữ system+user → MiniLM τ=0.90 → F1 public / forensic / latency Colab → hạn chế private-template shift.

---

## 5. Khi xong, báo Tú một dòng

`CKPT_URL=... | latency median=...s (... ms/prompt) | GPU=... | đã gửi email=yes/no`

Có blocker (Drive quyền, Colab hết GPU, BTC hỏi thêm format) — nhắn ngay, đừng tự đổi cấu hình nộp.
