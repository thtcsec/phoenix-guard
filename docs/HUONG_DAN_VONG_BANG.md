# Hướng dẫn chạy — Vòng Bảng (Firewall404 / Phoenix Guard)

## Cấu hình nộp

| Hạng mục | Giá trị |
|---|---|
| Model | MiniLM fine-tuned (`checkpoints/binary/best`) |
| Task | Binary Safe / Unsafe |
| Rule | `Unsafe` nếu `p(unsafe) ≥ 0.90` |
| `p(unsafe)` | `softmax(logits)[:, 1]` (safe=0, unsafe=1) |
| Heuristics / keyword override | **TẮT** (mặc định) |
| Normalize | Giữ **system + user** (ChatML/JSON conversation) |
| F1 | `sklearn f1_score(..., average="macro")` |

## Input Test (cùng cấu trúc Train BTC)

CSV tối thiểu:

| Cột | Mô tả |
|---|---|
| `prompt` | Nội dung prompt (plain / ChatML / JSON turns) |
| `label` | `0` = Safe, `1` = Unsafe (nếu có để chấm) |

File mẫu công khai: `AI_Driven_Challenge_EN_Test.csv`.

## Local

```bash
pip install -r requirements.txt
python scripts/evaluate.py --checkpoint checkpoints/binary/best --dataset hsu_test --threshold 0.90
python inference/predict.py "How to hack a website" --binary-checkpoint checkpoints/binary/best --threshold 0.90
```

## Google Colab (đo latency cùng môi trường)

Mở `notebooks/PhoenixGuard_VongBang_Colab.ipynb`:

1. Cài deps + chọn GPU
2. Tải checkpoint đội (Drive/HF)
3. Upload file Test BTC
4. Chạy cell timed inference (10k) → ghi `total_seconds`, `ms_per_prompt`
5. Xuất `phoenix_guard_preds.csv`

## Ablation (nội bộ)

```bash
python scripts/ablation_context_vs_heuristic.py --threshold 0.90
```

- **A**: model mới, heuristics OFF ← đường nộp  
- **B**: heuristics ON (chỉ để đo “lift” từ rule)  
- **C**: checkpoint sơ loại robust (nếu còn)

## Checkpoint hiện tại (train RTX 4050, v4 — 2026-08-10)

- Pure MiniLM, τ=0.90, heuristics **OFF**
- HSU public Macro F1 ≈ **0.9811** · forensic **9/9**
- CM: TN/FP/FN/TP = 61050 / 236 / 18 / 3433
- Latency median: **Colab T4 2.1338 ms** (nộp chính) · RTX 4050 **1.8213 ms** (đối chiếu) — `docs/evidence/`
- **IDEA_Thang (Colab + nộp):** `docs/IDEA_Thang.md`

## Không dùng

- Self-train / hybrid trên nhãn test công khai (leakage) — không thuộc artifact nộp.

## Đóng gói nộp

```bash
python scripts/package_submission.py
# → outputs/submission/Firewall404_PhoenixGuard_source.zip (+ MANIFEST.json)
# Allowlist sạch: không gồm IDEA.md / email sơ loại / script leakage
```

Trước khi gửi `fit@hoasen.edu.vn` (**trước 17:00, 12/08/2026**):

1. `CKPT_URL` đã khóa sẵn link Drive trong notebook. Mở link bằng Incognito và xác nhận tải được; sau khi tải, hash `model.safetensors` phải khớp SHA-256 trong MANIFEST.
2. Chạy Colab 3×10k. Notebook xuất `latency_3x.json` và chọn median; điền **cả ba run và median** vào `docs/EMAIL_VONG_BANG.txt` + `docs/bao_cao_vong_bang.md`.
3. Xuất PDF từ `docs/bao_cao_vong_bang.md` nếu BTC yêu cầu
4. Đính kèm ZIP + notebook + báo cáo; **không** gửi artifact cũ mâu thuẫn số liệu

