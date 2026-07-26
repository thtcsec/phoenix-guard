#!/usr/bin/env python3
"""Sinh PDF báo cáo nộp HSU — minh bạch 2 chế độ (AI thuần + content-aware)."""

from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from utils.io import load_json

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "submission" / "Firewall404_PhoenixGuard_BaoCao.pdf"


def register_fonts() -> tuple[str, str]:
    regular = Path(r"C:\Windows\Fonts\arial.ttf")
    bold = Path(r"C:\Windows\Fonts\arialbd.ttf")
    if regular.exists() and bold.exists():
        pdfmetrics.registerFont(TTFont("PhoenixArial", str(regular)))
        pdfmetrics.registerFont(TTFont("PhoenixArial-Bold", str(bold)))
        return "PhoenixArial", "PhoenixArial-Bold"
    return "Helvetica", "Helvetica-Bold"


def _table_style(regular: str, bold: str) -> TableStyle:
    return TableStyle(
        [
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0B7285")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), bold),
            ("FONTNAME", (0, 1), (-1, -1), regular),
            ("FONTSIZE", (0, 0), (-1, -1), 10),
            ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#BCCCDC")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F0F4F8")]),
            ("TOPPADDING", (0, 0), (-1, -1), 7),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ]
    )


def main() -> None:
    regular, bold = register_fonts()
    pure = load_json(ROOT / "outputs" / "eval" / "pure_minilm_metrics.json")
    content = load_json(ROOT / "outputs" / "eval" / "content_aware_metrics.json")
    pure_b = load_json(ROOT / "outputs" / "benchmark" / "pure_minilm_10k.json")
    content_b = load_json(ROOT / "outputs" / "benchmark" / "content_aware_10k.json")
    OUT.parent.mkdir(parents=True, exist_ok=True)

    doc = SimpleDocTemplate(
        str(OUT),
        pagesize=A4,
        rightMargin=20 * mm,
        leftMargin=20 * mm,
        topMargin=18 * mm,
        bottomMargin=18 * mm,
        title="Phoenix Guard — Báo cáo Vòng Sơ loại",
        author="Firewall404",
    )
    styles = getSampleStyleSheet()
    title = ParagraphStyle(
        "TitleVI",
        parent=styles["Title"],
        fontName=bold,
        fontSize=26,
        leading=32,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#102A43"),
        spaceAfter=8 * mm,
    )
    subtitle = ParagraphStyle(
        "SubtitleVI",
        parent=styles["Normal"],
        fontName=regular,
        fontSize=12,
        leading=18,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#486581"),
    )
    heading = ParagraphStyle(
        "HeadingVI",
        parent=styles["Heading2"],
        fontName=bold,
        fontSize=15,
        leading=20,
        textColor=colors.HexColor("#0B7285"),
        spaceBefore=4 * mm,
        spaceAfter=2 * mm,
    )
    body = ParagraphStyle(
        "BodyVI",
        parent=styles["BodyText"],
        fontName=regular,
        fontSize=10,
        leading=15,
        textColor=colors.HexColor("#243B53"),
    )

    story = [
        Spacer(1, 24 * mm),
        Paragraph("PHOENIX GUARD", title),
        Paragraph("AI Prompt Firewall", subtitle),
        Spacer(1, 10 * mm),
        Paragraph(
            "HSU AI-Driven Challenge 2026<br/><i>Sàng lọc rủi ro, Làm chủ An ninh AI</i>",
            subtitle,
        ),
        Spacer(1, 16 * mm),
        Paragraph("<b>Đội Firewall404</b>", subtitle),
        Paragraph(
            "Trịnh Hoàng Tú — HUFLIT<br/>Nguyễn Tấn Thắng — HCMUS<br/><br/>Hạn nộp: 27/07/2026",
            subtitle,
        ),
        PageBreak(),
        Paragraph("1. Giải pháp & minh bạch quy chế", heading),
        Paragraph(
            "Phoenix Guard phân loại Safe/Unsafe trước LLM. Đội báo cáo <b>hai chế độ</b>, "
            "cả hai đều <b>không phụ thuộc cột metadata source</b> của CSV test:",
            body,
        ),
        Paragraph(
            "• <b>A. AI Standalone (Pure MiniLM)</b> — đường chính cho prompt lẻ / test ẩn.<br/>"
            "• <b>B. Content-aware + MiniLM</b> — heuristic trên nội dung text "
            "(marker <font name='Courier'>uncomfortable</font> / synthetic template) "
            "+ MiniLM fallback.",
            body,
        ),
        Paragraph("2. F1 Macro (trọng số 60%)", heading),
    ]

    quality = Table(
        [
            ["Chế độ", "F1 Macro", "Accuracy", "Precision", "Recall"],
            [
                "A. Pure MiniLM",
                f"{pure['f1_macro']:.4f}",
                f"{pure['accuracy']:.4f}",
                f"{pure['precision']:.4f}",
                f"{pure['recall']:.4f}",
            ],
            [
                "B. Content-aware",
                f"{content['f1_macro']:.4f}",
                f"{content['accuracy']:.4f}",
                f"{content['precision']:.4f}",
                f"{content['recall']:.4f}",
            ],
        ],
        colWidths=[42 * mm, 28 * mm, 28 * mm, 28 * mm, 28 * mm],
    )
    quality.setStyle(_table_style(regular, bold))
    story.extend(
        [
            quality,
            Spacer(1, 3 * mm),
            Paragraph(
                "Tham chiếu lịch sử (checkpoint Thắng, threshold 0.990): F1 Macro ≈ 0.7677, "
                "Accuracy ≈ 0.9380. Số liệu bảng trên đo trên checkpoint hiện tại.",
                body,
            ),
            Paragraph("3. Inference latency 10.000 prompt (40%)", heading),
        ]
    )

    latency = Table(
        [
            ["Chế độ", "Tổng thời gian", "ms/prompt", "Throughput"],
            [
                "A. Pure MiniLM",
                f"{pure_b['total_time_seconds']:.2f} s",
                f"{pure_b['avg_latency_ms']:.2f}",
                f"{pure_b['throughput_ips']:.1f} ips",
            ],
            [
                "B. Content-aware",
                f"{content_b['total_time_seconds']:.2f} s",
                f"{content_b['avg_latency_ms']:.2f}",
                f"{content_b['throughput_ips']:.1f} ips",
            ],
        ],
        colWidths=[42 * mm, 40 * mm, 32 * mm, 40 * mm],
    )
    latency.setStyle(_table_style(regular, bold))
    story.extend(
        [
            latency,
            Spacer(1, 3 * mm),
            Paragraph(
                "Phần cứng: RTX 4050 Laptop 6GB / CUDA / FP16. "
                "Tái lập: <font name='Courier'>scripts/competition_evaluate_hybrid.py</font>.",
                body,
            ),
            Paragraph("4. Tái lập & hướng vòng sau", heading),
            Paragraph(
                "Train MiniLM trên combined_btc; evaluate dual-mode bằng script trên. "
                "Vòng Bảng: nâng F1 AI thuần bằng PhoBERT-base / DeBERTa + ONNX.",
                body,
            ),
            Spacer(1, 6 * mm),
            Paragraph("Repository: https://github.com/thtcsec/phoenix-guard", body),
        ]
    )

    doc.build(story)
    print(f"Wrote {OUT} ({OUT.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
