"""Reporting & export module: CSV, JSON, Markdown, and PDF report generation."""

from __future__ import annotations

import io
import json
from datetime import datetime, timezone
from typing import Any

import pandas as pd
from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.graphics.charts.legends import Legend
from reportlab.graphics.shapes import Drawing, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def build_comparison_json_bytes(
    eval_result: dict[str, Any],
    provenance: dict[str, Any] | None = None,
) -> bytes:
    """Serialize Before-vs-After comparison metrics and provenance to formatted JSON bytes."""
    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "project": "IndicMind AI - Telugu-English Learning Assistant",
        "evaluation_type": eval_result.get("evaluation_type", ""),
        "disclaimer": eval_result.get("disclaimer", ""),
        "provenance": provenance or {},
        "original_stats": eval_result.get("original_stats", {}),
        "improved_stats": eval_result.get("improved_stats", {}),
        "original_heldout": eval_result.get("original_heldout", {}),
        "improved_heldout": eval_result.get("improved_heldout", {}),
        "deltas": eval_result.get("deltas", {}),
        "formulas": eval_result.get("formulas", {}),
    }
    return json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")


def build_eval_csv_bytes(eval_result: dict[str, Any]) -> bytes:
    """Serialize per-question held-out evaluation results to CSV bytes."""
    df = eval_result.get("per_question_df")
    if isinstance(df, pd.DataFrame) and not df.empty:
        return df.to_csv(index=False).encode("utf-8-sig")
    return b"question_id,dataset,question,top_similarity,covered,keyword_recall_pct,language_match\n"


def build_project_markdown_report(
    eval_result: dict[str, Any],
    provenance: dict[str, Any] | None = None,
) -> str:
    """Generate a complete Markdown project & evaluation report."""
    prov = provenance or {}
    orig = eval_result.get("original_stats", {})
    impr = eval_result.get("improved_stats", {})
    orig_h = eval_result.get("original_heldout", {})
    impr_h = eval_result.get("improved_heldout", {})
    deltas = eval_result.get("deltas", {})

    lines = [
        "# IndicMind AI — Evaluation & Project Report",
        "",
        f"**Generated (UTC):** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}",
        f"**Evaluation Mode:** {eval_result.get('evaluation_type', 'Dataset-Quality Evaluation')}",
        "",
        f"> **Methodology Note:** {eval_result.get('disclaimer', '')}",
        "",
        "## 1. Dataset Provenance & Adaption Run Details",
        f"- **Original Dataset Source:** {prov.get('original_source', 'Uploaded / Sample Original Dataset')}",
        f"- **Improved Dataset Source:** {prov.get('improved_source', 'Adaption / Sample Improved Dataset')}",
        f"- **Adaption Dataset ID:** {prov.get('adaption_dataset_id', 'N/A (Manual / Sample)')}",
        f"- **Adaption Run Status:** {prov.get('adaption_status', 'N/A')}",
        "",
        "## 2. Dataset Quality Comparison (Before vs After)",
        "| Metric | Original | Improved | Delta |",
        "|---|---:|---:|---:|",
        f"| Total Examples | {orig.get('total_examples', 0)} | {impr.get('total_examples', 0)} | {deltas.get('total_examples_delta', 0):+d} |",
        f"| Missing-Field % | {orig.get('missing_field_pct', 0)}% | {impr.get('missing_field_pct', 0)}% | {deltas.get('missing_field_pct_delta', 0):+.2f}% |",
        f"| Duplicate % | {orig.get('duplicate_pct', 0)}% | {impr.get('duplicate_pct', 0)}% | {deltas.get('duplicate_pct_delta', 0):+.2f}% |",
        f"| Unique Instruction % | {orig.get('unique_instruction_pct', 0)}% | {impr.get('unique_instruction_pct', 0)}% | {deltas.get('unique_instruction_pct_delta', 0):+.2f}% |",
        f"| Avg Response Length (chars) | {orig.get('avg_response_length', 0)} | {impr.get('avg_response_length', 0)} | {deltas.get('avg_response_length_delta', 0):+.2f} |",
        f"| Language Consistency % | {orig.get('language_consistency_pct', 0)}% | {impr.get('language_consistency_pct', 0)}% | {deltas.get('language_consistency_pct_delta', 0):+.2f}% |",
        f"| Response Quality Score | {orig.get('response_quality_score', 0)} | {impr.get('response_quality_score', 0)} | {deltas.get('response_quality_score_delta', 0):+.2f} |",
        "",
        "## 3. Fixed 60 Held-Out Questions Retrieval Coverage",
        "| Metric | Original | Improved | Delta |",
        "|---|---:|---:|---:|",
        f"| Mean TF-IDF Similarity | {orig_h.get('mean_similarity', 0)} | {impr_h.get('mean_similarity', 0)} | {deltas.get('heldout_similarity_delta', 0):+.4f} |",
        f"| Coverage Rate (>= 0.18) | {orig_h.get('coverage_rate_pct', 0)}% | {impr_h.get('coverage_rate_pct', 0)}% | {deltas.get('heldout_coverage_delta_pct', 0):+.2f}% |",
        f"| Keyword Recall % | {orig_h.get('keyword_recall_pct', 0)}% | {impr_h.get('keyword_recall_pct', 0)}% | {deltas.get('heldout_keyword_recall_delta_pct', 0):+.2f}% |",
        f"| Language Match % | {orig_h.get('language_match_pct', 0)}% | {impr_h.get('language_match_pct', 0)}% | — |",
        "",
        "## 4. Visual Comparison Graphs",
        "```mermaid",
        "xychart-beta",
        '    title "Dataset Quality Comparison: Original vs Improved (%)"',
        '    x-axis ["Unique %", "Lang Consist %", "Quality Score", "Missing %", "Duplicate %"]',
        "    y-axis 0 --> 100",
        (
            f"    bar [{orig.get('unique_instruction_pct', 0)}, {orig.get('language_consistency_pct', 0)}, "
            f"{orig.get('response_quality_score', 0)}, {orig.get('missing_field_pct', 0)}, {orig.get('duplicate_pct', 0)}]"
        ),
        (
            f"    bar [{impr.get('unique_instruction_pct', 0)}, {impr.get('language_consistency_pct', 0)}, "
            f"{impr.get('response_quality_score', 0)}, {impr.get('missing_field_pct', 0)}, {impr.get('duplicate_pct', 0)}]"
        ),
        "```",
        "",
        "```mermaid",
        "xychart-beta",
        '    title "60 Held-Out Questions Evaluation: Original vs Improved (%)"',
        '    x-axis ["Coverage Rate %", "Keyword Recall %", "Language Match %"]',
        "    y-axis 0 --> 100",
        (
            f"    bar [{orig_h.get('coverage_rate_pct', 0)}, {orig_h.get('keyword_recall_pct', 0)}, "
            f"{orig_h.get('language_match_pct', 0)}]"
        ),
        (
            f"    bar [{impr_h.get('coverage_rate_pct', 0)}, {impr_h.get('keyword_recall_pct', 0)}, "
            f"{impr_h.get('language_match_pct', 0)}]"
        ),
        "```",
        "",
        "## 5. Evaluation Formulas",
    ]
    for name, formula in eval_result.get("formulas", {}).items():
        lines.append(f"- **{name}:** `{formula}`")

    return "\n".join(lines) + "\n"


def _build_pdf_bar_chart(
    title: str,
    categories: list[str],
    orig_values: list[float],
    impr_values: list[float],
    width: int = 480,
    height: int = 190,
) -> Drawing:
    """Create a grouped VerticalBarChart Drawing for ReportLab PDF reports."""
    drawing = Drawing(width, height)
    drawing.add(String(10, height - 14, title, fontName="Helvetica-Bold", fontSize=10, fillColor=colors.HexColor("#1E1B4B")))

    chart = VerticalBarChart()
    chart.x = 40
    chart.y = 32
    chart.width = width - 70
    chart.height = height - 62
    chart.data = [orig_values, impr_values]
    chart.categoryAxis.categoryNames = categories
    chart.categoryAxis.labels.fontName = "Helvetica"
    chart.categoryAxis.labels.fontSize = 8
    chart.valueAxis.valueMin = 0
    chart.valueAxis.valueMax = 105
    chart.valueAxis.valueStep = 20
    chart.valueAxis.labels.fontSize = 8
    chart.bars[0].fillColor = colors.HexColor("#94A3B8")
    chart.bars[1].fillColor = colors.HexColor("#4F46E5")
    chart.groupSpacing = 12
    chart.barSpacing = 3
    drawing.add(chart)

    legend = Legend()
    legend.x = width - 135
    legend.y = height - 16
    legend.fontSize = 8
    legend.alignment = "right"
    legend.columnMaximum = 1
    legend.colorNamePairs = [
        (colors.HexColor("#94A3B8"), "Original"),
        (colors.HexColor("#4F46E5"), "Improved"),
    ]
    drawing.add(legend)
    return drawing


def build_evaluation_pdf_bytes(
    eval_result: dict[str, Any],
    provenance: dict[str, Any] | None = None,
) -> bytes:
    """Generate a clean, structured PDF evaluation report using ReportLab."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=36, leftMargin=36, topMargin=36, bottomMargin=36)
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "IndicTitle", parent=styles["Heading1"], fontSize=18, textColor=colors.HexColor("#1E1B4B"), spaceAfter=8
    )
    h2_style = ParagraphStyle(
        "IndicH2", parent=styles["Heading2"], fontSize=13, textColor=colors.HexColor("#4F46E5"), spaceBefore=12, spaceAfter=6
    )
    body_style = styles["BodyText"]

    prov = provenance or {}
    orig = eval_result.get("original_stats", {})
    impr = eval_result.get("improved_stats", {})
    orig_h = eval_result.get("original_heldout", {})
    impr_h = eval_result.get("improved_heldout", {})
    deltas = eval_result.get("deltas", {})

    elements: list[Any] = [
        Paragraph("IndicMind AI — Evaluation Report", title_style),
        Paragraph(
            f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} | "
            f"Mode: {eval_result.get('evaluation_type', 'Dataset-Quality Evaluation')}",
            body_style,
        ),
        Spacer(1, 8),
        Paragraph(f"<b>Methodology Note:</b> {eval_result.get('disclaimer', '')}", body_style),
        Paragraph("1. Dataset Provenance & Adaption Details", h2_style),
        Paragraph(
            f"Original Source: {prov.get('original_source', 'Sample / Uploaded')}<br/>"
            f"Improved Source: {prov.get('improved_source', 'Sample / Uploaded')}<br/>"
            f"Adaption Dataset ID: {prov.get('adaption_dataset_id', 'N/A')}<br/>"
            f"Adaption Status: {prov.get('adaption_status', 'N/A')}",
            body_style,
        ),
        Paragraph("2. Dataset Quality Metrics (Original vs Improved)", h2_style),
    ]

    table_data = [
        ["Metric", "Original", "Improved", "Delta"],
        ["Total Examples", str(orig.get("total_examples", 0)), str(impr.get("total_examples", 0)), f"{deltas.get('total_examples_delta', 0):+d}"],
        ["Missing-Field %", f"{orig.get('missing_field_pct', 0)}%", f"{impr.get('missing_field_pct', 0)}%", f"{deltas.get('missing_field_pct_delta', 0):+.2f}%"],
        ["Duplicate %", f"{orig.get('duplicate_pct', 0)}%", f"{impr.get('duplicate_pct', 0)}%", f"{deltas.get('duplicate_pct_delta', 0):+.2f}%"],
        ["Unique Instruction %", f"{orig.get('unique_instruction_pct', 0)}%", f"{impr.get('unique_instruction_pct', 0)}%", f"{deltas.get('unique_instruction_pct_delta', 0):+.2f}%"],
        ["Avg Response Length (chars)", str(orig.get("avg_response_length", 0)), str(impr.get("avg_response_length", 0)), f"{deltas.get('avg_response_length_delta', 0):+.2f}"],
        ["Language Consistency %", f"{orig.get('language_consistency_pct', 0)}%", f"{impr.get('language_consistency_pct', 0)}%", f"{deltas.get('language_consistency_pct_delta', 0):+.2f}%"],
        ["Response Quality Score", str(orig.get("response_quality_score", 0)), str(impr.get("response_quality_score", 0)), f"{deltas.get('response_quality_score_delta', 0):+.2f}"],
        ["60-Q Coverage Rate %", f"{orig_h.get('coverage_rate_pct', 0)}%", f"{impr_h.get('coverage_rate_pct', 0)}%", f"{deltas.get('heldout_coverage_delta_pct', 0):+.2f}%"],
        ["60-Q Keyword Recall %", f"{orig_h.get('keyword_recall_pct', 0)}%", f"{impr_h.get('keyword_recall_pct', 0)}%", f"{deltas.get('heldout_keyword_recall_delta_pct', 0):+.2f}%"],
    ]

    table = Table(table_data, colWidths=[190, 95, 95, 95])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#4F46E5")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    elements.append(table)
    elements.append(Spacer(1, 12))
    elements.append(Paragraph("3. Visual Comparison Charts", h2_style))
    elements.append(
        _build_pdf_bar_chart(
            title="Dataset Quality Metrics: Original vs Improved (%)",
            categories=["Unique %", "Lang Consist %", "Quality Score", "Missing %", "Duplicate %"],
            orig_values=[
                float(orig.get("unique_instruction_pct", 0)),
                float(orig.get("language_consistency_pct", 0)),
                float(orig.get("response_quality_score", 0)),
                float(orig.get("missing_field_pct", 0)),
                float(orig.get("duplicate_pct", 0)),
            ],
            impr_values=[
                float(impr.get("unique_instruction_pct", 0)),
                float(impr.get("language_consistency_pct", 0)),
                float(impr.get("response_quality_score", 0)),
                float(impr.get("missing_field_pct", 0)),
                float(impr.get("duplicate_pct", 0)),
            ],
        )
    )
    elements.append(Spacer(1, 8))
    elements.append(
        _build_pdf_bar_chart(
            title="60 Held-Out Questions Retrieval Metrics: Original vs Improved (%)",
            categories=["Coverage Rate %", "Keyword Recall %", "Language Match %"],
            orig_values=[
                float(orig_h.get("coverage_rate_pct", 0)),
                float(orig_h.get("keyword_recall_pct", 0)),
                float(orig_h.get("language_match_pct", 0)),
            ],
            impr_values=[
                float(impr_h.get("coverage_rate_pct", 0)),
                float(impr_h.get("keyword_recall_pct", 0)),
                float(impr_h.get("language_match_pct", 0)),
            ],
        )
    )
    elements.append(Paragraph("4. Evaluation Metric Formulas", h2_style))
    for name, formula in eval_result.get("formulas", {}).items():
        elements.append(Paragraph(f"<b>{name}:</b> {formula}", body_style))

    doc.build(elements)
    return buffer.getvalue()
