"""Page 7: Reports and Exports — Download Datasets, Evaluation CSV/JSON, PDF & Project Report."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from modules.dataset_manager import export_dataset_bytes
from modules.evaluator import compare_datasets, load_heldout_questions
from modules.reporting import (
    build_comparison_json_bytes,
    build_eval_csv_bytes,
    build_evaluation_pdf_bytes,
    build_project_markdown_report,
)
from modules.ui_helpers import apply_saas_theme, init_session_state, render_sidebar_status

st.set_page_config(page_title="Reports and Exports — IndicMind AI", page_icon="📥", layout="wide")
apply_saas_theme()
init_session_state()
render_sidebar_status()

st.title("Reports and Exports")
st.caption(
    "Download original and improved datasets, evaluation CSV/JSON, a formatted PDF evaluation report, "
    "and the complete Markdown project report with provenance."
)

orig_df = st.session_state.get("original_df")
impr_df = st.session_state.get("improved_df")

if orig_df is None and impr_df is None:
    st.info("Load or upload datasets first to enable exports.")
    st.stop()

st.subheader("1. Dataset Exports")
d1, d2, d3, d4 = st.columns(4)
with d1:
    if orig_df is not None:
        st.download_button(
            "Original Dataset (CSV)",
            data=export_dataset_bytes(orig_df, "csv"),
            file_name="indicmind_original.csv",
            mime="text/csv",
            use_container_width=True,
        )
with d2:
    if orig_df is not None:
        st.download_button(
            "Original Dataset (JSONL)",
            data=export_dataset_bytes(orig_df, "jsonl"),
            file_name="indicmind_original.jsonl",
            mime="application/jsonl",
            use_container_width=True,
        )
with d3:
    if impr_df is not None:
        st.download_button(
            "Improved Dataset (CSV)",
            data=export_dataset_bytes(impr_df, "csv"),
            file_name="indicmind_improved.csv",
            mime="text/csv",
            use_container_width=True,
        )
with d4:
    if impr_df is not None:
        st.download_button(
            "Improved Dataset (JSONL)",
            data=export_dataset_bytes(impr_df, "jsonl"),
            file_name="indicmind_improved.jsonl",
            mime="application/jsonl",
            use_container_width=True,
        )

st.divider()
st.subheader("2. Evaluation & Project Reports")

if orig_df is None or impr_df is None:
    st.warning("Load both Original and Improved datasets to generate Before-vs-After evaluation reports.")
    st.stop()

eval_res = st.session_state.get("eval_result")
if eval_res is None:
    with st.spinner("Computing evaluation metrics for report export..."):
        eval_res = compare_datasets(orig_df, impr_df, heldout_df=load_heldout_questions())
        st.session_state["eval_result"] = eval_res

provenance = {
    "original_source": st.session_state.get("original_source", "Unknown"),
    "improved_source": st.session_state.get("improved_source", "Unknown"),
    "adaption_dataset_id": st.session_state.get("adaption_dataset_id") or "N/A",
    "adaption_status": st.session_state.get("adaption_status") or "N/A",
    "adaption_is_real_run": bool(st.session_state.get("adaption_is_real_run", False)),
}

r1, r2, r3, r4 = st.columns(4)
with r1:
    st.download_button(
        "Evaluation Results (CSV)",
        data=build_eval_csv_bytes(eval_res),
        file_name="indicmind_evaluation_results.csv",
        mime="text/csv",
        use_container_width=True,
    )
with r2:
    st.download_button(
        "Dataset Comparison (JSON)",
        data=build_comparison_json_bytes(eval_res, provenance=provenance),
        file_name="indicmind_dataset_comparison.json",
        mime="application/json",
        use_container_width=True,
    )
with r3:
    st.download_button(
        "Evaluation Report (PDF)",
        data=build_evaluation_pdf_bytes(eval_res, provenance=provenance),
        file_name="indicmind_evaluation_report.pdf",
        mime="application/pdf",
        use_container_width=True,
    )
with r4:
    md_report = build_project_markdown_report(eval_res, provenance=provenance)
    st.download_button(
        "Complete Project Report (MD)",
        data=md_report.encode("utf-8"),
        file_name="indicmind_project_report.md",
        mime="text/markdown",
        use_container_width=True,
    )

with st.expander("Preview Project Report & Comparison Graphs"):
    orig_s = eval_res["original_stats"]
    impr_s = eval_res["improved_stats"]
    orig_h = eval_res["original_heldout"]
    impr_h = eval_res["improved_heldout"]

    g1, g2 = st.columns(2)
    with g1:
        fig_q = go.Figure(
            data=[
                go.Bar(
                    name="Original",
                    x=["Unique %", "Lang Consist %", "Quality Score", "Missing %", "Duplicate %"],
                    y=[
                        orig_s["unique_instruction_pct"],
                        orig_s["language_consistency_pct"],
                        orig_s["response_quality_score"],
                        orig_s["missing_field_pct"],
                        orig_s["duplicate_pct"],
                    ],
                    marker_color="#94A3B8",
                ),
                go.Bar(
                    name="Improved",
                    x=["Unique %", "Lang Consist %", "Quality Score", "Missing %", "Duplicate %"],
                    y=[
                        impr_s["unique_instruction_pct"],
                        impr_s["language_consistency_pct"],
                        impr_s["response_quality_score"],
                        impr_s["missing_field_pct"],
                        impr_s["duplicate_pct"],
                    ],
                    marker_color="#4F46E5",
                ),
            ]
        )
        fig_q.update_layout(title="Dataset Quality Comparison", barmode="group", height=320, margin=dict(t=40, b=20))
        st.plotly_chart(fig_q, use_container_width=True)
    with g2:
        fig_h = go.Figure(
            data=[
                go.Bar(
                    name="Original",
                    x=["Coverage Rate %", "Keyword Recall %", "Language Match %"],
                    y=[orig_h["coverage_rate_pct"], orig_h["keyword_recall_pct"], orig_h["language_match_pct"]],
                    marker_color="#94A3B8",
                ),
                go.Bar(
                    name="Improved",
                    x=["Coverage Rate %", "Keyword Recall %", "Language Match %"],
                    y=[impr_h["coverage_rate_pct"], impr_h["keyword_recall_pct"], impr_h["language_match_pct"]],
                    marker_color="#10B981",
                ),
            ]
        )
        fig_h.update_layout(title="60 Held-Out Questions Comparison", barmode="group", yaxis_range=[0, 105], height=320, margin=dict(t=40, b=20))
        st.plotly_chart(fig_h, use_container_width=True)

    st.markdown(md_report)
