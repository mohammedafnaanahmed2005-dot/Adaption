"""Page 4: Before vs After Evaluation — Fixed 60 Held-Out Questions & Quality Metrics."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from modules.evaluator import compare_datasets, load_heldout_questions
from modules.ui_helpers import apply_saas_theme, init_session_state, render_sidebar_status

st.set_page_config(page_title="Before vs After Evaluation — IndicMind AI", page_icon="📊", layout="wide")
apply_saas_theme()
init_session_state()
render_sidebar_status()

st.title("Before vs After Evaluation")
st.caption(
    "Reproducible comparison of Original vs Improved datasets using dataset-quality metrics "
    "and the same fixed 60 independent held-out test questions."
)

orig_df = st.session_state.get("original_df")
impr_df = st.session_state.get("improved_df")

if orig_df is None or impr_df is None:
    st.warning(
        "Both an **Original Dataset** and an **Improved Dataset** are required for Before vs After evaluation. "
        "Upload them in **Dataset Studio** or load the built-in sample datasets from the sidebar."
    )
    st.stop()

if st.button("Run Reproducible Evaluation (60 Held-Out Questions)", type="primary"):
    with st.spinner("Evaluating Original and Improved datasets against 60 held-out questions..."):
        heldout_df = load_heldout_questions()
        st.session_state["eval_result"] = compare_datasets(orig_df, impr_df, heldout_df=heldout_df)

eval_res = st.session_state.get("eval_result")
if eval_res is None:
    with st.spinner("Computing initial evaluation..."):
        heldout_df = load_heldout_questions()
        eval_res = compare_datasets(orig_df, impr_df, heldout_df=heldout_df)
        st.session_state["eval_result"] = eval_res

st.info(f"**{eval_res['evaluation_type']}** — {eval_res['disclaimer']}")

orig_s = eval_res["original_stats"]
impr_s = eval_res["improved_stats"]
orig_h = eval_res["original_heldout"]
impr_h = eval_res["improved_heldout"]
deltas = eval_res["deltas"]

# Summary KPIs
k1, k2, k3, k4 = st.columns(4)
k1.metric(
    "Response Quality Score",
    f"{impr_s['response_quality_score']} / 100",
    delta=f"{deltas['response_quality_score_delta']:+.2f}",
)
k2.metric(
    "60-Q Coverage Rate",
    f"{impr_h['coverage_rate_pct']}%",
    delta=f"{deltas['heldout_coverage_delta_pct']:+.2f}%",
)
k3.metric(
    "60-Q Keyword Recall",
    f"{impr_h['keyword_recall_pct']}%",
    delta=f"{deltas['heldout_keyword_recall_delta_pct']:+.2f}%",
)
k4.metric(
    "Duplicate Rate",
    f"{impr_s['duplicate_pct']}%",
    delta=f"{deltas['duplicate_pct_delta']:+.2f}%",
    delta_color="inverse",
)

st.divider()

# Comparison Charts
c1, c2 = st.columns(2)
with c1:
    st.subheader("Dataset Quality Metrics")
    labels = ["Unique Inst %", "Lang Consistency %", "Quality Score", "Missing Field %", "Duplicate %"]
    orig_vals = [
        orig_s["unique_instruction_pct"],
        orig_s["language_consistency_pct"],
        orig_s["response_quality_score"],
        orig_s["missing_field_pct"],
        orig_s["duplicate_pct"],
    ]
    impr_vals = [
        impr_s["unique_instruction_pct"],
        impr_s["language_consistency_pct"],
        impr_s["response_quality_score"],
        impr_s["missing_field_pct"],
        impr_s["duplicate_pct"],
    ]
    fig = go.Figure(
        data=[
            go.Bar(name="Original", x=labels, y=orig_vals, marker_color="#94A3B8"),
            go.Bar(name="Improved", x=labels, y=impr_vals, marker_color="#4F46E5"),
        ]
    )
    fig.update_layout(barmode="group", height=360, margin=dict(t=20, b=20))
    st.plotly_chart(fig, use_container_width=True)

with c2:
    st.subheader("60 Held-Out Question Retrieval Metrics")
    h_labels = ["Coverage Rate %", "Keyword Recall %", "Language Match %"]
    h_orig = [orig_h["coverage_rate_pct"], orig_h["keyword_recall_pct"], orig_h["language_match_pct"]]
    h_impr = [impr_h["coverage_rate_pct"], impr_h["keyword_recall_pct"], impr_h["language_match_pct"]]
    fig_h = go.Figure(
        data=[
            go.Bar(name="Original", x=h_labels, y=h_orig, marker_color="#94A3B8"),
            go.Bar(name="Improved", x=h_labels, y=h_impr, marker_color="#10B981"),
        ]
    )
    fig_h.update_layout(barmode="group", yaxis_range=[0, 105], height=360, margin=dict(t=20, b=20))
    st.plotly_chart(fig_h, use_container_width=True)

# Detailed Comparison Table
st.subheader("Side-by-Side Metric Breakdown")
comparison_rows = [
    {"Metric": "Total Examples", "Original": orig_s["total_examples"], "Improved": impr_s["total_examples"], "Delta": deltas["total_examples_delta"]},
    {"Metric": "Missing-Field %", "Original": orig_s["missing_field_pct"], "Improved": impr_s["missing_field_pct"], "Delta": deltas["missing_field_pct_delta"]},
    {"Metric": "Duplicate %", "Original": orig_s["duplicate_pct"], "Improved": impr_s["duplicate_pct"], "Delta": deltas["duplicate_pct_delta"]},
    {"Metric": "Unique Instruction %", "Original": orig_s["unique_instruction_pct"], "Improved": impr_s["unique_instruction_pct"], "Delta": deltas["unique_instruction_pct_delta"]},
    {"Metric": "Avg Instruction Length (chars)", "Original": orig_s["avg_instruction_length"], "Improved": impr_s["avg_instruction_length"], "Delta": round(impr_s["avg_instruction_length"] - orig_s["avg_instruction_length"], 2)},
    {"Metric": "Avg Response Length (chars)", "Original": orig_s["avg_response_length"], "Improved": impr_s["avg_response_length"], "Delta": deltas["avg_response_length_delta"]},
    {"Metric": "Language Consistency %", "Original": orig_s["language_consistency_pct"], "Improved": impr_s["language_consistency_pct"], "Delta": deltas["language_consistency_pct_delta"]},
    {"Metric": "Response Quality Score", "Original": orig_s["response_quality_score"], "Improved": impr_s["response_quality_score"], "Delta": deltas["response_quality_score_delta"]},
    {"Metric": "Held-Out Mean Similarity", "Original": orig_h["mean_similarity"], "Improved": impr_h["mean_similarity"], "Delta": deltas["heldout_similarity_delta"]},
    {"Metric": "Held-Out Coverage Rate %", "Original": orig_h["coverage_rate_pct"], "Improved": impr_h["coverage_rate_pct"], "Delta": deltas["heldout_coverage_delta_pct"]},
    {"Metric": "Held-Out Keyword Recall %", "Original": orig_h["keyword_recall_pct"], "Improved": impr_h["keyword_recall_pct"], "Delta": deltas["heldout_keyword_recall_delta_pct"]},
]
st.dataframe(comparison_rows, use_container_width=True)

with st.expander("Metric Formulas & Methodology"):
    for name, formula in eval_res["formulas"].items():
        st.markdown(f"- **{name}:** `{formula}`")

with st.expander("Per-Question Held-Out Evaluation Results (120 rows: 60 Original + 60 Improved)"):
    st.dataframe(eval_res["per_question_df"], use_container_width=True)
