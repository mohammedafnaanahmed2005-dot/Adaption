"""IndicMind AI — Home Dashboard (Streamlit Entry Point)."""

from __future__ import annotations

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from modules.dataset_quality import compute_dataset_statistics
from modules.ui_helpers import (
    apply_saas_theme,
    init_session_state,
    load_sample_datasets,
    render_sidebar_status,
)

st.set_page_config(
    page_title="IndicMind AI — Telugu-English Learning Assistant",
    page_icon="🎓",
    layout="wide",
)

apply_saas_theme()
init_session_state()
render_sidebar_status()

st.title("IndicMind AI — Telugu-English Learning Assistant")
st.caption(
    "Dataset-centric educational AI platform demonstrating how Adaption Labs dataset curation "
    "improves bilingual Telugu-English instruction data quality and retrieval coverage."
)

orig_df = st.session_state.get("original_df")
impr_df = st.session_state.get("improved_df")

if orig_df is None and impr_df is None:
    st.info(
        "No datasets are currently loaded. Upload your own datasets in **Dataset Studio**, "
        "run optimization in **Adaption Integration**, or load the built-in sample datasets to explore."
    )
    if st.button("Load Built-in Sample Datasets (45 Original / 44 Improved)", type="primary"):
        load_sample_datasets()
        st.rerun()
    st.stop()

orig_stats = compute_dataset_statistics(orig_df) if orig_df is not None else None
impr_stats = compute_dataset_statistics(impr_df) if impr_df is not None else None

# Top KPI Row
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric(
        "Original Dataset Rows",
        orig_stats["total_examples"] if orig_stats else 0,
    )
with col2:
    delta_rows = (
        impr_stats["total_examples"] - orig_stats["total_examples"]
        if (orig_stats and impr_stats)
        else None
    )
    st.metric(
        "Improved Dataset Rows",
        impr_stats["total_examples"] if impr_stats else 0,
        delta=delta_rows,
    )
with col3:
    if orig_stats and impr_stats:
        dup_delta = round(impr_stats["duplicate_pct"] - orig_stats["duplicate_pct"], 2)
        st.metric(
            "Duplicate Rate (Improved)",
            f"{impr_stats['duplicate_pct']}%",
            delta=f"{dup_delta:+.2f}%",
            delta_color="inverse",
        )
    else:
        active = impr_stats or orig_stats
        st.metric("Duplicate Rate", f"{active['duplicate_pct']}%")
with col4:
    if orig_stats and impr_stats:
        miss_delta = round(impr_stats["missing_field_pct"] - orig_stats["missing_field_pct"], 2)
        st.metric(
            "Missing Data Rate (Improved)",
            f"{impr_stats['missing_field_pct']}%",
            delta=f"{miss_delta:+.2f}%",
            delta_color="inverse",
        )
    else:
        active = impr_stats or orig_stats
        st.metric("Missing Data Rate", f"{active['missing_field_pct']}%")

st.divider()

# Quality Comparison & Coverage Charts
chart_col1, chart_col2 = st.columns(2)

with chart_col1:
    st.subheader("Dataset Quality Comparison")
    if orig_stats and impr_stats:
        metrics = [
            "Unique Instruction %",
            "Language Consistency %",
            "Response Quality Score",
        ]
        orig_vals = [
            orig_stats["unique_instruction_pct"],
            orig_stats["language_consistency_pct"],
            orig_stats["response_quality_score"],
        ]
        impr_vals = [
            impr_stats["unique_instruction_pct"],
            impr_stats["language_consistency_pct"],
            impr_stats["response_quality_score"],
        ]
        fig = go.Figure(
            data=[
                go.Bar(name="Original", x=metrics, y=orig_vals, marker_color="#94A3B8"),
                go.Bar(name="Improved", x=metrics, y=impr_vals, marker_color="#4F46E5"),
            ]
        )
        fig.update_layout(barmode="group", yaxis_range=[0, 105], height=340, margin=dict(t=20, b=20))
        st.plotly_chart(fig, use_container_width=True)
    else:
        active = impr_stats or orig_stats
        st.metric("Response Quality Score", f"{active['response_quality_score']} / 100")

with chart_col2:
    st.subheader("Language Coverage")
    target_stats = impr_stats or orig_stats
    lang_dist = target_stats["language_distribution"]
    if lang_dist:
        fig_lang = px.pie(
            names=list(lang_dist.keys()),
            values=list(lang_dist.values()),
            hole=0.45,
            color_discrete_sequence=["#4F46E5", "#0EA5E9", "#10B981", "#F59E0B"],
        )
        fig_lang.update_layout(height=340, margin=dict(t=20, b=20))
        st.plotly_chart(fig_lang, use_container_width=True)

st.subheader("Topic Coverage")
topic_dist = (impr_stats or orig_stats)["topic_distribution"]
if topic_dist:
    fig_topic = px.bar(
        x=list(topic_dist.keys()),
        y=list(topic_dist.values()),
        labels={"x": "Topic", "y": "Examples"},
        color_discrete_sequence=["#4F46E5"],
    )
    fig_topic.update_layout(height=300, margin=dict(t=15, b=20))
    st.plotly_chart(fig_topic, use_container_width=True)

st.markdown(
    f"**Original Source:** `{st.session_state['original_source']}`  \n"
    f"**Improved Source:** `{st.session_state['improved_source']}`"
)
