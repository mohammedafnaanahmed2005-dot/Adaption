"""Page 6: Dataset Explorer — Filter, Search, and Inspect Dataset Records."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from modules.dataset_manager import prepare_standard_copy
from modules.ui_helpers import apply_saas_theme, init_session_state, render_sidebar_status

st.set_page_config(page_title="Dataset Explorer — IndicMind AI", page_icon="🔍", layout="wide")
apply_saas_theme()
init_session_state()
render_sidebar_status()

st.title("Dataset Explorer")
st.caption("Filter, search, and inspect Original and Improved instruction-response pairs.")

orig_df = st.session_state.get("original_df")
impr_df = st.session_state.get("improved_df")

if orig_df is None and impr_df is None:
    st.info("No datasets loaded. Upload datasets in **Dataset Studio** or load sample datasets from the sidebar.")
    st.stop()

available = []
if impr_df is not None:
    available.append("Improved Dataset")
if orig_df is not None:
    available.append("Original Dataset")

dataset_choice = st.radio("Dataset", options=available, horizontal=True)
raw_df = impr_df if dataset_choice == "Improved Dataset" else orig_df
df = prepare_standard_copy(raw_df)

f1, f2, f3, f4 = st.columns(4)
with f1:
    search_q = st.text_input("Search keyword (Telugu or English)", placeholder="e.g., Python, ఫిషింగ్, RAM")
with f2:
    langs = ["All"] + sorted([x for x in df["language"].unique() if x])
    sel_lang = st.selectbox("Language", langs)
with f3:
    topics = ["All"] + sorted([x for x in df["topic"].unique() if x])
    sel_topic = st.selectbox("Topic", topics)
with f4:
    diffs = ["All"] + sorted([x for x in df["difficulty"].unique() if x])
    sel_diff = st.selectbox("Difficulty", diffs)

filtered = df.copy()
if sel_lang != "All":
    filtered = filtered[filtered["language"] == sel_lang]
if sel_topic != "All":
    filtered = filtered[filtered["topic"] == sel_topic]
if sel_diff != "All":
    filtered = filtered[filtered["difficulty"] == sel_diff]
if search_q.strip():
    q_lower = search_q.strip().lower()
    mask = (
        filtered["instruction"].str.lower().str.contains(q_lower, regex=False)
        | filtered["response"].str.lower().str.contains(q_lower, regex=False)
    )
    filtered = filtered[mask]

st.write(f"Showing **{len(filtered)}** of **{len(df)}** rows.")
st.dataframe(filtered, use_container_width=True, height=400)

c1, c2 = st.columns(2)
with c1:
    st.subheader("Topic Distribution")
    topic_counts = filtered["topic"].replace("", "Unspecified").value_counts()
    if not topic_counts.empty:
        fig = px.bar(x=topic_counts.index, y=topic_counts.values, labels={"x": "Topic", "y": "Count"})
        fig.update_layout(height=300, margin=dict(t=15, b=20))
        st.plotly_chart(fig, use_container_width=True)
with c2:
    st.subheader("Difficulty Distribution")
    diff_counts = filtered["difficulty"].replace("", "Unspecified").value_counts()
    if not diff_counts.empty:
        fig2 = px.pie(names=diff_counts.index, values=diff_counts.values, hole=0.4)
        fig2.update_layout(height=300, margin=dict(t=15, b=20))
        st.plotly_chart(fig2, use_container_width=True)
