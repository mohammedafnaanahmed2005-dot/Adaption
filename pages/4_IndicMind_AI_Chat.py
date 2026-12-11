"""Page 5: IndicMind AI Chat — Bilingual Educational Assistant (LLM or TF-IDF Retrieval)."""

from __future__ import annotations

import streamlit as st

from modules.chatbot import answer_question, detect_available_llm_provider
from modules.config import SUPPORTED_DIFFICULTIES, SUPPORTED_TOPICS
from modules.ui_helpers import apply_saas_theme, init_session_state, render_sidebar_status

st.set_page_config(page_title="IndicMind AI Chat — IndicMind AI", page_icon="💬", layout="wide")
apply_saas_theme()
init_session_state()
render_sidebar_status()

st.title("IndicMind AI Chat")
st.caption("Ask educational questions in Telugu, English, or Telugu-English.")

orig_df = st.session_state.get("original_df")
impr_df = st.session_state.get("improved_df")

if orig_df is None and impr_df is None:
    st.warning(
        "No dataset is loaded for grounding or retrieval. "
        "Load the built-in sample datasets from the sidebar or upload a dataset in **Dataset Studio**."
    )
    st.stop()

provider, api_key = detect_available_llm_provider()
if provider != "none" and api_key:
    st.success(f"LLM Mode Active: `{provider.upper()}` (grounded with active dataset examples).")
else:
    st.info(
        "**Dataset-Retrieval Mode (Non-Generative):** No LLM API key is configured. "
        "Responses are retrieved directly from the active dataset using TF-IDF similarity. "
        "No answers are fabricated if no matching example exists."
    )

# Controls
ctrl1, ctrl2, ctrl3, ctrl4 = st.columns(4)
with ctrl1:
    kb_options = []
    if orig_df is not None and impr_df is not None:
        kb_options.append("Both (Original vs Improved)")
    if impr_df is not None:
        kb_options.append("Improved Dataset")
    if orig_df is not None:
        kb_options.append("Original Dataset")
    kb_choice = st.selectbox("Knowledge Base", options=kb_options)
with ctrl2:
    topic = st.selectbox("Topic", options=["All"] + SUPPORTED_TOPICS)
with ctrl3:
    difficulty = st.selectbox("Difficulty", options=["All"] + SUPPORTED_DIFFICULTIES)
with ctrl4:
    response_lang = st.selectbox(
        "Response Style",
        options=["Bilingual (Telugu-English)", "English", "Telugu"],
    )

active_df = impr_df if kb_choice == "Improved Dataset" else orig_df

# Example questions & clear chat
ex_col1, ex_col2, ex_col3, ex_col4 = st.columns(4)
selected_example = None
if ex_col1.button("What is Machine Learning?", use_container_width=True):
    selected_example = "What is Machine Learning?"
if ex_col2.button("కంప్యూటర్ ఆపరేటింగ్ సిస్టమ్ అంటే ఏమిటి?", use_container_width=True):
    selected_example = "కంప్యూటర్ ఆపరేటింగ్ సిస్టమ్ అంటే ఏమిటి?"
if ex_col3.button("RAM మరియు Storage difference?", use_container_width=True):
    selected_example = "RAM మరియు Storage మధ్య difference ఏమిటి?"
if ex_col4.button("Clear Conversation", use_container_width=True):
    st.session_state["chat_history"] = []
    st.rerun()

# Render chat history
for msg in st.session_state["chat_history"]:
    with st.chat_message(msg["role"]):
        if msg.get("both"):
            col_o, col_i = st.columns(2)
            with col_o:
                st.markdown("**Original Dataset Response**")
                st.markdown(msg["both"]["original_answer"])
                st.caption(msg["both"]["original_meta"])
            with col_i:
                st.markdown("**Improved Dataset Response**")
                st.markdown(msg["both"]["improved_answer"])
                st.caption(msg["both"]["improved_meta"])
        else:
            st.markdown(msg["content"])
            if msg.get("meta"):
                st.caption(msg["meta"])

user_prompt = st.chat_input("Ask a question in Telugu, English, or Telugu-English...")
query = selected_example or user_prompt

if query:
    st.session_state["chat_history"].append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        if kb_choice == "Both (Original vs Improved)":
            with st.spinner("Comparing Original vs Improved dataset responses..."):
                orig_reply = answer_question(
                    query=query,
                    dataset_df=orig_df,
                    topic=topic,
                    difficulty=difficulty,
                    response_language=response_lang,
                )
                impr_reply = answer_question(
                    query=query,
                    dataset_df=impr_df,
                    topic=topic,
                    difficulty=difficulty,
                    response_language=response_lang,
                )

            def _mode_label(r):
                return (
                    f"Generative LLM ({r.provider})"
                    if r.mode == "llm"
                    else "Dataset Retrieval — Non-Generative (TF-IDF)"
                )

            orig_meta = f"Source: Original | Mode: {_mode_label(orig_reply)} | Top Similarity: {orig_reply.confidence:.2f}"
            impr_meta = f"Source: Improved | Mode: {_mode_label(impr_reply)} | Top Similarity: {impr_reply.confidence:.2f}"

            col_o, col_i = st.columns(2)
            with col_o:
                st.markdown("**Original Dataset Response**")
                st.markdown(orig_reply.answer)
                st.caption(orig_meta)
                if orig_reply.matched_examples:
                    with st.expander("Original Top Matches"):
                        for idx, ex in enumerate(orig_reply.matched_examples, start=1):
                            st.markdown(
                                f"**#{idx} (Similarity: {ex['similarity']:.2f} | {ex['language']} | {ex['topic']})**  \n"
                                f"*Q:* {ex['instruction']}  \n"
                                f"*A:* {ex['response']}"
                            )
            with col_i:
                st.markdown("**Improved Dataset Response**")
                st.markdown(impr_reply.answer)
                st.caption(impr_meta)
                if impr_reply.matched_examples:
                    with st.expander("Improved Top Matches"):
                        for idx, ex in enumerate(impr_reply.matched_examples, start=1):
                            st.markdown(
                                f"**#{idx} (Similarity: {ex['similarity']:.2f} | {ex['language']} | {ex['topic']})**  \n"
                                f"*Q:* {ex['instruction']}  \n"
                                f"*A:* {ex['response']}"
                            )

            st.session_state["chat_history"].append(
                {
                    "role": "assistant",
                    "content": "",
                    "both": {
                        "original_answer": orig_reply.answer,
                        "original_meta": orig_meta,
                        "improved_answer": impr_reply.answer,
                        "improved_meta": impr_meta,
                    },
                }
            )
        else:
            with st.spinner("Searching dataset & generating response..."):
                reply = answer_question(
                    query=query,
                    dataset_df=active_df,
                    topic=topic,
                    difficulty=difficulty,
                    response_language=response_lang,
                )
            st.markdown(reply.answer)
            mode_label = (
                f"Generative LLM ({reply.provider})"
                if reply.mode == "llm"
                else "Dataset Retrieval — Non-Generative (TF-IDF)"
            )
            meta = f"Source: {kb_choice} | Mode: {mode_label} | Top Similarity: {reply.confidence:.2f}"
            st.caption(meta)

            if reply.matched_examples:
                with st.expander("Top Matched Dataset Examples"):
                    for idx, ex in enumerate(reply.matched_examples, start=1):
                        st.markdown(
                            f"**#{idx} (Similarity: {ex['similarity']:.2f} | {ex['language']} | {ex['topic']})**  \n"
                            f"*Q:* {ex['instruction']}  \n"
                            f"*A:* {ex['response']}"
                        )

            st.session_state["chat_history"].append(
                {"role": "assistant", "content": reply.answer, "meta": meta}
            )
