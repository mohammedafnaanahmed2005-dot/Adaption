"""Shared Streamlit session state, styling, and chart helpers."""

from __future__ import annotations

import streamlit as st

from modules.config import SAMPLE_DATA_DIR, ensure_directories
from modules.dataset_manager import load_dataset_from_path


def apply_saas_theme() -> None:
    """Apply clean SaaS CSS styling across all pages."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
        }
        .indic-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 1.1rem 1.25rem;
            margin-bottom: 1rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }
        .indic-badge {
            display: inline-block;
            padding: 0.2rem 0.6rem;
            border-radius: 9999px;
            font-size: 0.78rem;
            font-weight: 600;
            background: #EEF2FF;
            color: #4338CA;
        }
        .indic-badge-warn {
            background: #FEF3C7;
            color: #92400E;
        }
        .indic-badge-ok {
            background: #DCFCE7;
            color: #166534;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def init_session_state() -> None:
    """Initialize shared session state keys without modifying source data."""
    ensure_directories()
    defaults = {
        "original_df": None,
        "improved_df": None,
        "original_source": "Not loaded",
        "improved_source": "Not loaded",
        "adaption_dataset_id": None,
        "adaption_status": "Not started",
        "adaption_is_real_run": False,
        "eval_result": None,
        "chat_history": [],
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def load_sample_datasets() -> None:
    """Load the clearly labelled local sample datasets into session state."""
    orig_path = SAMPLE_DATA_DIR / "sample_original_dataset.jsonl"
    impr_path = SAMPLE_DATA_DIR / "sample_improved_dataset.jsonl"
    st.session_state["original_df"] = load_dataset_from_path(orig_path)
    st.session_state["improved_df"] = load_dataset_from_path(impr_path)
    st.session_state["original_source"] = "Sample Original Dataset (data/sample/sample_original_dataset.jsonl)"
    st.session_state["improved_source"] = "Sample Improved Dataset (data/sample/sample_improved_dataset.jsonl — local sample, not an Adaption API run)"
    st.session_state["eval_result"] = None


def render_sidebar_status() -> None:
    """Render concise dataset & Adaption status in the sidebar."""
    with st.sidebar:
        st.markdown("### IndicMind AI")
        st.caption("Telugu-English Learning Assistant")
        st.divider()

        orig_df = st.session_state.get("original_df")
        impr_df = st.session_state.get("improved_df")
        st.markdown("**Active Datasets**")
        st.write(f"Original: `{len(orig_df) if orig_df is not None else 0}` rows")
        st.write(f"Improved: `{len(impr_df) if impr_df is not None else 0}` rows")

        if st.session_state.get("adaption_dataset_id"):
            st.write(f"Adaption ID: `{st.session_state['adaption_dataset_id']}`")
            st.write(f"Run Status: `{st.session_state['adaption_status']}`")

        st.divider()
        if st.button("Load Sample Datasets", use_container_width=True):
            load_sample_datasets()
            st.success("Loaded local sample datasets.")
            st.rerun()
