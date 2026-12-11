"""Page 2: Dataset Studio — Upload, Validate, Diagnose, Clean, and Export Datasets."""

from __future__ import annotations

import streamlit as st

from modules.config import IMPROVED_DATA_DIR, ORIGINAL_DATA_DIR
from modules.dataset_manager import (
    clean_dataset,
    export_dataset_bytes,
    load_dataset_from_upload,
    save_dataset,
    validate_schema,
)
from modules.dataset_quality import (
    compute_dataset_statistics,
    detect_duplicates,
    detect_inconsistent_language_labels,
    detect_missing_values,
)
from modules.ui_helpers import apply_saas_theme, init_session_state, render_sidebar_status

st.set_page_config(page_title="Dataset Studio — IndicMind AI", page_icon="🗂️", layout="wide")
apply_saas_theme()
init_session_state()
render_sidebar_status()

st.title("Dataset Studio")
st.caption(
    "Upload original and Adaption-improved datasets (CSV, JSON, JSONL), inspect data quality "
    "issues, and export cleaned copies without modifying your uploaded source files."
)

up_col1, up_col2 = st.columns(2)

with up_col1:
    st.subheader("1. Upload Original Dataset")
    orig_file = st.file_uploader(
        "Upload Original Dataset (.csv, .json, .jsonl)",
        type=["csv", "json", "jsonl"],
        key="orig_uploader",
    )
    if orig_file is not None:
        try:
            df = load_dataset_from_upload(orig_file)
            schema = validate_schema(df)
            if not schema["is_valid"]:
                st.error(
                    f"Missing required columns: {', '.join(schema['missing_required'])}. "
                    "Required: instruction, response."
                )
            else:
                st.session_state["original_df"] = df
                st.session_state["original_source"] = f"Uploaded: {orig_file.name}"
                st.session_state["eval_result"] = None
                save_dataset(df, ORIGINAL_DATA_DIR, orig_file.name.rsplit(".", 1)[0], fmt="jsonl")
                st.success(f"Loaded {len(df)} original rows from {orig_file.name}.")
        except Exception as exc:
            st.error(f"Failed to load original dataset: {exc}")

with up_col2:
    st.subheader("2. Upload Adaption-Improved Dataset")
    impr_file = st.file_uploader(
        "Upload Improved Dataset (.csv, .json, .jsonl)",
        type=["csv", "json", "jsonl"],
        key="impr_uploader",
    )
    if impr_file is not None:
        try:
            df = load_dataset_from_upload(impr_file)
            schema = validate_schema(df)
            if not schema["is_valid"]:
                st.error(
                    f"Missing required columns: {', '.join(schema['missing_required'])}. "
                    "Required: instruction, response."
                )
            else:
                st.session_state["improved_df"] = df
                st.session_state["improved_source"] = f"Uploaded Improved: {impr_file.name}"
                st.session_state["eval_result"] = None
                save_dataset(df, IMPROVED_DATA_DIR, impr_file.name.rsplit(".", 1)[0], fmt="jsonl")
                st.success(f"Loaded {len(df)} improved rows from {impr_file.name}.")
        except Exception as exc:
            st.error(f"Failed to load improved dataset: {exc}")

st.divider()

target_choice = st.radio(
    "Select dataset to inspect",
    options=["Original Dataset", "Improved Dataset"],
    horizontal=True,
)
active_df = (
    st.session_state.get("original_df")
    if target_choice == "Original Dataset"
    else st.session_state.get("improved_df")
)

if active_df is None:
    st.info(f"No {target_choice.lower()} loaded yet. Upload a file above or load sample datasets from the sidebar.")
    st.stop()

schema_info = validate_schema(active_df)
stats = compute_dataset_statistics(active_df)
missing_info = detect_missing_values(active_df)
dup_info = detect_duplicates(active_df)
lang_mismatches = detect_inconsistent_language_labels(active_df)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Rows", stats["total_examples"])
m2.metric("Missing Field %", f"{stats['missing_field_pct']}%")
m3.metric("Duplicate %", f"{stats['duplicate_pct']}%")
m4.metric("Language Consistency %", f"{stats['language_consistency_pct']}%")

tab_preview, tab_quality, tab_export = st.tabs(
    ["Preview Records", "Quality Diagnostics", "Clean & Export Copy"]
)

with tab_preview:
    st.write(f"**Columns detected:** `{', '.join(schema_info['columns'])}`")
    st.dataframe(active_df.head(50), use_container_width=True)

with tab_quality:
    q_col1, q_col2 = st.columns(2)
    with q_col1:
        st.markdown("**Missing Values per Standard Column**")
        st.json(missing_info["missing_per_column"])
    with q_col2:
        st.markdown("**Duplicate Analysis**")
        st.write(f"- Exact duplicates: `{dup_info['exact_duplicate_count']}`")
        st.write(f"- Near-duplicates (>= 0.85 similarity): `{dup_info['near_duplicate_count']}`")
        st.write(f"- Unique instruction %: `{dup_info['unique_instruction_pct']}%`")

    if dup_info["near_duplicate_pairs"]:
        st.markdown("**Near-Duplicate Pairs Detected**")
        st.dataframe(dup_info["near_duplicate_pairs"], use_container_width=True)

    st.markdown("**Inconsistent Language Labels (Declared vs Detected Script)**")
    if lang_mismatches.empty:
        st.success("No inconsistent language labels detected.")
    else:
        st.warning(f"Found {len(lang_mismatches)} row(s) with language label mismatches.")
        st.dataframe(lang_mismatches, use_container_width=True)

with tab_export:
    st.caption(
        "Creates a non-destructive cleaned copy (drops rows missing instruction/response and "
        "removes exact duplicate instructions) without altering your source dataset."
    )
    cleaned_df, clean_summary = clean_dataset(active_df)
    st.write(
        f"Cleaned copy preview: `{clean_summary['final_rows']}` rows "
        f"(removed `{clean_summary['removed_missing_required']}` missing-required, "
        f"`{clean_summary['removed_exact_duplicates']}` exact duplicates)."
    )
    e_col1, e_col2 = st.columns(2)
    with e_col1:
        st.download_button(
            label="Download Cleaned CSV",
            data=export_dataset_bytes(cleaned_df, "csv"),
            file_name=f"indicmind_{target_choice.lower().replace(' ', '_')}_cleaned.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with e_col2:
        st.download_button(
            label="Download Cleaned JSONL",
            data=export_dataset_bytes(cleaned_df, "jsonl"),
            file_name=f"indicmind_{target_choice.lower().replace(' ', '_')}_cleaned.jsonl",
            mime="application/jsonl",
            use_container_width=True,
        )
