"""Page 3: Adaption Labs Integration — Live SDK Workflow & Manual Fallback."""

from __future__ import annotations

import streamlit as st

from modules.adaption_client import AdaptionService
from modules.config import IMPROVED_DATA_DIR, ORIGINAL_DATA_DIR
from modules.dataset_manager import (
    load_dataset_from_path,
    load_dataset_from_upload,
    save_dataset,
    validate_schema,
)
from modules.ui_helpers import apply_saas_theme, init_session_state, render_sidebar_status

st.set_page_config(page_title="Adaption Integration — IndicMind AI", page_icon="⚡", layout="wide")
apply_saas_theme()
init_session_state()
render_sidebar_status()

st.title("Adaption Labs Integration")
st.caption(
    "Real integration with the official Adaption Python SDK (`adaption`). "
    "No simulated runs are ever presented as real Adaption execution."
)

service = AdaptionService()

# Connectivity Status Card
st.subheader("1. Adaption API Connectivity")
status_col1, status_col2 = st.columns([3, 1])
with status_col1:
    if service.is_configured:
        st.success("`ADAPTION_API_KEY` is configured via environment or Streamlit secrets.")
    else:
        st.warning(
            "`ADAPTION_API_KEY` is not configured. Live API calls are disabled; "
            "use the **Manual Adaption Workflow** section below after running Adaptive Data in the Adaption web console."
        )
with status_col2:
    if st.button("Test API Connection", disabled=not service.is_configured, use_container_width=True):
        with st.spinner("Checking Adaption Labs API..."):
            res = service.test_connection()
        if res.success:
            st.success(res.message)
        else:
            st.error(res.message)

st.divider()

# Live SDK Workflow
st.subheader("2. Live Adaption SDK Workflow")
if not service.is_configured:
    st.info("Configure `ADAPTION_API_KEY` in `.env` or `.streamlit/secrets.toml` to enable live SDK execution.")
else:
    orig_df = st.session_state.get("original_df")
    dataset_name = st.text_input("Adaption Dataset Name", value="indicmind-telugu-english-edu")

    c1, c2, c3 = st.columns(3)
    with c1:
        if st.button("Upload Original Dataset to Adaption", type="primary", use_container_width=True):
            if orig_df is None:
                st.error("Load or upload an Original Dataset in Dataset Studio first.")
            else:
                with st.spinner("Uploading dataset to Adaption Labs..."):
                    local_path = save_dataset(orig_df, ORIGINAL_DATA_DIR, dataset_name, fmt="jsonl")
                    res = service.upload_dataset(local_path, name=dataset_name)
                if res.success and res.dataset_id:
                    st.session_state["adaption_dataset_id"] = res.dataset_id
                    st.session_state["adaption_status"] = res.status or "uploaded"
                    st.session_state["adaption_is_real_run"] = True
                    st.success(res.message)
                else:
                    st.error(res.message)

    current_id = st.session_state.get("adaption_dataset_id") or ""
    if current_id == "manual-upload":
        current_id = ""

    dataset_id_input = st.text_input(
        "Adaption Dataset ID",
        value=current_id,
        placeholder="Paste real Adaption UUID (e.g., 3e6a2fe6-378a-486b-a160-9a62b7579205)",
    )

    with c2:
        if st.button("Run Adaptive Data Optimization", use_container_width=True):
            if not dataset_id_input.strip():
                st.error("Provide an Adaption Dataset ID first.")
            else:
                with st.spinner("Starting Adaptive Data job..."):
                    res = service.run_adaptation(dataset_id_input.strip())
                if res.success:
                    st.session_state["adaption_dataset_id"] = dataset_id_input.strip()
                    st.session_state["adaption_status"] = res.status or "adapting"
                    st.session_state["adaption_is_real_run"] = True
                    st.success(res.message)
                else:
                    st.error(res.message)

    with c3:
        if st.button("Check Dataset Status", use_container_width=True):
            if not dataset_id_input.strip():
                st.error("Provide an Adaption Dataset ID first.")
            else:
                with st.spinner("Fetching status from Adaption..."):
                    res = service.get_dataset_status(dataset_id_input.strip())
                if res.success:
                    st.session_state["adaption_dataset_id"] = dataset_id_input.strip()
                    st.session_state["adaption_status"] = res.status or "unknown"
                    st.success(res.message)
                    st.json(res.data)
                else:
                    st.error(res.message)

    dl_col1, dl_col2 = st.columns(2)
    with dl_col1:
        if st.button("Download Improved Dataset from Adaption", use_container_width=True):
            if not dataset_id_input.strip():
                st.error("Provide an Adaption Dataset ID first.")
            else:
                out_path = IMPROVED_DATA_DIR / f"adaption_{dataset_id_input.strip()}.jsonl"
                with st.spinner("Downloading improved dataset from Adaption..."):
                    res = service.download_dataset(dataset_id_input.strip(), out_path, file_format="jsonl")
                if res.success:
                    improved_df = load_dataset_from_path(out_path)
                    st.session_state["improved_df"] = improved_df
                    st.session_state["improved_source"] = f"Adaption API Dataset ({dataset_id_input.strip()})"
                    st.session_state["adaption_status"] = "completed"
                    st.session_state["adaption_is_real_run"] = True
                    st.session_state["eval_result"] = None
                    st.success(f"Loaded {len(improved_df)} Adaption-improved rows.")
                else:
                    st.error(res.message)

    with dl_col2:
        if st.button("List Workspace Datasets", use_container_width=True):
            with st.spinner("Listing Adaption datasets..."):
                res = service.list_datasets(limit=20)
            if res.success:
                st.dataframe(res.data.get("datasets", []), use_container_width=True)
            else:
                st.error(res.message)

st.divider()

# Clearly Labelled Manual Adaption Workflow
st.subheader("3. Manual Adaption Workflow (When API Access Is Unavailable)")
st.markdown(
    """
    If you do not have an `ADAPTION_API_KEY` configured in this environment, follow these exact steps:
    1. Export your original dataset from **Dataset Studio** (`.jsonl` or `.csv`).
    2. Open the Adaption Labs platform ([docs.adaptionlabs.ai](https://docs.adaptionlabs.ai/)), upload your dataset, and run **Adaptive Data**.
    3. Download the Adaption-generated improved dataset and upload it below (with its real Adaption Dataset ID if available).
    """
)

manual_id = st.text_input("Optional Adaption Dataset ID (for provenance tracking)", key="manual_adaption_id")
manual_file = st.file_uploader(
    "Upload Adaption-Generated Improved Dataset (.csv, .json, .jsonl)",
    type=["csv", "json", "jsonl"],
    key="manual_adaption_uploader",
)
if manual_file is not None:
    try:
        df = load_dataset_from_upload(manual_file)
        schema = validate_schema(df)
        if not schema["is_valid"]:
            st.error(f"Missing required columns: {', '.join(schema['missing_required'])}")
        else:
            save_dataset(df, IMPROVED_DATA_DIR, manual_file.name.rsplit(".", 1)[0], fmt="jsonl")
            st.session_state["improved_df"] = df
            st.session_state["improved_source"] = f"Manual Adaption Upload: {manual_file.name}"
            if manual_id.strip():
                st.session_state["adaption_dataset_id"] = manual_id.strip()
            st.session_state["adaption_status"] = "manual-upload"
            st.session_state["adaption_is_real_run"] = False
            st.session_state["eval_result"] = None
            st.success(f"Loaded {len(df)} rows from {manual_file.name} as the Improved Dataset.")
    except Exception as exc:
        st.error(f"Failed to load uploaded file: {exc}")
