"""Page 8: About the Project — Architecture, Adaption Workflow, and Methodology."""

from __future__ import annotations

import streamlit as st

from modules.ui_helpers import apply_saas_theme, init_session_state, render_sidebar_status

st.set_page_config(page_title="About the Project — IndicMind AI", page_icon="ℹ️", layout="wide")
apply_saas_theme()
init_session_state()
render_sidebar_status()

st.title("About IndicMind AI")
st.caption("Telugu-English Learning Assistant — Dataset-Centric AI Engineering with Adaption Labs")

st.markdown(
    """
### Problem Statement
Indian students learning Computer Literacy, Python Programming, AI/ML Fundamentals, and Digital Safety
often struggle with English-only technical resources. Bilingual Telugu-English instruction datasets
frequently suffer from duplicate prompts, missing responses, inconsistent language labels, and uneven depth.

### Proposed Solution
**IndicMind AI** provides an end-to-end dataset engineering and educational assistant platform:
1. **Dataset Studio:** Validates CSV/JSON/JSONL instruction-response datasets, detects missing values,
   exact & near-duplicate instructions, and script-vs-label mismatches without mutating source files.
2. **Adaption Labs Integration:** Connects to the official `adaption` Python SDK (`client.datasets.upload_file`,
   `client.datasets.adapt`, `client.datasets.get_status`, `client.datasets.download`) to run Adaptive Data
   optimization — with a clearly labelled manual upload workflow when API access is unavailable.
3. **Reproducible Evaluation:** Evaluates Original vs Improved datasets on the same **60 independent held-out
   questions** (20 English, 20 Telugu, 20 Telugu-English) using transparent formulas.
4. **IndicMind AI Chat:** Supports Telugu, English, and bilingual queries via a configured LLM provider
   or an honest TF-IDF dataset-retrieval mode that never fabricates answers.

### Limitations & Honest Reporting
- Dataset-quality and retrieval-coverage improvements measure **data readiness and alignment**; they do not
  by themselves prove improved fine-tuned model performance without controlled model training and testing.
- On Streamlit Community Cloud, local filesystem writes to `data/` are ephemeral across container restarts;
  use **Reports and Exports** to download cleaned datasets and evaluation reports.
"""
)
