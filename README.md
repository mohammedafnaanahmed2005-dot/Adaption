# IndicMind AI — Telugu-English Learning Assistant

**IndicMind AI** is a dataset-centric educational AI platform for Indian students that understands **Telugu**, **English**, and **bilingual Telugu-English**, answers educational questions, and demonstrates how **Adaption Labs** dataset optimization improves training data quality and held-out question coverage.

---

## 1. Problem Statement
Indian students learning Computer Literacy, Python Programming, AI/ML Fundamentals, Digital Safety, and Academic Study Skills often face English-only technical resources. Meanwhile, bilingual Telugu-English instruction datasets frequently contain duplicate prompts, missing responses, inconsistent language labels, and uneven depth—degrading downstream AI assistant quality.

## 2. Proposed Solution
IndicMind AI combines:
- **Dataset Studio**: Upload CSV/JSON/JSONL instruction-response datasets, validate schemas, detect missing fields, exact/near-duplicate instructions, and Unicode script-vs-label mismatches without mutating source files.
- **Adaption Labs Integration**: Real programmatic integration with the official `adaption` Python SDK (`client.datasets.upload_file`, `client.datasets.adapt`, `client.datasets.get_status`, `client.datasets.download`), plus a clearly labelled manual upload workflow when API access is unavailable.
- **Reproducible Evaluation Engine**: Compares Original vs. Improved datasets using transparent dataset-quality formulas and a fixed **60 independent held-out test questions** (20 English, 20 Telugu, 20 Telugu-English).
- **IndicMind AI Chat**: Interactive bilingual assistant powered by a configured LLM provider (`gemini`, `openai`, or `groq`) or an honest **TF-IDF Dataset Retrieval (Non-Generative)** fallback that never fabricates answers when no suitable example exists.

## 3. Target Users
- Indian high school, undergraduate, and self-taught students comfortable in Telugu, English, or Telugu-English.
- AI/ML educators and data engineers curating regional-language instruction-tuning datasets.

## 4. Architecture
```text
Uploaded / Sample Datasets (CSV, JSON, JSONL)
        │
        ▼
[Dataset Studio] ──► Schema Validation + Quality Diagnostics (Missing, Duplicates, Script Consistency)
        │
        ▼
[Adaption Labs SDK] ──► upload_file() -> adapt() -> get_status() -> download()
        │                    (or clearly labelled Manual Adaption Upload)
        ▼
[Evaluation Engine] ──► Before-vs-After Quality Metrics + Fixed 60 Held-Out Questions
        │
        ├──► [IndicMind AI Chat] (LLM + Dataset Grounding OR TF-IDF Retrieval Fallback)
        └──► [Reports & Exports] (CSV, JSON, PDF via ReportLab, Markdown)
```

## 5. Technology Stack
- **Python 3.11+** (tested on Python 3.13.2)
- **UI & Visualization**: Streamlit, Plotly
- **Data & ML**: Pandas, NumPy, Scikit-learn (TF-IDF + cosine similarity)
- **Data Curation**: Adaption Python SDK (`adaption>=0.21.0`)
- **Reporting & Testing**: ReportLab (PDF), Pytest, Python-dotenv
- **Optional LLM Providers**: Google Gemini (`google-genai`), OpenAI (`openai`), Groq (`groq`)

## 6. How Adaption Labs Is Used
IndicMind AI integrates `adaption.Adaption` in `modules/adaption_client.py`:
1. `client.datasets.list()` verifies live API connectivity.
2. `client.datasets.upload_file()` uploads the Original dataset with `column_mapping={"prompt": "instruction", "completion": "response"}`.
3. `client.datasets.adapt()` launches an Adaptive Data optimization job (`training_type="instruction_dataset"`).
4. `client.datasets.get_status()` and `client.datasets.get()` monitor live dataset ID and run status.
5. `client.datasets.download()` exports the improved dataset for evaluation and chat grounding.

If `ADAPTION_API_KEY` is not configured, the app never simulates Adaption runs; instead, it provides a clearly labelled manual workflow to upload the actual Adaption-generated dataset.

## 7. Dataset Creation & Evaluation Methodology
- **Schema**: `instruction`, `response`, `language` (`English`, `Telugu`, `Telugu-English`), `topic`, `difficulty`.
- **Fixed Held-Out Set**: `data/sample/heldout_eval_60.jsonl` contains 60 independent questions (20 English, 20 Telugu, 20 Telugu-English; Beginner and Intermediate).
- **Important Note**: Dataset quality and retrieval coverage improvements measure data readiness and alignment; they do not by themselves prove improved fine-tuned model performance without controlled model training and testing.

## 8. Sample Results (Built-In Sample Datasets)
Comparing `data/sample/sample_original_dataset.jsonl` (45 rows with intentional duplicates/missing/mislabeled rows) against `data/sample/sample_improved_dataset.jsonl` (44 clean rows):
- Duplicate rate drops from **4.44%** to **0.0%**
- Missing-field rate drops from **1.78%** to **0.0%**
- Language consistency improves from **97.78%** to **100.0%**
- Response Quality Score improves from **93.86** to **98.97**

## 9. Local Installation & Running
```powershell
git clone <your-repo-url>
cd ADAPTION
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
# Edit .env to add ADAPTION_API_KEY and optional GEMINI_API_KEY / OPENAI_API_KEY / GROQ_API_KEY
streamlit run app.py
```

Run tests:
```powershell
pytest -v
```

## 10. Streamlit Community Cloud Deployment
1. Push this repository to GitHub (`.gitignore` excludes `.env`, `.streamlit/secrets.toml`, and runtime uploads).
2. Go to [share.streamlit.io](https://share.streamlit.io), select your repository, and set the main file path to `app.py`.
3. In **App Settings → Secrets**, add:
   ```toml
   ADAPTION_API_KEY = "your-adaption-key"
   LLM_PROVIDER = "gemini"
   GEMINI_API_KEY = "your-gemini-key"
   ```
4. **Storage Limitation**: Streamlit Community Cloud uses ephemeral container storage. Uploaded files written to `data/original/` or `data/improved/` do not persist across container restarts—always use **Reports and Exports** to download your cleaned datasets, JSON/CSV metrics, and PDF reports.

## 11. Screenshots
*(Add screenshots of Home Dashboard, Dataset Studio, Adaption Integration, Before vs After Evaluation, and IndicMind AI Chat before hackathon submission.)*

## 12. Limitations & Future Improvements
- **Limitations**: Retrieval-only fallback cannot synthesize novel explanations outside the active dataset; Streamlit Cloud storage is ephemeral.
- **Future Improvements**: Add automated fine-tuning comparison via Adaption `AutoScientist`, voice-to-text Telugu input, and persistent object storage (S3/GCS).
