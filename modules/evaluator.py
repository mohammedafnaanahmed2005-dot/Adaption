"""Reproducible Before-vs-After evaluation engine using the fixed 60 held-out questions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from modules.config import SAMPLE_DATA_DIR
from modules.dataset_manager import prepare_standard_copy
from modules.dataset_quality import compute_dataset_statistics, detect_script_language

METRIC_FORMULAS: dict[str, str] = {
    "Missing-Field Percentage": "(Count of empty/null cells across 5 standard columns / (Rows * 5)) * 100",
    "Duplicate Percentage": "((Exact duplicate instructions + Near-duplicate instructions >= 0.85 cosine sim) / Total rows) * 100",
    "Unique Instruction Percentage": "100 - Duplicate Percentage",
    "Language Consistency (%)": "((Labeled rows matching detected Unicode script / Total labeled rows) * 100)",
    "Response Quality Score (0-100)": "0.35 * NonEmptyResponse% + 0.25 * UniqueInstruction% + 0.20 * min(100, AvgRespChars/150*100) + 0.20 * LanguageConsistency%",
    "Held-Out Retrieval Similarity": "Mean TF-IDF char_wb (3-5 gram) cosine similarity between each of the 60 held-out questions and its top-1 retrieved dataset example",
    "Held-Out Keyword Recall (%)": "Mean percentage of reference keywords from each held-out question found in its top-1 retrieved dataset response",
    "Held-Out Language Match (%)": "Percentage of the 60 held-out questions where the top-1 retrieved example matches the question's target language",
}


def load_heldout_questions(path: Path | None = None) -> pd.DataFrame:
    """Load the fixed 60 independent held-out evaluation questions."""
    target = path or (SAMPLE_DATA_DIR / "heldout_eval_60.jsonl")
    if not target.exists():
        raise FileNotFoundError(f"Held-out evaluation set not found at {target}")
    records = []
    with open(target, "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))
    return pd.DataFrame(records)


def evaluate_heldout_retrieval(
    dataset_df: pd.DataFrame,
    heldout_df: pd.DataFrame,
    label: str = "Dataset",
    similarity_threshold: float = 0.18,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Evaluate how well a dataset covers the fixed 60 held-out questions via TF-IDF retrieval.

    Note: This measures dataset coverage and retrieval alignment, NOT fine-tuned model accuracy.
    """
    working = prepare_standard_copy(dataset_df)
    valid_rows = working[
        working["instruction"].str.len().gt(0) & working["response"].str.len().gt(0)
    ].reset_index(drop=True)

    if valid_rows.empty or heldout_df.empty:
        return {
            "label": label,
            "heldout_count": int(len(heldout_df)),
            "mean_similarity": 0.0,
            "coverage_rate_pct": 0.0,
            "keyword_recall_pct": 0.0,
            "language_match_pct": 0.0,
        }, pd.DataFrame()

    corpus = (valid_rows["instruction"] + " " + valid_rows["response"]).tolist()
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
    corpus_matrix = vectorizer.fit_transform(corpus)

    query_texts = heldout_df["instruction"].astype(str).tolist()
    query_matrix = vectorizer.transform(query_texts)
    sim_matrix = cosine_similarity(query_matrix, corpus_matrix)

    per_question_rows: list[dict[str, Any]] = []
    for i, q_row in heldout_df.iterrows():
        scores = sim_matrix[i]
        best_idx = int(np.argmax(scores))
        best_score = float(scores[best_idx])
        matched_row = valid_rows.iloc[best_idx]

        # Keyword recall
        keywords = q_row.get("reference_keywords", [])
        if isinstance(keywords, str):
            keywords = [k.strip() for k in keywords.split(",") if k.strip()]
        resp_lower = matched_row["response"].lower()
        if keywords:
            hits = sum(1 for kw in keywords if str(kw).lower() in resp_lower)
            kw_recall = (hits / len(keywords)) * 100.0
        else:
            kw_recall = 0.0

        # Language match
        q_lang = str(q_row.get("language", "")).strip()
        r_lang = matched_row["language"].strip() or detect_script_language(matched_row["response"])
        lang_match = (
            q_lang.lower() == r_lang.lower()
            or (q_lang == "Telugu-English" and r_lang in ("Telugu-English", "Telugu", "English"))
        )

        per_question_rows.append(
            {
                "question_id": q_row.get("id", i + 1),
                "dataset": label,
                "question": q_row["instruction"],
                "target_language": q_lang,
                "topic": q_row.get("topic", ""),
                "difficulty": q_row.get("difficulty", ""),
                "top_similarity": round(best_score, 4),
                "covered": best_score >= similarity_threshold,
                "keyword_recall_pct": round(kw_recall, 2),
                "language_match": bool(lang_match),
                "matched_instruction": matched_row["instruction"][:120],
            }
        )

    results_df = pd.DataFrame(per_question_rows)
    summary = {
        "label": label,
        "heldout_count": int(len(results_df)),
        "mean_similarity": round(float(results_df["top_similarity"].mean()), 4),
        "coverage_rate_pct": round(float(results_df["covered"].mean() * 100.0), 2),
        "keyword_recall_pct": round(float(results_df["keyword_recall_pct"].mean()), 2),
        "language_match_pct": round(float(results_df["language_match"].mean() * 100.0), 2),
    }
    return summary, results_df


def compare_datasets(
    original_df: pd.DataFrame,
    improved_df: pd.DataFrame,
    heldout_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Run a reproducible Before-vs-After dataset quality and held-out coverage comparison."""
    if heldout_df is None:
        heldout_df = load_heldout_questions()

    orig_stats = compute_dataset_statistics(original_df)
    impr_stats = compute_dataset_statistics(improved_df)

    orig_eval_summary, orig_eval_df = evaluate_heldout_retrieval(
        original_df, heldout_df, label="Original"
    )
    impr_eval_summary, impr_eval_df = evaluate_heldout_retrieval(
        improved_df, heldout_df, label="Improved"
    )

    delta = {
        "total_examples_delta": impr_stats["total_examples"] - orig_stats["total_examples"],
        "missing_field_pct_delta": round(
            impr_stats["missing_field_pct"] - orig_stats["missing_field_pct"], 2
        ),
        "duplicate_pct_delta": round(
            impr_stats["duplicate_pct"] - orig_stats["duplicate_pct"], 2
        ),
        "unique_instruction_pct_delta": round(
            impr_stats["unique_instruction_pct"] - orig_stats["unique_instruction_pct"], 2
        ),
        "avg_response_length_delta": round(
            impr_stats["avg_response_length"] - orig_stats["avg_response_length"], 2
        ),
        "language_consistency_pct_delta": round(
            impr_stats["language_consistency_pct"] - orig_stats["language_consistency_pct"], 2
        ),
        "response_quality_score_delta": round(
            impr_stats["response_quality_score"] - orig_stats["response_quality_score"], 2
        ),
        "heldout_coverage_delta_pct": round(
            impr_eval_summary["coverage_rate_pct"] - orig_eval_summary["coverage_rate_pct"], 2
        ),
        "heldout_keyword_recall_delta_pct": round(
            impr_eval_summary["keyword_recall_pct"] - orig_eval_summary["keyword_recall_pct"], 2
        ),
        "heldout_similarity_delta": round(
            impr_eval_summary["mean_similarity"] - orig_eval_summary["mean_similarity"], 4
        ),
    }

    combined_eval_df = pd.concat([orig_eval_df, impr_eval_df], ignore_index=True)
    return {
        "evaluation_type": "Dataset-Quality & Held-Out Retrieval Coverage Evaluation",
        "disclaimer": (
            "Dataset quality and retrieval coverage improvements do not by themselves prove "
            "improved fine-tuned model performance without controlled model training and testing."
        ),
        "original_stats": orig_stats,
        "improved_stats": impr_stats,
        "original_heldout": orig_eval_summary,
        "improved_heldout": impr_eval_summary,
        "deltas": delta,
        "per_question_df": combined_eval_df,
        "formulas": METRIC_FORMULAS,
    }
