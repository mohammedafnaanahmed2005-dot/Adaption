"""Dataset quality diagnostics: missingness, duplicates, language consistency, and statistics."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from modules.config import ALL_STANDARD_COLUMNS, REQUIRED_COLUMNS
from modules.dataset_manager import prepare_standard_copy

_TELUGU_RE = re.compile(r"[\u0C00-\u0C7F]")
_LATIN_RE = re.compile(r"[A-Za-z]")


def detect_script_language(text: str) -> str:
    """Infer script language ('Telugu', 'English', 'Telugu-English', or 'Unknown') from text."""
    if not text or not text.strip():
        return "Unknown"
    telugu_chars = len(_TELUGU_RE.findall(text))
    latin_chars = len(_LATIN_RE.findall(text))
    total_alpha = telugu_chars + latin_chars
    if total_alpha == 0:
        return "Unknown"

    telugu_ratio = telugu_chars / total_alpha
    latin_ratio = latin_chars / total_alpha

    if telugu_ratio >= 0.75:
        return "Telugu"
    if latin_ratio >= 0.85:
        return "English"
    if telugu_chars >= 3 and latin_chars >= 3:
        return "Telugu-English"
    return "Telugu" if telugu_chars > latin_chars else "English"


def detect_missing_values(df: pd.DataFrame) -> dict[str, Any]:
    """Detect null, empty, or whitespace-only values across standard columns."""
    working = prepare_standard_copy(df)
    total_rows = len(working)
    if total_rows == 0:
        return {
            "total_rows": 0,
            "missing_per_column": {col: 0 for col in ALL_STANDARD_COLUMNS},
            "missing_field_pct": 0.0,
            "missing_required_pct": 0.0,
            "rows_with_any_missing": 0,
        }

    missing_per_col: dict[str, int] = {}
    missing_mask_any = pd.Series(False, index=working.index)
    missing_mask_req = pd.Series(False, index=working.index)

    for col in ALL_STANDARD_COLUMNS:
        col_missing = working[col].astype(str).str.strip().eq("")
        missing_per_col[col] = int(col_missing.sum())
        missing_mask_any = missing_mask_any | col_missing
        if col in REQUIRED_COLUMNS:
            missing_mask_req = missing_mask_req | col_missing

    total_cells = total_rows * len(ALL_STANDARD_COLUMNS)
    total_missing_cells = sum(missing_per_col.values())

    return {
        "total_rows": total_rows,
        "missing_per_column": missing_per_col,
        "missing_field_pct": round((total_missing_cells / total_cells) * 100, 2),
        "missing_required_pct": round((int(missing_mask_req.sum()) / total_rows) * 100, 2),
        "rows_with_any_missing": int(missing_mask_any.sum()),
    }


def detect_duplicates(df: pd.DataFrame, near_dup_threshold: float = 0.85) -> dict[str, Any]:
    """Detect exact and near-duplicate instructions using normalized text and char-ngram TF-IDF."""
    working = prepare_standard_copy(df)
    total_rows = len(working)
    if total_rows == 0:
        return {
            "exact_duplicate_count": 0,
            "near_duplicate_count": 0,
            "total_duplicate_count": 0,
            "duplicate_pct": 0.0,
            "unique_instruction_pct": 0.0,
            "near_duplicate_pairs": [],
        }

    normalized = (
        working["instruction"]
        .str.lower()
        .str.replace(r"[^\w\s\u0C00-\u0C7F]", "", regex=True)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )

    exact_dup_mask = normalized.duplicated(keep="first") & normalized.ne("")
    exact_count = int(exact_dup_mask.sum())

    # Near-duplicate detection on non-empty, non-exact-duplicate instructions
    unique_indices = working.index[~exact_dup_mask & normalized.ne("")].tolist()
    near_pairs: list[dict[str, Any]] = []
    near_dup_indices: set[int] = set()

    if len(unique_indices) >= 2:
        texts = normalized.loc[unique_indices].tolist()
        vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
        tfidf = vectorizer.fit_transform(texts)
        sim_matrix = cosine_similarity(tfidf)
        np.fill_diagonal(sim_matrix, 0.0)

        for i in range(len(unique_indices)):
            for j in range(i + 1, len(unique_indices)):
                score = float(sim_matrix[i, j])
                if score >= near_dup_threshold:
                    idx_a, idx_b = unique_indices[i], unique_indices[j]
                    near_dup_indices.add(idx_b)
                    near_pairs.append(
                        {
                            "row_a": int(idx_a),
                            "row_b": int(idx_b),
                            "similarity": round(score, 4),
                            "instruction_a": working.loc[idx_a, "instruction"][:100],
                            "instruction_b": working.loc[idx_b, "instruction"][:100],
                        }
                    )

    near_count = len(near_dup_indices)
    total_dup = exact_count + near_count
    unique_count = max(0, total_rows - total_dup)

    return {
        "exact_duplicate_count": exact_count,
        "near_duplicate_count": near_count,
        "total_duplicate_count": total_dup,
        "duplicate_pct": round((total_dup / total_rows) * 100, 2),
        "unique_instruction_pct": round((unique_count / total_rows) * 100, 2),
        "near_duplicate_pairs": near_pairs[:25],
    }


def detect_inconsistent_language_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Return rows whose declared 'language' label conflicts with detected script."""
    working = prepare_standard_copy(df)
    mismatches = []
    for idx, row in working.iterrows():
        declared = row["language"].strip()
        if not declared:
            continue
        combined_text = f"{row['instruction']} {row['response']}".strip()
        detected = detect_script_language(combined_text)
        if detected == "Unknown":
            continue
        # Bilingual labels are compatible with any mix, but pure Telugu vs pure English is a mismatch
        is_consistent = (
            declared.lower() == detected.lower()
            or (declared.lower() == "telugu-english" and detected in ("Telugu-English", "Telugu", "English"))
        )
        if not is_consistent:
            mismatches.append(
                {
                    "row_index": int(idx),
                    "declared_language": declared,
                    "detected_script": detected,
                    "instruction_preview": row["instruction"][:90],
                }
            )
    return pd.DataFrame(mismatches)


def compute_dataset_statistics(
    df: pd.DataFrame, near_dup_threshold: float = 0.85
) -> dict[str, Any]:
    """Compute comprehensive dataset quality and distribution metrics."""
    working = prepare_standard_copy(df)
    total_rows = len(working)
    missing_info = detect_missing_values(working)
    dup_info = detect_duplicates(working, near_dup_threshold=near_dup_threshold)
    mismatches_df = detect_inconsistent_language_labels(working)

    if total_rows == 0:
        return {
            "total_examples": 0,
            "missing_field_pct": 0.0,
            "missing_required_pct": 0.0,
            "duplicate_pct": 0.0,
            "exact_duplicate_count": 0,
            "near_duplicate_count": 0,
            "unique_instruction_pct": 0.0,
            "language_distribution": {},
            "topic_distribution": {},
            "difficulty_distribution": {},
            "avg_instruction_length": 0.0,
            "avg_response_length": 0.0,
            "avg_instruction_words": 0.0,
            "avg_response_words": 0.0,
            "language_consistency_pct": 0.0,
            "inconsistent_language_count": 0,
            "response_quality_score": 0.0,
            "missing_per_column": missing_info["missing_per_column"],
        }

    inst_chars = working["instruction"].str.len()
    resp_chars = working["response"].str.len()
    inst_words = working["instruction"].str.split().str.len()
    resp_words = working["response"].str.split().str.len()

    labeled_rows = int(working["language"].str.strip().ne("").sum())
    inconsistent_count = int(len(mismatches_df))
    if labeled_rows > 0:
        lang_consistency_pct = round(((labeled_rows - inconsistent_count) / labeled_rows) * 100, 2)
    else:
        lang_consistency_pct = 0.0

    # Transparent composite response quality heuristic (0-100):
    # - Completeness (non-empty responses): 35%
    # - Uniqueness (100 - duplicate_pct): 25%
    # - Response depth (avg response >= 120 chars scales to 100%): 20%
    # - Language label consistency: 20%
    non_empty_resp_pct = float((resp_chars > 0).mean() * 100)
    depth_score = min(100.0, (float(resp_chars.mean()) / 150.0) * 100.0)
    response_quality_score = round(
        0.35 * non_empty_resp_pct
        + 0.25 * dup_info["unique_instruction_pct"]
        + 0.20 * depth_score
        + 0.20 * lang_consistency_pct,
        2,
    )

    def _dist(series: pd.Series) -> dict[str, int]:
        cleaned = series.replace("", "Unspecified")
        return {str(k): int(v) for k, v in cleaned.value_counts().items()}

    return {
        "total_examples": total_rows,
        "missing_field_pct": missing_info["missing_field_pct"],
        "missing_required_pct": missing_info["missing_required_pct"],
        "duplicate_pct": dup_info["duplicate_pct"],
        "exact_duplicate_count": dup_info["exact_duplicate_count"],
        "near_duplicate_count": dup_info["near_duplicate_count"],
        "unique_instruction_pct": dup_info["unique_instruction_pct"],
        "language_distribution": _dist(working["language"]),
        "topic_distribution": _dist(working["topic"]),
        "difficulty_distribution": _dist(working["difficulty"]),
        "avg_instruction_length": round(float(inst_chars.mean()), 2),
        "avg_response_length": round(float(resp_chars.mean()), 2),
        "avg_instruction_words": round(float(inst_words.mean()), 2),
        "avg_response_words": round(float(resp_words.mean()), 2),
        "language_consistency_pct": lang_consistency_pct,
        "inconsistent_language_count": inconsistent_count,
        "response_quality_score": response_quality_score,
        "missing_per_column": missing_info["missing_per_column"],
    }
