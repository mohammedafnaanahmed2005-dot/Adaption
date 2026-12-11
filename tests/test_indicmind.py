"""Automated test suite for IndicMind AI."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from modules.adaption_client import AdaptionService
from modules.chatbot import answer_question, retrieve_relevant_examples
from modules.config import SAMPLE_DATA_DIR
from modules.dataset_manager import (
    clean_dataset,
    export_dataset_bytes,
    load_dataset_from_bytes,
    load_dataset_from_path,
    validate_schema,
)
from modules.dataset_quality import (
    compute_dataset_statistics,
    detect_duplicates,
    detect_inconsistent_language_labels,
    detect_missing_values,
)
from modules.evaluator import compare_datasets, load_heldout_questions
from modules.reporting import (
    build_comparison_json_bytes,
    build_eval_csv_bytes,
    build_evaluation_pdf_bytes,
    build_project_markdown_report,
)


def test_dataset_upload_formats():
    csv_bytes = b"instruction,response,language,topic,difficulty\nWhat is RAM?,Temporary memory,English,Computer Literacy,Beginner\n"
    df_csv = load_dataset_from_bytes(csv_bytes, "sample.csv")
    assert len(df_csv) == 1
    assert validate_schema(df_csv)["is_valid"] is True

    json_payload = json.dumps({
        "examples": [
            {
                "instruction": "Python అంటే ఏమిటి?",
                "response": "పైథాన్ ఒక ప్రోగ్రామింగ్ భాష.",
                "language": "Telugu",
                "topic": "Python Programming",
                "difficulty": "Beginner",
            }
        ]
    }).encode("utf-8")
    df_json = load_dataset_from_bytes(json_payload, "sample.json")
    assert len(df_json) == 1
    assert validate_schema(df_json)["is_valid"] is True

    jsonl_bytes = b'{"instruction": "Hi", "response": "Hello"}\n{"instruction": "Bye", "response": "See you"}\n'
    df_jsonl = load_dataset_from_bytes(jsonl_bytes, "sample.jsonl")
    assert len(df_jsonl) == 2


def test_schema_validation_missing_required():
    bad_df = pd.DataFrame([{"instruction": "Only question", "topic": "AI"}])
    schema = validate_schema(bad_df)
    assert schema["is_valid"] is False
    assert "response" in schema["missing_required"]


def test_missing_value_and_duplicate_detection():
    df = pd.DataFrame([
        {"instruction": "What is Python?", "response": "A language.", "language": "English", "topic": "Python", "difficulty": "Beginner"},
        {"instruction": "What is Python?", "response": "A programming language.", "language": "English", "topic": "Python", "difficulty": "Beginner"},
        {"instruction": "What is Python in simple words?", "response": "A beginner-friendly language.", "language": "English", "topic": "", "difficulty": ""},
        {"instruction": "Empty response test", "response": "", "language": "English", "topic": "Python", "difficulty": "Beginner"},
    ])
    missing = detect_missing_values(df)
    assert missing["missing_per_column"]["response"] == 1
    assert missing["missing_per_column"]["topic"] == 1
    assert missing["missing_required_pct"] == 25.0

    dups = detect_duplicates(df, near_dup_threshold=0.75)
    assert dups["exact_duplicate_count"] == 1
    assert dups["total_duplicate_count"] >= 1


def test_inconsistent_language_label_detection():
    df = pd.DataFrame([
        {
            "instruction": "కంప్యూటర్ నెట్‌వర్క్ అంటే ఏమిటి?",
            "response": "రెండు లేదా అంతకంటే ఎక్కువ కంప్యూటర్లు అనుసంధానించబడిన వ్యవస్థ.",
            "language": "English",  # mismatch
            "topic": "Computer Literacy",
            "difficulty": "Beginner",
        }
    ])
    mismatches = detect_inconsistent_language_labels(df)
    assert len(mismatches) == 1
    assert mismatches.iloc[0]["detected_script"] == "Telugu"


def test_non_destructive_clean_and_export():
    dirty = pd.DataFrame([
        {"instruction": "What is RAM?", "response": "Temporary memory.", "language": "English", "topic": "Computer Literacy", "difficulty": "Beginner"},
        {"instruction": "What is RAM?", "response": "Temporary memory.", "language": "English", "topic": "Computer Literacy", "difficulty": "Beginner"},
        {"instruction": "Empty response", "response": "", "language": "English", "topic": "Computer Literacy", "difficulty": "Beginner"},
    ])
    dirty_len = len(dirty)
    cleaned, summary = clean_dataset(dirty)
    assert len(dirty) == dirty_len  # source DataFrame unchanged
    assert summary["final_rows"] == 1
    assert len(export_dataset_bytes(cleaned, "csv")) > 0
    assert len(export_dataset_bytes(cleaned, "jsonl")) > 0


def test_heldout_60_and_before_after_comparison():
    heldout = load_heldout_questions()
    assert len(heldout) == 60
    assert set(heldout["language"].unique()) == {"English", "Telugu", "Telugu-English"}

    orig = load_dataset_from_path(SAMPLE_DATA_DIR / "sample_original_dataset.jsonl")
    impr = load_dataset_from_path(SAMPLE_DATA_DIR / "sample_improved_dataset.jsonl")
    result = compare_datasets(orig, impr, heldout_df=heldout)

    assert result["improved_stats"]["total_examples"] > result["original_stats"]["total_examples"]
    assert result["improved_stats"]["avg_response_length"] > result["original_stats"]["avg_response_length"]
    assert result["improved_stats"]["duplicate_pct"] <= result["original_stats"]["duplicate_pct"]
    assert len(result["per_question_df"]) == 120


def test_chat_retrieval_and_no_fabrication():
    impr = load_dataset_from_path(SAMPLE_DATA_DIR / "sample_improved_dataset.jsonl")

    # Telugu query match
    reply = answer_question(
        "కంప్యూటర్ ఆపరేటింగ్ సిస్టమ్ అంటే ఏమిటి?",
        dataset_df=impr,
        use_llm_if_available=False,
    )
    assert reply.mode == "retrieval"
    assert "ఆపరేటింగ్" in reply.answer

    # Unrelated query should not fabricate
    no_match = answer_question(
        "zzzzxqwertyyuiop123456789",
        dataset_df=impr,
        use_llm_if_available=False,
    )
    assert no_match.mode == "no_match"


def test_report_generation_outputs():
    orig = load_dataset_from_path(SAMPLE_DATA_DIR / "sample_original_dataset.jsonl")
    impr = load_dataset_from_path(SAMPLE_DATA_DIR / "sample_improved_dataset.jsonl")
    eval_res = compare_datasets(orig, impr)
    prov = {"original_source": "sample_orig", "improved_source": "sample_impr", "adaption_dataset_id": "N/A"}

    csv_bytes = build_eval_csv_bytes(eval_res)
    json_bytes = build_comparison_json_bytes(eval_res, provenance=prov)
    pdf_bytes = build_evaluation_pdf_bytes(eval_res, provenance=prov)
    md_text = build_project_markdown_report(eval_res, provenance=prov)

    assert b"question_id" in csv_bytes
    assert b"original_stats" in json_bytes
    assert pdf_bytes.startswith(b"%PDF")
    assert "# IndicMind AI" in md_text


def test_adaption_service_without_key():
    service = AdaptionService(api_key="")
    assert service.is_configured is False
    res = service.test_connection()
    assert res.success is False
    assert res.is_real_api is False
