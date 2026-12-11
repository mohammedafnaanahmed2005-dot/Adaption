"""Centralized path and environment configuration for IndicMind AI."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
SAMPLE_DATA_DIR: Path = DATA_DIR / "sample"
ORIGINAL_DATA_DIR: Path = DATA_DIR / "original"
IMPROVED_DATA_DIR: Path = DATA_DIR / "improved"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
ASSETS_DIR: Path = PROJECT_ROOT / "assets"

REQUIRED_COLUMNS = ["instruction", "response"]
OPTIONAL_COLUMNS = ["language", "topic", "difficulty"]
ALL_STANDARD_COLUMNS = REQUIRED_COLUMNS + OPTIONAL_COLUMNS

SUPPORTED_LANGUAGES = ["English", "Telugu", "Telugu-English"]
SUPPORTED_TOPICS = [
    "Computer Literacy",
    "Python Programming",
    "AI/ML Fundamentals",
    "Digital Safety",
    "Academic Learning",
    "Telugu-English Explanations",
]
SUPPORTED_DIFFICULTIES = ["Beginner", "Intermediate", "Advanced"]

# Load .env if present
load_dotenv(PROJECT_ROOT / ".env")


def get_secret(key: str, default: str = "") -> str:
    """Retrieve a configuration value from Streamlit secrets or environment variables."""
    try:
        import streamlit as st

        if key in st.secrets:
            val = st.secrets[key]
            if val is not None and str(val).strip():
                return str(val).strip()
    except Exception:
        pass
    return os.environ.get(key, default).strip()


def ensure_directories() -> None:
    """Ensure runtime data and report directories exist."""
    for directory in (
        DATA_DIR,
        SAMPLE_DATA_DIR,
        ORIGINAL_DATA_DIR,
        IMPROVED_DATA_DIR,
        REPORTS_DIR,
        ASSETS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
