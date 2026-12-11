"""Dataset loading, schema validation, cleaning, and export utilities."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import IO, Any

import pandas as pd

from modules.config import (
    ALL_STANDARD_COLUMNS,
    OPTIONAL_COLUMNS,
    REQUIRED_COLUMNS,
)


def _extract_records_from_json(payload: Any) -> list[dict[str, Any]]:
    """Extract a list of record dictionaries from JSON payload variants."""
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    if isinstance(payload, dict):
        for key in ("examples", "dataset", "data", "records", "rows", "items"):
            if key in payload and isinstance(payload[key], list):
                return [item for item in payload[key] if isinstance(item, dict)]
        return [payload]
    raise ValueError("Unsupported JSON structure: expected a list of objects or an object containing 'examples'.")


def load_dataset_from_bytes(raw_bytes: bytes, filename: str) -> pd.DataFrame:
    """Load CSV, JSON, or JSONL bytes into a DataFrame without modifying source data."""
    ext = Path(filename).suffix.lower()
    text = raw_bytes.decode("utf-8-sig")

    if ext == ".csv":
        df = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)
    elif ext == ".jsonl":
        records = []
        for line_no, line in enumerate(text.splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no}: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"Line {line_no} is not a JSON object.")
            records.append(obj)
        df = pd.DataFrame(records)
    elif ext == ".json":
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON file: {exc}") from exc
        records = _extract_records_from_json(payload)
        df = pd.DataFrame(records)
    else:
        raise ValueError(f"Unsupported file format '{ext}'. Please upload .csv, .json, or .jsonl.")

    if df.empty:
        raise ValueError("The uploaded dataset contains 0 rows.")

    return df


def load_dataset_from_path(path: Path | str) -> pd.DataFrame:
    """Load a dataset from a local file path."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")
    return load_dataset_from_bytes(file_path.read_bytes(), file_path.name)


def load_dataset_from_upload(uploaded_file: IO[bytes] | Any) -> pd.DataFrame:
    """Load a dataset from a Streamlit UploadedFile or file-like object."""
    name = getattr(uploaded_file, "name", "dataset.csv")
    if hasattr(uploaded_file, "getvalue"):
        raw = uploaded_file.getvalue()
    else:
        raw = uploaded_file.read()
    if isinstance(raw, str):
        raw = raw.encode("utf-8")
    return load_dataset_from_bytes(raw, name)


def validate_schema(df: pd.DataFrame) -> dict[str, Any]:
    """Validate required and optional dataset columns without mutating df."""
    columns_lower = {str(c).strip().lower(): str(c) for c in df.columns}
    missing_required = [col for col in REQUIRED_COLUMNS if col not in columns_lower]
    present_optional = [col for col in OPTIONAL_COLUMNS if col in columns_lower]
    missing_optional = [col for col in OPTIONAL_COLUMNS if col not in columns_lower]
    extra_columns = [
        str(c) for c in df.columns if str(c).strip().lower() not in ALL_STANDARD_COLUMNS
    ]

    is_valid = len(missing_required) == 0 and len(df) > 0
    return {
        "is_valid": is_valid,
        "row_count": int(len(df)),
        "columns": [str(c) for c in df.columns],
        "missing_required": missing_required,
        "present_optional": present_optional,
        "missing_optional": missing_optional,
        "extra_columns": extra_columns,
    }


def prepare_standard_copy(df: pd.DataFrame) -> pd.DataFrame:
    """Return a clean copy with normalized column names and string values (non-destructive)."""
    copy_df = df.copy()
    rename_map = {}
    for col in copy_df.columns:
        lower = str(col).strip().lower()
        if lower in ALL_STANDARD_COLUMNS and col != lower:
            rename_map[col] = lower
    if rename_map:
        copy_df = copy_df.rename(columns=rename_map)

    for col in ALL_STANDARD_COLUMNS:
        if col not in copy_df.columns:
            copy_df[col] = ""
        copy_df[col] = copy_df[col].fillna("").astype(str).str.strip()

    return copy_df


def clean_dataset(
    df: pd.DataFrame,
    drop_missing_required: bool = True,
    deduplicate: bool = True,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Create a cleaned copy of the dataset without modifying the source DataFrame."""
    working = prepare_standard_copy(df)
    initial_rows = len(working)
    removed_missing = 0
    removed_duplicates = 0

    if drop_missing_required:
        valid_mask = (working["instruction"].str.len() > 0) & (working["response"].str.len() > 0)
        removed_missing = int((~valid_mask).sum())
        working = working[valid_mask].copy()

    if deduplicate and not working.empty:
        norm_inst = working["instruction"].str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
        dup_mask = norm_inst.duplicated(keep="first")
        removed_duplicates = int(dup_mask.sum())
        working = working[~dup_mask].copy()

    working = working.reset_index(drop=True)
    summary = {
        "initial_rows": initial_rows,
        "final_rows": len(working),
        "removed_missing_required": removed_missing,
        "removed_exact_duplicates": removed_duplicates,
    }
    return working, summary


def export_dataset_bytes(df: pd.DataFrame, fmt: str = "csv") -> bytes:
    """Serialize a DataFrame to UTF-8 CSV or JSONL bytes."""
    fmt_lower = fmt.lower().strip()
    if fmt_lower == "csv":
        return df.to_csv(index=False).encode("utf-8-sig")
    if fmt_lower == "jsonl":
        lines = [
            json.dumps(record, ensure_ascii=False)
            for record in df.to_dict(orient="records")
        ]
        return ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")
    raise ValueError(f"Unsupported export format '{fmt}'. Use 'csv' or 'jsonl'.")


def save_dataset(df: pd.DataFrame, target_dir: Path, base_name: str, fmt: str = "jsonl") -> Path:
    """Save a DataFrame to disk in the specified format."""
    target_dir.mkdir(parents=True, exist_ok=True)
    safe_name = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in base_name)
    out_path = target_dir / f"{safe_name}.{fmt.lower()}"
    out_path.write_bytes(export_dataset_bytes(df, fmt=fmt))
    return out_path
