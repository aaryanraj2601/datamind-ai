"""Data loading, validation, profiling, and cleaning utilities."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np
import openpyxl
import pandas as pd

MAX_FILE_SIZE_MB = 20
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024
SAMPLE_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "sample.csv"


def validate_file_size(size_bytes: int) -> None:
    """Validate that an uploaded file is non-empty and within the 20 MB limit."""
    if size_bytes <= 0:
        raise ValueError("The uploaded file is empty (0 bytes).")
    if size_bytes > MAX_FILE_SIZE_BYTES:
        size_mb = size_bytes / (1024 * 1024)
        raise ValueError(
            f"File size ({size_mb:.2f} MB) exceeds the {MAX_FILE_SIZE_MB} MB limit."
        )


def get_excel_sheets(file_bytes: bytes) -> list[str]:
    """Return sheet names from an Excel workbook."""
    validate_file_size(len(file_bytes))
    try:
        wb = openpyxl.load_workbook(io.BytesIO(file_bytes), read_only=True, data_only=True)
        sheets = list(wb.sheetnames)
        wb.close()
    except Exception as exc:
        raise ValueError(f"Could not read Excel workbook: {exc}") from exc
    if not sheets:
        raise ValueError("The Excel workbook contains no sheets.")
    return sheets


def validate_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure a DataFrame has usable rows, columns, and at least some non-missing values."""
    if df is None or df.empty or df.shape[0] == 0 or df.shape[1] == 0:
        raise ValueError("The dataset is empty or has no columns.")
    cleaned_cols = [str(c).strip() if str(c).strip() else f"Column_{i}" for i, c in enumerate(df.columns)]
    df = df.copy()
    df.columns = cleaned_cols
    if int(df.notna().sum().sum()) == 0:
        raise ValueError("All values in the dataset are missing (NaN/empty).")
    return df


def load_dataset(
    file_bytes: bytes,
    filename: str,
    sheet_name: str | None = None,
) -> pd.DataFrame:
    """Load a CSV or Excel file from bytes and validate its contents."""
    validate_file_size(len(file_bytes))
    ext = Path(filename).suffix.lower()

    if ext == ".csv":
        df = _read_csv_bytes(file_bytes)
    elif ext in {".xlsx", ".xlsm", ".xls"}:
        try:
            df = pd.read_excel(
                io.BytesIO(file_bytes),
                sheet_name=sheet_name if sheet_name else 0,
                engine="openpyxl",
            )
        except Exception as exc:
            raise ValueError(f"Failed to parse Excel file: {exc}") from exc
    else:
        raise ValueError(
            f"Unsupported file type '{ext or 'unknown'}'. Please upload a CSV or Excel (.xlsx) file."
        )

    return validate_dataframe(df)


def _read_csv_bytes(file_bytes: bytes) -> pd.DataFrame:
    """Decode and parse CSV bytes with encoding fallback."""
    last_err: Exception | None = None
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            text = file_bytes.decode(encoding)
            return pd.read_csv(io.StringIO(text))
        except UnicodeDecodeError as exc:
            last_err = exc
        except pd.errors.EmptyDataError as exc:
            raise ValueError("The CSV file is empty or contains no parseable data.") from exc
        except Exception as exc:
            raise ValueError(f"Could not parse CSV file: {exc}") from exc
    raise ValueError(f"Could not decode CSV file encoding: {last_err}")


def load_sample_dataset() -> pd.DataFrame:
    """Load the bundled sample dataset."""
    if not SAMPLE_DATA_PATH.exists():
        raise FileNotFoundError(f"Sample dataset not found at {SAMPLE_DATA_PATH}.")
    df = pd.read_csv(SAMPLE_DATA_PATH)
    return validate_dataframe(df)


def assess_dataset_health(df: pd.DataFrame) -> dict[str, Any]:
    """Return structural health flags for edge-case handling across pages."""
    all_missing_cols = [col for col in df.columns if df[col].isna().all()]
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "is_single_column": df.shape[1] < 2,
        "is_too_small": df.shape[0] < 10,
        "all_missing_cols": all_missing_cols,
        "missing_cells": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
    }


def get_dataset_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Compute live summary metrics and column profile for a DataFrame."""
    rows, cols = df.shape
    total_cells = max(rows * cols, 1)
    missing_cells = int(df.isna().sum().sum())
    duplicate_rows = int(df.duplicated().sum())
    memory_bytes = int(df.memory_usage(deep=True).sum())

    profile_rows = []
    for col in df.columns:
        series = df[col]
        missing = int(series.isna().sum())
        profile_rows.append(
            {
                "Column": col,
                "Dtype": str(series.dtype),
                "Non-Null": int(series.notna().sum()),
                "Missing": missing,
                "Missing (%)": round((missing / max(rows, 1)) * 100, 2),
                "Unique": int(series.nunique(dropna=True)),
            }
        )

    return {
        "rows": int(rows),
        "columns": int(cols),
        "missing_cells": missing_cells,
        "missing_pct": round((missing_cells / total_cells) * 100, 2),
        "duplicate_rows": duplicate_rows,
        "memory_mb": round(memory_bytes / (1024 * 1024), 4),
        "memory_kb": round(memory_bytes / 1024, 2),
        "numeric_columns": df.select_dtypes(include=[np.number]).columns.tolist(),
        "categorical_columns": df.select_dtypes(exclude=[np.number]).columns.tolist(),
        "profile_df": pd.DataFrame(profile_rows),
    }


def _infer_and_convert_dtypes(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Convert object columns that are mostly numeric or date strings."""
    out = df.copy()
    converted: list[str] = []

    for col in out.select_dtypes(include=["object", "string"]).columns:
        non_null = out[col].dropna()
        if non_null.empty:
            continue

        # Try numeric conversion first (strip commas/currency if common)
        cleaned_str = non_null.astype(str).str.strip()
        num_candidate = pd.to_numeric(cleaned_str.str.replace(",", "", regex=False), errors="coerce")
        if num_candidate.notna().mean() >= 0.85:
            full_num = pd.to_numeric(
                out[col].astype(str).str.strip().str.replace(",", "", regex=False),
                errors="coerce",
            )
            out[col] = full_num.where(out[col].notna(), np.nan)
            converted.append(f"{col} → numeric")
            continue

        # Try datetime conversion only if column name hints at date or strings look like dates
        col_lower = col.lower()
        looks_like_date_col = any(k in col_lower for k in ("date", "time", "day", "month", "year"))
        has_date_sep = cleaned_str.str.contains(r"[-/]", regex=True).mean() >= 0.7
        if looks_like_date_col or has_date_sep:
            dt_candidate = pd.to_datetime(cleaned_str, errors="coerce", format="mixed")
            if dt_candidate.notna().mean() >= 0.85:
                out[col] = pd.to_datetime(out[col], errors="coerce", format="mixed")
                converted.append(f"{col} → datetime")

    return out, converted


def clean_dataset(
    df: pd.DataFrame,
    drop_duplicates: bool = True,
    numeric_strategy: str = "median",
    categorical_strategy: str = "mode",
    custom_numeric_value: float = 0.0,
    custom_categorical_value: str = "Unknown",
    convert_types: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean missing values, duplicates, and wrong dtypes, returning cleaned df and report."""
    before = {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "missing_cells": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
    }

    cleaned = df.copy()
    dtype_changes: list[str] = []
    if convert_types:
        cleaned, dtype_changes = _infer_and_convert_dtypes(cleaned)

    # Drop columns that are 100% missing so imputation doesn't fail silently
    all_missing_cols = [c for c in cleaned.columns if cleaned[c].isna().all()]
    if all_missing_cols:
        cleaned = cleaned.drop(columns=all_missing_cols)

    duplicates_removed = 0
    if drop_duplicates:
        dup_count = int(cleaned.duplicated().sum())
        if dup_count > 0:
            cleaned = cleaned.drop_duplicates().reset_index(drop=True)
            duplicates_removed = dup_count

    num_cols = cleaned.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = cleaned.select_dtypes(exclude=[np.number]).columns.tolist()

    # Handle drop_rows first if chosen for either type
    if numeric_strategy == "drop_rows" and num_cols:
        cleaned = cleaned.dropna(subset=num_cols).reset_index(drop=True)
    if categorical_strategy == "drop_rows" and cat_cols:
        cleaned = cleaned.dropna(subset=cat_cols).reset_index(drop=True)

    # Impute numeric columns
    for col in num_cols:
        if cleaned[col].isna().sum() == 0 or numeric_strategy in {"none", "drop_rows"}:
            continue
        if numeric_strategy == "mean":
            fill_val = float(cleaned[col].mean())
        elif numeric_strategy == "median":
            fill_val = float(cleaned[col].median())
        elif numeric_strategy == "zero":
            fill_val = 0.0
        elif numeric_strategy == "custom":
            fill_val = float(custom_numeric_value)
        else:
            continue
        cleaned[col] = cleaned[col].fillna(fill_val)

    # Impute non-numeric columns (skip datetime unless drop_rows)
    for col in cat_cols:
        if cleaned[col].isna().sum() == 0 or categorical_strategy in {"none", "drop_rows"}:
            continue
        if pd.api.types.is_datetime64_any_dtype(cleaned[col]):
            continue
        if categorical_strategy == "mode":
            modes = cleaned[col].mode(dropna=True)
            fill_val = modes.iloc[0] if not modes.empty else custom_categorical_value
        elif categorical_strategy == "unknown":
            fill_val = "Unknown"
        elif categorical_strategy == "custom":
            fill_val = str(custom_categorical_value)
        else:
            continue
        cleaned[col] = cleaned[col].fillna(fill_val)

    after = {
        "rows": int(cleaned.shape[0]),
        "columns": int(cleaned.shape[1]),
        "missing_cells": int(cleaned.isna().sum().sum()),
        "duplicate_rows": int(cleaned.duplicated().sum()),
    }

    report = {
        "before": before,
        "after": after,
        "duplicates_removed": duplicates_removed,
        "dropped_all_missing_cols": all_missing_cols,
        "dtype_changes": dtype_changes,
    }
    return cleaned, report
