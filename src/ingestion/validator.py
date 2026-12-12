"""Validates loaded DataFrames without modifying the original dataset."""

import warnings
import pandas as pd


def _looks_like_date_series(series: pd.Series) -> bool:
    """Check whether a text/object series mostly contains valid date strings."""
    non_null = series.dropna()
    if non_null.empty:
        return False

    # Convert to stripped strings and skip values that look like plain numbers
    as_text = non_null.astype(str).str.strip()
    if as_text.str.fullmatch(r"[-+]?\d+(\.\d+)?").all():
        return False

    # Sample up to 100 values for fast checking
    sample = as_text.head(100)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        parsed = pd.to_datetime(sample, errors="coerce", format="mixed")

    valid_ratio = float(parsed.notna().mean())
    return valid_ratio >= 0.8


def detect_column_types(df: pd.DataFrame) -> dict[str, list[str]]:
    """Classify DataFrame columns into numeric, categorical, and date lists."""
    numeric_cols: list[str] = []
    categorical_cols: list[str] = []
    date_cols: list[str] = []

    for col in df.columns:
        col_name = str(col)
        series = df[col]

        if pd.api.types.is_bool_dtype(series):
            categorical_cols.append(col_name)
        elif pd.api.types.is_numeric_dtype(series):
            numeric_cols.append(col_name)
        elif pd.api.types.is_datetime64_any_dtype(series):
            date_cols.append(col_name)
        elif _looks_like_date_series(series):
            date_cols.append(col_name)
        else:
            categorical_cols.append(col_name)

    return {
        "numeric": numeric_cols,
        "categorical": categorical_cols,
        "date": date_cols,
    }


def validate_dataframe(df: pd.DataFrame) -> dict:
    """Run non-destructive data quality checks and return validation details."""
    if df is None or len(df.columns) == 0:
        return {
            "is_valid": False,
            "is_empty": True,
            "empty_rows_count": 0,
            "empty_columns": [],
            "duplicate_rows_count": 0,
            "columns_with_missing": {},
            "column_types": {"numeric": [], "categorical": [], "date": []},
            "warnings": ["The dataset has no columns."],
        }

    is_empty = bool(df.empty)
    empty_rows_count = int(df.isna().all(axis=1).sum()) if not is_empty else 0
    empty_columns = [str(col) for col in df.columns if df[col].isna().all()]
    duplicate_rows_count = int(df.duplicated().sum()) if not is_empty else 0

    columns_with_missing: dict[str, int] = {}
    for col in df.columns:
        missing_count = int(df[col].isna().sum())
        if missing_count > 0:
            columns_with_missing[str(col)] = missing_count

    column_types = detect_column_types(df)
    validation_warnings: list[str] = []

    if is_empty:
        validation_warnings.append("The dataset contains headers but 0 data rows.")
    if empty_rows_count > 0:
        validation_warnings.append(
            f"Found {empty_rows_count} completely empty row(s)."
        )
    if empty_columns:
        validation_warnings.append(
            f"Found {len(empty_columns)} completely empty column(s): {', '.join(empty_columns)}."
        )
    if duplicate_rows_count > 0:
        validation_warnings.append(
            f"Found {duplicate_rows_count} duplicate row(s) in the dataset."
        )
    if columns_with_missing:
        total_missing = sum(columns_with_missing.values())
        validation_warnings.append(
            f"Found {total_missing} missing value(s) across {len(columns_with_missing)} column(s)."
        )
    if not is_empty and not column_types["numeric"]:
        validation_warnings.append(
            "No numeric columns were detected. Numeric statistics are unavailable."
        )

    return {
        "is_valid": not is_empty,
        "is_empty": is_empty,
        "empty_rows_count": empty_rows_count,
        "empty_columns": empty_columns,
        "duplicate_rows_count": duplicate_rows_count,
        "columns_with_missing": columns_with_missing,
        "column_types": column_types,
        "warnings": validation_warnings,
    }
