"""Profiles datasets for column types, missing values, duplicates, and summary stats."""

import warnings
import pandas as pd

from src.ingestion.validator import detect_column_types


def _get_column_kind(col_name: str, column_types: dict[str, list[str]]) -> str:
    """Return a readable type label for a column."""
    if col_name in column_types["numeric"]:
        return "Numeric"
    if col_name in column_types["date"]:
        return "Date"
    return "Categorical"


def _build_column_profiles(
    df: pd.DataFrame,
    column_types: dict[str, list[str]],
) -> list[dict]:
    """Create per-column metadata including missing counts, percentages, and unique values."""
    total_rows = len(df)
    profiles: list[dict] = []

    for col in df.columns:
        col_name = str(col)
        series = df[col]
        missing_count = int(series.isna().sum())
        missing_pct = round((missing_count / total_rows) * 100, 2) if total_rows > 0 else 0.0
        unique_count = int(series.nunique(dropna=True))

        profiles.append(
            {
                "Column": col_name,
                "Detected Type": _get_column_kind(col_name, column_types),
                "Pandas Dtype": str(series.dtype),
                "Missing Count": missing_count,
                "Missing %": missing_pct,
                "Unique Values": unique_count,
            }
        )

    return profiles


def _build_numeric_summary(df: pd.DataFrame, numeric_cols: list[str]) -> list[dict]:
    """Compute mean, median, min, max, and std for each numeric column."""
    summaries: list[dict] = []

    for col in numeric_cols:
        series = df[col].dropna()
        if series.empty:
            summaries.append(
                {
                    "Column": col,
                    "Count": 0,
                    "Mean": None,
                    "Median": None,
                    "Min": None,
                    "Max": None,
                    "Std Dev": None,
                }
            )
            continue

        std_val = series.std()
        summaries.append(
            {
                "Column": col,
                "Count": int(series.count()),
                "Mean": round(float(series.mean()), 4),
                "Median": round(float(series.median()), 4),
                "Min": round(float(series.min()), 4),
                "Max": round(float(series.max()), 4),
                "Std Dev": round(float(std_val), 4) if pd.notna(std_val) else 0.0,
            }
        )

    return summaries


def _build_categorical_summary(
    df: pd.DataFrame,
    categorical_cols: list[str],
) -> list[dict]:
    """Compute unique count and top frequent values for each categorical column."""
    summaries: list[dict] = []

    for col in categorical_cols:
        series = df[col].dropna().astype(str)
        if series.empty:
            summaries.append(
                {
                    "Column": col,
                    "Unique Values": 0,
                    "Most Frequent": "—",
                    "Top Frequency": 0,
                    "Top 3 Values": "—",
                }
            )
            continue

        counts = series.value_counts()
        top_value = str(counts.index[0])
        top_freq = int(counts.iloc[0])
        top_three = ", ".join(f"{val} ({cnt})" for val, cnt in counts.head(3).items())

        summaries.append(
            {
                "Column": col,
                "Unique Values": int(series.nunique()),
                "Most Frequent": top_value,
                "Top Frequency": top_freq,
                "Top 3 Values": top_three,
            }
        )

    return summaries


def _build_date_summary(df: pd.DataFrame, date_cols: list[str]) -> list[dict]:
    """Compute earliest and latest dates for detected date columns without mutating df."""
    summaries: list[dict] = []

    for col in date_cols:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            parsed = pd.to_datetime(df[col], errors="coerce", format="mixed")

        valid = parsed.dropna()
        if valid.empty:
            summaries.append(
                {
                    "Column": col,
                    "Valid Dates": 0,
                    "Earliest Date": "—",
                    "Latest Date": "—",
                }
            )
            continue

        summaries.append(
            {
                "Column": col,
                "Valid Dates": int(len(valid)),
                "Earliest Date": str(valid.min().date()),
                "Latest Date": str(valid.max().date()),
            }
        )

    return summaries


def profile_dataset(
    df: pd.DataFrame,
    column_types: dict[str, list[str]] | None = None,
) -> dict:
    """Generate a complete, dataset-agnostic profile using Pandas."""
    if column_types is None:
        column_types = detect_column_types(df)

    total_rows = int(len(df))
    total_columns = int(len(df.columns))
    total_missing = int(df.isna().sum().sum())
    duplicate_rows = int(df.duplicated().sum()) if total_rows > 0 else 0

    return {
        "total_rows": total_rows,
        "total_columns": total_columns,
        "column_names": [str(col) for col in df.columns],
        "total_missing": total_missing,
        "duplicate_rows": duplicate_rows,
        "column_types": column_types,
        "column_profiles": _build_column_profiles(df, column_types),
        "numeric_summary": _build_numeric_summary(df, column_types["numeric"]),
        "categorical_summary": _build_categorical_summary(df, column_types["categorical"]),
        "possible_date_columns": column_types["date"],
        "date_summary": _build_date_summary(df, column_types["date"]),
    }
