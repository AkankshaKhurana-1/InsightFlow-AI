"""Generates dynamic KPIs, filtered DataFrame copies, and Pandas summaries."""

import re
import warnings
import pandas as pd

from src.ingestion.validator import detect_column_types


def format_kpi_number(value: float | int | None) -> str:
    """Format a numeric KPI value into a readable string."""
    if value is None or pd.isna(value):
        return "—"
    if isinstance(value, int) or float(value).is_integer():
        return f"{int(value):,}"
    if abs(float(value)) >= 1000:
        return f"{float(value):,.2f}"
    return f"{float(value):.2f}"


def _is_identifier_column(series: pd.Series, col_name: str) -> bool:
    """Check whether a numeric column looks like an ID or code rather than a metric."""
    tokens = re.split(r"[^a-zA-Z0-9]+", col_name.lower())
    if any(token in {"id", "code", "zip", "postal"} for token in tokens):
        return True
    non_null = series.dropna()
    if len(non_null) >= 10 and pd.api.types.is_integer_dtype(non_null):
        if non_null.nunique() == len(non_null) and bool(non_null.is_monotonic_increasing):
            return True
    return False


def apply_dashboard_filters(
    df: pd.DataFrame,
    categorical_filters: dict[str, list[str]] | None = None,
    date_filters: dict[str, tuple] | None = None,
    numeric_filters: dict[str, tuple[float, float]] | None = None,
) -> pd.DataFrame:
    """Return a filtered copy of df without modifying the original DataFrame."""
    filtered = df.copy()
    if filtered.empty:
        return filtered

    if categorical_filters:
        for col, selected_values in categorical_filters.items():
            if col in filtered.columns and selected_values:
                selected_set = set(str(v) for v in selected_values)
                filtered = filtered[filtered[col].astype(str).isin(selected_set)]

    if date_filters and not filtered.empty:
        for col, date_range in date_filters.items():
            if col in filtered.columns and date_range and len(date_range) == 2:
                start_date, end_date = date_range
                if start_date is not None and end_date is not None:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", UserWarning)
                        parsed_dates = pd.to_datetime(
                            filtered[col], errors="coerce", format="mixed"
                        ).dt.date
                    valid_dates = parsed_dates.dropna()
                    if not valid_dates.empty:
                        full_min = valid_dates.min()
                        full_max = valid_dates.max()
                        if start_date > full_min or end_date < full_max:
                            mask = parsed_dates.notna() & (parsed_dates >= start_date) & (
                                parsed_dates <= end_date
                            )
                            filtered = filtered[mask]

    if numeric_filters and not filtered.empty:
        for col, bounds in numeric_filters.items():
            if col in filtered.columns and bounds and len(bounds) == 2:
                low, high = bounds
                series = pd.to_numeric(filtered[col], errors="coerce")
                non_null = series.dropna()
                if not non_null.empty:
                    full_min = float(non_null.min())
                    full_max = float(non_null.max())
                    if low > full_min or high < full_max:
                        mask = series.notna() & (series >= low) & (series <= high)
                        filtered = filtered[mask]

    return filtered


def generate_dashboard_kpis(
    df: pd.DataFrame,
    column_types: dict[str, list[str]] | None = None,
) -> dict:
    """Compute generic, dataset-agnostic KPIs from a DataFrame."""
    if column_types is None:
        column_types = detect_column_types(df)

    total_records = int(len(df))
    total_columns = int(len(df.columns))
    numeric_cols = [c for c in column_types["numeric"] if c in df.columns]
    categorical_cols = [c for c in column_types["categorical"] if c in df.columns]
    date_cols = [c for c in column_types["date"] if c in df.columns]

    missing_values = int(df.isna().sum().sum()) if total_columns > 0 else 0
    duplicate_records = int(df.duplicated().sum()) if total_records > 0 else 0

    numeric_kpis: list[dict] = []
    for col in numeric_cols:
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        if series.empty:
            numeric_kpis.append(
                {
                    "column": col,
                    "count": 0,
                    "sum": None,
                    "average": None,
                    "min": None,
                    "max": None,
                    "sum_appropriate": False,
                }
            )
            continue

        is_id = _is_identifier_column(series, col)
        numeric_kpis.append(
            {
                "column": col,
                "count": int(series.count()),
                "sum": None if is_id else float(series.sum()),
                "average": float(series.mean()),
                "min": float(series.min()),
                "max": float(series.max()),
                "sum_appropriate": not is_id,
            }
        )

    categorical_kpis: list[dict] = []
    for col in categorical_cols:
        series = df[col].dropna().astype(str)
        if series.empty:
            categorical_kpis.append(
                {
                    "column": col,
                    "unique_count": 0,
                    "most_frequent": "—",
                    "top_count": 0,
                    "top_share_pct": 0.0,
                }
            )
            continue

        counts = series.value_counts()
        top_val = str(counts.index[0])
        top_cnt = int(counts.iloc[0])
        share = round((top_cnt / len(series)) * 100, 1)
        categorical_kpis.append(
            {
                "column": col,
                "unique_count": int(series.nunique()),
                "most_frequent": top_val,
                "top_count": top_cnt,
                "top_share_pct": share,
            }
        )

    date_kpis: list[dict] = []
    for col in date_cols:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            parsed = pd.to_datetime(df[col], errors="coerce", format="mixed").dropna()

        if parsed.empty:
            date_kpis.append(
                {
                    "column": col,
                    "valid_count": 0,
                    "min_date": "—",
                    "max_date": "—",
                    "span_days": 0,
                }
            )
            continue

        min_dt = parsed.min()
        max_dt = parsed.max()
        date_kpis.append(
            {
                "column": col,
                "valid_count": int(len(parsed)),
                "min_date": str(min_dt.date()),
                "max_date": str(max_dt.date()),
                "span_days": int((max_dt - min_dt).days),
            }
        )

    return {
        "total_records": total_records,
        "total_columns": total_columns,
        "numeric_column_count": len(numeric_cols),
        "categorical_column_count": len(categorical_cols),
        "date_column_count": len(date_cols),
        "missing_values": missing_values,
        "duplicate_records": duplicate_records,
        "numeric_kpis": numeric_kpis,
        "categorical_kpis": categorical_kpis,
        "date_kpis": date_kpis,
    }


def generate_data_summaries(
    df: pd.DataFrame,
    column_types: dict[str, list[str]] | None = None,
) -> dict:
    """Compute factual Pandas summaries for numeric, categorical, and date columns."""
    if column_types is None:
        column_types = detect_column_types(df)

    if df.empty:
        return {
            "highest_numeric_values": [],
            "frequent_categories": [],
            "numeric_distributions": [],
            "date_distributions": [],
        }

    numeric_cols = [c for c in column_types["numeric"] if c in df.columns]
    categorical_cols = [c for c in column_types["categorical"] if c in df.columns]
    date_cols = [c for c in column_types["date"] if c in df.columns]

    # 1. Highest numeric values with lightweight row context
    highest_numeric_values: list[dict] = []
    for col in numeric_cols:
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        if series.empty:
            continue
        max_idx = series.idxmax()
        max_val = float(series.loc[max_idx])
        context_parts = []
        for cat_col in categorical_cols[:2]:
            val = df.loc[max_idx, cat_col]
            if pd.notna(val):
                context_parts.append(f"{cat_col}: {val}")
        highest_numeric_values.append(
            {
                "Column": col,
                "Highest Value": round(max_val, 4),
                "Record Context": ", ".join(context_parts) if context_parts else f"Row {max_idx}",
            }
        )

    # 2. Most frequent categories (skip pure unique-ID columns when many columns exist)
    frequent_categories: list[dict] = []
    for col in categorical_cols:
        series = df[col].dropna().astype(str)
        if series.empty:
            continue
        counts = series.value_counts()
        top_items = ", ".join(
            f"{val} ({cnt}, {round((cnt / len(series)) * 100, 1)}%)"
            for val, cnt in counts.head(3).items()
        )
        frequent_categories.append(
            {
                "Column": col,
                "Unique Values": int(series.nunique()),
                "Top Categories": top_items,
            }
        )

    # 3. Distribution of numerical columns
    numeric_distributions: list[dict] = []
    for col in numeric_cols:
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        if series.empty:
            continue
        std_val = series.std()
        numeric_distributions.append(
            {
                "Column": col,
                "Min": round(float(series.min()), 4),
                "25% (Q1)": round(float(series.quantile(0.25)), 4),
                "Median (50%)": round(float(series.median()), 4),
                "75% (Q3)": round(float(series.quantile(0.75)), 4),
                "Max": round(float(series.max()), 4),
                "Mean": round(float(series.mean()), 4),
                "Std Dev": round(float(std_val), 4) if pd.notna(std_val) else 0.0,
            }
        )

    # 4. Date range and monthly record distribution
    date_distributions: list[dict] = []
    for col in date_cols:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            parsed = pd.to_datetime(df[col], errors="coerce", format="mixed").dropna()
        if parsed.empty:
            continue
        monthly_counts = parsed.dt.to_period("M").value_counts().sort_index()
        busiest_period = str(monthly_counts.idxmax())
        busiest_count = int(monthly_counts.max())
        date_distributions.append(
            {
                "Date Column": col,
                "Valid Dates": int(len(parsed)),
                "Earliest": str(parsed.min().date()),
                "Latest": str(parsed.max().date()),
                "Busiest Month": f"{busiest_period} ({busiest_count} records)",
            }
        )

    return {
        "highest_numeric_values": highest_numeric_values,
        "frequent_categories": frequent_categories,
        "numeric_distributions": numeric_distributions,
        "date_distributions": date_distributions,
    }
