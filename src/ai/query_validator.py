"""Validates AI-generated JSON query plans against an explicit allowlist."""

import pandas as pd

from src.ingestion.validator import detect_column_types


ALLOWED_OPERATIONS = {
    "describe",
    "groupby_aggregate",
    "filter",
    "sort",
    "top_n",
    "time_series",
    "correlation",
    "missing_values",
}

ALLOWED_AGGREGATIONS = {
    "sum",
    "mean",
    "median",
    "min",
    "max",
    "count",
    "nunique",
}

ALLOWED_FILTER_OPERATORS = {
    "==",
    "!=",
    ">",
    ">=",
    "<",
    "<=",
    "contains",
    "in",
}

ALLOWED_TIME_GRANULARITIES = {"day", "week", "month", "quarter", "year"}
MAX_RESULT_LIMIT = 200


def _resolve_column_name(col_name: str | None, df_columns: list[str]) -> str | None:
    """Match a column name exactly or case-insensitively when unambiguous."""
    if not col_name:
        return None
    if col_name in df_columns:
        return col_name

    lowered = col_name.strip().lower()
    matches = [c for c in df_columns if str(c).strip().lower() == lowered]
    if len(matches) == 1:
        return matches[0]
    return None


def validate_query_plan(
    plan: dict,
    df: pd.DataFrame,
    column_types: dict[str, list[str]] | None = None,
) -> dict:
    """Validate an AI query plan before local Pandas execution."""
    if not isinstance(plan, dict):
        return {
            "is_valid": False,
            "needs_clarification": False,
            "message": "Invalid query plan format. Expected a JSON object.",
            "errors": ["Query plan is not a dictionary."],
            "normalized_plan": None,
        }

    if df is None or df.empty or len(df.columns) == 0:
        return {
            "is_valid": False,
            "needs_clarification": False,
            "message": "Cannot execute a query on an empty dataset.",
            "errors": ["Dataset is empty."],
            "normalized_plan": None,
        }

    if column_types is None:
        column_types = detect_column_types(df)

    df_columns = [str(c) for c in df.columns]
    numeric_set = set(column_types["numeric"])
    date_set = set(column_types["date"])

    # Pass through explicit clarification requests from Gemini cleanly
    if plan.get("needs_clarification"):
        msg = plan.get("clarification_message") or (
            "Your question needs clarification or asks for unavailable fields. "
            f"Available columns: {', '.join(df_columns)}."
        )
        return {
            "is_valid": False,
            "needs_clarification": True,
            "message": msg,
            "errors": [],
            "normalized_plan": plan,
        }

    operation = str(plan.get("operation") or "").strip().lower()
    if operation not in ALLOWED_OPERATIONS:
        return {
            "is_valid": False,
            "needs_clarification": True,
            "message": (
                f"The requested operation '{operation or 'unknown'}' is not supported. "
                f"Supported operations: {', '.join(sorted(ALLOWED_OPERATIONS))}."
            ),
            "errors": [f"Operation '{operation}' is not in ALLOWED_OPERATIONS."],
            "normalized_plan": None,
        }

    errors: list[str] = []

    def check_col(raw_name: str | None, field_label: str) -> str | None:
        if raw_name is None or str(raw_name).strip() == "":
            return None
        resolved = _resolve_column_name(str(raw_name), df_columns)
        if resolved is None:
            errors.append(
                f"Column '{raw_name}' ({field_label}) does not exist. "
                f"Available columns: {', '.join(df_columns)}."
            )
        return resolved

    target_col = check_col(plan.get("target_column"), "target_column")
    secondary_col = check_col(plan.get("secondary_column"), "secondary_column")
    groupby_col = check_col(plan.get("groupby_column"), "groupby_column")
    date_col = check_col(plan.get("date_column"), "date_column")
    sort_col = check_col(plan.get("sort_column"), "sort_column")

    aggregation = str(plan.get("aggregation") or "sum").strip().lower()
    if aggregation not in ALLOWED_AGGREGATIONS:
        errors.append(
            f"Aggregation '{aggregation}' is not allowed. "
            f"Allowed: {', '.join(sorted(ALLOWED_AGGREGATIONS))}."
        )

    time_granularity = str(plan.get("time_granularity") or "month").strip().lower()
    if time_granularity not in ALLOWED_TIME_GRANULARITIES:
        errors.append(
            f"Time granularity '{time_granularity}' is not allowed. "
            f"Allowed: {', '.join(sorted(ALLOWED_TIME_GRANULARITIES))}."
        )

    sort_direction = str(plan.get("sort_direction") or "desc").strip().lower()
    if sort_direction not in {"asc", "desc"}:
        sort_direction = "desc"

    raw_limit = plan.get("limit", 10)
    try:
        limit = int(raw_limit) if raw_limit is not None else 10
    except (TypeError, ValueError):
        errors.append("Result limit must be an integer.")
        limit = 10
    if limit < 1 or limit > MAX_RESULT_LIMIT:
        errors.append(f"Result limit must be between 1 and {MAX_RESULT_LIMIT}.")

    # Validate filters
    normalized_filters: list[dict] = []
    raw_filters = plan.get("filters") or []
    if not isinstance(raw_filters, list):
        errors.append("Filters must be a list.")
    else:
        for idx, item in enumerate(raw_filters):
            if not isinstance(item, dict):
                errors.append(f"Filter #{idx + 1} must be an object.")
                continue
            f_col = check_col(item.get("column"), f"filter[{idx}].column")
            f_op = str(item.get("operator") or "").strip().lower()
            f_val = item.get("value")

            if f_op not in ALLOWED_FILTER_OPERATORS:
                errors.append(f"Filter operator '{f_op}' is not allowed.")
                continue
            if f_val is None or str(f_val).strip() == "":
                errors.append(f"Filter on '{f_col or 'unknown'}' is missing a value.")
                continue

            if f_col and f_op in {">", ">=", "<", "<="}:
                if f_col in numeric_set:
                    try:
                        float(f_val)
                    except (TypeError, ValueError):
                        errors.append(
                            f"Filter value '{f_val}' for numeric column '{f_col}' must be a number."
                        )
                elif f_col in date_set:
                    parsed = pd.to_datetime(str(f_val), errors="coerce")
                    if pd.isna(parsed):
                        errors.append(
                            f"Filter value '{f_val}' for date column '{f_col}' is not a valid date."
                        )
                else:
                    errors.append(
                        f"Range comparison '{f_op}' is only supported on numeric or date columns, not '{f_col}'."
                    )

            if f_col:
                normalized_filters.append(
                    {"column": f_col, "operator": f_op, "value": f_val}
                )

    # Operation-specific parameter and data-type requirements
    numeric_aggs = {"sum", "mean", "median", "min", "max"}

    if operation == "groupby_aggregate":
        if not groupby_col:
            errors.append("groupby_aggregate requires a 'groupby_column'.")
        if aggregation in numeric_aggs:
            if not target_col:
                errors.append(
                    f"groupby_aggregate with '{aggregation}' requires a numeric 'target_column'."
                )
            elif target_col not in numeric_set:
                errors.append(
                    f"Cannot compute '{aggregation}' on non-numeric column '{target_col}'."
                )

    elif operation == "top_n":
        if groupby_col:
            if aggregation in numeric_aggs:
                if not target_col:
                    errors.append(
                        f"top_n grouped by '{groupby_col}' with '{aggregation}' requires a numeric 'target_column'."
                    )
                elif target_col not in numeric_set:
                    errors.append(
                        f"Cannot rank '{groupby_col}' by '{aggregation}' of non-numeric column '{target_col}'."
                    )
        else:
            rank_col = sort_col or target_col
            if not rank_col:
                errors.append("top_n requires either 'groupby_column' or a 'sort_column'/'target_column'.")

    elif operation == "sort":
        if not (sort_col or target_col):
            errors.append("sort requires a 'sort_column' or 'target_column'.")

    elif operation == "filter":
        if not normalized_filters and not errors:
            errors.append("filter operation requires at least one valid filter condition.")

    elif operation == "time_series":
        resolved_date = date_col or (target_col if target_col in date_set else None)
        if not resolved_date:
            if len(column_types["date"]) == 1:
                resolved_date = column_types["date"][0]
            else:
                errors.append("time_series requires a valid 'date_column'.")
        elif resolved_date not in date_set:
            errors.append(f"Column '{resolved_date}' is not a detected date column.")
        date_col = resolved_date

        if aggregation in numeric_aggs:
            if not target_col or target_col == date_col:
                errors.append(
                    f"time_series with '{aggregation}' requires a numeric 'target_column'."
                )
            elif target_col not in numeric_set:
                errors.append(
                    f"Cannot compute '{aggregation}' on non-numeric column '{target_col}'."
                )

    elif operation == "correlation":
        if not target_col or not secondary_col:
            errors.append(
                "correlation requires two numeric columns ('target_column' and 'secondary_column')."
            )
        else:
            if target_col not in numeric_set:
                errors.append(f"Column '{target_col}' must be numeric for correlation.")
            if secondary_col not in numeric_set:
                errors.append(f"Column '{secondary_col}' must be numeric for correlation.")
            if target_col == secondary_col:
                errors.append("Please choose two different numeric columns for correlation.")

    if errors:
        return {
            "is_valid": False,
            "needs_clarification": True,
            "message": " ".join(errors),
            "errors": errors,
            "normalized_plan": None,
        }

    normalized_plan = {
        "operation": operation,
        "target_column": target_col,
        "secondary_column": secondary_col,
        "groupby_column": groupby_col,
        "date_column": date_col,
        "time_granularity": time_granularity,
        "aggregation": aggregation,
        "filters": normalized_filters,
        "sort_column": sort_col or target_col,
        "sort_direction": sort_direction,
        "limit": limit,
        "reasoning": plan.get("reasoning"),
    }

    return {
        "is_valid": True,
        "needs_clarification": False,
        "message": "Query plan validated successfully.",
        "errors": [],
        "normalized_plan": normalized_plan,
    }
