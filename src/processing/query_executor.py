"""Executes validated JSON query plans locally using Pandas."""

import warnings
import pandas as pd

from src.ai.query_validator import validate_query_plan
from src.ingestion.validator import detect_column_types


def _format_num(value: float | int | None) -> str:
    """Format numeric results neatly for answers."""
    if value is None or pd.isna(value):
        return "N/A"
    if isinstance(value, int) or float(value).is_integer():
        return f"{int(value):,}"
    return f"{float(value):,.2f}"


def _apply_plan_filters(
    df: pd.DataFrame,
    filters: list[dict],
    column_types: dict[str, list[str]],
) -> pd.DataFrame:
    """Apply validated filter conditions onto a copy of df."""
    result = df.copy()
    numeric_set = set(column_types["numeric"])
    date_set = set(column_types["date"])

    for flt in filters:
        if result.empty:
            break
        col = flt["column"]
        op = flt["operator"]
        raw_val = flt["value"]

        if col in numeric_set and op in {"==", "!=", ">", ">=", "<", "<="}:
            series = pd.to_numeric(result[col], errors="coerce")
            num_val = float(raw_val)
            if op == "==":
                result = result[series == num_val]
            elif op == "!=":
                result = result[series != num_val]
            elif op == ">":
                result = result[series > num_val]
            elif op == ">=":
                result = result[series >= num_val]
            elif op == "<":
                result = result[series < num_val]
            elif op == "<=":
                result = result[series <= num_val]

        elif col in date_set and op in {"==", "!=", ">", ">=", "<", "<="}:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                series = pd.to_datetime(result[col], errors="coerce", format="mixed")
            dt_val = pd.to_datetime(str(raw_val), errors="coerce")
            if op == "==":
                result = result[series == dt_val]
            elif op == "!=":
                result = result[series != dt_val]
            elif op == ">":
                result = result[series > dt_val]
            elif op == ">=":
                result = result[series >= dt_val]
            elif op == "<":
                result = result[series < dt_val]
            elif op == "<=":
                result = result[series <= dt_val]

        else:
            as_str = result[col].astype(str)
            val_str = str(raw_val).strip()
            if op == "==":
                result = result[as_str.str.lower() == val_str.lower()]
            elif op == "!=":
                result = result[as_str.str.lower() != val_str.lower()]
            elif op == "contains":
                result = result[
                    result[col].notna() & as_str.str.contains(val_str, case=False, na=False)
                ]
            elif op == "in":
                choices = (
                    [str(v).strip().lower() for v in raw_val]
                    if isinstance(raw_val, list)
                    else [part.strip().lower() for part in val_str.split(",") if part.strip()]
                )
                result = result[as_str.str.lower().isin(choices)]

    return result


def _execute_describe(df: pd.DataFrame, plan: dict, column_types: dict[str, list[str]]) -> dict:
    """Compute descriptive statistics for a specific column or all numeric columns."""
    target = plan.get("target_column")
    if target:
        if target in column_types["numeric"]:
            series = pd.to_numeric(df[target], errors="coerce").dropna()
            if series.empty:
                return {
                    "status": "success",
                    "operation": "describe",
                    "answer": f"Column '{target}' has no non-null numeric values.",
                    "summary_text": f"No valid numeric values in {target}",
                    "result_df": pd.DataFrame(),
                    "scalar_value": None,
                    "chart_hint": None,
                    "warnings": [],
                }
            agg_name = plan.get("aggregation") or "mean"
            stats = {
                "Column": target,
                "Count": int(series.count()),
                "Sum": round(float(series.sum()), 4),
                "Mean": round(float(series.mean()), 4),
                "Median": round(float(series.median()), 4),
                "Min": round(float(series.min()), 4),
                "Max": round(float(series.max()), 4),
                "Std Dev": round(float(series.std()), 4) if len(series) > 1 else 0.0,
            }
            scalar_map = {
                "sum": stats["Sum"],
                "mean": stats["Mean"],
                "median": stats["Median"],
                "min": stats["Min"],
                "max": stats["Max"],
                "count": stats["Count"],
            }
            scalar = scalar_map.get(agg_name, stats["Mean"])
            answer = (
                f"For **{target}**: average is **{_format_num(stats['Mean'])}**, "
                f"total is **{_format_num(stats['Sum'])}**, range is **{_format_num(stats['Min'])}** "
                f"to **{_format_num(stats['Max'])}** across **{stats['Count']:,}** records."
            )
            return {
                "status": "success",
                "operation": "describe",
                "answer": answer,
                "summary_text": f"{target} mean={_format_num(stats['Mean'])}, sum={_format_num(stats['Sum'])}",
                "result_df": pd.DataFrame([stats]),
                "scalar_value": scalar,
                "chart_hint": {"chart_type": "Histogram", "x_col": target, "y_col": None},
                "warnings": [],
            }

        counts = df[target].dropna().astype(str).value_counts().head(plan["limit"]).reset_index()
        counts.columns = [target, "Count"]
        top_val = counts.iloc[0][target] if not counts.empty else "N/A"
        top_cnt = int(counts.iloc[0]["Count"]) if not counts.empty else 0
        return {
            "status": "success",
            "operation": "describe",
            "answer": f"Column **{target}** has **{df[target].nunique(dropna=True)}** unique values; most frequent is **{top_val}** ({top_cnt:,} records).",
            "summary_text": f"{target}: {df[target].nunique(dropna=True)} unique, top={top_val}",
            "result_df": counts,
            "scalar_value": top_val,
            "chart_hint": {"chart_type": "Bar", "x_col": target, "y_col": "(Row Count)"},
            "warnings": [],
        }

    # Dataset-wide numeric describe
    numeric_cols = column_types["numeric"]
    if not numeric_cols:
        summary = pd.DataFrame(
            [{"Column": str(c), "Non-Null": int(df[c].notna().sum()), "Unique": int(df[c].nunique(dropna=True))} for c in df.columns]
        )
        return {
            "status": "success",
            "operation": "describe",
            "answer": f"The dataset contains **{len(df):,}** rows and **{len(df.columns)}** columns (no numeric columns).",
            "summary_text": f"{len(df)} rows, {len(df.columns)} cols",
            "result_df": summary,
            "scalar_value": len(df),
            "chart_hint": None,
            "warnings": [],
        }

    desc = df[numeric_cols].describe().T.reset_index().rename(columns={"index": "Column"})
    return {
        "status": "success",
        "operation": "describe",
        "answer": f"Summary statistics across **{len(numeric_cols)}** numeric column(s) and **{len(df):,}** rows.",
        "summary_text": f"Described {len(numeric_cols)} numeric columns across {len(df)} rows",
        "result_df": desc,
        "scalar_value": len(df),
        "chart_hint": {"chart_type": "Histogram", "x_col": numeric_cols[0], "y_col": None},
        "warnings": [],
    }


def _execute_groupby_or_top_n(df: pd.DataFrame, plan: dict, operation: str) -> dict:
    """Run grouped aggregation or top-N ranking using Pandas."""
    groupby_col = plan.get("groupby_column")
    target_col = plan.get("target_column")
    agg = plan.get("aggregation") or "sum"
    ascending = plan.get("sort_direction") == "asc"
    limit = plan.get("limit", 10)

    if groupby_col:
        if agg in {"count", "nunique"} and (not target_col or target_col == groupby_col):
            grouped = (
                df.dropna(subset=[groupby_col])
                .groupby(groupby_col, as_index=False)
                .size()
                .rename(columns={"size": "Record Count"})
            )
            metric_col = "Record Count"
        elif agg == "nunique":
            grouped = (
                df.dropna(subset=[groupby_col])
                .groupby(groupby_col, as_index=False)[target_col]
                .nunique()
            )
            metric_col = f"Unique {target_col}"
            grouped = grouped.rename(columns={target_col: metric_col})
        else:
            clean = df[[groupby_col, target_col]].dropna()
            if clean.empty:
                return {
                    "status": "success",
                    "operation": operation,
                    "answer": f"No non-missing pairs found for '{groupby_col}' and '{target_col}'.",
                    "summary_text": "Empty result after dropping missing values",
                    "result_df": pd.DataFrame(),
                    "scalar_value": None,
                    "chart_hint": None,
                    "warnings": ["All matching rows had missing values."],
                }
            grouped = clean.groupby(groupby_col, as_index=False)[target_col].agg(agg)
            metric_col = f"{agg.title()} of {target_col}"
            grouped = grouped.rename(columns={target_col: metric_col})

        grouped = grouped.sort_values(by=metric_col, ascending=ascending).reset_index(drop=True)
        if operation == "top_n":
            grouped = grouped.head(limit)
        else:
            grouped = grouped.head(limit)

        if grouped.empty:
            return {
                "status": "success",
                "operation": operation,
                "answer": "No matching groups were found.",
                "summary_text": "0 matching groups",
                "result_df": grouped,
                "scalar_value": None,
                "chart_hint": None,
                "warnings": [],
            }

        top_label = grouped.iloc[0][groupby_col]
        top_val = grouped.iloc[0][metric_col]
        rank_word = "lowest" if ascending else "highest"
        answer = (
            f"**{top_label}** has the {rank_word} **{metric_col}** at **{_format_num(top_val)}** "
            f"(showing {len(grouped)} {groupby_col} group(s))."
        )
        return {
            "status": "success",
            "operation": operation,
            "answer": answer,
            "summary_text": f"Top {groupby_col}: {top_label} ({_format_num(top_val)})",
            "result_df": grouped,
            "scalar_value": top_val,
            "chart_hint": {
                "chart_type": "Bar",
                "x_col": groupby_col,
                "y_col": metric_col,
                "direct_df": True,
            },
            "warnings": [],
        }

    # Row-level top_n or sort
    sort_col = plan.get("sort_column") or target_col
    sorted_df = df.dropna(subset=[sort_col]).sort_values(by=sort_col, ascending=ascending).head(limit)
    if sorted_df.empty:
        return {
            "status": "success",
            "operation": operation,
            "answer": f"No non-missing rows available to rank by '{sort_col}'.",
            "summary_text": "0 matching rows",
            "result_df": sorted_df,
            "scalar_value": None,
            "chart_hint": None,
            "warnings": [],
        }
    top_val = sorted_df.iloc[0][sort_col]
    return {
        "status": "success",
        "operation": operation,
        "answer": f"Showing top {len(sorted_df)} record(s) sorted by **{sort_col}** ({'ascending' if ascending else 'descending'}). Leading value: **{_format_num(top_val) if isinstance(top_val, (int, float)) else top_val}**.",
        "summary_text": f"Top {len(sorted_df)} rows by {sort_col}",
        "result_df": sorted_df.reset_index(drop=True),
        "scalar_value": top_val,
        "chart_hint": None,
        "warnings": [],
    }


def _execute_filter(df: pd.DataFrame, plan: dict) -> dict:
    """Return filtered rows and count summary."""
    limit = plan.get("limit", 25)
    if df.empty:
        return {
            "status": "success",
            "operation": "filter",
            "answer": "0 records match the specified filter conditions.",
            "summary_text": "0 matching records",
            "result_df": df,
            "scalar_value": 0,
            "chart_hint": None,
            "warnings": [],
        }

    preview = df.head(limit).reset_index(drop=True)
    return {
        "status": "success",
        "operation": "filter",
        "answer": f"Found **{len(df):,}** matching record(s) (showing first {len(preview)}).",
        "summary_text": f"{len(df):,} records matched filter",
        "result_df": preview,
        "scalar_value": int(len(df)),
        "chart_hint": None,
        "warnings": [],
    }


def _execute_time_series(df: pd.DataFrame, plan: dict) -> dict:
    """Aggregate a metric or record count over time buckets using Pandas."""
    date_col = plan["date_column"]
    target_col = plan.get("target_column")
    agg = plan.get("aggregation") or "sum"
    granularity = plan.get("time_granularity") or "month"

    period_freq_map = {
        "day": "D",
        "week": "W",
        "month": "M",
        "quarter": "Q",
        "year": "Y",
    }
    freq = period_freq_map[granularity]

    temp = df.copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        temp["_parsed_dt"] = pd.to_datetime(temp[date_col], errors="coerce", format="mixed")
    temp = temp.dropna(subset=["_parsed_dt"])

    if temp.empty:
        return {
            "status": "success",
            "operation": "time_series",
            "answer": f"No valid dates were found in '{date_col}'.",
            "summary_text": f"No valid dates in {date_col}",
            "result_df": pd.DataFrame(),
            "scalar_value": None,
            "chart_hint": None,
            "warnings": [],
        }

    temp["Period"] = temp["_parsed_dt"].dt.to_period(freq).astype(str)

    if agg == "count" or not target_col or target_col == date_col:
        ts = temp.groupby("Period", as_index=False).size().rename(columns={"size": "Record Count"})
        metric_col = "Record Count"
    else:
        temp = temp.dropna(subset=[target_col])
        if temp.empty:
            return {
                "status": "success",
                "operation": "time_series",
                "answer": f"No non-missing values in '{target_col}' for time-series analysis.",
                "summary_text": f"No non-missing values in {target_col}",
                "result_df": pd.DataFrame(),
                "scalar_value": None,
                "chart_hint": None,
                "warnings": [],
            }
        metric_col = f"{agg.title()} of {target_col}"
        ts = temp.groupby("Period", as_index=False)[target_col].agg(agg).rename(
            columns={target_col: metric_col}
        )

    ts = ts.sort_values("Period").reset_index(drop=True)
    peak_idx = ts[metric_col].idxmax()
    peak_period = ts.loc[peak_idx, "Period"]
    peak_val = ts.loc[peak_idx, metric_col]

    return {
        "status": "success",
        "operation": "time_series",
        "answer": (
            f"Computed **{granularity}ly {metric_col}** across **{len(ts)}** period(s). "
            f"Peak period was **{peak_period}** (**{_format_num(peak_val)}**)."
        ),
        "summary_text": f"{granularity}ly {metric_col}: peak {peak_period} ({_format_num(peak_val)})",
        "result_df": ts,
        "scalar_value": float(peak_val),
        "chart_hint": {
            "chart_type": "Line",
            "x_col": "Period",
            "y_col": metric_col,
            "direct_df": True,
        },
        "warnings": [],
    }


def _execute_correlation(df: pd.DataFrame, plan: dict) -> dict:
    """Compute Pearson correlation between two numeric columns."""
    col_a = plan["target_column"]
    col_b = plan["secondary_column"]

    pair = df[[col_a, col_b]].apply(pd.to_numeric, errors="coerce").dropna()
    if len(pair) < 2:
        return {
            "status": "success",
            "operation": "correlation",
            "answer": f"Need at least 2 valid paired records in '{col_a}' and '{col_b}' to compute correlation.",
            "summary_text": "Insufficient valid pairs for correlation",
            "result_df": pd.DataFrame(),
            "scalar_value": None,
            "chart_hint": None,
            "warnings": ["Fewer than 2 complete numeric pairs available."],
        }

    corr_val = round(float(pair[col_a].corr(pair[col_b])), 4)
    abs_r = abs(corr_val)
    if abs_r >= 0.7:
        strength = "strong"
    elif abs_r >= 0.4:
        strength = "moderate"
    elif abs_r >= 0.2:
        strength = "weak"
    else:
        strength = "very weak / negligible"

    direction = "positive" if corr_val >= 0 else "negative"
    summary_df = pd.DataFrame(
        [
            {
                "Column 1": col_a,
                "Column 2": col_b,
                "Pearson Correlation (r)": corr_val,
                "Relationship": f"{strength.title()} {direction}",
                "Valid Pairs": int(len(pair)),
            }
        ]
    )

    return {
        "status": "success",
        "operation": "correlation",
        "answer": (
            f"The Pearson correlation between **{col_a}** and **{col_b}** is **{corr_val:.4f}** "
            f"(a **{strength} {direction}** linear relationship across **{len(pair):,}** valid pairs)."
        ),
        "summary_text": f"corr({col_a}, {col_b}) = {corr_val:.4f}",
        "result_df": summary_df,
        "scalar_value": corr_val,
        "chart_hint": {
            "chart_type": "Scatter",
            "x_col": col_a,
            "y_col": col_b,
            "direct_df": False,
        },
        "warnings": [],
    }


def _execute_missing_values(df: pd.DataFrame) -> dict:
    """Analyze missing value counts and percentages per column."""
    total_rows = len(df)
    rows = []
    for col in df.columns:
        missing = int(df[col].isna().sum())
        non_null = int(total_rows - missing)
        pct = round((missing / total_rows) * 100, 2) if total_rows > 0 else 0.0
        rows.append(
            {
                "Column": str(col),
                "Missing Count": missing,
                "Missing %": pct,
                "Non-Null Count": non_null,
            }
        )

    result_df = pd.DataFrame(rows).sort_values("Missing Count", ascending=False).reset_index(drop=True)
    total_missing = int(result_df["Missing Count"].sum())
    cols_with_missing = int((result_df["Missing Count"] > 0).sum())

    chart_df = result_df[result_df["Missing Count"] > 0]
    chart_hint = (
        {"chart_type": "Bar", "x_col": "Column", "y_col": "Missing Count", "direct_df": True}
        if not chart_df.empty
        else None
    )

    return {
        "status": "success",
        "operation": "missing_values",
        "answer": (
            f"Found **{total_missing:,}** missing cell(s) across **{cols_with_missing}** of "
            f"**{len(df.columns)}** columns."
        ),
        "summary_text": f"{total_missing} missing cells across {cols_with_missing} columns",
        "result_df": result_df,
        "scalar_value": total_missing,
        "chart_hint": chart_hint,
        "warnings": [],
    }


def execute_query_plan(
    plan: dict,
    df: pd.DataFrame,
    column_types: dict[str, list[str]] | None = None,
) -> dict:
    """Validate a query plan and execute it locally using Pandas."""
    if column_types is None:
        column_types = detect_column_types(df)

    validation = validate_query_plan(plan, df, column_types=column_types)
    if not validation["is_valid"]:
        return {
            "status": "clarification" if validation["needs_clarification"] else "error",
            "operation": (plan or {}).get("operation", "unsupported") if isinstance(plan, dict) else "invalid",
            "answer": validation["message"],
            "summary_text": validation["message"][:200],
            "result_df": pd.DataFrame(),
            "scalar_value": None,
            "chart_hint": None,
            "warnings": validation["errors"],
            "validated_plan": None,
        }

    norm_plan = validation["normalized_plan"]
    working_df = _apply_plan_filters(df, norm_plan["filters"], column_types)

    if working_df.empty and norm_plan["operation"] != "filter":
        return {
            "status": "success",
            "operation": norm_plan["operation"],
            "answer": "No records matched the requested filters, so there is no data to analyze.",
            "summary_text": "0 records after filtering",
            "result_df": pd.DataFrame(),
            "scalar_value": None,
            "chart_hint": None,
            "warnings": ["Filter conditions matched 0 rows."],
            "validated_plan": norm_plan,
        }

    op = norm_plan["operation"]
    if op == "describe":
        res = _execute_describe(working_df, norm_plan, column_types)
    elif op in {"groupby_aggregate", "top_n", "sort"}:
        res = _execute_groupby_or_top_n(working_df, norm_plan, op)
    elif op == "filter":
        res = _execute_filter(working_df, norm_plan)
    elif op == "time_series":
        res = _execute_time_series(working_df, norm_plan)
    elif op == "correlation":
        res = _execute_correlation(working_df, norm_plan)
    elif op == "missing_values":
        res = _execute_missing_values(working_df)
    else:
        res = {
            "status": "error",
            "operation": op,
            "answer": f"Unsupported operation '{op}'.",
            "summary_text": f"Unsupported operation '{op}'",
            "result_df": pd.DataFrame(),
            "scalar_value": None,
            "chart_hint": None,
            "warnings": [],
        }

    res["validated_plan"] = norm_plan
    return res
