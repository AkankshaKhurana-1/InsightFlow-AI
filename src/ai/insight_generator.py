"""Generates plain-language business explanations and automated insights from Pandas stats."""

import json
import warnings
import pandas as pd
from pydantic import BaseModel, Field

from src.ai.gemini_client import (
    GeminiClientError,
    generate_structured_json,
    generate_text_response,
    is_gemini_configured,
)
from src.ai.query_planner import build_dataset_context
from src.analytics.anomaly_detector import summarize_anomalies_across_columns
from src.analytics.kpi_engine import generate_dashboard_kpis, generate_data_summaries
from src.ingestion.validator import detect_column_types


INSIGHT_SYSTEM_INSTRUCTION = """
You are a senior business intelligence analyst explaining verified Pandas calculation results.
Strict rules:
1. Only cite numbers that appear in the provided Pandas results. Never invent, estimate, or alter numbers.
2. Explain the findings in clear, simple business language (2-4 concise sentences or short bullet points).
3. Mention relevant caveats or limitations when applicable (for example: missing values excluded, correlation does not imply causation, or limited number of records).
""".strip()


AUTOMATED_INSIGHTS_SYSTEM_INSTRUCTION = """
You are a senior business intelligence advisor summarizing verified statistical calculations for an executive dashboard.
Strict rules:
1. Use ONLY the calculated numbers provided in the JSON context. NEVER fabricate, guess, or alter any statistics.
2. Never claim causation from correlation or trends alone.
3. Clearly separate factual observations (executive_summary, key_findings, positive_trends, areas_of_concern) from recommendations (suggested_actions).
4. Remember that statistical anomalies are unusual observations, not automatically errors or fraud.
5. Mention real data caveats in data_limitations (missing values, duplicates, small sample size, or missing date columns).
""".strip()


class AutomatedInsightsSchema(BaseModel):
    """Structured automated executive insights returned by Gemini."""

    executive_summary: str = Field(
        description="Concise 2-3 sentence executive summary citing only verified numbers."
    )
    key_findings: list[str] = Field(
        description="3-5 factual observations backed strictly by the calculated statistics."
    )
    positive_trends: list[str] = Field(
        description="Upward trends, strong performers, or healthy metrics observed in the stats."
    )
    areas_of_concern: list[str] = Field(
        description="Low performers, high missingness, duplicates, negative values, or outlier concentrations."
    )
    suggested_actions: list[str] = Field(
        description="Practical next steps or investigations clearly framed as recommendations, not facts."
    )
    data_limitations: list[str] = Field(
        description="Caveats such as missing values, duplicates, small counts, or absent date/numeric fields."
    )


def _serialize_result_for_ai(execution_result: dict) -> str:
    """Create a compact JSON summary of calculated Pandas results without raw dataset dumps."""
    result_df = execution_result.get("result_df")
    preview_rows = []
    total_result_rows = 0
    if isinstance(result_df, pd.DataFrame) and not result_df.empty:
        total_result_rows = int(len(result_df))
        preview_rows = result_df.head(15).to_dict(orient="records")

    payload = {
        "operation": execution_result.get("operation"),
        "pandas_answer": execution_result.get("answer"),
        "scalar_value": execution_result.get("scalar_value"),
        "total_result_rows": total_result_rows,
        "result_table_preview": preview_rows,
        "warnings": execution_result.get("warnings", []),
    }
    return json.dumps(payload, default=str, indent=2)


def generate_business_insight(
    question: str,
    execution_result: dict,
    client=None,
) -> dict:
    """Ask Gemini to explain verified Pandas results, with safe fallback if unavailable."""
    if not execution_result or execution_result.get("status") != "success":
        return {
            "available": False,
            "explanation": None,
            "notice": None,
        }

    if client is None and not is_gemini_configured():
        return {
            "available": False,
            "explanation": None,
            "notice": (
                "Gemini API key is not configured. Showing verified Pandas results without AI commentary."
            ),
        }

    result_summary_json = _serialize_result_for_ai(execution_result)
    prompt = (
        f"ORIGINAL USER QUESTION:\n{question}\n\n"
        f"VERIFIED PANDAS CALCULATION RESULTS:\n{result_summary_json}\n\n"
        "Provide a clear business explanation of these exact numbers, key takeaways, and any limitations."
    )

    try:
        explanation = generate_text_response(
            prompt=prompt,
            system_instruction=INSIGHT_SYSTEM_INSTRUCTION,
            client=client,
        )
        return {
            "available": True,
            "explanation": explanation,
            "notice": None,
        }
    except GeminiClientError as exc:
        return {
            "available": False,
            "explanation": None,
            "notice": f"AI explanation unavailable ({exc}). Showing verified Pandas results above.",
        }


def _build_category_performance(
    df: pd.DataFrame,
    column_types: dict[str, list[str]],
    kpis: dict,
) -> list[dict]:
    """Compute highest and lowest performing categories for non-ID numeric metrics."""
    metric_cols = [
        item["column"]
        for item in kpis.get("numeric_kpis", [])
        if item.get("sum_appropriate", True) and item.get("count", 0) > 0
    ]
    cat_cols = [
        c
        for c in column_types.get("categorical", [])
        if c in df.columns and 2 <= df[c].dropna().nunique() <= 25
    ]

    highlights: list[dict] = []
    if not metric_cols or not cat_cols:
        return highlights

    primary_metric = metric_cols[0]
    for cat_col in cat_cols[:3]:
        clean = df[[cat_col, primary_metric]].dropna()
        if clean.empty:
            continue
        grouped = clean.groupby(cat_col)[primary_metric].agg(["sum", "mean", "count"]).sort_values(
            "sum", ascending=False
        )
        if grouped.empty:
            continue
        top_name = str(grouped.index[0])
        bottom_name = str(grouped.index[-1])
        highlights.append(
            {
                "category_column": cat_col,
                "metric": primary_metric,
                "highest_category": top_name,
                "highest_total": round(float(grouped.iloc[0]["sum"]), 2),
                "highest_average": round(float(grouped.iloc[0]["mean"]), 2),
                "lowest_category": bottom_name,
                "lowest_total": round(float(grouped.iloc[-1]["sum"]), 2),
                "lowest_average": round(float(grouped.iloc[-1]["mean"]), 2),
            }
        )
    return highlights


def _build_monthly_time_series_summary(
    df: pd.DataFrame,
    column_types: dict[str, list[str]],
    kpis: dict,
) -> list[dict]:
    """Summarize monthly totals/counts when date columns exist."""
    date_cols = [c for c in column_types.get("date", []) if c in df.columns]
    if not date_cols or df.empty:
        return []

    metric_cols = [
        item["column"]
        for item in kpis.get("numeric_kpis", [])
        if item.get("sum_appropriate", True) and item.get("count", 0) > 0
    ]
    date_col = date_cols[0]

    temp = df.copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        temp["_dt"] = pd.to_datetime(temp[date_col], errors="coerce", format="mixed")
    temp = temp.dropna(subset=["_dt"])
    if temp.empty:
        return []

    temp["Month"] = temp["_dt"].dt.to_period("M").astype(str)
    if metric_cols:
        metric = metric_cols[0]
        monthly = (
            temp.dropna(subset=[metric])
            .groupby("Month", as_index=False)[metric]
            .sum()
            .sort_values("Month")
        )
        return [
            {
                "date_column": date_col,
                "metric": metric,
                "month": row["Month"],
                "total": round(float(row[metric]), 2),
            }
            for _, row in monthly.tail(12).iterrows()
        ]

    monthly_counts = temp.groupby("Month").size().reset_index(name="count").sort_values("Month")
    return [
        {
            "date_column": date_col,
            "metric": "Record Count",
            "month": row["Month"],
            "total": int(row["count"]),
        }
        for _, row in monthly_counts.tail(12).iterrows()
    ]


def prepare_dataset_insights_context(
    df: pd.DataFrame,
    column_types: dict[str, list[str]] | None = None,
    anomaly_summaries: list[dict] | None = None,
) -> dict:
    """Calculate all statistical summaries locally using Pandas before calling Gemini."""
    if column_types is None:
        column_types = detect_column_types(df)

    schema_context = build_dataset_context(df, column_types=column_types)
    kpis = generate_dashboard_kpis(df, column_types=column_types)
    summaries = generate_data_summaries(df, column_types=column_types)
    category_performance = _build_category_performance(df, column_types, kpis)
    monthly_trends = _build_monthly_time_series_summary(df, column_types, kpis)

    if anomaly_summaries is None:
        anomaly_summaries = summarize_anomalies_across_columns(
            df,
            numeric_cols=column_types.get("numeric", []),
            method="IQR",
        )

    return {
        "schema": schema_context,
        "overview_kpis": {
            "total_records": kpis["total_records"],
            "total_columns": kpis["total_columns"],
            "numeric_column_count": kpis["numeric_column_count"],
            "missing_values": kpis["missing_values"],
            "duplicate_records": kpis["duplicate_records"],
        },
        "numeric_kpis": kpis["numeric_kpis"],
        "categorical_kpis": kpis["categorical_kpis"],
        "date_kpis": kpis["date_kpis"],
        "category_performance": category_performance,
        "monthly_trends": monthly_trends,
        "numeric_distributions": summaries["numeric_distributions"],
        "anomaly_summaries": anomaly_summaries,
    }


def generate_automated_insights(
    df: pd.DataFrame,
    column_types: dict[str, list[str]] | None = None,
    anomaly_summaries: list[dict] | None = None,
    client=None,
) -> dict:
    """Compute Pandas summaries first, then ask Gemini to synthesize executive insights."""
    if df is None or df.empty or len(df.columns) == 0:
        return {
            "available": False,
            "insights": None,
            "calculated_stats": {},
            "notice": "Cannot generate insights on an empty dataset.",
        }

    calculated_stats = prepare_dataset_insights_context(
        df=df,
        column_types=column_types,
        anomaly_summaries=anomaly_summaries,
    )

    if client is None and not is_gemini_configured():
        return {
            "available": False,
            "insights": None,
            "calculated_stats": calculated_stats,
            "notice": (
                "Gemini API key is not configured. Showing verified Pandas statistics below; "
                "AI-written executive insights could not be generated."
            ),
        }

    prompt = (
        "VERIFIED PANDAS DATASET STATISTICS AND SUMMARIES (JSON):\n"
        f"{json.dumps(calculated_stats, default=str, indent=2)}\n\n"
        "Generate executive_summary, key_findings, positive_trends, areas_of_concern, "
        "suggested_actions, and data_limitations strictly grounded in these calculated figures."
    )

    try:
        insights_json = generate_structured_json(
            prompt=prompt,
            response_schema=AutomatedInsightsSchema,
            system_instruction=AUTOMATED_INSIGHTS_SYSTEM_INSTRUCTION,
            client=client,
        )
        return {
            "available": True,
            "insights": insights_json,
            "calculated_stats": calculated_stats,
            "notice": None,
        }
    except GeminiClientError as exc:
        return {
            "available": False,
            "insights": None,
            "calculated_stats": calculated_stats,
            "notice": (
                f"AI insights could not be generated ({exc}). "
                "Showing verified Pandas statistics instead."
            ),
        }
