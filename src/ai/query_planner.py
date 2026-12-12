"""Uses Google Gemini to convert natural-language questions into JSON query plans."""

import re
from typing import Literal, Optional
import pandas as pd
from pydantic import BaseModel, Field

from src.ai.gemini_client import generate_structured_json
from src.ingestion.validator import detect_column_types


SENSITIVE_NAME_PATTERN = re.compile(
    r"(email|phone|mobile|ssn|passport|address|password|secret|token|card)",
    re.IGNORECASE,
)


class FilterConditionSchema(BaseModel):
    """Structured filter condition inside an AI query plan."""

    column: str = Field(description="Exact column name from the dataset schema.")
    operator: Literal["==", "!=", ">", ">=", "<", "<=", "contains", "in"]
    value: str = Field(
        description="Comparison value as a string (for 'in', use comma-separated values)."
    )


class QueryPlanSchema(BaseModel):
    """Structured JSON query plan returned by Gemini."""

    operation: Literal[
        "describe",
        "groupby_aggregate",
        "filter",
        "sort",
        "top_n",
        "time_series",
        "correlation",
        "missing_values",
        "unsupported",
    ]
    target_column: Optional[str] = Field(
        default=None,
        description="Primary column to aggregate, inspect, or correlate.",
    )
    secondary_column: Optional[str] = Field(
        default=None,
        description="Second numeric column used only for correlation.",
    )
    groupby_column: Optional[str] = Field(
        default=None,
        description="Categorical column used to group rows.",
    )
    date_column: Optional[str] = Field(
        default=None,
        description="Date column used for time_series analysis.",
    )
    time_granularity: Optional[Literal["day", "week", "month", "quarter", "year"]] = Field(
        default="month",
        description="Time bucket size for time_series.",
    )
    aggregation: Optional[
        Literal["sum", "mean", "median", "min", "max", "count", "nunique"]
    ] = Field(
        default="sum",
        description="Aggregation function to apply.",
    )
    filters: list[FilterConditionSchema] = Field(
        default_factory=list,
        description="Optional row filters applied before aggregation or sorting.",
    )
    sort_column: Optional[str] = Field(
        default=None,
        description="Column used for sorting results.",
    )
    sort_direction: Literal["desc", "asc"] = Field(
        default="desc",
        description="Sort direction: desc (highest first) or asc (lowest first).",
    )
    limit: int = Field(
        default=10,
        description="Maximum number of rows to return (e.g. 5 for top five).",
    )
    needs_clarification: bool = Field(
        default=False,
        description="True when the question is ambiguous, unsupported, or references missing columns.",
    )
    clarification_message: Optional[str] = Field(
        default=None,
        description="Polite question or explanation for the user when needs_clarification is True.",
    )
    reasoning: Optional[str] = Field(
        default=None,
        description="Short plain-English summary of how the question was interpreted.",
    )


def build_dataset_context(
    df: pd.DataFrame,
    column_types: dict[str, list[str]] | None = None,
) -> dict:
    """Create a compact, privacy-safe schema summary without sending the full dataset."""
    if column_types is None:
        column_types = detect_column_types(df)

    columns_info: list[dict] = []
    for col in df.columns:
        col_name = str(col)
        series = df[col]

        if col_name in column_types["numeric"]:
            detected_type = "numeric"
        elif col_name in column_types["date"]:
            detected_type = "date"
        else:
            detected_type = "categorical"

        non_null = series.dropna()
        unique_count = int(non_null.nunique())

        # Only include safe, non-sensitive summary examples
        sample_values: list[str] = []
        if not SENSITIVE_NAME_PATTERN.search(col_name) and not non_null.empty:
            if detected_type == "numeric":
                sample_values = [
                    f"min={non_null.min()}",
                    f"max={non_null.max()}",
                ]
            elif detected_type == "date":
                sample_values = [str(val) for val in non_null.astype(str).head(2).tolist()]
            elif unique_count <= 30:
                sample_values = [
                    str(val) for val in non_null.astype(str).value_counts().head(3).index.tolist()
                ]

        columns_info.append(
            {
                "name": col_name,
                "detected_type": detected_type,
                "pandas_dtype": str(series.dtype),
                "non_null_count": int(non_null.shape[0]),
                "unique_count": unique_count,
                "safe_examples": sample_values,
            }
        )

    return {
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "column_types": column_types,
        "columns": columns_info,
    }


def _format_context_prompt(context: dict) -> str:
    """Format compact schema context into readable text for Gemini."""
    lines = [
        f"Dataset size: {context['row_count']} rows, {context['column_count']} columns.",
        f"Numeric columns: {context['column_types']['numeric']}",
        f"Categorical columns: {context['column_types']['categorical']}",
        f"Date columns: {context['column_types']['date']}",
        "Columns:",
    ]
    for col in context["columns"]:
        examples = f" | examples: {col['safe_examples']}" if col["safe_examples"] else ""
        lines.append(
            f"- {col['name']} ({col['detected_type']}, dtype={col['pandas_dtype']}, "
            f"unique={col['unique_count']}{examples})"
        )
    return "\n".join(lines)


SYSTEM_INSTRUCTION = """
You are a senior business intelligence query planner.
Convert the user's question into a single structured JSON query plan using ONLY the columns listed in the schema.
Rules:
1. Never invent column names. Never write Python code or SQL.
2. Only use one of the allowed operations:
   - describe: general statistics or counts of the dataset or a single column
   - groupby_aggregate: group by one categorical column and aggregate a metric (e.g. compare average profit across regions)
   - filter: filter rows matching specific criteria
   - sort: sort rows by a column
   - top_n: top or bottom N items (grouped by a column or individual rows)
   - time_series: aggregate a metric or record count over time using a date column
   - correlation: Pearson correlation between two numeric columns (target_column and secondary_column)
   - missing_values: count and percentage of missing values per column
3. If the user asks about a concept or column that does not exist in the schema (for example, salary in a sales dataset),
   or if the request is ambiguous or outside these analytics operations (e.g. predictions, modifying data, external knowledge),
   set needs_clarification=true, operation="unsupported", and write a helpful clarification_message listing relevant available columns.
4. For top/highest/lowest questions grouped by a category (e.g. "Which product generated the highest total sales?" or "Top 5 products by quantity"),
   use operation="top_n" with groupby_column, target_column, aggregation, sort_direction, and an appropriate limit (e.g., 5 or 10).
""".strip()


def plan_query(
    question: str,
    df: pd.DataFrame,
    column_types: dict[str, list[str]] | None = None,
    client=None,
) -> dict:
    """Ask Gemini to translate a natural-language question into a JSON query plan."""
    clean_question = (question or "").strip()
    if not clean_question:
        return {
            "operation": "unsupported",
            "needs_clarification": True,
            "clarification_message": "Please enter a question about your dataset.",
        }

    context = build_dataset_context(df, column_types=column_types)
    prompt = (
        f"DATASET SCHEMA:\n{_format_context_prompt(context)}\n\n"
        f"USER QUESTION:\n{clean_question}"
    )

    return generate_structured_json(
        prompt=prompt,
        response_schema=QueryPlanSchema,
        system_instruction=SYSTEM_INSTRUCTION,
        client=client,
    )
