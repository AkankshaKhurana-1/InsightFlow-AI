"""Tests for Stage 4: Gemini planner, validator, Pandas executor, insights, and SQLite history."""

import json
from pathlib import Path
from types import SimpleNamespace
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.ai.gemini_client import GeminiClientError
from src.ai.insight_generator import generate_business_insight
from src.ai.query_planner import build_dataset_context, plan_query
from src.ai.query_validator import validate_query_plan
from src.database.history_repository import (
    clear_query_history,
    get_recent_queries,
    save_query_record,
)
from src.ingestion.file_loader import load_local_file
from src.ingestion.validator import detect_column_types
from src.processing.query_executor import execute_query_plan


ROOT_DIR = Path(__file__).resolve().parent.parent
ANALYST_PAGE_PATH = ROOT_DIR / "pages" / "2_AI_Analyst.py"


class _FakeModels:
    """Minimal mock for google.genai client.models."""

    def __init__(self, response_text: str | None = None, exc: Exception | None = None):
        self._response_text = response_text
        self._exc = exc

    def generate_content(self, model, contents, config):
        if self._exc is not None:
            raise self._exc
        return SimpleNamespace(text=self._response_text)


class _FakeGenAIClient:
    """Minimal mock Gemini client for offline testing."""

    def __init__(self, response_text: str | None = None, exc: Exception | None = None):
        self.models = _FakeModels(response_text=response_text, exc=exc)


def test_executor_on_all_required_sales_questions():
    """Execute predefined query plans for all required test questions on sample_sales.csv."""
    df, _ = load_local_file(ROOT_DIR / "data" / "sample_sales.csv")
    snapshot = df.copy(deep=True)
    col_types = detect_column_types(df)

    # 1. Which product generated the highest total sales?
    res1 = execute_query_plan(
        {
            "operation": "top_n",
            "groupby_column": "Product",
            "target_column": "Sales",
            "aggregation": "sum",
            "sort_direction": "desc",
            "limit": 1,
        },
        df,
        col_types,
    )
    assert res1["status"] == "success"
    assert len(res1["result_df"]) == 1

    # 2. Compare average profit across regions.
    res2 = execute_query_plan(
        {
            "operation": "groupby_aggregate",
            "groupby_column": "Region",
            "target_column": "Profit",
            "aggregation": "mean",
            "sort_direction": "desc",
        },
        df,
        col_types,
    )
    assert res2["status"] == "success"
    assert len(res2["result_df"]) == 4

    # 3. Show monthly sales trends.
    res3 = execute_query_plan(
        {
            "operation": "time_series",
            "date_column": "Order Date",
            "target_column": "Sales",
            "aggregation": "sum",
            "time_granularity": "month",
        },
        df,
        col_types,
    )
    assert res3["status"] == "success"
    assert "Period" in res3["result_df"].columns
    assert len(res3["result_df"]) >= 10

    # 4. Find the top five products by quantity sold.
    res4 = execute_query_plan(
        {
            "operation": "top_n",
            "groupby_column": "Product",
            "target_column": "Quantity",
            "aggregation": "sum",
            "sort_direction": "desc",
            "limit": 5,
        },
        df,
        col_types,
    )
    assert res4["status"] == "success"
    assert len(res4["result_df"]) == 5

    # 5. Which category has the highest average sales?
    res5 = execute_query_plan(
        {
            "operation": "top_n",
            "groupby_column": "Category",
            "target_column": "Sales",
            "aggregation": "mean",
            "sort_direction": "desc",
            "limit": 1,
        },
        df,
        col_types,
    )
    assert res5["status"] == "success"
    assert len(res5["result_df"]) == 1

    # 6. Calculate the correlation between sales and profit.
    res6 = execute_query_plan(
        {
            "operation": "correlation",
            "target_column": "Sales",
            "secondary_column": "Profit",
        },
        df,
        col_types,
    )
    assert res6["status"] == "success"
    assert -1.0 <= res6["scalar_value"] <= 1.0

    # 7. Show missing values in each column.
    res7 = execute_query_plan({"operation": "missing_values"}, df, col_types)
    assert res7["status"] == "success"
    assert res7["scalar_value"] == 8

    # 8. Average salary of employees -> missing column / clarification
    res8 = execute_query_plan(
        {
            "operation": "describe",
            "target_column": "Salary",
            "aggregation": "mean",
        },
        df,
        col_types,
    )
    assert res8["status"] == "clarification"
    assert "Salary" in res8["answer"]

    # 9. Unsupported operation -> rejected safely
    res9 = execute_query_plan({"operation": "exec_python"}, df, col_types)
    assert res9["status"] == "clarification"

    # Original DataFrame must remain untouched
    pd.testing.assert_frame_equal(df, snapshot)


def test_query_validator_security_and_type_checks():
    """Validator blocks missing columns, bad types, bad operators, and oversized limits."""
    df = pd.DataFrame(
        {
            "Region": ["North", "South", "East"],
            "Sales": [100.0, 200.0, 150.0],
        }
    )

    # Disallow mean on categorical column
    v_bad_type = validate_query_plan(
        {"operation": "groupby_aggregate", "groupby_column": "Region", "target_column": "Region", "aggregation": "mean"},
        df,
    )
    assert v_bad_type["is_valid"] is False

    # Disallow huge limit
    v_bad_limit = validate_query_plan({"operation": "describe", "limit": 5000}, df)
    assert v_bad_limit["is_valid"] is False

    # Case-insensitive column resolution works safely
    v_ok = validate_query_plan(
        {"operation": "describe", "target_column": "sales", "aggregation": "mean"},
        df,
    )
    assert v_ok["is_valid"] is True
    assert v_ok["normalized_plan"]["target_column"] == "Sales"


def test_filter_and_sort_execution_on_different_columns():
    """Filter, sort, and describe work on datasets with completely different column names."""
    hr_df = pd.DataFrame(
        {
            "Department": ["Engineering", "Marketing", "Engineering", "Finance"],
            "Salary": [130000, 82000, 115000, 95000],
            "Hire Date": ["2022-05-01", "2023-08-15", "2024-01-10", "2021-11-20"],
        }
    )

    res_filter = execute_query_plan(
        {
            "operation": "filter",
            "filters": [{"column": "Department", "operator": "==", "value": "Engineering"}],
        },
        hr_df,
    )
    assert res_filter["status"] == "success"
    assert res_filter["scalar_value"] == 2

    res_sort = execute_query_plan(
        {"operation": "sort", "sort_column": "Salary", "sort_direction": "desc", "limit": 2},
        hr_df,
    )
    assert res_sort["status"] == "success"
    assert res_sort["result_df"].iloc[0]["Salary"] == 130000


def test_dataset_context_omits_sensitive_examples_and_full_rows():
    """Dataset context sends compact schema only and hides sensitive column samples."""
    df = pd.DataFrame(
        {
            "Email": ["a@example.com", "b@example.com"],
            "Region": ["North", "South"],
            "Sales": [100.0, 250.0],
        }
    )
    ctx = build_dataset_context(df)
    assert ctx["row_count"] == 2
    email_col = [c for c in ctx["columns"] if c["name"] == "Email"][0]
    assert email_col["safe_examples"] == []


def test_mocked_planner_and_insight_generator_and_error_handling(monkeypatch):
    """Planner and insight generator parse mocked responses and handle failures safely."""
    df, _ = load_local_file(ROOT_DIR / "data" / "sample_sales.csv")
    fake_plan = {
        "operation": "groupby_aggregate",
        "groupby_column": "Region",
        "target_column": "Profit",
        "aggregation": "mean",
        "filters": [],
        "sort_direction": "desc",
        "limit": 10,
        "needs_clarification": False,
    }
    mock_client = _FakeGenAIClient(response_text=json.dumps(fake_plan))
    planned = plan_query("Compare average profit across regions.", df, client=mock_client)
    assert planned["operation"] == "groupby_aggregate"
    assert planned["groupby_column"] == "Region"

    executed = execute_query_plan(planned, df)
    assert executed["status"] == "success"

    insight_client = _FakeGenAIClient(response_text="Average profit is highest in the leading region.")
    insight = generate_business_insight("Compare average profit across regions.", executed, client=insight_client)
    assert insight["available"] is True
    assert "Average profit" in insight["explanation"]

    # Malformed JSON from Gemini raises GeminiClientError
    bad_json_client = _FakeGenAIClient(response_text="{not-valid-json")
    with pytest.raises(GeminiClientError):
        plan_query("Show sales", df, client=bad_json_client)

    # Network error raises GeminiClientError and insight_generator falls back gracefully
    net_err_client = _FakeGenAIClient(exc=ConnectionError("offline"))
    fallback = generate_business_insight("Compare average profit across regions.", executed, client=net_err_client)
    assert fallback["available"] is False
    assert "unavailable" in fallback["notice"].lower()


def test_sqlite_query_history_repository(tmp_path):
    """Query history stores and retrieves records in SQLite without datasets or API keys."""
    test_db = tmp_path / "test_history.db"
    save_query_record(
        question="Compare average profit across regions.",
        operation="groupby_aggregate",
        status="success",
        result_summary="Top Region: East",
        dataset_name="sample_sales.csv",
        db_path=test_db,
    )
    rows = get_recent_queries(limit=10, db_path=test_db)
    assert len(rows) == 1
    assert rows[0]["question"] == "Compare average profit across regions."
    assert rows[0]["operation"] == "groupby_aggregate"

    clear_query_history(db_path=test_db)
    assert get_recent_queries(limit=10, db_path=test_db) == []


def test_ai_analyst_page_renders_cleanly_with_and_without_dataset():
    """AI Analyst Streamlit page renders cleanly in empty and dataset-loaded states."""
    at = AppTest.from_file(ANALYST_PAGE_PATH, default_timeout=10).run()
    assert not at.exception

    sample_btn = [b for b in at.button if "Load Sample Sales Data" in b.label][0]
    sample_btn.click().run()
    assert not at.exception
    assert at.session_state["df"] is not None


def test_ai_analyst_multiple_history_entries_with_charts_no_duplicate_id():
    """Multiple AI Analyst history entries with charts render without StreamlitDuplicateElementId."""
    at = AppTest.from_file(ANALYST_PAGE_PATH, default_timeout=10).run()
    sample_btn = [b for b in at.button if "Load Sample Sales Data" in b.label][0]
    sample_btn.click().run()

    df = at.session_state["df"]
    col_types = at.session_state["validation"]["column_types"]

    plan1 = {
        "operation": "groupby_aggregate",
        "groupby_column": "Region",
        "target_column": "Profit",
        "aggregation": "mean",
        "sort_direction": "desc",
    }
    plan2 = {
        "operation": "time_series",
        "date_column": "Order Date",
        "target_column": "Sales",
        "aggregation": "sum",
        "time_granularity": "month",
    }
    plan3 = {
        "operation": "groupby_aggregate",
        "groupby_column": "Region",
        "target_column": "Profit",
        "aggregation": "mean",
        "sort_direction": "desc",
    }

    res1 = execute_query_plan(plan1, df, col_types)
    res2 = execute_query_plan(plan2, df, col_types)
    res3 = execute_query_plan(plan3, df, col_types)

    at.session_state["analyst_history"] = [
        {
            "id": "item_3_dup",
            "question": "Compare average profit across regions.",
            "raw_plan": plan3,
            "execution_result": res3,
            "insight": {"available": False, "explanation": None, "notice": "Offline"},
        },
        {
            "id": "item_2_ts",
            "question": "Show monthly sales trends.",
            "raw_plan": plan2,
            "execution_result": res2,
            "insight": {"available": False, "explanation": None, "notice": "Offline"},
        },
        {
            "id": "item_1_reg",
            "question": "Compare average profit across regions.",
            "raw_plan": plan1,
            "execution_result": res1,
            "insight": {"available": False, "explanation": None, "notice": "Offline"},
        },
    ]

    at.run()
    assert not at.exception
