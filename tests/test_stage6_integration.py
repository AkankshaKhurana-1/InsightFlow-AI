"""Stage 6 integration tests: full workflow, SQLite resilience, PDF export, and Reports UI."""

from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace
import pandas as pd
from streamlit.testing.v1 import AppTest

from src.ai.insight_generator import generate_automated_insights, generate_business_insight
from src.ai.query_planner import plan_query
from src.analytics.anomaly_detector import detect_anomalies, summarize_anomalies_across_columns
from src.analytics.chart_engine import create_chart, recommend_default_charts
from src.analytics.kpi_engine import apply_dashboard_filters, generate_dashboard_kpis
from src.database.history_repository import (
    clear_query_history,
    get_recent_queries_safe,
    save_query_record,
)
from src.ingestion.file_loader import load_file_from_bytes, load_local_file
from src.ingestion.profiler import profile_dataset
from src.ingestion.validator import validate_dataframe
from src.processing.query_executor import execute_query_plan
from src.utils.export import dataframe_to_csv_bytes, generate_pdf_report


ROOT_DIR = Path(__file__).resolve().parent.parent
REPORTS_PAGE_PATH = ROOT_DIR / "pages" / "5_Reports.py"


class _FakeModels:
    def __init__(self, responses: list[str]):
        self._responses = list(responses)

    def generate_content(self, model, contents, config):
        text = self._responses.pop(0) if self._responses else "{}"
        return SimpleNamespace(text=text)


class _FakeGenAIClient:
    def __init__(self, responses: list[str]):
        self.models = _FakeModels(responses)


def test_full_end_to_end_workflow_csv_to_pdf(tmp_path):
    """Test upload -> profile -> dashboard -> AI analyst -> insights -> anomalies -> DB -> CSV/PDF."""
    # 1. Load CSV sample dataset
    df, meta = load_local_file(ROOT_DIR / "data" / "sample_sales.csv")
    assert meta["extension"] == "csv"

    # 2. Validate & profile
    validation = validate_dataframe(df)
    profile = profile_dataset(df, column_types=validation["column_types"])
    assert validation["is_valid"] is True
    assert profile["total_rows"] == 165

    # 3. Dashboard filters, KPIs, and charts
    filtered = apply_dashboard_filters(df, categorical_filters={"Region": ["North", "East"]})
    assert not filtered.empty
    kpis = generate_dashboard_kpis(filtered, column_types=validation["column_types"])
    recs = recommend_default_charts(filtered, column_types=validation["column_types"])
    fig, err = create_chart(filtered, **recs["primary"], column_types=validation["column_types"])
    assert fig is not None and err is None

    # 4. AI Analyst (mocked Gemini planner + local Pandas execution + insight)
    plan_json = json.dumps(
        {
            "operation": "groupby_aggregate",
            "groupby_column": "Region",
            "target_column": "Sales",
            "aggregation": "sum",
            "filters": [],
            "sort_direction": "desc",
            "limit": 10,
            "needs_clarification": False,
        }
    )
    planner_client = _FakeGenAIClient([plan_json, "North and East regions show strong total sales."])
    plan = plan_query("Compare total sales by region", df, client=planner_client)
    exec_res = execute_query_plan(plan, df, column_types=validation["column_types"])
    assert exec_res["status"] == "success"
    ai_note = generate_business_insight("Compare total sales by region", exec_res, client=planner_client)
    assert ai_note["available"] is True

    # 5. Automated insights
    insights_payload = json.dumps(
        {
            "executive_summary": "Verified summary from Pandas metrics.",
            "key_findings": ["Sales vary across regions & categories (<script>safe</script>)."],
            "positive_trends": ["Strong volume in Technology."],
            "areas_of_concern": ["Missing cells and outliers present."],
            "suggested_actions": ["Review outlier orders."],
            "data_limitations": ["Synthetic sample dataset with 8 missing cells."],
        }
    )
    insights_res = generate_automated_insights(
        filtered,
        column_types=validation["column_types"],
        client=_FakeGenAIClient([insights_payload]),
    )
    assert insights_res["available"] is True

    # 6. Anomaly detection
    anom_res = detect_anomalies(df, column="Sales", method="IQR", iqr_multiplier=1.5)
    assert anom_res["anomaly_count"] >= 1
    anom_summaries = summarize_anomalies_across_columns(df)

    # 7. Save SQLite query history
    test_db = tmp_path / "integration.db"
    ok, db_err = save_query_record(
        question="Compare total sales by region",
        operation=exec_res["operation"],
        status=exec_res["status"],
        result_summary=exec_res["summary_text"],
        dataset_name="sample_sales.csv",
        db_path=test_db,
    )
    assert ok is True and db_err is None
    history, read_err = get_recent_queries_safe(limit=10, db_path=test_db)
    assert read_err is None and len(history) == 1

    # 8. CSV and PDF exports
    csv_bytes = dataframe_to_csv_bytes(exec_res["result_df"])
    assert b"Region" in csv_bytes

    pdf_bytes = generate_pdf_report(
        dataset_name="sample_sales.csv",
        kpis=kpis,
        profile=profile,
        insights_result=insights_res,
        anomaly_summaries=anom_summaries,
        query_history=history,
    )
    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 1500


def test_pdf_export_without_ai_or_numeric_columns_and_excel_roundtrip():
    """PDF export works without AI insights or numeric columns, and Excel files work end-to-end."""
    df_text = pd.DataFrame({"Team & Dept": ["R&D", "Sales <West>", "R&D"], "Tier": ["A", "B", "A"]})
    excel_buf = BytesIO()
    df_text.to_excel(excel_buf, index=False, engine="openpyxl")

    loaded_df, _ = load_file_from_bytes("teams.xlsx", excel_buf.getvalue())
    validation = validate_dataframe(loaded_df)
    profile = profile_dataset(loaded_df, column_types=validation["column_types"])
    kpis = generate_dashboard_kpis(loaded_df, column_types=validation["column_types"])

    pdf_bytes = generate_pdf_report(
        dataset_name="teams.xlsx",
        kpis=kpis,
        profile=profile,
        insights_result=None,
        anomaly_summaries=[],
        query_history=[],
    )
    assert pdf_bytes.startswith(b"%PDF")


def test_database_error_handling_on_invalid_path(tmp_path):
    """SQLite repository handles invalid database paths gracefully without raising."""
    # Point db_path to an existing directory so sqlite3.connect fails
    bad_db_path = tmp_path / "dir_as_db"
    bad_db_path.mkdir()

    ok, err = save_query_record(
        question="Test",
        operation="describe",
        status="success",
        result_summary="ok",
        db_path=bad_db_path,
    )
    assert ok is False and err is not None

    rows, read_err = get_recent_queries_safe(db_path=bad_db_path)
    assert rows == [] and read_err is not None

    ok_clear, clear_err = clear_query_history(db_path=bad_db_path)
    assert ok_clear is False and clear_err is not None


def test_security_no_eval_exec_and_env_gitignored():
    """Confirm eval()/exec() are absent in source code and .env is in .gitignore."""
    gitignore_text = (ROOT_DIR / ".gitignore").read_text(encoding="utf-8")
    assert ".env" in gitignore_text

    code_files = (
        [ROOT_DIR / "app.py", ROOT_DIR / "config.py"]
        + list((ROOT_DIR / "pages").glob("*.py"))
        + list((ROOT_DIR / "src").rglob("*.py"))
    )
    for file_path in code_files:
        text = file_path.read_text(encoding="utf-8")
        assert "eval(" not in text, f"eval() found in {file_path}"
        assert "exec(" not in text, f"exec() found in {file_path}"


def test_reports_page_renders_and_generates_pdf():
    """Reports page renders empty state, sample dataset summaries, and generates PDF cleanly."""
    at = AppTest.from_file(REPORTS_PAGE_PATH, default_timeout=15).run()
    assert not at.exception

    sample_btn = [b for b in at.button if "Load Sample Sales Data" in b.label][0]
    sample_btn.click().run()
    assert not at.exception

    pdf_btn = [b for b in at.button if "Generate PDF Executive Report" in b.label][0]
    pdf_btn.click().run()
    assert not at.exception
    assert at.session_state["generated_pdf_bytes"] is not None
    assert at.session_state["generated_pdf_bytes"].startswith(b"%PDF")


def test_invalid_api_key_error_does_not_leak_secret(monkeypatch):
    """Invalid API key errors return a friendly message and never expose the key."""
    from google.genai import errors as genai_errors
    from src.ai.gemini_client import GeminiClientError, generate_structured_json
    from src.ai.query_planner import QueryPlanSchema

    secret_key = "fake-secret-key-xyz-999"
    monkeypatch.setenv("GEMINI_API_KEY", secret_key)

    class _AuthFailModels:
        def generate_content(self, model, contents, config):
            raise genai_errors.APIError(401, {"error": {"message": "API key not valid"}})

    fake_client = SimpleNamespace(models=_AuthFailModels())
    try:
        generate_structured_json("hello", QueryPlanSchema, client=fake_client)
        assert False, "Expected GeminiClientError"
    except GeminiClientError as exc:
        msg = str(exc)
        assert "authentication failed" in msg.lower()
        assert secret_key not in msg


def test_invalid_model_error_and_default_model_config():
    """Default model is gemini-3.5-flash-lite and invalid model errors are clear."""
    import config
    from google.genai import errors as genai_errors
    from src.ai.gemini_client import GeminiClientError, generate_text_response

    assert config.DEFAULT_GEMINI_MODEL == "gemini-3.5-flash-lite"

    class _ModelNotFound:
        def generate_content(self, model, contents, config):
            raise genai_errors.APIError(404, {"error": {"message": "Model not found"}})

    fake_client = SimpleNamespace(models=_ModelNotFound())
    try:
        generate_text_response("hello", client=fake_client, model="bad-model-xyz")
        assert False, "Expected GeminiClientError"
    except GeminiClientError as exc:
        assert "bad-model-xyz" in str(exc)
        assert "gemini_model" in str(exc).lower()


def test_cross_page_navigation_preserves_dataset_across_all_pages():
    """Uploading/loading once on app.py keeps the dataset available across all 5 subpages."""
    at = AppTest.from_file(ROOT_DIR / "app.py", default_timeout=15).run()
    assert not at.exception

    sample_btn = [b for b in at.button if "Load Sample Sales Data" in b.label][0]
    sample_btn.click().run()
    assert at.session_state["filename"] == "sample_sales.csv"

    for page_rel in [
        "pages/1_Dashboard.py",
        "pages/2_AI_Analyst.py",
        "pages/3_Data_Explorer.py",
        "pages/4_Anomaly_Detection.py",
        "pages/5_Reports.py",
    ]:
        at.switch_page(page_rel).run()
        assert not at.exception, f"Exception on {page_rel}: {at.exception}"
        assert at.session_state["df"] is not None
        assert at.session_state["filename"] == "sample_sales.csv"
