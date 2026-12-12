"""Tests for Stage 5: anomaly detection (IQR & Z-score), automated insights, and UI."""

import json
from pathlib import Path
from types import SimpleNamespace
import pandas as pd
from streamlit.testing.v1 import AppTest

from src.ai.insight_generator import (
    generate_automated_insights,
    prepare_dataset_insights_context,
)
from src.analytics.anomaly_detector import (
    ANOMALY_DISCLAIMER,
    detect_anomalies,
    summarize_anomalies_across_columns,
)
from src.analytics.chart_engine import create_anomaly_chart
from src.ingestion.file_loader import load_local_file


ROOT_DIR = Path(__file__).resolve().parent.parent
ANOMALY_PAGE_PATH = ROOT_DIR / "pages" / "4_Anomaly_Detection.py"
DASHBOARD_PAGE_PATH = ROOT_DIR / "pages" / "1_Dashboard.py"


class _FakeModels:
    def __init__(self, response_text: str | None = None, exc: Exception | None = None):
        self._response_text = response_text
        self._exc = exc

    def generate_content(self, model, contents, config):
        if self._exc is not None:
            raise self._exc
        return SimpleNamespace(text=self._response_text)


class _FakeGenAIClient:
    def __init__(self, response_text: str | None = None, exc: Exception | None = None):
        self.models = _FakeModels(response_text=response_text, exc=exc)


def test_anomaly_detection_normal_and_extreme_values_iqr_and_zscore():
    """Verify exact IQR bounds, Z-score thresholds, and original DataFrame immutability."""
    normal_df = pd.DataFrame({"Value": [10, 12, 11, 13, 12, 10, 11, 12]})
    res_norm = detect_anomalies(normal_df, column="Value", method="IQR", iqr_multiplier=1.5)
    assert res_norm["status"] == "success"
    assert res_norm["anomaly_count"] == 0

    extreme_df = pd.DataFrame(
        {
            "ID": [f"R{i}" for i in range(12)],
            "Amount": [100, 105, 98, 102, 101, 99, 103, 97, 104, 100, 102, 5000],
        }
    )
    snapshot = extreme_df.copy(deep=True)

    # IQR detection
    res_iqr = detect_anomalies(extreme_df, column="Amount", method="IQR", iqr_multiplier=1.5)
    assert res_iqr["status"] == "success"
    assert res_iqr["anomaly_count"] == 1
    assert res_iqr["flagged_df"].iloc[0]["Amount"] == 5000
    assert "Upper Bound" in res_iqr["flagged_df"].iloc[0]["Anomaly Reason"]
    assert res_iqr["bounds"]["iqr"] == res_iqr["bounds"]["q3"] - res_iqr["bounds"]["q1"]

    # Z-score detection (with threshold 3.0)
    res_z = detect_anomalies(extreme_df, column="Amount", method="Z-score", z_threshold=3.0)
    assert res_z["status"] == "success"
    assert res_z["anomaly_count"] == 1
    assert "Z-Score" in res_z["flagged_df"].columns

    # Chart generation works
    fig = create_anomaly_chart(res_iqr["annotated_df"], "Amount", res_iqr["bounds"], "IQR")
    assert fig is not None

    # Original DataFrame must remain untouched
    pd.testing.assert_frame_equal(extreme_df, snapshot)


def test_anomaly_detection_edge_cases():
    """Test constant column, missing values, no numeric columns, and small dataset."""
    # Constant column
    const_df = pd.DataFrame({"Price": [50.0, 50.0, 50.0, 50.0, 50.0]})
    res_const_iqr = detect_anomalies(const_df, "Price", method="IQR")
    res_const_z = detect_anomalies(const_df, "Price", method="Z-score")
    assert res_const_iqr["anomaly_count"] == 0
    assert res_const_z["anomaly_count"] == 0

    # Column with missing values
    missing_df = pd.DataFrame({"Sales": [10, 12, 11, None, 13, None, 10, 200]})
    res_missing = detect_anomalies(missing_df, "Sales", method="IQR", iqr_multiplier=1.5)
    assert res_missing["total_analyzed"] == 6
    assert res_missing["missing_excluded"] == 2
    assert res_missing["anomaly_count"] == 1

    # Non-numeric column / dataset with no numeric columns
    text_df = pd.DataFrame({"Region": ["North", "South", "East"]})
    res_non_num = detect_anomalies(text_df, "Region", method="IQR")
    assert res_non_num["status"] == "error"

    # Small dataset (< 4 records)
    small_df = pd.DataFrame({"Score": [10.0, 12.0, 11.0]})
    res_small = detect_anomalies(small_df, "Score", method="IQR")
    assert res_small["status"] == "success"
    assert any("Small sample size" in w for w in res_small["warnings"])


def test_anomaly_summary_on_synthetic_sales_dataset():
    """Summarize IQR anomalies across numeric columns of sample_sales.csv."""
    df, _ = load_local_file(ROOT_DIR / "data" / "sample_sales.csv")
    summaries = summarize_anomalies_across_columns(df)
    assert len(summaries) == 3
    sales_row = [r for r in summaries if r["Column"] == "Sales"][0]
    assert sales_row["Anomalies"] >= 1


def test_automated_insights_with_sales_and_other_datasets():
    """Automated insights compute accurate Pandas stats and parse Gemini JSON cleanly."""
    sales_df, _ = load_local_file(ROOT_DIR / "data" / "sample_sales.csv")
    fake_insights_payload = {
        "executive_summary": "Dataset contains 165 records across 9 columns with 8 missing cells.",
        "key_findings": ["Sales averages vary across categories and regions."],
        "positive_trends": ["Leading product category generates strong total sales."],
        "areas_of_concern": ["8 missing cells and 4 duplicate rows require review."],
        "suggested_actions": ["Review flagged outliers in Sales and Profit."],
        "data_limitations": ["Dataset includes 8 missing values and 4 duplicate records."],
    }
    mock_client = _FakeGenAIClient(response_text=json.dumps(fake_insights_payload))
    res = generate_automated_insights(sales_df, client=mock_client)

    assert res["available"] is True
    assert res["insights"]["executive_summary"].startswith("Dataset contains")
    assert res["calculated_stats"]["overview_kpis"]["total_records"] == 165
    assert len(res["calculated_stats"]["monthly_trends"]) >= 1

    # Dataset with different column names and NO date columns + missing values
    hr_df = pd.DataFrame(
        {
            "Department": ["Eng", "Eng", "HR", "Sales", None],
            "Budget": [100000, 120000, 50000, 80000, 75000],
            "Headcount": [10, 12, 4, 8, None],
        }
    )
    ctx = prepare_dataset_insights_context(hr_df)
    assert ctx["overview_kpis"]["total_records"] == 5
    assert ctx["overview_kpis"]["missing_values"] == 2
    assert ctx["monthly_trends"] == []
    assert len(ctx["category_performance"]) == 1
    assert ctx["category_performance"][0]["highest_category"] == "Eng"


def test_automated_insights_fallback_when_gemini_unavailable(monkeypatch):
    """When Gemini is unavailable, calculated Pandas statistics are still returned."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    df, _ = load_local_file(ROOT_DIR / "data" / "sample_sales.csv")
    res = generate_automated_insights(df, client=None)
    assert res["available"] is False
    assert res["insights"] is None
    assert res["calculated_stats"]["overview_kpis"]["total_records"] == 165
    assert "could not be generated" in res["notice"].lower() or "not configured" in res["notice"].lower()

    # Network error fallback
    err_client = _FakeGenAIClient(exc=ConnectionError("offline"))
    res_err = generate_automated_insights(df, client=err_client)
    assert res_err["available"] is False
    assert res_err["calculated_stats"]["overview_kpis"]["total_records"] == 165


def test_anomaly_and_dashboard_pages_render_and_run_cleanly(monkeypatch):
    """Anomaly Detection and Dashboard pages execute Stage 5 flows without exceptions."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    # Anomaly Detection page
    at_anom = AppTest.from_file(ANOMALY_PAGE_PATH, default_timeout=10).run()
    assert not at_anom.exception
    assert any(ANOMALY_DISCLAIMER in info.value for info in at_anom.info)

    sample_btn = [b for b in at_anom.button if "Load Sample Sales Data" in b.label][0]
    sample_btn.click().run()
    assert not at_anom.exception

    run_btn = [b for b in at_anom.button if "Run Detection" in b.label][0]
    run_btn.click().run()
    assert not at_anom.exception
    assert at_anom.session_state["last_anomaly_result"]["anomaly_count"] >= 1

    # Switch to Z-score and run detection
    method_sel = [s for s in at_anom.selectbox if "detection method" in s.label.lower()][0]
    method_sel.select("Z-score").run()
    run_btn = [b for b in at_anom.button if "Run Detection" in b.label][0]
    run_btn.click().run()
    assert not at_anom.exception
    assert at_anom.session_state["last_anomaly_result"]["method"] == "Z-score"

    # Dashboard page integration (Anomaly Overview + Generate Insights fallback)
    at_dash = AppTest.from_file(DASHBOARD_PAGE_PATH, default_timeout=10).run()
    sample_dash_btn = [b for b in at_dash.button if "Load Sample Sales Data" in b.label][0]
    sample_dash_btn.click().run()
    assert not at_dash.exception

    gen_btn = [b for b in at_dash.button if "Generate Insights" in b.label][0]
    gen_btn.click().run()
    assert not at_dash.exception
    assert at_dash.session_state["automated_insights"] is not None
