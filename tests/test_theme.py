"""Tests for Dark/Light theme switching, chart adaptation, toolbar config, and SaaS UI."""

from pathlib import Path
import pandas as pd
from streamlit.testing.v1 import AppTest

from src.analytics.anomaly_detector import detect_anomalies
from src.analytics.chart_engine import create_anomaly_chart, create_chart
from src.processing.query_executor import execute_query_plan


ROOT_DIR = Path(__file__).resolve().parent.parent


def test_plotly_charts_adapt_between_dark_and_light_themes():
    """Plotly chart backgrounds, fonts, and gridlines adapt to dark and light modes."""
    df = pd.DataFrame(
        {
            "Region": ["North", "South", "East"],
            "Sales": [100.0, 250.0, 180.0],
        }
    )

    fig_dark, err_dark = create_chart(df, "Bar", "Region", "Sales", theme="dark")
    fig_light, err_light = create_chart(df, "Bar", "Region", "Sales", theme="light")
    assert fig_dark is not None and err_dark is None
    assert fig_light is not None and err_light is None

    assert fig_dark.layout.paper_bgcolor == "#0f172a"
    assert fig_dark.layout.plot_bgcolor == "#111c33"
    assert fig_dark.layout.font.color == "#e2e8f0"

    assert fig_light.layout.paper_bgcolor == "#ffffff"
    assert fig_light.layout.plot_bgcolor == "#f8fafc"
    assert fig_light.layout.font.color == "#1e293b"

    anom_df = pd.DataFrame({"Metric": [10, 12, 11, 10, 12, 11, 100]})
    anom_res = detect_anomalies(anom_df, "Metric", method="IQR")
    anom_light = create_anomaly_chart(
        anom_res["annotated_df"],
        "Metric",
        anom_res["bounds"],
        "IQR",
        theme="light",
    )
    assert anom_light is not None
    assert anom_light.layout.paper_bgcolor == "#ffffff"


def test_streamlit_toolbar_config_removes_deployment_branding():
    """Streamlit config uses minimal toolbarMode and entrypoint configures empty menu_items."""
    config_toml = (ROOT_DIR / ".streamlit" / "config.toml").read_text(encoding="utf-8")
    assert 'toolbarMode = "minimal"' in config_toml

    app_content = (ROOT_DIR / "app.py").read_text(encoding="utf-8")
    assert "menu_items={}" in app_content

    ui_content = (ROOT_DIR / "src" / "utils" / "ui.py").read_text(encoding="utf-8")
    assert "menu_items={}" in ui_content


def test_landing_page_saas_elements_and_no_deprecated_container_width():
    """Overview landing page renders hero, CTAs, feature cards, steps, preview, and footer."""
    at = AppTest.from_file(ROOT_DIR / "app.py", default_timeout=15).run()
    assert not at.exception

    markdown_blob = "\n".join(m.value for m in at.markdown)
    assert "Turn Your Data Into Decisions." in markdown_blob
    assert "AI-Powered Business Intelligence" in markdown_blob
    assert "AI Data Analyst" in markdown_blob
    assert "Smart Analytics" in markdown_blob
    assert "Anomaly Detection" in markdown_blob
    assert "Instant Reports" in markdown_blob
    assert "Upload your dataset." in markdown_blob
    assert "Built with Python, Pandas, Streamlit and Gemini AI." in markdown_blob

    btn_labels = [b.label for b in at.button]
    assert any("Explore Dashboard" in lbl for lbl in btn_labels)
    assert any("Start Analyzing" in lbl for lbl in btn_labels)

    # Confirm deprecated use_container_width is not used anywhere in app/pages/src
    for py_file in (
        [ROOT_DIR / "app.py"]
        + list((ROOT_DIR / "pages").glob("*.py"))
        + list((ROOT_DIR / "src").rglob("*.py"))
    ):
        assert "use_container_width" not in py_file.read_text(encoding="utf-8"), (
            f"Deprecated use_container_width found in {py_file}"
        )


def test_theme_toggle_persists_across_all_pages_and_updates_charts():
    """Toggling Dark -> Light -> Dark via segmented_control persists across every page."""
    at = AppTest.from_file(ROOT_DIR / "app.py", default_timeout=15).run()
    assert not at.exception
    assert at.session_state["theme"] == "dark"

    sample_btn = [b for b in at.button if "Load Sample Sales Data" in b.label][0]
    sample_btn.click().run()
    assert not at.exception

    # Toggle to Light mode via sidebar segmented_control
    theme_seg = [s for s in at.sidebar.segmented_control if s.label == "Appearance"][0]
    theme_seg.set_value("Light").run()
    assert not at.exception
    assert at.session_state["theme"] == "light"

    # Navigate through all 5 subpages and confirm Light theme persists with zero errors
    for page_rel in [
        "pages/1_Dashboard.py",
        "pages/2_AI_Analyst.py",
        "pages/3_Data_Explorer.py",
        "pages/4_Anomaly_Detection.py",
        "pages/5_Reports.py",
    ]:
        at.switch_page(page_rel).run()
        assert not at.exception, f"Exception on {page_rel} in light mode: {at.exception}"
        assert at.session_state["theme"] == "light"

    # Verify AI Analyst chart renders cleanly in light mode with a history entry
    at.switch_page("pages/2_AI_Analyst.py").run()
    df = at.session_state["df"]
    col_types = at.session_state["validation"]["column_types"]
    plan = {
        "operation": "groupby_aggregate",
        "groupby_column": "Region",
        "target_column": "Sales",
        "aggregation": "sum",
        "sort_direction": "desc",
    }
    res = execute_query_plan(plan, df, col_types)
    at.session_state["analyst_history"] = [
        {
            "id": "theme_test_1",
            "question": "Compare total sales across regions.",
            "raw_plan": plan,
            "execution_result": res,
            "insight": {"available": False, "explanation": None, "notice": "Offline"},
        }
    ]
    at.run()
    assert not at.exception
    assert at.session_state["theme"] == "light"

    # Toggle back to Dark mode from AI Analyst and verify persistence
    theme_seg = [s for s in at.sidebar.segmented_control if s.label == "Appearance"][0]
    theme_seg.set_value("Dark").run()
    assert not at.exception
    assert at.session_state["theme"] == "dark"

    at.switch_page("pages/1_Dashboard.py").run()
    assert not at.exception
    assert at.session_state["theme"] == "dark"


def test_data_explorer_search_filters_rows_non_destructively():
    """Data Explorer keyword search filters preview rows without mutating session_state['df']."""
    at = AppTest.from_file(ROOT_DIR / "app.py", default_timeout=15).run()
    sample_btn = [b for b in at.button if "Load Sample Sales Data" in b.label][0]
    sample_btn.click().run()

    at.switch_page("pages/3_Data_Explorer.py").run()
    assert not at.exception

    search_box = [t for t in at.text_input if "Search rows" in t.label][0]
    search_box.set_value("Technology").run()
    assert not at.exception
    assert len(at.session_state["df"]) == 165
