"""Tests for Stage 3: dynamic KPIs, Plotly charts, filters, and Dashboard UI."""

from datetime import date
from pathlib import Path
import pandas as pd
from streamlit.testing.v1 import AppTest

from src.analytics.chart_engine import CHART_TYPES, ROW_COUNT_OPTION, create_chart, recommend_default_charts
from src.analytics.kpi_engine import (
    apply_dashboard_filters,
    generate_dashboard_kpis,
    generate_data_summaries,
)
from src.ingestion.file_loader import load_local_file
from src.ingestion.validator import detect_column_types


ROOT_DIR = Path(__file__).resolve().parent.parent
DASHBOARD_PATH = ROOT_DIR / "pages" / "1_Dashboard.py"


def test_dashboard_logic_with_synthetic_sales_dataset():
    """KPIs, chart recommendations, all 6 chart types, and summaries work on sample_sales.csv."""
    df, _ = load_local_file(ROOT_DIR / "data" / "sample_sales.csv")
    col_types = detect_column_types(df)

    kpis = generate_dashboard_kpis(df, column_types=col_types)
    assert kpis["total_records"] == 165
    assert kpis["total_columns"] == 9
    assert kpis["numeric_column_count"] == 3
    assert kpis["missing_values"] > 0
    assert kpis["duplicate_records"] > 0

    recs = recommend_default_charts(df, column_types=col_types)
    fig1, err1 = create_chart(df, **recs["primary"], column_types=col_types)
    fig2, err2 = create_chart(df, **recs["secondary"], column_types=col_types)
    assert fig1 is not None and err1 is None
    assert fig2 is not None and err2 is None

    # Verify all 6 supported chart types work on suitable columns
    chart_cases = [
        ("Bar", "Region", "Sales"),
        ("Line", "Order Date", "Sales"),
        ("Pie", "Category", "Sales"),
        ("Scatter", "Sales", "Profit"),
        ("Histogram", "Sales", None),
        ("Box", "Region", "Sales"),
    ]
    for ctype, x_c, y_c in chart_cases:
        fig, err = create_chart(df, ctype, x_c, y_c, column_types=col_types)
        assert fig is not None, f"{ctype} failed: {err}"

    # Pie chart with negative grouped totals should return clear explanation instead of crashing
    neg_df = pd.DataFrame({"Category": ["A", "B"], "Net": [100.0, -50.0]})
    fig_neg, err_neg = create_chart(neg_df, "Pie", "Category", "Net")
    assert fig_neg is None
    assert "negative" in err_neg.lower()

    summaries = generate_data_summaries(df, column_types=col_types)
    assert len(summaries["highest_numeric_values"]) == 3
    assert len(summaries["date_distributions"]) == 1


def test_different_column_names_and_id_kpi_handling():
    """Works with completely different column names and marks numeric IDs appropriately."""
    df = pd.DataFrame(
        {
            "Employee ID": [101, 102, 103, 104],
            "Department": ["Engineering", "Marketing", "Engineering", "Finance"],
            "Salary": [120000, 85000, 130000, 95000],
            "Hire Date": ["2023-01-15", "2023-06-01", "2024-02-10", "2024-08-20"],
        }
    )
    col_types = detect_column_types(df)
    kpis = generate_dashboard_kpis(df, column_types=col_types)

    id_kpi = [item for item in kpis["numeric_kpis"] if item["column"] == "Employee ID"][0]
    salary_kpi = [item for item in kpis["numeric_kpis"] if item["column"] == "Salary"][0]
    assert id_kpi["sum_appropriate"] is False
    assert salary_kpi["sum_appropriate"] is True
    assert salary_kpi["sum"] == 430000.0
    assert kpis["date_kpis"][0]["min_date"] == "2023-01-15"


def test_categorical_only_and_single_column_datasets():
    """Datasets with only categorical columns (even 1 column) render KPIs and charts cleanly."""
    df_cat = pd.DataFrame(
        {
            "Status": ["Open", "Closed", "Open", "Pending", "Open"],
            "Priority": ["High", "Low", "High", "Medium", "Low"],
        }
    )
    col_types = detect_column_types(df_cat)
    kpis = generate_dashboard_kpis(df_cat, column_types=col_types)
    assert kpis["numeric_column_count"] == 0
    assert kpis["categorical_kpis"][0]["most_frequent"] == "Open"

    recs = recommend_default_charts(df_cat, column_types=col_types)
    fig, err = create_chart(df_cat, **recs["primary"], column_types=col_types)
    assert fig is not None and err is None

    # Unsuitable scatter on categorical columns returns clear explanation
    fig_sc, err_sc = create_chart(df_cat, "Scatter", "Status", "Priority", column_types=col_types)
    assert fig_sc is None and "numeric" in err_sc.lower()

    # Single-column dataset
    df_one = pd.DataFrame({"Tier": ["Free", "Pro", "Pro", "Enterprise"]})
    recs_one = recommend_default_charts(df_one)
    fig_one, err_one = create_chart(df_one, **recs_one["primary"])
    assert fig_one is not None and err_one is None


def test_numeric_only_dataset():
    """Datasets with only numeric columns generate KPIs, Histogram, Box, and Scatter charts."""
    df_num = pd.DataFrame(
        {
            "Score": [72.5, 88.0, 91.2, 64.0, 79.5],
            "Hours": [4.0, 7.5, 8.0, 3.0, 5.5],
        }
    )
    col_types = detect_column_types(df_num)
    kpis = generate_dashboard_kpis(df_num, column_types=col_types)
    assert kpis["numeric_column_count"] == 2
    assert kpis["categorical_column_count"] == 0

    recs = recommend_default_charts(df_num, column_types=col_types)
    fig1, err1 = create_chart(df_num, **recs["primary"], column_types=col_types)
    fig2, err2 = create_chart(df_num, **recs["secondary"], column_types=col_types)
    assert fig1 is not None and err1 is None
    assert fig2 is not None and err2 is None


def test_missing_values_and_empty_filtered_results():
    """Filters do not mutate original df and handle missing values and 0-row results cleanly."""
    df = pd.DataFrame(
        {
            "Date": ["2025-01-10", "2025-02-15", "2025-03-20", None],
            "Team": ["Alpha", "Beta", None, "Alpha"],
            "Metric": [100.0, None, 250.0, 300.0],
        }
    )
    snapshot = df.copy(deep=True)
    col_types = detect_column_types(df)

    # Full-range filters preserve missing values
    unfiltered = apply_dashboard_filters(
        df,
        categorical_filters={"Team": []},
        date_filters={"Date": (date(2025, 1, 10), date(2025, 3, 20))},
        numeric_filters={"Metric": (100.0, 300.0)},
    )
    assert len(unfiltered) == 4

    # Narrow filter matching 0 rows
    empty_filtered = apply_dashboard_filters(df, categorical_filters={"Team": ["NonExistent"]})
    assert empty_filtered.empty
    empty_kpis = generate_dashboard_kpis(empty_filtered, column_types=col_types)
    assert empty_kpis["total_records"] == 0
    fig_empty, err_empty = create_chart(empty_filtered, "Bar", "Team", ROW_COUNT_OPTION)
    assert fig_empty is None and "0 matching rows" in err_empty

    pd.testing.assert_frame_equal(df, snapshot)


def test_dashboard_streamlit_page_empty_loaded_and_empty_filter():
    """Dashboard page renders empty state, sample data state, and 0-row filter state cleanly."""
    at = AppTest.from_file(DASHBOARD_PATH, default_timeout=10).run()
    assert not at.exception

    sample_btn = [b for b in at.button if "Load Sample Sales Data" in b.label][0]
    sample_btn.click().run()

    assert not at.exception
    assert at.session_state["df"] is not None
    assert len(at.multiselect) >= 1

    # Filter Region to North and confirm Dashboard updates without errors
    region_ms = [m for m in at.multiselect if "Region" in m.label][0]
    region_ms.select("North").run()
    assert not at.exception

    # Also test filtering down to 0 rows via incompatible Category + Product or Sales slider
    cat_ms = [m for m in at.multiselect if "Category" in m.label][0]
    prod_ms = [m for m in at.multiselect if "Product" in m.label][0]
    cat_ms.select("Furniture").run()
    prod_ms.select("Wireless Mechanical Keyboard").run()
    assert not at.exception
    assert any("No records match" in w.value for w in at.warning)
