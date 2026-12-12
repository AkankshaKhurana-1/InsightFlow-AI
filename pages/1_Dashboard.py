"""Interactive Business Intelligence Dashboard page for InsightFlow AI."""

import html
import warnings
import pandas as pd
import streamlit as st

from src.ai.insight_generator import generate_automated_insights
from src.analytics.anomaly_detector import (
    ANOMALY_DISCLAIMER,
    summarize_anomalies_across_columns,
)
from src.analytics.chart_engine import (
    CHART_TYPES,
    NONE_OPTION,
    ROW_COUNT_OPTION,
    create_chart,
    recommend_default_charts,
)
from src.analytics.kpi_engine import (
    apply_dashboard_filters,
    format_kpi_number,
    generate_dashboard_kpis,
    generate_data_summaries,
)
from src.utils.session import get_active_theme, has_dataset
from src.utils.ui import ensure_page_chrome, render_file_uploader


def _render_kpi_card(container, label: str, value: str, subtext: str) -> None:
    """Render a compact SaaS KPI card with safe HTML escaping."""
    with container:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">{html.escape(label)}</div>
                <div class="kpi-value">{html.escape(value)}</div>
                <div class="kpi-subtext">{html.escape(subtext)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_filter_panel(
    df: pd.DataFrame,
    column_types: dict[str, list[str]],
) -> pd.DataFrame:
    """Render dynamic date, categorical, and numeric filters and return a filtered copy."""
    date_cols = [c for c in column_types["date"] if c in df.columns][:2]
    categorical_cols = [
        c
        for c in column_types["categorical"]
        if c in df.columns and 2 <= df[c].dropna().nunique() <= 50
    ][:4]
    numeric_cols = [c for c in column_types["numeric"] if c in df.columns][:3]

    date_filters: dict[str, tuple] = {}
    categorical_filters: dict[str, list[str]] = {}
    numeric_filters: dict[str, tuple[float, float]] = {}

    if not date_cols and not categorical_cols and not numeric_cols:
        return df.copy()

    with st.expander("Filters", expanded=True, icon=":material/filter_alt:"):
        if date_cols:
            d_cols = st.columns(len(date_cols))
            for idx, col in enumerate(date_cols):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    parsed = pd.to_datetime(df[col], errors="coerce", format="mixed").dropna()
                if not parsed.empty:
                    min_dt = parsed.min().date()
                    max_dt = parsed.max().date()
                    if min_dt < max_dt:
                        selected_range = d_cols[idx].date_input(
                            f"Date range ({col})",
                            value=(min_dt, max_dt),
                            min_value=min_dt,
                            max_value=max_dt,
                            key=f"dash_date_{col}",
                        )
                        if isinstance(selected_range, tuple) and len(selected_range) == 2:
                            date_filters[col] = selected_range

        if categorical_cols:
            c_cols = st.columns(min(len(categorical_cols), 4))
            for idx, col in enumerate(categorical_cols):
                options = sorted(df[col].dropna().astype(str).unique().tolist())
                selected = c_cols[idx % len(c_cols)].multiselect(
                    f"Filter {col}",
                    options=options,
                    default=[],
                    placeholder="All values",
                    key=f"dash_cat_{col}",
                )
                if selected:
                    categorical_filters[col] = selected

        if numeric_cols:
            n_cols = st.columns(len(numeric_cols))
            for idx, col in enumerate(numeric_cols):
                series = pd.to_numeric(df[col], errors="coerce").dropna()
                if not series.empty:
                    low = float(series.min())
                    high = float(series.max())
                    if low < high:
                        chosen_bounds = n_cols[idx].slider(
                            f"Range ({col})",
                            min_value=low,
                            max_value=high,
                            value=(low, high),
                            key=f"dash_num_{col}",
                        )
                        numeric_filters[col] = chosen_bounds

    return apply_dashboard_filters(
        df,
        categorical_filters=categorical_filters,
        date_filters=date_filters,
        numeric_filters=numeric_filters,
    )


def _render_kpi_section(kpis: dict) -> None:
    """Render the four primary KPI cards and column-level metric tables."""
    cols = st.columns(4)
    _render_kpi_card(
        cols[0],
        "Total Records",
        f"{kpis['total_records']:,}",
        f"{kpis['duplicate_records']:,} duplicate rows",
    )
    _render_kpi_card(
        cols[1],
        "Total Columns",
        f"{kpis['total_columns']:,}",
        f"{kpis['categorical_column_count']:,} categorical · {kpis['date_column_count']:,} date",
    )
    _render_kpi_card(
        cols[2],
        "Missing Values",
        f"{kpis['missing_values']:,}",
        "Empty cells in view",
    )
    _render_kpi_card(
        cols[3],
        "Numeric Columns",
        f"{kpis['numeric_column_count']:,}",
        "Measurable metrics",
    )

    if kpis["numeric_kpis"]:
        with st.container(border=True):
            st.markdown("**Numeric Column Metrics**")
            rows = []
            for item in kpis["numeric_kpis"]:
                rows.append(
                    {
                        "Column": item["column"],
                        "Valid Values": f"{item['count']:,}",
                        "Sum": format_kpi_number(item["sum"]) if item["sum_appropriate"] else "— (ID)",
                        "Average": format_kpi_number(item["average"]),
                        "Minimum": format_kpi_number(item["min"]),
                        "Maximum": format_kpi_number(item["max"]),
                    }
                )
            st.dataframe(
                pd.DataFrame(rows),
                width="stretch",
                hide_index=True,
                alt="Numeric column sums, averages, minimums, and maximums",
            )

    if kpis["categorical_kpis"] or kpis["date_kpis"]:
        col_cat_kpi, col_date_kpi = st.columns(2)
        with col_cat_kpi:
            if kpis["categorical_kpis"]:
                with st.container(border=True):
                    st.markdown("**Top Categorical Values**")
                    cat_rows = [
                        {
                            "Column": item["column"],
                            "Unique": item["unique_count"],
                            "Most Frequent": item["most_frequent"],
                            "Share": f"{item['top_count']:,} ({item['top_share_pct']}%)",
                        }
                        for item in kpis["categorical_kpis"]
                    ]
                    st.dataframe(
                        pd.DataFrame(cat_rows),
                        width="stretch",
                        hide_index=True,
                        alt="Most frequent value per categorical column",
                    )

        with col_date_kpi:
            if kpis["date_kpis"]:
                with st.container(border=True):
                    st.markdown("**Date Coverage**")
                    date_rows = [
                        {
                            "Column": item["column"],
                            "Valid Dates": f"{item['valid_count']:,}",
                            "Earliest": item["min_date"],
                            "Latest": item["max_date"],
                            "Span (Days)": f"{item['span_days']:,}",
                        }
                        for item in kpis["date_kpis"]
                    ]
                    st.dataframe(
                        pd.DataFrame(date_rows),
                        width="stretch",
                        hide_index=True,
                        alt="Earliest and latest date ranges",
                    )


def _render_chart_panel(
    title: str,
    df: pd.DataFrame,
    column_types: dict[str, list[str]],
    default_cfg: dict,
    key_prefix: str,
) -> None:
    """Render a bordered chart card with interactive axis/type controls."""
    with st.container(border=True):
        st.markdown(f"**{title}**")
        all_columns = list(df.columns)
        x_options = [NONE_OPTION] + all_columns
        y_options = [ROW_COUNT_OPTION, NONE_OPTION] + all_columns

        default_type = default_cfg.get("chart_type", "Bar")
        default_x = default_cfg.get("x_col") or NONE_OPTION
        default_y = default_cfg.get("y_col") or ROW_COUNT_OPTION

        if default_x not in x_options:
            default_x = all_columns[0] if all_columns else NONE_OPTION
        if default_y not in y_options:
            default_y = ROW_COUNT_OPTION

        c1, c2, c3, c4 = st.columns([1.15, 1.35, 1.35, 0.95])
        chart_type = c1.selectbox(
            "Chart type",
            options=CHART_TYPES,
            index=CHART_TYPES.index(default_type) if default_type in CHART_TYPES else 0,
            key=f"{key_prefix}_type",
        )
        x_col = c2.selectbox(
            "X-axis",
            options=x_options,
            index=x_options.index(default_x),
            key=f"{key_prefix}_x",
        )
        y_col = c3.selectbox(
            "Y-axis",
            options=y_options,
            index=y_options.index(default_y),
            key=f"{key_prefix}_y",
        )
        agg = c4.selectbox(
            "Aggregate",
            options=["sum", "mean"],
            index=0,
            key=f"{key_prefix}_agg",
        )

        active_theme = get_active_theme()
        fig, explanation = create_chart(
            df=df,
            chart_type=chart_type,
            x_col=x_col,
            y_col=y_col,
            column_types=column_types,
            aggregation=agg,
            theme=active_theme,
        )
        if fig is not None:
            fig.update_layout(height=360)
            st.plotly_chart(
                fig,
                width="stretch",
                theme=None,
                key=f"{key_prefix}_plotly_chart_{active_theme}",
                alt=f"{chart_type} visualization for {x_col} and {y_col}",
            )
        else:
            st.info(
                explanation or "Select compatible columns to display this chart.",
                icon=":material/info:",
            )


def _render_data_summaries(summaries: dict) -> None:
    """Render factual Pandas summaries calculated from the filtered dataset."""
    st.subheader("Calculated Data Summaries", anchor=False)
    tabs = st.tabs(
        [
            "Highest Numerical Values",
            "Most Frequent Categories",
            "Numeric Distributions",
            "Date Distributions",
        ]
    )

    with tabs[0]:
        if summaries["highest_numeric_values"]:
            st.dataframe(
                pd.DataFrame(summaries["highest_numeric_values"]),
                width="stretch",
                hide_index=True,
                alt="Highest numerical values across columns",
            )
        else:
            st.info("No numeric columns are available to compute maximum values.")

    with tabs[1]:
        if summaries["frequent_categories"]:
            st.dataframe(
                pd.DataFrame(summaries["frequent_categories"]),
                width="stretch",
                hide_index=True,
                alt="Most frequent categorical values",
            )
        else:
            st.info("No categorical columns are available in this dataset.")

    with tabs[2]:
        if summaries["numeric_distributions"]:
            st.dataframe(
                pd.DataFrame(summaries["numeric_distributions"]),
                width="stretch",
                hide_index=True,
                alt="Quartile and spread statistics for numeric columns",
            )
        else:
            st.info("No numeric columns are available to compute distributions.")

    with tabs[3]:
        if summaries["date_distributions"]:
            st.dataframe(
                pd.DataFrame(summaries["date_distributions"]),
                width="stretch",
                hide_index=True,
                alt="Date coverage and busiest months",
            )
        else:
            st.info("No date columns were detected in this dataset.")


def _render_anomaly_overview(
    filtered_df: pd.DataFrame,
    column_types: dict[str, list[str]],
) -> list[dict]:
    """Render an IQR anomaly summary across numeric columns of the filtered dataset."""
    with st.container(border=True):
        st.subheader("Statistical Anomaly Overview", anchor=False)
        st.caption(ANOMALY_DISCLAIMER)

        numeric_cols = [c for c in column_types.get("numeric", []) if c in filtered_df.columns]
        if not numeric_cols:
            st.info("No numeric columns detected for anomaly scanning.")
            return []

        anomaly_summaries = summarize_anomalies_across_columns(
            filtered_df,
            numeric_cols=numeric_cols,
            method="IQR",
            iqr_multiplier=1.5,
        )
        if anomaly_summaries:
            st.dataframe(
                pd.DataFrame(anomaly_summaries),
                width="stretch",
                hide_index=True,
                alt="IQR statistical outlier summary across numeric columns",
            )
            st.caption("Use Anomaly Detection in the sidebar to tune sensitivity and export flagged rows.")
        else:
            st.info("No numeric values available to scan for anomalies.")
        return anomaly_summaries


def _render_automated_insights_section(
    filtered_df: pd.DataFrame,
    column_types: dict[str, list[str]],
    anomaly_summaries: list[dict],
) -> None:
    """Render the Automated AI Insights section grounded in Pandas statistics."""
    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            with st.container(gap=None):
                st.subheader("Automated AI Insights", anchor=False)
                st.caption(
                    "Metrics are computed locally by Pandas first; Gemini summarizes verified statistics only."
                )
            generate_clicked = st.button(
                "Generate Insights",
                type="primary",
                icon=":material/auto_awesome:",
                key="dash_generate_insights_btn",
            )

        index_hash = int(pd.util.hash_pandas_object(filtered_df.index).sum()) if not filtered_df.empty else 0
        current_sig = f"{st.session_state.get('file_signature')}:{len(filtered_df)}:{index_hash}"
        cached_sig = st.session_state.get("automated_insights_signature")
        cached_result = st.session_state.get("automated_insights")

        if generate_clicked:
            with st.spinner("Calculating Pandas summaries and generating AI insights..."):
                result = generate_automated_insights(
                    df=filtered_df,
                    column_types=column_types,
                    anomaly_summaries=anomaly_summaries,
                )
            st.session_state["automated_insights"] = result
            st.session_state["automated_insights_signature"] = current_sig
            cached_result = result
            cached_sig = current_sig

        if cached_result is None or cached_sig != current_sig:
            st.info(
                "Click Generate Insights to synthesize executive findings from the current filtered view.",
                icon=":material/info:",
            )
            return

        if cached_result.get("available") and cached_result.get("insights"):
            ins = cached_result["insights"]
            st.markdown(
                f"""
                <div class="insight-card">
                    <h3>Executive Summary</h3>
                    <p>{html.escape(ins.get("executive_summary", ""))}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Key Findings**")
                for item in ins.get("key_findings", []):
                    st.markdown(f"- {item}")

                st.markdown("**Positive Trends**")
                for item in ins.get("positive_trends", []):
                    st.markdown(f"- {item}")

            with c2:
                st.markdown("**Areas of Concern**")
                for item in ins.get("areas_of_concern", []):
                    st.markdown(f"- {item}")

                st.markdown("**Suggested Actions**")
                for item in ins.get("suggested_actions", []):
                    st.markdown(f"- {item}")

            if ins.get("data_limitations"):
                st.markdown("**Data Limitations**")
                for item in ins.get("data_limitations", []):
                    st.markdown(f"- {item}")
        else:
            st.warning(
                cached_result.get("notice")
                or "AI insights could not be generated. Showing verified Pandas statistics below.",
                icon=":material/warning:",
            )
            calc = cached_result.get("calculated_stats") or {}
            if calc.get("category_performance"):
                st.markdown("**Calculated Category Performance (Pandas)**")
                st.dataframe(
                    pd.DataFrame(calc["category_performance"]),
                    width="stretch",
                    hide_index=True,
                    alt="Category performance calculated locally by Pandas",
                )
            if calc.get("monthly_trends"):
                st.markdown("**Calculated Monthly Trends (Pandas)**")
                st.dataframe(
                    pd.DataFrame(calc["monthly_trends"]),
                    width="stretch",
                    hide_index=True,
                    alt="Monthly trends calculated locally by Pandas",
                )


def main() -> None:
    """Render the interactive BI Dashboard page."""
    ensure_page_chrome("Dashboard | InsightFlow AI", ":material/dashboard:")

    st.markdown('<span class="status-pill">Analytics Dashboard</span>', unsafe_allow_html=True)

    with st.container(horizontal=True, vertical_alignment="center"):
        with st.container(gap=None):
            st.title("Business Intelligence Dashboard", anchor=False)
            if has_dataset():
                filename = st.session_state["filename"]
                loaded_at = st.session_state.get("dataset_loaded_at") or "Session active"
                sample_tag = " · Synthetic sample" if st.session_state.get("is_sample_data") else ""
                st.caption(f"Dataset: **{filename}**{sample_tag} · Last updated: {loaded_at}")
            else:
                st.caption("Upload a dataset to generate dynamic KPIs, interactive charts, and insights.")

        with st.popover("Upload / Change Dataset", icon=":material/upload_file:"):
            render_file_uploader(key_prefix="dashboard_header", compact=True)

    if not has_dataset():
        with st.container(border=True):
            st.info(
                "No dataset is currently loaded. Upload a CSV or Excel file below or load the synthetic sample dataset.",
                icon=":material/info:",
            )
            render_file_uploader(key_prefix="dashboard")
        return

    df = st.session_state["df"]
    column_types = st.session_state["validation"]["column_types"]

    if df.empty or len(df.columns) == 0:
        st.warning(
            "The active dataset contains 0 rows. Upload a populated file to view the dashboard.",
            icon=":material/warning:",
        )
        return

    filtered_df = _render_filter_panel(df, column_types)
    st.caption(f"Showing **{len(filtered_df):,}** of **{len(df):,}** records")

    kpis = generate_dashboard_kpis(filtered_df, column_types=column_types)
    _render_kpi_section(kpis)

    if filtered_df.empty:
        st.warning(
            "No records match the current filter criteria. Adjust or clear filters above to display charts and summaries.",
            icon=":material/warning:",
        )
        return

    st.subheader("Interactive Visualizations", anchor=False)
    recommendations = recommend_default_charts(filtered_df, column_types=column_types)

    col_main, col_secondary = st.columns(2)
    with col_main:
        _render_chart_panel(
            title="Primary Visualization",
            df=filtered_df,
            column_types=column_types,
            default_cfg=recommendations["primary"],
            key_prefix="dash_primary",
        )
    with col_secondary:
        _render_chart_panel(
            title="Secondary Visualization",
            df=filtered_df,
            column_types=column_types,
            default_cfg=recommendations["secondary"],
            key_prefix="dash_secondary",
        )

    summaries = generate_data_summaries(filtered_df, column_types=column_types)
    _render_data_summaries(summaries)

    anomaly_summaries = _render_anomaly_overview(filtered_df, column_types)
    _render_automated_insights_section(filtered_df, column_types, anomaly_summaries)


if __name__ == "__main__":
    main()
