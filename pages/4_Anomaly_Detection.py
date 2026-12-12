"""Anomaly Detection workspace using IQR and Z-score statistical methods."""

import html
import pandas as pd
import streamlit as st

from src.analytics.anomaly_detector import (
    ANOMALY_DISCLAIMER,
    ANOMALY_METHODS,
    detect_anomalies,
)
from src.analytics.chart_engine import create_anomaly_chart
from src.utils.export import dataframe_to_csv_bytes
from src.utils.session import get_active_theme, has_dataset
from src.utils.ui import ensure_page_chrome, render_file_uploader


def _render_anomaly_kpis(result: dict) -> None:
    """Display 4 compact KPI cards for anomaly detection results."""
    c1, c2, c3, c4 = st.columns(4)
    cards = [
        (c1, "Records Analyzed", f"{result['total_analyzed']:,}", f"Column: {result['column']}"),
        (c2, "Anomalies Detected", f"{result['anomaly_count']:,}", f"Rule: {result['threshold_label']}"),
        (c3, "Anomaly Percentage", f"{result['anomaly_percentage']:.2f}%", "Share of analyzed rows"),
        (c4, "Missing Excluded", f"{result['missing_excluded']:,}", "Skipped empty values"),
    ]
    for container, label, val, sub in cards:
        with container:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">{html.escape(label)}</div>
                    <div class="kpi-value">{html.escape(val)}</div>
                    <div class="kpi-subtext">{html.escape(sub)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def _render_bounds_summary(result: dict) -> None:
    """Display exact statistical thresholds used to flag anomalies."""
    bounds = result.get("bounds") or {}
    if not bounds:
        return

    if result["method"] == "IQR":
        rows = [
            {
                "Q1 (25th %)": f"{bounds.get('q1', 0):,.4f}",
                "Q3 (75th %)": f"{bounds.get('q3', 0):,.4f}",
                "IQR (Q3 - Q1)": f"{bounds.get('iqr', 0):,.4f}",
                "Lower Bound": f"{bounds.get('lower', 0):,.4f}",
                "Upper Bound": f"{bounds.get('upper', 0):,.4f}",
            }
        ]
    else:
        rows = [
            {
                "Mean": f"{bounds.get('mean', 0):,.4f}",
                "Std Dev": f"{bounds.get('std', 0):,.4f}",
                "Z-Threshold": f"|Z| > {bounds.get('z_threshold', 3.0)}",
                "Lower Cutoff": f"{bounds.get('lower', 0):,.4f}",
                "Upper Cutoff": f"{bounds.get('upper', 0):,.4f}",
            }
        ]

    with st.container(border=True):
        st.markdown("**Calculated Statistical Boundaries**")
        st.dataframe(
            pd.DataFrame(rows),
            width="stretch",
            hide_index=True,
            alt="Statistical boundaries used for outlier detection",
        )


def main() -> None:
    """Render the Anomaly Detection page."""
    ensure_page_chrome("Anomaly Detection | InsightFlow AI", ":material/troubleshoot:")

    st.markdown('<span class="status-pill">Statistical Outliers</span>', unsafe_allow_html=True)
    st.title("Anomaly Detection", anchor=False)
    st.info(ANOMALY_DISCLAIMER, icon=":material/info:")

    with st.expander("How IQR and Z-score anomaly detection work", icon=":material/help:"):
        c_iqr, c_z = st.columns(2)
        with c_iqr:
            st.markdown(
                "**Interquartile Range (IQR)**\n\n"
                "- Splits sorted values at Q1 (25th percentile) and Q3 (75th percentile).\n"
                "- Computes `IQR = Q3 - Q1` (the middle 50% spread).\n"
                "- Flags points below `Q1 - multiplier × IQR` or above `Q3 + multiplier × IQR` (default multiplier `1.5`)."
            )
        with c_z:
            st.markdown(
                "**Z-score Method**\n\n"
                "- Measures how many standard deviations a value lies from the mean: `Z = (value - mean) / std`.\n"
                "- Flags observations where `|Z| > threshold` (default `3.0`).\n"
                "- Works best when values are roughly bell-shaped."
            )

    if not has_dataset():
        with st.container(border=True):
            st.warning("No dataset is currently loaded.", icon=":material/warning:")
            st.caption("Upload a CSV or Excel file below (or load the synthetic sample dataset) to detect outliers.")
            render_file_uploader(key_prefix="anomaly")
        return

    df = st.session_state["df"]
    filename = st.session_state["filename"]
    column_types = st.session_state["validation"]["column_types"]
    numeric_cols = [c for c in column_types["numeric"] if c in df.columns]

    st.caption(f"Active dataset: **{filename}** ({len(df):,} rows)")

    if not numeric_cols:
        st.warning(
            "No numeric columns were detected in this dataset. Anomaly detection requires at least one numeric column.",
            icon=":material/warning:",
        )
        return

    with st.container(border=True):
        st.markdown("**Detection Configuration**")
        col_col, col_method, col_sens, col_btn = st.columns(
            [1.4, 1.2, 1.4, 1.0],
            vertical_alignment="bottom",
        )

        selected_col = col_col.selectbox(
            "Numeric column",
            options=numeric_cols,
            key="anom_col_select",
        )
        selected_method = col_method.selectbox(
            "Detection method",
            options=ANOMALY_METHODS,
            key="anom_method_select",
        )

        if selected_method == "IQR":
            iqr_mult = col_sens.slider(
                "IQR multiplier",
                min_value=0.5,
                max_value=4.0,
                value=1.5,
                step=0.25,
                key="anom_iqr_slider",
                help="Standard fence is 1.5. Lower values flag more points; higher values flag only extreme outliers.",
            )
            z_thresh = 3.0
        else:
            z_thresh = col_sens.slider(
                "Z-score threshold (|Z| >)",
                min_value=1.5,
                max_value=5.0,
                value=3.0,
                step=0.25,
                key="anom_z_slider",
                help="Default is 3.0 standard deviations from the mean.",
            )
            iqr_mult = 1.5

        run_clicked = col_btn.button(
            "Run Detection",
            type="primary",
            icon=":material/play_arrow:",
            width="stretch",
            key="anom_run_btn",
        )

    if run_clicked or st.session_state.get("last_anomaly_result") is None:
        result = detect_anomalies(
            df=df,
            column=selected_col,
            method=selected_method,
            iqr_multiplier=iqr_mult,
            z_threshold=z_thresh,
        )
        st.session_state["last_anomaly_result"] = result
    else:
        result = st.session_state["last_anomaly_result"]

    if result["status"] == "error":
        st.error(result["message"], icon=":material/error:")
        return

    if result["status"] == "warning":
        st.warning(result["message"], icon=":material/warning:")
    else:
        st.success(result["message"], icon=":material/check_circle:")

    for warn_msg in result.get("warnings", []):
        st.caption(f"Note: {warn_msg}")

    _render_anomaly_kpis(result)
    _render_bounds_summary(result)

    # Normal vs. Unusual visualization
    with st.container(border=True):
        st.markdown("**Normal vs. Unusual Value Distribution**")
        active_theme = get_active_theme()
        fig = create_anomaly_chart(
            annotated_df=result["annotated_df"],
            column=result["column"],
            bounds=result["bounds"],
            method=result["method"],
            theme=active_theme,
        )
        if fig is not None:
            fig.update_layout(height=380)
            st.plotly_chart(
                fig,
                width="stretch",
                theme=None,
                key=f"anomaly_chart_{result['column']}_{result['method']}_{active_theme}",
                alt=f"Scatter plot comparing normal and anomalous values for {result['column']}",
            )
        else:
            st.info("No numeric values available to visualize.")

    # Flagged records table + CSV export
    with st.container(border=True):
        st.markdown("**Flagged Records**")
        flagged_df = result["flagged_df"]
        if flagged_df.empty:
            st.info("No records fell outside the statistical bounds for the current settings.")
        else:
            st.dataframe(
                flagged_df,
                width="stretch",
                hide_index=True,
                alt=f"Rows flagged as statistical outliers in {result['column']}",
            )
            st.download_button(
                label="Download Flagged Records (CSV)",
                data=dataframe_to_csv_bytes(flagged_df),
                file_name=f"anomalies_{result['column']}_{result['method'].lower()}.csv",
                mime="text/csv",
                icon=":material/download:",
                key="export_anomalies_csv",
            )


if __name__ == "__main__":
    main()
