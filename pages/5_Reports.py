"""Reports and Query History workspace for CSV/PDF exports and SQLite logs."""

import html
from pathlib import Path
import pandas as pd
import streamlit as st

from src.analytics.anomaly_detector import summarize_anomalies_across_columns
from src.analytics.kpi_engine import format_kpi_number, generate_dashboard_kpis
from src.database.history_repository import clear_query_history, get_recent_queries_safe
from src.utils.export import dataframe_to_csv_bytes, generate_pdf_report
from src.utils.session import has_dataset
from src.utils.ui import ensure_page_chrome, render_file_uploader


def _render_overview_cards(kpis: dict) -> None:
    """Render 4 compact overview KPI cards for the active dataset."""
    c1, c2, c3, c4 = st.columns(4)
    cards = [
        (c1, "Total Records", f"{kpis['total_records']:,}", "Rows in active dataset"),
        (c2, "Total Columns", f"{kpis['total_columns']:,}", "Detected fields"),
        (c3, "Missing Values", f"{kpis['missing_values']:,}", "Empty cells"),
        (c4, "Duplicate Records", f"{kpis['duplicate_records']:,}", "Exact row duplicates"),
    ]
    for container, label, value, subtext in cards:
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


def main() -> None:
    """Render the Reports and Query History workspace."""
    ensure_page_chrome("Reports | InsightFlow AI", ":material/description:")

    st.markdown('<span class="status-pill">Exports & Audit Log</span>', unsafe_allow_html=True)
    st.title("Reports & Query History", anchor=False)
    st.caption(
        "Export verified CSV summaries and formatted PDF executive reports, and manage saved SQLite query logs."
    )

    history_records, db_err = get_recent_queries_safe(limit=50)

    # --- SECTION 1: REPORT EXPORTS & DATASET OVERVIEW ---
    st.subheader("Executive Reports & Data Exports", anchor=False)

    if not has_dataset():
        with st.container(border=True):
            st.info(
                "No dataset is currently loaded. Upload a CSV or Excel dataset (or load the synthetic sample dataset) "
                "to export statistical summaries and generate a PDF executive report.",
                icon=":material/info:",
            )
            render_file_uploader(key_prefix="reports")
    else:
        df = st.session_state["df"]
        filename = st.session_state["filename"]
        profile = st.session_state["profile"]
        column_types = st.session_state["validation"]["column_types"]
        insights_result = st.session_state.get("automated_insights")

        st.caption(f"Active dataset: **{filename}**")
        kpis = generate_dashboard_kpis(df, column_types=column_types)
        _render_overview_cards(kpis)

        numeric_summary_rows = [
            {
                "Column": item["column"],
                "Valid Values": item["count"],
                "Sum": format_kpi_number(item["sum"]) if item["sum_appropriate"] else "— (ID)",
                "Average": format_kpi_number(item["average"]),
                "Min": format_kpi_number(item["min"]),
                "Max": format_kpi_number(item["max"]),
            }
            for item in kpis.get("numeric_kpis", [])
        ]
        summary_df = (
            pd.DataFrame(numeric_summary_rows)
            if numeric_summary_rows
            else pd.DataFrame(profile.get("column_profiles", []))
        )

        anomaly_summaries = summarize_anomalies_across_columns(
            df,
            numeric_cols=column_types.get("numeric", []),
            method="IQR",
        )

        # Export Actions card
        with st.container(border=True):
            st.markdown("**Export Controls**")
            col_csv, col_raw_csv, col_pdf = st.columns(3)
            stem = Path(filename).stem

            with col_csv:
                st.download_button(
                    label="Export Summary (CSV)",
                    data=dataframe_to_csv_bytes(summary_df),
                    file_name=f"{stem}_statistical_summary.csv",
                    mime="text/csv",
                    icon=":material/download:",
                    width="stretch",
                    key="reports_download_summary_csv",
                )

            with col_raw_csv:
                st.download_button(
                    label="Export Dataset (CSV)",
                    data=dataframe_to_csv_bytes(df),
                    file_name=f"{stem}_active_data.csv",
                    mime="text/csv",
                    icon=":material/table_view:",
                    width="stretch",
                    key="reports_download_dataset_csv",
                )

            with col_pdf:
                if st.button(
                    "Generate PDF Executive Report",
                    type="primary",
                    icon=":material/picture_as_pdf:",
                    width="stretch",
                    key="reports_generate_pdf_btn",
                ):
                    with st.spinner("Generating PDF executive report..."):
                        pdf_bytes = generate_pdf_report(
                            dataset_name=filename,
                            kpis=kpis,
                            profile=profile,
                            insights_result=insights_result,
                            anomaly_summaries=anomaly_summaries,
                            query_history=history_records,
                        )
                    st.session_state["generated_pdf_bytes"] = pdf_bytes
                    st.session_state["generated_pdf_filename"] = f"{stem}_executive_report.pdf"

            if st.session_state.get("generated_pdf_bytes"):
                st.success(
                    "Executive PDF report is ready for download.",
                    icon=":material/check_circle:",
                )
                st.download_button(
                    label="Download Executive Report (PDF)",
                    data=st.session_state["generated_pdf_bytes"],
                    file_name=st.session_state.get("generated_pdf_filename") or "insightflow_report.pdf",
                    mime="application/pdf",
                    icon=":material/download:",
                    key="reports_download_pdf_btn",
                )

        with st.container(border=True):
            st.markdown("**Report Summary Preview**")
            tab_stats, tab_anom, tab_ai = st.tabs(
                ["Statistical Summary", "Anomaly Summary", "Automated AI Insights"]
            )
            with tab_stats:
                if not summary_df.empty:
                    st.dataframe(
                        summary_df,
                        width="stretch",
                        hide_index=True,
                        alt="Statistical summary included in the report",
                    )
                else:
                    st.info("No summary statistics available.")

            with tab_anom:
                if anomaly_summaries:
                    st.dataframe(
                        pd.DataFrame(anomaly_summaries),
                        width="stretch",
                        hide_index=True,
                        alt="IQR anomaly summary included in the report",
                    )
                else:
                    st.info("No numeric columns available for anomaly detection.")

            with tab_ai:
                if insights_result and insights_result.get("available") and insights_result.get("insights"):
                    ins = insights_result["insights"]
                    st.markdown(f"**Executive Summary:** {ins.get('executive_summary', '')}")
                    for finding in ins.get("key_findings", []):
                        st.markdown(f"- {finding}")
                else:
                    st.info(
                        "Automated AI Insights have not been generated for this dataset yet. "
                        "Visit Dashboard and click Generate Insights to include them in your PDF report.",
                        icon=":material/info:",
                    )

    # --- SECTION 2: QUERY HISTORY (SQLITE) ---
    st.subheader("Query History & Previous Analyses", anchor=False)
    if db_err:
        st.error(db_err, icon=":material/error:")
        return

    if not history_records:
        with st.container(border=True):
            st.info(
                "No AI Analyst queries have been recorded yet. Ask a question on AI Analyst to view history here.",
                icon=":material/history:",
            )
        return

    with st.container(border=True):
        history_df = pd.DataFrame(history_records)
        col_f1, col_f2 = st.columns(2)
        status_options = ["All"] + sorted(history_df["status"].dropna().unique().tolist())
        selected_status = col_f1.selectbox(
            "Filter by status",
            options=status_options,
            key="rep_hist_status",
        )
        dataset_options = ["All"] + sorted(history_df["dataset_name"].dropna().unique().tolist())
        selected_dataset = col_f2.selectbox(
            "Filter by dataset",
            options=dataset_options,
            key="rep_hist_ds",
        )

        filtered_hist = history_df.copy()
        if selected_status != "All":
            filtered_hist = filtered_hist[filtered_hist["status"] == selected_status]
        if selected_dataset != "All":
            filtered_hist = filtered_hist[filtered_hist["dataset_name"] == selected_dataset]

        st.dataframe(
            filtered_hist,
            width="stretch",
            hide_index=True,
            alt="Persisted SQLite AI Analyst query history",
        )

        col_dl_hist, col_clear_hist = st.columns([1.2, 2.0], vertical_alignment="top")
        with col_dl_hist:
            st.download_button(
                label="Export Query History (CSV)",
                data=dataframe_to_csv_bytes(filtered_hist),
                file_name="insightflow_query_history.csv",
                mime="text/csv",
                icon=":material/download:",
                width="stretch",
                key="reports_download_history_csv",
            )

        with col_clear_hist:
            with st.expander("Clear Query History", icon=":material/delete_outline:"):
                st.warning(
                    "This permanently deletes all saved query history records from SQLite.",
                    icon=":material/warning:",
                )
                confirm_delete = st.checkbox(
                    "I confirm I want to clear all saved query history",
                    key="reports_confirm_clear_checkbox",
                )
                if st.button(
                    "Confirm Clear History",
                    icon=":material/delete:",
                    disabled=not confirm_delete,
                    key="reports_clear_history_btn",
                ):
                    ok, clear_err = clear_query_history()
                    if ok:
                        st.success("Query history cleared.", icon=":material/check_circle:")
                        st.rerun()
                    else:
                        st.error(clear_err, icon=":material/error:")


if __name__ == "__main__":
    main()
