"""Main entry point and SaaS navigation shell for InsightFlow AI."""

import html
import pandas as pd
import streamlit as st

from config import APP_NAME, DATA_DIR
from src.analytics.chart_engine import create_chart, recommend_default_charts
from src.ingestion.file_loader import load_local_file
from src.ingestion.validator import detect_column_types
from src.utils.session import get_active_theme, has_dataset, init_session_state
from src.utils.ui import (
    apply_custom_theme,
    render_file_and_validation_status,
    render_file_uploader,
    render_kpi_cards,
    render_sidebar_status,
)


@st.cache_data(show_spinner=False)
def _load_sample_preview_df() -> pd.DataFrame | None:
    """Load the synthetic sample dataset read-only for the landing page preview."""
    sample_path = DATA_DIR / "sample_sales.csv"
    if not sample_path.exists():
        return None
    df, _ = load_local_file(sample_path)
    return df


def render_overview_page() -> None:
    """Render the InsightFlow AI SaaS product landing and overview workspace."""
    active_theme = get_active_theme()

    # Hero section
    st.markdown(
        f"""
        <div class="hero-card">
            <span class="status-pill">AI-Powered Business Intelligence</span>
            <div style="font-size:0.9rem;font-weight:600;color:var(--accent-text);margin-top:0.25rem;">
                {html.escape(APP_NAME)}
            </div>
            <h1 class="hero-title">Turn Your Data Into Decisions.</h1>
            <p class="hero-subtitle">
                An intelligent analytics workspace that transforms raw business data into actionable
                insights through natural language, automated analysis and interactive visualizations.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.container(horizontal=True):
        if st.button(
            "Explore Dashboard",
            type="primary",
            icon=":material/dashboard:",
            key="hero_explore_dashboard_btn",
        ):
            st.switch_page("pages/1_Dashboard.py")
        if st.button(
            "Start Analyzing",
            type="secondary",
            icon=":material/smart_toy:",
            key="hero_start_analyzing_btn",
        ):
            st.switch_page("pages/2_AI_Analyst.py")

    # Quick dataset upload / active status
    st.subheader("Workspace Dataset", anchor=False)
    render_file_uploader(key_prefix="home")

    if has_dataset():
        df = st.session_state["df"]
        metadata = st.session_state["file_metadata"]
        profile = st.session_state["profile"]
        validation = st.session_state["validation"]
        is_sample = st.session_state["is_sample_data"]

        render_file_and_validation_status(
            metadata=metadata,
            validation=validation,
            is_sample_data=is_sample,
        )
        render_kpi_cards(profile)

    # Four core feature cards
    st.subheader("Platform Capabilities", anchor=False)
    features = [
        (
            "AI Data Analyst",
            "Ask business questions in natural language and get data-backed answers.",
        ),
        (
            "Smart Analytics",
            "Explore trends, KPIs and interactive visualizations.",
        ),
        (
            "Anomaly Detection",
            "Identify unusual data patterns using statistical methods.",
        ),
        (
            "Instant Reports",
            "Generate downloadable analytical reports.",
        ),
    ]
    feat_cols = st.columns(4)
    for col, (title, desc) in zip(feat_cols, features):
        with col:
            st.markdown(
                f"""
                <div class="feature-card">
                    <h3>{html.escape(title)}</h3>
                    <p>{html.escape(desc)}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Three-step workflow
    st.subheader("How It Works", anchor=False)
    steps = [
        ("Step 01", "Upload your dataset.", "Import CSV or Excel spreadsheets up to 20 MB with automatic schema and quality checks."),
        ("Step 02", "Ask questions in plain English.", "Gemini translates questions into validated JSON query plans executed locally by Pandas."),
        ("Step 03", "Discover insights and generate reports.", "Inspect interactive charts, flag statistical outliers, and export PDF or CSV summaries."),
    ]
    step_cols = st.columns(3)
    for col, (num, heading, body) in zip(step_cols, steps):
        with col:
            st.markdown(
                f"""
                <div class="step-card">
                    <span class="step-number">{html.escape(num)}</span>
                    <h3>{html.escape(heading)}</h3>
                    <p>{html.escape(body)}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Sample analytics preview using real data
    preview_df = st.session_state["df"] if has_dataset() else _load_sample_preview_df()
    if preview_df is not None and not preview_df.empty:
        st.subheader("Sample Analytics Preview", anchor=False)
        if has_dataset():
            st.caption(f"Live preview from your active dataset: {st.session_state['filename']}")
        else:
            st.caption("Live preview generated locally from the synthetic sample dataset (sample_sales.csv).")

        col_types = (
            st.session_state["validation"]["column_types"]
            if has_dataset()
            else detect_column_types(preview_df)
        )
        recs = recommend_default_charts(preview_df, column_types=col_types)
        p_col1, p_col2 = st.columns(2)

        with p_col1:
            with st.container(border=True):
                fig1, err1 = create_chart(
                    preview_df,
                    **recs["primary"],
                    column_types=col_types,
                    theme=active_theme,
                )
                if fig1 is not None:
                    fig1.update_layout(height=320)
                    st.plotly_chart(
                        fig1,
                        width="stretch",
                        theme=None,
                        key=f"overview_preview_primary_{active_theme}",
                        alt="Primary preview chart from dataset",
                    )
                elif err1:
                    st.caption(err1)

        with p_col2:
            with st.container(border=True):
                fig2, err2 = create_chart(
                    preview_df,
                    **recs["secondary"],
                    column_types=col_types,
                    theme=active_theme,
                )
                if fig2 is not None:
                    fig2.update_layout(height=320)
                    st.plotly_chart(
                        fig2,
                        width="stretch",
                        theme=None,
                        key=f"overview_preview_secondary_{active_theme}",
                        alt="Secondary preview chart from dataset",
                    )
                elif err2:
                    st.caption(err2)

    # Footer
    st.markdown(
        """
        <div class="saas-footer">
            <span><strong>InsightFlow AI</strong> &middot; Intelligent Business Analytics</span>
            <span>Built with Python, Pandas, Streamlit and Gemini AI.</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    """Configure global app chrome, navigation, and run the active page."""
    st.set_page_config(
        page_title="InsightFlow AI",
        page_icon=":material/insights:",
        layout="wide",
        initial_sidebar_state="expanded",
        menu_items={},
    )

    init_session_state()
    apply_custom_theme()

    pages = [
        st.Page(
            render_overview_page,
            title="Overview",
            icon=":material/home:",
            default=True,
            help="InsightFlow AI overview, dataset upload, and sample analytics preview.",
        ),
        st.Page(
            "pages/1_Dashboard.py",
            title="Dashboard",
            icon=":material/dashboard:",
            help="Dynamic KPIs, interactive filters, Plotly charts, and automated insights.",
        ),
        st.Page(
            "pages/2_AI_Analyst.py",
            title="AI Analyst",
            icon=":material/smart_toy:",
            help="Ask natural-language questions powered by validated Pandas query plans.",
        ),
        st.Page(
            "pages/3_Data_Explorer.py",
            title="Data Explorer",
            icon=":material/table_view:",
            help="Searchable data preview, column profiling, and statistical summaries.",
        ),
        st.Page(
            "pages/4_Anomaly_Detection.py",
            title="Anomaly Detection",
            icon=":material/troubleshoot:",
            help="Statistical outlier detection using IQR and Z-score methods.",
        ),
        st.Page(
            "pages/5_Reports.py",
            title="Reports",
            icon=":material/description:",
            help="Export CSV/PDF executive reports and manage SQLite query history.",
        ),
    ]

    pg = st.navigation(pages, position="sidebar")
    render_sidebar_status()

    st.session_state["_nav_chrome_rendered"] = True
    try:
        pg.run()
    finally:
        st.session_state["_nav_chrome_rendered"] = False


if __name__ == "__main__":
    main()
