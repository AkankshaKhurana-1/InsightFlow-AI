"""Data Explorer workspace for searchable previews, column info, and profiling."""

import pandas as pd
import streamlit as st

from src.utils.session import has_dataset
from src.utils.ui import (
    ensure_page_chrome,
    render_file_and_validation_status,
    render_file_uploader,
    render_kpi_cards,
    render_profiling_section,
)


def _filter_preview_rows(df: pd.DataFrame, search_term: str) -> pd.DataFrame:
    """Return a non-destructive row subset matching search_term across any visible column."""
    clean_term = search_term.strip()
    if not clean_term or df.empty:
        return df

    lowered = clean_term.lower()
    mask = df.astype(str).apply(
        lambda col: col.str.lower().str.contains(lowered, na=False, regex=False)
    ).any(axis=1)
    return df[mask]


def main() -> None:
    """Render the Data Explorer page using shared session_state."""
    ensure_page_chrome("Data Explorer | InsightFlow AI", ":material/table_view:")

    st.markdown('<span class="status-pill">Data Profiling</span>', unsafe_allow_html=True)
    with st.container(horizontal=True, vertical_alignment="center"):
        with st.container(gap=None):
            st.title("Data Explorer", anchor=False)
            st.caption(
                "Search preview rows, inspect column types, missing-value indicators, and summary statistics."
            )
        with st.popover("Upload / Switch Dataset", icon=":material/upload_file:"):
            render_file_uploader(key_prefix="explorer_header", compact=True)

    if not has_dataset():
        with st.container(border=True):
            st.info(
                "No dataset is currently loaded. Upload a CSV/Excel file below or load the synthetic sample dataset.",
                icon=":material/info:",
            )
            render_file_uploader(key_prefix="explorer")
        return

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

    # Searchable & filterable non-destructive preview controls
    with st.container(border=True):
        st.markdown("**Search & Preview Controls**")
        col_search, col_rows, col_cols = st.columns([1.4, 1.0, 2.0])

        search_query = col_search.text_input(
            "Search rows",
            placeholder="Keyword across visible columns...",
            key="explorer_row_search",
        )
        max_rows = max(1, min(len(df), 200))
        default_rows = min(25, max_rows)
        preview_count = col_rows.slider(
            "Rows to preview",
            min_value=1,
            max_value=max_rows,
            value=default_rows,
            key="explorer_row_slider",
        )
        all_columns = list(df.columns)
        selected_columns = col_cols.multiselect(
            "Columns to display",
            options=all_columns,
            default=all_columns,
            key="explorer_col_multiselect",
        )

    display_df = df[selected_columns] if selected_columns else df
    searched_df = _filter_preview_rows(display_df, search_query)

    if search_query.strip():
        st.caption(
            f"Search matched **{len(searched_df):,}** of **{len(display_df):,}** rows (original dataset preserved)."
        )

    render_profiling_section(searched_df, profile, preview_rows=preview_count)


if __name__ == "__main__":
    main()
