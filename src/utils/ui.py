"""Shared Streamlit UI helpers, theming, and sidebar chrome for InsightFlow AI."""

import html
import pandas as pd
import streamlit as st

from config import APP_NAME, ASSETS_DIR, DATA_DIR, MAX_FILE_SIZE_MB
from src.ingestion.file_loader import (
    FileLoadError,
    get_supported_extensions,
    load_file_from_bytes,
)
from src.ingestion.profiler import profile_dataset
from src.ingestion.validator import validate_dataframe
from src.utils.session import (
    build_file_signature,
    clear_dataset,
    get_active_theme,
    init_session_state,
    is_same_loaded_file,
    set_active_theme,
    store_dataset,
)


SAMPLE_DATA_PATH = DATA_DIR / "sample_sales.csv"

THEME_VARIABLES = {
    "dark": {
        "bg-app": "#090e1a",
        "bg-sidebar": "#0c1324",
        "bg-surface": "#0f172a",
        "bg-card": "rgba(17, 28, 51, 0.88)",
        "bg-hero": "linear-gradient(135deg, rgba(15, 23, 42, 0.96) 0%, rgba(23, 37, 84, 0.85) 62%, rgba(49, 46, 129, 0.52) 100%)",
        "bg-input": "#111c33",
        "bg-hover": "#1e293b",
        "border-color": "rgba(148, 163, 184, 0.18)",
        "card-shadow": "0 4px 14px rgba(0, 0, 0, 0.28)",
        "text-primary": "#f8fafc",
        "text-secondary": "#94a3b8",
        "accent-blue": "#2563eb",
        "accent-violet": "#7c3aed",
        "accent-soft": "rgba(37, 99, 235, 0.18)",
        "accent-border": "rgba(59, 130, 246, 0.45)",
        "accent-text": "#60a5fa",
        "background-color": "#090e1a",
        "secondary-background-color": "#0f172a",
        "text-color": "#f8fafc",
        "primary-color": "#2563eb",
        "color-scheme": "dark",
    },
    "light": {
        "bg-app": "#f8fafc",
        "bg-sidebar": "#f1f5f9",
        "bg-surface": "#ffffff",
        "bg-card": "#ffffff",
        "bg-hero": "linear-gradient(135deg, #ffffff 0%, #eff6ff 65%, #f5f3ff 100%)",
        "bg-input": "#ffffff",
        "bg-hover": "#e2e8f0",
        "border-color": "#cbd5e1",
        "card-shadow": "0 1px 4px rgba(15, 23, 42, 0.07)",
        "text-primary": "#0f172a",
        "text-secondary": "#475569",
        "accent-blue": "#2563eb",
        "accent-violet": "#6d28d9",
        "accent-soft": "rgba(37, 99, 235, 0.1)",
        "accent-border": "rgba(37, 99, 235, 0.35)",
        "accent-text": "#1d4ed8",
        "background-color": "#f8fafc",
        "secondary-background-color": "#f1f5f9",
        "text-color": "#0f172a",
        "primary-color": "#2563eb",
        "color-scheme": "light",
    },
}


def apply_custom_theme() -> None:
    """Apply the selected Dark or Light CSS theme from assets/style.css."""
    theme_name = get_active_theme()
    palette = THEME_VARIABLES[theme_name]
    vars_css = "\n".join(f"    --{k}: {v};" for k, v in palette.items() if k != "color-scheme")
    root_block = (
        f":root, .stApp {{\n"
        f"    color-scheme: {palette['color-scheme']};\n"
        f"{vars_css}\n"
        f"}}\n"
    )

    css_path = ASSETS_DIR / "style.css"
    base_css = css_path.read_text(encoding="utf-8") if css_path.exists() else ""
    st.markdown(f"<style>{root_block}\n{base_css}</style>", unsafe_allow_html=True)


def _ingest_and_store(
    filename: str,
    file_bytes: bytes,
    is_sample_data: bool = False,
) -> tuple[bool, str | None, bool]:
    """Load, validate, profile, and store a dataset if it is not already cached."""
    signature = build_file_signature(filename, file_bytes)
    if is_same_loaded_file(signature):
        return True, None, False

    try:
        df, metadata = load_file_from_bytes(
            filename,
            file_bytes,
            max_size_mb=MAX_FILE_SIZE_MB,
        )
    except FileLoadError as exc:
        return False, str(exc), False

    validation = validate_dataframe(df)
    profile = profile_dataset(df, column_types=validation["column_types"])

    store_dataset(
        df=df,
        filename=filename,
        file_signature=signature,
        file_metadata=metadata,
        profile=profile,
        validation=validation,
        is_sample_data=is_sample_data,
    )
    return True, None, True


def render_file_uploader(key_prefix: str = "main", compact: bool = False) -> None:
    """Render the file uploader and synthetic sample loader button."""
    supported = get_supported_extensions()

    if compact:
        uploaded_file = st.file_uploader(
            f"Upload CSV or Excel (max {MAX_FILE_SIZE_MB} MB)",
            type=supported,
            key=f"{key_prefix}_file_uploader",
            help="Supported formats: " + ", ".join(f".{ext}" for ext in supported) + ".",
        )
        load_sample_clicked = st.button(
            "Load Sample Sales Data",
            key=f"{key_prefix}_sample_btn",
            icon=":material/dataset:",
            width="stretch",
            help="Loads synthetic sample business sales data for testing.",
        )
    else:
        col_upload, col_sample = st.columns([3, 1], vertical_alignment="bottom")
        with col_upload:
            uploaded_file = st.file_uploader(
                f"Upload a CSV or Excel dataset (max {MAX_FILE_SIZE_MB} MB)",
                type=supported,
                key=f"{key_prefix}_file_uploader",
                help="Supported formats: " + ", ".join(f".{ext}" for ext in supported) + ".",
            )
        with col_sample:
            load_sample_clicked = st.button(
                "Load Sample Sales Data",
                key=f"{key_prefix}_sample_btn",
                icon=":material/dataset:",
                width="stretch",
                help="Loads synthetic sample business sales data for testing.",
            )

    if load_sample_clicked:
        if SAMPLE_DATA_PATH.exists():
            ok, err, changed = _ingest_and_store(
                SAMPLE_DATA_PATH.name,
                SAMPLE_DATA_PATH.read_bytes(),
                is_sample_data=True,
            )
            if ok and changed:
                st.rerun()
            elif ok:
                st.success(f"Loaded synthetic sample dataset: {SAMPLE_DATA_PATH.name}")
            else:
                st.error(err)
        else:
            st.error(f"Sample dataset not found at {SAMPLE_DATA_PATH}.")

    if uploaded_file is not None:
        file_bytes = uploaded_file.getvalue()
        ok, err, changed = _ingest_and_store(
            uploaded_file.name,
            file_bytes,
            is_sample_data=False,
        )
        if ok and changed:
            st.rerun()
        elif not ok:
            st.error(err)


def render_sidebar_status() -> None:
    """Render shared sidebar branding, Dark/Light theme toggle, dataset status, and upload popover."""
    init_session_state()
    with st.sidebar:
        st.markdown(
            f"""
            <div class="sidebar-brand">
                <p class="sidebar-brand-title">{html.escape(APP_NAME)}</p>
                <p class="sidebar-brand-subtitle">Intelligent Analytics</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Clean Dark / Light mode toggle
        current_theme = get_active_theme()
        selected_mode = st.segmented_control(
            "Appearance",
            options=["Dark", "Light"],
            default="Dark" if current_theme == "dark" else "Light",
            selection_mode="single",
            key="sidebar_theme_mode_toggle",
            width="stretch",
        )
        if selected_mode:
            chosen_theme = selected_mode.lower()
            if chosen_theme != current_theme:
                set_active_theme(chosen_theme)
                st.rerun()

        # Dataset status & quick upload action
        if st.session_state["df"] is not None:
            filename = st.session_state["filename"]
            profile = st.session_state["profile"]
            st.success(f"Dataset: {filename}", icon=":material/check_circle:")
            st.caption(
                f"{profile['total_rows']:,} rows · {profile['total_columns']} columns"
                + (" · Synthetic sample" if st.session_state["is_sample_data"] else "")
            )
            with st.popover("Switch Dataset", icon=":material/upload_file:", width="stretch"):
                render_file_uploader(key_prefix="sidebar_switch", compact=True)
                if st.button(
                    "Clear Dataset",
                    icon=":material/delete_outline:",
                    width="stretch",
                    key="sidebar_clear_dataset_btn",
                ):
                    clear_dataset()
                    st.rerun()
        else:
            st.caption("Dataset: None loaded")
            with st.popover("Upload Dataset", icon=":material/upload_file:", width="stretch"):
                render_file_uploader(key_prefix="sidebar_upload", compact=True)


def ensure_page_chrome(page_title: str, page_icon: str) -> None:
    """Ensure page config, theme, and sidebar render even if a page runs standalone."""
    if not st.session_state.get("_nav_chrome_rendered"):
        st.set_page_config(
            page_title=page_title,
            page_icon=page_icon,
            layout="wide",
            initial_sidebar_state="expanded",
            menu_items={},
        )
        init_session_state()
        apply_custom_theme()
        render_sidebar_status()


def render_kpi_cards(profile: dict) -> None:
    """Display four compact SaaS KPI cards for dataset overview metrics."""
    col1, col2, col3, col4 = st.columns(4)

    cards = [
        (col1, "Total Rows", f"{profile['total_rows']:,}", "Records in dataset"),
        (col2, "Total Columns", f"{profile['total_columns']:,}", "Detected fields"),
        (
            col3,
            "Missing Values",
            f"{profile['total_missing']:,}",
            "Empty cells across columns",
        ),
        (
            col4,
            "Duplicate Rows",
            f"{profile['duplicate_rows']:,}",
            "Exact duplicate records",
        ),
    ]

    for col, label, value, subtext in cards:
        with col:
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


def render_file_and_validation_status(
    metadata: dict,
    validation: dict,
    is_sample_data: bool = False,
) -> None:
    """Display uploaded file metadata, synthetic data badge, and validation warnings."""
    safe_filename = html.escape(str(metadata["filename"]))
    safe_size = html.escape(str(metadata["size_formatted"]))
    safe_detail = html.escape(str(metadata["loader_detail"]))
    sample_note = (
        " &nbsp;|&nbsp; <strong>Type:</strong> Synthetic Sample Dataset"
        if is_sample_data
        else ""
    )
    st.markdown(
        f"""
        <div class="file-info-bar">
            <strong>File:</strong> {safe_filename} &nbsp;|&nbsp;
            <strong>Size:</strong> {safe_size} &nbsp;|&nbsp;
            <strong>Loader:</strong> {safe_detail}{sample_note}
        </div>
        """,
        unsafe_allow_html=True,
    )

    if validation["is_valid"]:
        st.success(
            "Dataset loaded and validated. Original data is preserved untouched.",
            icon=":material/check_circle:",
        )
    else:
        st.error("The uploaded file contains 0 data rows.", icon=":material/error:")

    for warning_msg in validation.get("warnings", []):
        st.warning(warning_msg, icon=":material/warning:")


def render_profiling_section(df: pd.DataFrame, profile: dict, preview_rows: int = 20) -> None:
    """Render dataset preview, column profiling table, and statistical summaries."""
    st.subheader("Dataset Preview")
    st.caption(f"Showing up to the first {min(preview_rows, len(df))} of {len(df):,} rows.")
    st.dataframe(
        df.head(preview_rows),
        width="stretch",
        alt="Preview of the active dataset rows",
    )

    st.subheader("Column Profiling")
    profile_df = pd.DataFrame(profile["column_profiles"])
    st.dataframe(
        profile_df,
        width="stretch",
        hide_index=True,
        column_config={
            "Missing %": st.column_config.ProgressColumn(
                "Missing %",
                min_value=0,
                max_value=100,
                format="%.1f%%",
            )
        },
        alt="Column types, missing value percentages, and unique counts",
    )

    st.subheader("Statistical Summary")
    tab_num, tab_cat, tab_date = st.tabs(
        [
            f"Numeric ({len(profile['numeric_summary'])})",
            f"Categorical ({len(profile['categorical_summary'])})",
            f"Date Columns ({len(profile['date_summary'])})",
        ]
    )

    with tab_num:
        if profile["numeric_summary"]:
            st.dataframe(
                pd.DataFrame(profile["numeric_summary"]),
                width="stretch",
                hide_index=True,
                alt="Numeric column summary statistics",
            )
        else:
            st.info("No numeric columns were detected in this dataset.")

    with tab_cat:
        if profile["categorical_summary"]:
            st.dataframe(
                pd.DataFrame(profile["categorical_summary"]),
                width="stretch",
                hide_index=True,
                alt="Categorical column frequency summaries",
            )
        else:
            st.info("No categorical columns were detected in this dataset.")

    with tab_date:
        if profile["date_summary"]:
            st.dataframe(
                pd.DataFrame(profile["date_summary"]),
                width="stretch",
                hide_index=True,
                alt="Detected date column ranges",
            )
        else:
            st.info("No date-like columns were detected in this dataset.")
