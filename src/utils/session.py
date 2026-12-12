"""Helpers for managing Streamlit session state safely across pages."""

from datetime import datetime, timezone
import hashlib
import streamlit as st


SESSION_DEFAULTS = {
    "df": None,
    "filename": None,
    "file_signature": None,
    "file_metadata": None,
    "profile": None,
    "validation": None,
    "is_sample_data": False,
    "dataset_loaded_at": None,
    "analyst_history": [],
    "last_anomaly_result": None,
    "automated_insights": None,
    "automated_insights_signature": None,
    "generated_pdf_bytes": None,
    "generated_pdf_filename": None,
    "theme": "dark",
}


def init_session_state() -> None:
    """Ensure all expected session_state keys exist with safe defaults."""
    for key, default_value in SESSION_DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = default_value


def build_file_signature(filename: str, file_bytes: bytes) -> str:
    """Build a lightweight signature from filename, size, and content hash."""
    digest = hashlib.sha256(file_bytes).hexdigest()[:16]
    return f"{filename}:{len(file_bytes)}:{digest}"


def is_same_loaded_file(signature: str) -> bool:
    """Check whether the given file signature matches the currently loaded dataset."""
    init_session_state()
    return (
        st.session_state["df"] is not None
        and st.session_state["file_signature"] == signature
    )


def has_dataset() -> bool:
    """Return True if a dataset DataFrame is currently stored in session_state."""
    init_session_state()
    return st.session_state["df"] is not None


def store_dataset(
    df,
    filename: str,
    file_signature: str,
    file_metadata: dict,
    profile: dict,
    validation: dict,
    is_sample_data: bool = False,
) -> None:
    """Save the uploaded DataFrame, profile, and validation results in session_state."""
    init_session_state()
    st.session_state["df"] = df
    st.session_state["filename"] = filename
    st.session_state["file_signature"] = file_signature
    st.session_state["file_metadata"] = file_metadata
    st.session_state["profile"] = profile
    st.session_state["validation"] = validation
    st.session_state["is_sample_data"] = is_sample_data
    st.session_state["dataset_loaded_at"] = datetime.now(timezone.utc).strftime(
        "%Y-%m-%d %H:%M UTC"
    )
    st.session_state["analyst_history"] = []
    st.session_state["last_anomaly_result"] = None
    st.session_state["automated_insights"] = None
    st.session_state["automated_insights_signature"] = None
    st.session_state["generated_pdf_bytes"] = None
    st.session_state["generated_pdf_filename"] = None


def get_active_theme() -> str:
    """Return the active UI theme ('dark' or 'light') from session_state."""
    init_session_state()
    theme = str(st.session_state.get("theme", "dark")).lower()
    return theme if theme in {"dark", "light"} else "dark"


def set_active_theme(theme: str) -> None:
    """Persist the selected UI theme ('dark' or 'light') in session_state."""
    init_session_state()
    normalized = str(theme).lower()
    if normalized in {"dark", "light"}:
        st.session_state["theme"] = normalized


def clear_dataset() -> None:
    """Reset dataset-related values in session_state while preserving theme."""
    current_theme = get_active_theme()
    for key, default_value in SESSION_DEFAULTS.items():
        st.session_state[key] = default_value
    st.session_state["theme"] = current_theme
