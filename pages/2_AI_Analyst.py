"""AI Data Analyst workspace powered by Gemini query planning and local Pandas execution."""

import hashlib
import html
import pandas as pd
import streamlit as st

from src.ai.gemini_client import GeminiClientError, is_gemini_configured
from src.ai.insight_generator import generate_business_insight
from src.ai.query_planner import plan_query
from src.analytics.chart_engine import create_chart
from src.database.history_repository import (
    clear_query_history,
    get_recent_queries_safe,
    save_query_record,
)
from src.processing.query_executor import execute_query_plan
from src.utils.export import dataframe_to_csv_bytes
from src.utils.session import get_active_theme, has_dataset
from src.utils.ui import ensure_page_chrome, render_file_uploader


SUGGESTED_QUESTIONS = [
    "Which product has generated the highest sales?",
    "Show average profit by region.",
    "What are the monthly trends?",
    "Which category performs best?",
    "Find unusual values in the dataset.",
]


def _render_result_chart(
    chart_hint: dict | None,
    result_df: pd.DataFrame,
    source_df: pd.DataFrame,
    column_types: dict,
    entry_id: str = "default",
) -> None:
    """Render an appropriate, theme-aware Plotly visualization for a query result."""
    if not chart_hint:
        return

    use_direct = (
        bool(chart_hint.get("direct_df"))
        and isinstance(result_df, pd.DataFrame)
        and not result_df.empty
    )
    chart_df = result_df if use_direct else source_df
    chart_col_types = None if use_direct else column_types
    active_theme = get_active_theme()

    fig, err = create_chart(
        df=chart_df,
        chart_type=chart_hint["chart_type"],
        x_col=chart_hint.get("x_col"),
        y_col=chart_hint.get("y_col"),
        column_types=chart_col_types,
        theme=active_theme,
    )
    if fig is not None:
        fig.update_layout(height=340)
        chart_sig = f"{chart_hint.get('chart_type')}|{chart_hint.get('x_col')}|{chart_hint.get('y_col')}"
        chart_hash = hashlib.sha256(chart_sig.encode("utf-8")).hexdigest()[:8]
        chart_key = f"analyst_chart_{entry_id}_{chart_hash}_{active_theme}"
        st.plotly_chart(
            fig,
            width="stretch",
            theme=None,
            key=chart_key,
            alt=f"{chart_hint.get('chart_type')} chart for query result",
        )
    elif err:
        st.caption(err)


def _run_analysis(question: str, df: pd.DataFrame, filename: str, column_types: dict) -> None:
    """Plan, validate, execute locally with Pandas, explain with Gemini, and persist history."""
    clean_question = question.strip()
    if not clean_question:
        st.warning("Please enter a question to analyze.", icon=":material/warning:")
        return

    if not is_gemini_configured():
        st.error(
            "Gemini API key is not configured. Add GEMINI_API_KEY (or GOOGLE_API_KEY) "
            "to your .env file to enable natural-language query planning.",
            icon=":material/error:",
        )
        return

    with st.spinner("Interpreting question and running local Pandas analysis..."):
        try:
            raw_plan = plan_query(clean_question, df, column_types=column_types)
        except GeminiClientError as exc:
            error_msg = str(exc)
            st.error(error_msg, icon=":material/error:")
            save_query_record(
                question=clean_question,
                operation="planner_error",
                status="error",
                result_summary=error_msg,
                dataset_name=filename,
            )
            return

        execution_result = execute_query_plan(raw_plan, df, column_types=column_types)
        insight = generate_business_insight(clean_question, execution_result)

    status = execution_result["status"]
    operation = execution_result.get("operation", "unknown")
    summary_text = execution_result.get("summary_text") or execution_result.get("answer", "")

    db_ok, db_err = save_query_record(
        question=clean_question,
        operation=operation,
        status=status,
        result_summary=summary_text,
        dataset_name=filename,
    )
    if not db_ok and db_err:
        st.caption(f"History warning: {db_err}")

    q_hash = hashlib.sha256(clean_question.encode("utf-8")).hexdigest()[:6]
    entry_id = f"item_{len(st.session_state['analyst_history']) + 1}_{q_hash}"
    entry = {
        "id": entry_id,
        "question": clean_question,
        "raw_plan": raw_plan,
        "execution_result": execution_result,
        "insight": insight,
    }
    st.session_state["analyst_history"].insert(0, entry)


def _render_analysis_entry(entry: dict, idx: int, source_df: pd.DataFrame, column_types: dict) -> None:
    """Render one completed AI Analyst question/answer block in a clean chat layout."""
    entry_id = str(entry.get("id") or f"idx_{idx}")
    question = entry["question"]
    raw_plan = entry["raw_plan"]
    result = entry["execution_result"]
    insight = entry["insight"]
    status = result["status"]
    operation = result.get("operation", "unknown")

    with st.chat_message("user", avatar=":material/person:"):
        st.markdown(f"**{question}**")

    with st.chat_message("assistant", avatar=":material/smart_toy:"):
        st.markdown(
            f'<span class="accent-badge">Operation: {html.escape(str(operation))}</span>',
            unsafe_allow_html=True,
        )

        if status == "clarification":
            st.warning(result["answer"], icon=":material/help:")
            with st.expander("Query plan & technical details", icon=":material/code:"):
                st.json(result.get("validated_plan") or raw_plan)
            return

        if status == "error":
            st.error(result["answer"], icon=":material/error:")
            with st.expander("Query plan & technical details", icon=":material/code:"):
                st.json(result.get("validated_plan") or raw_plan)
            return

        # Verified Pandas Result Summary
        st.success(result["answer"], icon=":material/check_circle:")

        for warning_msg in result.get("warnings", []):
            st.warning(warning_msg, icon=":material/warning:")

        result_df = result.get("result_df")
        has_table = isinstance(result_df, pd.DataFrame) and not result_df.empty
        has_chart = bool(result.get("chart_hint"))

        if has_table and has_chart:
            col_table, col_chart = st.columns([1.0, 1.15])
            with col_table:
                st.markdown("**Result Table (Pandas)**")
                st.dataframe(
                    result_df,
                    width="stretch",
                    hide_index=True,
                    alt=f"Pandas result table for {operation}",
                )
                st.download_button(
                    label="Download Result CSV",
                    data=dataframe_to_csv_bytes(result_df),
                    file_name=f"insightflow_{operation}_{idx + 1}.csv",
                    mime="text/csv",
                    icon=":material/download:",
                    key=f"download_csv_{entry_id}",
                )
            with col_chart:
                st.markdown("**Visualization**")
                _render_result_chart(
                    result.get("chart_hint"),
                    result_df,
                    source_df,
                    column_types,
                    entry_id=entry_id,
                )
        elif has_table:
            st.markdown("**Result Table (Pandas)**")
            st.dataframe(
                result_df,
                width="stretch",
                hide_index=True,
                alt=f"Pandas result table for {operation}",
            )
            st.download_button(
                label="Download Result CSV",
                data=dataframe_to_csv_bytes(result_df),
                file_name=f"insightflow_{operation}_{idx + 1}.csv",
                mime="text/csv",
                icon=":material/download:",
                key=f"download_csv_{entry_id}",
            )
        elif has_chart:
            st.markdown("**Visualization**")
            _render_result_chart(
                result.get("chart_hint"),
                pd.DataFrame(),
                source_df,
                column_types,
                entry_id=entry_id,
            )

        # AI Explanation
        st.markdown("**AI Explanation (Gemini)**")
        if insight.get("available") and insight.get("explanation"):
            st.info(insight["explanation"], icon=":material/auto_awesome:")
        elif insight.get("notice"):
            st.caption(insight["notice"])

        # Expandable query plan / technical explanation
        with st.expander("Query plan & technical explanation", icon=":material/code:"):
            validated = result.get("validated_plan") or raw_plan
            if isinstance(validated, dict) and validated.get("reasoning"):
                st.caption(f"Interpretation: {validated['reasoning']}")
            st.json(validated)


def main() -> None:
    """Render the AI Data Analyst workspace."""
    ensure_page_chrome("AI Analyst | InsightFlow AI", ":material/smart_toy:")

    st.markdown('<span class="status-pill">AI Workspace</span>', unsafe_allow_html=True)
    st.title("AI Data Analyst", anchor=False)
    st.caption(
        "Ask business questions in plain English. Gemini builds a validated JSON query plan, "
        "Pandas computes exact results locally, and Gemini explains the verified output."
    )

    # Compact status strip
    with st.container(horizontal=True):
        if has_dataset():
            st.badge(
                f"Dataset: {st.session_state['filename']} ({st.session_state['profile']['total_rows']:,} rows)",
                icon=":material/check_circle:",
                color="blue",
            )
        else:
            st.badge("No dataset loaded", icon=":material/warning:", color="orange")

        if is_gemini_configured():
            st.badge("Gemini API Ready", icon=":material/bolt:", color="green")
        else:
            st.badge("Gemini API Key Missing", icon=":material/error:", color="red")

    if not has_dataset():
        with st.container(border=True):
            st.info(
                "Upload a CSV or Excel dataset below (or load the synthetic sample dataset) to start asking questions.",
                icon=":material/info:",
            )
            render_file_uploader(key_prefix="analyst")
        return

    df = st.session_state["df"]
    filename = st.session_state["filename"]
    column_types = st.session_state["validation"]["column_types"]

    # Suggested question chips + prominent composer
    with st.container(border=True):
        st.markdown("**Suggested Questions**")
        picked_suggestion = st.pills(
            "Suggested questions",
            options=SUGGESTED_QUESTIONS,
            selection_mode="single",
            label_visibility="collapsed",
            key="analyst_suggested_pills",
        )

        pill_changed = bool(picked_suggestion) and picked_suggestion != st.session_state.get("_last_analyst_pill")
        if not picked_suggestion:
            st.session_state["_last_analyst_pill"] = None
        if pill_changed:
            st.session_state["_last_analyst_pill"] = picked_suggestion
            st.session_state["analyst_question_input"] = picked_suggestion

        with st.form("ai_analyst_form", clear_on_submit=False, border=False):
            q_col, btn_col = st.columns([4, 1], vertical_alignment="bottom")
            question_input = q_col.text_input(
                "Ask a question about your active dataset",
                key="analyst_question_input",
                placeholder="e.g., Show average profit by region.",
            )
            submitted = btn_col.form_submit_button(
                "Analyze",
                type="primary",
                icon=":material/send:",
                width="stretch",
            )

    question_to_run = question_input if submitted else (picked_suggestion if pill_changed else None)
    if question_to_run:
        _run_analysis(question_to_run, df=df, filename=filename, column_types=column_types)

    # Conversation results
    history = st.session_state.get("analyst_history", [])
    if history:
        st.subheader("Analysis Results", anchor=False)
        for idx, entry in enumerate(history):
            _render_analysis_entry(entry, idx, source_df=df, column_types=column_types)
    else:
        with st.container(border=True):
            st.info(
                "Select a suggested question chip above or type your own business question to begin.",
                icon=":material/chat:",
            )

    # Persisted SQLite query history
    with st.expander("Recent Query History (SQLite)", expanded=False, icon=":material/history:"):
        db_records, db_err = get_recent_queries_safe(limit=25)
        if db_err:
            st.warning(db_err, icon=":material/warning:")
        elif db_records:
            st.dataframe(
                pd.DataFrame(db_records),
                width="stretch",
                hide_index=True,
                alt="Persisted SQLite AI Analyst query history",
            )
            confirm_clear = st.checkbox(
                "Confirm clearing saved query history",
                key="analyst_confirm_clear",
            )
            if st.button(
                "Clear Saved History",
                icon=":material/delete:",
                key="clear_sqlite_history",
                disabled=not confirm_clear,
            ):
                ok, err = clear_query_history()
                if ok:
                    st.rerun()
                else:
                    st.error(err, icon=":material/error:")
        else:
            st.caption("No saved query history records in SQLite yet.")


if __name__ == "__main__":
    main()
