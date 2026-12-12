"""Stores and retrieves AI Analyst query history and metadata in SQLite."""

from datetime import datetime, timezone
from pathlib import Path
import sqlite3

from config import DB_PATH
from src.database.db import init_db, open_db_connection


def save_query_record(
    question: str,
    operation: str | None,
    status: str,
    result_summary: str,
    dataset_name: str | None = None,
    db_path: Path | str = DB_PATH,
) -> tuple[bool, str | None]:
    """Insert a query history record without storing API keys or raw datasets."""
    ok, err = init_db(db_path)
    if not ok:
        return False, err

    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    try:
        with open_db_connection(db_path) as conn:
            conn.execute(
                """
                INSERT INTO query_history (
                    timestamp, dataset_name, question, operation, status, result_summary
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    timestamp,
                    dataset_name,
                    question,
                    operation or "unknown",
                    status,
                    (result_summary or "")[:300],
                ),
            )
        return True, None
    except (sqlite3.Error, OSError) as exc:
        return False, f"Could not save query history: {exc}"


def get_recent_queries(
    limit: int = 20,
    db_path: Path | str = DB_PATH,
) -> list[dict]:
    """Return the most recent query history records ordered newest first."""
    ok, _ = init_db(db_path)
    if not ok:
        return []

    try:
        with open_db_connection(db_path) as conn:
            rows = conn.execute(
                """
                SELECT id, timestamp, dataset_name, question, operation, status, result_summary
                FROM query_history
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]
    except (sqlite3.Error, OSError):
        return []


def get_recent_queries_safe(
    limit: int = 20,
    db_path: Path | str = DB_PATH,
) -> tuple[list[dict], str | None]:
    """Return (records, error_message) so UI pages can report database issues cleanly."""
    ok, err = init_db(db_path)
    if not ok:
        return [], err

    try:
        with open_db_connection(db_path) as conn:
            rows = conn.execute(
                """
                SELECT id, timestamp, dataset_name, question, operation, status, result_summary
                FROM query_history
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows], None
    except (sqlite3.Error, OSError) as exc:
        return [], f"Could not read query history: {exc}"


def clear_query_history(db_path: Path | str = DB_PATH) -> tuple[bool, str | None]:
    """Delete all stored records from query_history."""
    ok, err = init_db(db_path)
    if not ok:
        return False, err

    try:
        with open_db_connection(db_path) as conn:
            conn.execute("DELETE FROM query_history")
        return True, None
    except (sqlite3.Error, OSError) as exc:
        return False, f"Could not clear query history: {exc}"
