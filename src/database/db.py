"""Manages SQLite database connections and schema initialization."""

from contextlib import contextmanager
import sqlite3
from pathlib import Path
from typing import Iterator

from config import DB_PATH


@contextmanager
def open_db_connection(db_path: Path | str = DB_PATH) -> Iterator[sqlite3.Connection]:
    """Yield a SQLite connection and guarantee it closes after use."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except sqlite3.Error:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path | str = DB_PATH) -> tuple[bool, str | None]:
    """Create required SQLite tables if they do not exist yet."""
    try:
        with open_db_connection(db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS query_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    dataset_name TEXT,
                    question TEXT NOT NULL,
                    operation TEXT,
                    status TEXT NOT NULL,
                    result_summary TEXT
                )
                """
            )
        return True, None
    except (sqlite3.Error, OSError) as exc:
        return False, f"Database initialization error: {exc}"
