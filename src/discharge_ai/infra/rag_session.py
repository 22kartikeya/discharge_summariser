"""SQLite session memory for RAG — last N turns per session."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from discharge_ai.infra.config import get_settings

DEFAULT_TURN_LIMIT = 3


class RagSessionStore:
    def __init__(self, db_path: Path | None = None, *, turn_limit: int = DEFAULT_TURN_LIMIT):
        settings = get_settings()
        sessions_dir = settings.abs_path(settings.paths.data_sessions)
        sessions_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = Path(db_path) if db_path else sessions_dir / "rag.db"
        self.turn_limit = turn_limit
        self._init()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    patient_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_turns_session ON turns(session_id, id)"
            )

    def add_turn(self, *, session_id: str, patient_id: str, role: str, content: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO turns(session_id, patient_id, role, content) VALUES (?, ?, ?, ?)",
                (session_id, patient_id, role, content),
            )
            # Keep only last turn_limit * 2 rows (user+assistant pairs ~ turn_limit turns)
            conn.execute(
                """
                DELETE FROM turns WHERE session_id = ? AND id NOT IN (
                    SELECT id FROM turns WHERE session_id = ?
                    ORDER BY id DESC LIMIT ?
                )
                """,
                (session_id, session_id, self.turn_limit * 2),
            )

    def recent_turns(self, session_id: str) -> list[dict[str, str]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT role, content FROM turns
                WHERE session_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (session_id, self.turn_limit * 2),
            ).fetchall()
        # Reverse to chronological
        return [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]
