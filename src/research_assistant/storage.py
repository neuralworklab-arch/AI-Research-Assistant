"""Persistent SQLite chat session & message storage for multi-turn research chats."""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_CHAT_DB_PATH = Path(".research_assistant_chats.db")
DEFAULT_SESSION_TITLE = "New Chat"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _make_title(text: str, max_len: int = 44) -> str:
    cleaned = " ".join((text or "").split()).strip()
    if not cleaned:
        return DEFAULT_SESSION_TITLE
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max_len - 3].rstrip() + "..."


@dataclass(frozen=True)
class ChatSession:
    """Metadata for a saved conversation thread."""

    id: str
    title: str
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class ChatMessage:
    """Single user or assistant turn stored inside a ChatSession."""

    id: int
    session_id: str
    role: str
    content: str
    quoted_text: str | None = None
    sources: list[dict[str, Any]] = field(default_factory=list)
    steps: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None
    created_at: str = ""


class ChatStore:
    """SQLite-backed store for multi-turn chat sessions and message history."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else DEFAULT_CHAT_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    quoted_text TEXT,
                    sources_json TEXT NOT NULL DEFAULT '[]',
                    steps_json TEXT NOT NULL DEFAULT '[]',
                    error TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_messages_session
                    ON messages(session_id, id);
                """
            )

    def create_session(self, title: str = DEFAULT_SESSION_TITLE) -> ChatSession:
        """Create and persist a new chat session."""
        now = _utc_now()
        session = ChatSession(
            id=uuid.uuid4().hex,
            title=title.strip() or DEFAULT_SESSION_TITLE,
            created_at=now,
            updated_at=now,
        )
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO sessions (id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
                (session.id, session.title, session.created_at, session.updated_at),
            )
        return session

    def list_sessions(self) -> list[ChatSession]:
        """Return all saved chat sessions ordered by most recently updated."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, title, created_at, updated_at FROM sessions ORDER BY updated_at DESC, rowid DESC"
            ).fetchall()
        return [
            ChatSession(
                id=row["id"],
                title=row["title"],
                created_at=row["created_at"],
                updated_at=row["updated_at"],
            )
            for row in rows
        ]

    def get_session(self, session_id: str) -> ChatSession | None:
        """Fetch a single session by ID, or None if not found."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, title, created_at, updated_at FROM sessions WHERE id = ?",
                (session_id,),
            ).fetchone()
        if row is None:
            return None
        return ChatSession(
            id=row["id"],
            title=row["title"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def get_messages(self, session_id: str) -> list[ChatMessage]:
        """Return ordered messages for a given chat session."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, session_id, role, content, quoted_text, sources_json, steps_json, error, created_at
                FROM messages
                WHERE session_id = ?
                ORDER BY id ASC
                """,
                (session_id,),
            ).fetchall()

        messages: list[ChatMessage] = []
        for row in rows:
            messages.append(
                ChatMessage(
                    id=row["id"],
                    session_id=row["session_id"],
                    role=row["role"],
                    content=row["content"],
                    quoted_text=row["quoted_text"],
                    sources=json.loads(row["sources_json"] or "[]"),
                    steps=json.loads(row["steps_json"] or "[]"),
                    error=row["error"],
                    created_at=row["created_at"],
                )
            )
        return messages

    def add_message(
        self,
        session_id: str,
        *,
        role: str,
        content: str,
        quoted_text: str | None = None,
        sources: list[dict[str, Any]] | None = None,
        steps: list[dict[str, Any]] | None = None,
        error: str | None = None,
    ) -> ChatMessage:
        """Append a message to a session and update its title/timestamp."""
        now = _utc_now()
        sources_payload = json.dumps(sources or [])
        steps_payload = json.dumps(steps or [])

        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO messages (
                    session_id, role, content, quoted_text, sources_json, steps_json, error, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    role,
                    content,
                    quoted_text,
                    sources_payload,
                    steps_payload,
                    error,
                    now,
                ),
            )
            msg_id = int(cursor.lastrowid or 0)

            row = conn.execute(
                "SELECT title FROM sessions WHERE id = ?",
                (session_id,),
            ).fetchone()
            if row is not None:
                if role == "user" and row["title"] == DEFAULT_SESSION_TITLE:
                    new_title = _make_title(content)
                    conn.execute(
                        "UPDATE sessions SET title = ?, updated_at = ? WHERE id = ?",
                        (new_title, now, session_id),
                    )
                else:
                    conn.execute(
                        "UPDATE sessions SET updated_at = ? WHERE id = ?",
                        (now, session_id),
                    )

        return ChatMessage(
            id=msg_id,
            session_id=session_id,
            role=role,
            content=content,
            quoted_text=quoted_text,
            sources=list(sources or []),
            steps=list(steps or []),
            error=error,
            created_at=now,
        )

    def delete_session(self, session_id: str) -> None:
        """Delete a chat session and all its messages."""
        with self._connect() as conn:
            conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
