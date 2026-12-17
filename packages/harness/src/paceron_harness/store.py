"""Sesiones (conversaciones) y sus mensajes, en SQLite."""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from paceron_common.messages import Message
from paceron_harness.context import User

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    harness TEXT NOT NULL,
    user_name TEXT NOT NULL,
    roles_json TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('open', 'closed')),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    session_id TEXT NOT NULL REFERENCES sessions(id),
    position INTEGER NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    visible_text TEXT,
    created_at TEXT NOT NULL,
    PRIMARY KEY (session_id, position)
);
"""


@dataclass(frozen=True)
class SessionRow:
    id: str
    harness: str
    user: User
    status: str


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class SessionStore:
    def __init__(self, path: Path | str):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript(_SCHEMA)

    def create_session(self, harness: str, user: User) -> str:
        sid = uuid.uuid4().hex
        now = _now()
        with self._lock:
            self._db.execute(
                "INSERT INTO sessions VALUES (?, ?, ?, ?, 'open', ?, ?)",
                (sid, harness, user.name, json.dumps(list(user.roles)), now, now),
            )
        return sid

    def session(self, sid: str) -> SessionRow | None:
        with self._lock:
            row = self._db.execute(
                "SELECT id, harness, user_name, roles_json, status FROM sessions WHERE id = ?", (sid,)
            ).fetchone()
        if row is None:
            return None
        return SessionRow(row[0], row[1], User(row[2], tuple(json.loads(row[3]))), row[4])

    def append(self, sid: str, messages: list[Message], visible: list[str | None]) -> None:
        if len(messages) != len(visible):
            raise ValueError("messages y visible tienen que tener el mismo largo")
        now = _now()
        with self._lock:
            self._db.execute("BEGIN")
            try:
                (start,) = self._db.execute(
                    "SELECT COALESCE(MAX(position) + 1, 0) FROM messages WHERE session_id = ?", (sid,)
                ).fetchone()
                self._db.executemany(
                    "INSERT INTO messages VALUES (?, ?, ?, ?, ?, ?)",
                    [
                        (sid, start + i, m["role"], m["content"], v, now)
                        for i, (m, v) in enumerate(zip(messages, visible))
                    ],
                )
                self._db.execute("UPDATE sessions SET updated_at = ? WHERE id = ?", (now, sid))
                self._db.execute("COMMIT")
            except BaseException:
                self._db.execute("ROLLBACK")
                raise

    def history(self, sid: str) -> list[Message]:
        with self._lock:
            rows = self._db.execute(
                "SELECT role, content FROM messages WHERE session_id = ? ORDER BY position", (sid,)
            ).fetchall()
        return [{"role": r, "content": c} for r, c in rows]

    def visible(self, sid: str) -> list[dict]:
        with self._lock:
            rows = self._db.execute(
                "SELECT role, visible_text, created_at FROM messages "
                "WHERE session_id = ? AND visible_text IS NOT NULL ORDER BY position",
                (sid,),
            ).fetchall()
        return [{"role": r, "text": t, "created_at": c} for r, t, c in rows]

    def trace(self, sid: str) -> list[dict]:
        """Todos los mensajes tal cual los ve el modelo (con thinking y herramientas), para depurar."""
        with self._lock:
            rows = self._db.execute(
                "SELECT position, role, content, visible_text, created_at FROM messages "
                "WHERE session_id = ? ORDER BY position",
                (sid,),
            ).fetchall()
        return [
            {"position": p, "role": r, "content": c, "visible_text": v, "created_at": t}
            for p, r, c, v, t in rows
        ]

    def close(self, sid: str) -> None:
        with self._lock:
            self._db.execute("UPDATE sessions SET status = 'closed', updated_at = ? WHERE id = ?", (_now(), sid))
