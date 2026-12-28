"""SQLite storage for accounts, login sessions, documents, conversations and messages.

Every method that touches user data takes ``user_id`` and puts it in the WHERE
clause, so one user can never read or change another user's rows by guessing an id.
"""
from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

SCHEMA_VERSION = 1
SCHEMA = """
CREATE TABLE users (
    id            TEXT PRIMARY KEY,
    email         TEXT NOT NULL UNIQUE COLLATE NOCASE,
    name          TEXT NOT NULL,
    password_hash TEXT NOT NULL,
    created_at    TEXT NOT NULL
);
CREATE TABLE login_sessions (
    token_hash TEXT PRIMARY KEY,
    user_id    TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    expires_at REAL NOT NULL
);
CREATE INDEX login_sessions_user ON login_sessions(user_id);
CREATE TABLE documents (
    user_id    TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    doc_id     TEXT NOT NULL,
    filename   TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    status     TEXT NOT NULL CHECK (status IN ('processing', 'ready', 'failed')),
    error      TEXT,
    num_pages  INTEGER NOT NULL DEFAULT 0,
    num_chunks INTEGER NOT NULL DEFAULT 0,
    summary    TEXT,
    questions  TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL,
    PRIMARY KEY (user_id, doc_id)
);
CREATE TABLE conversations (
    id         TEXT PRIMARY KEY,
    user_id    TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    title      TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX conversations_user ON conversations(user_id, updated_at DESC);
CREATE TABLE messages (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role            TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content         TEXT NOT NULL,
    sources         TEXT NOT NULL DEFAULT '[]',
    cited           TEXT NOT NULL DEFAULT '[]',
    standalone      TEXT,
    status          TEXT NOT NULL DEFAULT 'complete' CHECK (status IN ('complete', 'stopped')),
    feedback        INTEGER NOT NULL DEFAULT 0 CHECK (feedback IN (-1, 0, 1)),
    latency_ms      INTEGER,
    created_at      TEXT NOT NULL
);
CREATE INDEX messages_conversation ON messages(conversation_id, id);
"""


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class EmailTakenError(ValueError):
    pass


class Database:
    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as c:
            c.execute("PRAGMA journal_mode = WAL")  # readers don't block the writer
            if c.execute("PRAGMA user_version").fetchone()[0] < SCHEMA_VERSION:
                c.executescript(f"BEGIN; {SCHEMA} PRAGMA user_version = {SCHEMA_VERSION}; COMMIT;")

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """One short-lived connection per operation: safe across threads, commits or rolls back."""
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def ping(self) -> None:
        with self._connect() as c:
            c.execute("SELECT 1")

    # ------------------------------------------------------------------ users
    def create_user(self, email: str, name: str, password_hash: str) -> dict:
        user = {"id": uuid.uuid4().hex, "email": email, "name": name}
        try:
            with self._connect() as c:
                c.execute("INSERT INTO users VALUES (?, ?, ?, ?, ?)", (user["id"], email, name, password_hash, now()))
        except sqlite3.IntegrityError as e:
            raise EmailTakenError(email) from e
        return user

    def user_by_email(self, email: str) -> dict | None:
        with self._connect() as c:
            row = c.execute("SELECT id, email, name, password_hash FROM users WHERE email = ?", (email,)).fetchone()
        return dict(row) if row else None

    def set_password(self, user_id: str, password_hash: str, keep_token: str) -> None:
        """Change the password and sign out every other device."""
        with self._connect() as c:
            c.execute("UPDATE users SET password_hash = ? WHERE id = ?", (password_hash, user_id))
            c.execute("DELETE FROM login_sessions WHERE user_id = ? AND token_hash != ?", (user_id, keep_token))

    def delete_user(self, user_id: str) -> None:
        with self._connect() as c:
            c.execute("DELETE FROM users WHERE id = ?", (user_id,))

    # ----------------------------------------------------------------- logins
    def add_login(self, token_hash: str, user_id: str, expires_at: float, current: float) -> None:
        with self._connect() as c:
            c.execute("DELETE FROM login_sessions WHERE expires_at < ?", (current,))
            c.execute("INSERT INTO login_sessions VALUES (?, ?, ?)", (token_hash, user_id, expires_at))

    def user_by_login(self, token_hash: str, current: float) -> dict | None:
        with self._connect() as c:
            row = c.execute(
                "SELECT u.id, u.email, u.name FROM login_sessions s JOIN users u ON u.id = s.user_id "
                "WHERE s.token_hash = ? AND s.expires_at > ?", (token_hash, current),
            ).fetchone()
        return dict(row) if row else None

    def delete_login(self, token_hash: str) -> None:
        with self._connect() as c:
            c.execute("DELETE FROM login_sessions WHERE token_hash = ?", (token_hash,))

    # -------------------------------------------------------------- documents
    @staticmethod
    def _document(row: sqlite3.Row) -> dict:
        d = dict(row)
        d.pop("user_id")
        d["questions"] = json.loads(d["questions"])
        return d

    def list_documents(self, user_id: str) -> list[dict]:
        with self._connect() as c:
            rows = c.execute("SELECT * FROM documents WHERE user_id = ? ORDER BY created_at DESC", (user_id,))
            return [self._document(r) for r in rows]

    def get_document(self, user_id: str, doc_id: str) -> dict | None:
        with self._connect() as c:
            row = c.execute("SELECT * FROM documents WHERE user_id = ? AND doc_id = ?", (user_id, doc_id)).fetchone()
        return self._document(row) if row else None

    def start_document(self, user_id: str, doc_id: str, filename: str, size: int) -> bool:
        """Register an upload. False if this user already has the file (a failed one may be retried)."""
        with self._connect() as c:
            cur = c.execute(
                "INSERT INTO documents (user_id, doc_id, filename, size_bytes, status, created_at) "
                "VALUES (?, ?, ?, ?, 'processing', ?) ON CONFLICT (user_id, doc_id) DO UPDATE SET "
                "status = 'processing', error = NULL, filename = excluded.filename, created_at = excluded.created_at "
                "WHERE documents.status = 'failed'",
                (user_id, doc_id, filename, size, now()),
            )
            return cur.rowcount == 1

    def finish_document(
        self, user_id: str, doc_id: str, pages: int, chunks: int, summary: str | None, questions: list[str]
    ) -> None:
        with self._connect() as c:
            c.execute(
                "UPDATE documents SET status = 'ready', num_pages = ?, num_chunks = ?, summary = ?, questions = ? "
                "WHERE user_id = ? AND doc_id = ?", (pages, chunks, summary, json.dumps(questions), user_id, doc_id),
            )

    def fail_document(self, user_id: str, doc_id: str, error: str) -> None:
        with self._connect() as c:
            c.execute("UPDATE documents SET status = 'failed', error = ? WHERE user_id = ? AND doc_id = ?",
                      (error, user_id, doc_id))

    def fail_interrupted_documents(self) -> None:
        """Uploads are processed in memory, so a restart loses the ones that were in progress."""
        with self._connect() as c:
            c.execute("UPDATE documents SET status = 'failed', "
                      "error = 'The server restarted while reading this file. Upload it again.' "
                      "WHERE status = 'processing'")

    def delete_document(self, user_id: str, doc_id: str) -> None:
        with self._connect() as c:
            c.execute("DELETE FROM documents WHERE user_id = ? AND doc_id = ?", (user_id, doc_id))

    # ---------------------------------------------------------- conversations
    def create_conversation(self, user_id: str, title: str) -> dict:
        t = now()
        conv = {"id": uuid.uuid4().hex, "title": title, "created_at": t, "updated_at": t}
        with self._connect() as c:
            c.execute("INSERT INTO conversations VALUES (?, ?, ?, ?, ?)", (conv["id"], user_id, title, t, t))
        return conv

    def list_conversations(self, user_id: str) -> list[dict]:
        with self._connect() as c:
            return [dict(r) for r in c.execute(
                "SELECT id, title, created_at, updated_at FROM conversations WHERE user_id = ? "
                "ORDER BY updated_at DESC LIMIT 500", (user_id,))]

    def get_conversation(self, user_id: str, conv_id: str) -> dict | None:
        with self._connect() as c:
            row = c.execute("SELECT id, title, created_at, updated_at FROM conversations "
                            "WHERE id = ? AND user_id = ?", (conv_id, user_id)).fetchone()
        return dict(row) if row else None

    def rename_conversation(self, user_id: str, conv_id: str, title: str) -> bool:
        with self._connect() as c:
            return c.execute("UPDATE conversations SET title = ? WHERE id = ? AND user_id = ?",
                             (title, conv_id, user_id)).rowcount == 1

    def delete_conversation(self, user_id: str, conv_id: str) -> bool:
        with self._connect() as c:
            return c.execute("DELETE FROM conversations WHERE id = ? AND user_id = ?",
                             (conv_id, user_id)).rowcount == 1

    # --------------------------------------------------------------- messages
    # Callers get ``conv_id`` from create_conversation() or get_conversation(), which check the owner.
    def list_messages(self, conv_id: str) -> list[dict]:
        with self._connect() as c:
            rows = [dict(r) for r in c.execute("SELECT * FROM messages WHERE conversation_id = ? ORDER BY id",
                                               (conv_id,))]
        for m in rows:
            m.pop("conversation_id")
            m["sources"], m["cited"] = json.loads(m["sources"]), json.loads(m["cited"])
        return rows

    def recent_messages(self, conv_id: str, limit: int) -> list[dict]:
        with self._connect() as c:
            rows = c.execute("SELECT role, content FROM messages WHERE conversation_id = ? "
                             "ORDER BY id DESC LIMIT ?", (conv_id, limit)).fetchall()
        return [dict(r) for r in reversed(rows)]

    def add_message(
        self, conv_id: str, role: str, content: str, *, sources: list[dict] | None = None,
        cited: list[int] | None = None, standalone: str | None = None, status: str = "complete",
        latency_ms: int | None = None,
    ) -> int:
        t = now()
        with self._connect() as c:
            cur = c.execute(
                "INSERT INTO messages (conversation_id, role, content, sources, cited, standalone, status, "
                "latency_ms, created_at) SELECT ?, ?, ?, ?, ?, ?, ?, ?, ? "
                "WHERE EXISTS (SELECT 1 FROM conversations WHERE id = ?)",  # deleted while answering: skip
                (conv_id, role, content, json.dumps(sources or []), json.dumps(cited or []), standalone,
                 status, latency_ms, t, conv_id),
            )
            c.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (t, conv_id))
            return cur.lastrowid or 0

    def take_last_question(self, conv_id: str) -> str | None:
        """Remove the last question and its answer, and return the question, so it can be asked again."""
        with self._connect() as c:
            row = c.execute("SELECT id, content FROM messages WHERE conversation_id = ? AND role = 'user' "
                            "ORDER BY id DESC LIMIT 1", (conv_id,)).fetchone()
            if row is None:
                return None
            c.execute("DELETE FROM messages WHERE conversation_id = ? AND id >= ?", (conv_id, row["id"]))
            return row["content"]

    def set_feedback(self, user_id: str, message_id: int, value: int) -> bool:
        with self._connect() as c:
            return c.execute(
                "UPDATE messages SET feedback = ? WHERE id = ? AND role = 'assistant' AND conversation_id IN "
                "(SELECT id FROM conversations WHERE user_id = ?)", (value, message_id, user_id)).rowcount == 1
