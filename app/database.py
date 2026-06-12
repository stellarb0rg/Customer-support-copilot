"""
app/database.py — SQLite conversation-history persistence layer.

Provides four thin helpers that all take an explicit ``db_path`` argument so
tests can inject a temporary path without touching the production database.

Typical usage
-------------
    from app.database import init_db, save_message, get_history, get_last_n_turns
    from app.config import settings

    init_db(settings.SQLITE_DB_PATH)
    save_message(settings.SQLITE_DB_PATH, session_id="abc", role="user",
                 content="Hello!")
    history = get_history(settings.SQLITE_DB_PATH, session_id="abc")

Requirements: 7.1, 7.2, 7.3, 7.4, 12.1, 12.2, 12.3
"""

import sqlite3
from datetime import datetime, timezone
from typing import Optional

from app.config import settings  # noqa: F401  — re-exported for callers who want the default


# ---------------------------------------------------------------------------
# DDL
# ---------------------------------------------------------------------------

# The messages table stores every turn of every conversation.
# ``confidence`` and ``escalated`` are left NULL for user-role rows.
_CREATE_MESSAGES_TABLE = """
CREATE TABLE IF NOT EXISTS messages (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  TEXT    NOT NULL,
    role        TEXT    NOT NULL CHECK(role IN ('user', 'assistant')),
    content     TEXT    NOT NULL,
    timestamp   TEXT    NOT NULL,   -- ISO-8601 UTC
    confidence  REAL,               -- NULL for user messages
    escalated   INTEGER             -- NULL for user messages; 0 or 1
);
"""

# Index supports efficient per-session history queries ordered by time.
_CREATE_SESSION_INDEX = """
CREATE INDEX IF NOT EXISTS idx_session_timestamp
    ON messages (session_id, timestamp ASC);
"""


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def init_db(db_path: str = settings.SQLITE_DB_PATH) -> None:
    """Initialise the database, creating the table and index if they don't exist.

    This function is idempotent — calling it on an already-initialised database
    is safe and has no effect (``CREATE IF NOT EXISTS`` semantics).

    Args:
        db_path: File-system path to the SQLite database file.  Defaults to
            ``settings.SQLITE_DB_PATH``.  Pass a custom path (e.g. ``:memory:``
            or a ``tmp_path`` fixture path) in tests to avoid touching the
            production database.
    """
    with sqlite3.connect(db_path) as conn:
        # Create the messages table (no-op if it already exists).
        conn.execute(_CREATE_MESSAGES_TABLE)

        # Create the composite index on (session_id, timestamp) for fast
        # per-session ordered reads (no-op if it already exists).
        conn.execute(_CREATE_SESSION_INDEX)

        conn.commit()


def save_message(
    db_path: str = settings.SQLITE_DB_PATH,
    *,
    session_id: str,
    role: str,
    content: str,
    confidence: Optional[float] = None,
    escalated: Optional[bool] = None,
) -> None:
    """Persist a single conversation message with the current UTC timestamp.

    Args:
        db_path: Path to the SQLite database.  Defaults to
            ``settings.SQLITE_DB_PATH``.
        session_id: Opaque identifier grouping messages into a conversation
            (UUID v4 in normal usage).
        role: Either ``"user"`` or ``"assistant"``.  The table CHECK constraint
            will reject any other value.
        content: Raw message text.
        confidence: Retrieval confidence score in [0.0, 1.0]; ``None`` for
            user messages (Requirement 12.2).
        escalated: Whether the assistant response was escalated; ``None`` for
            user messages (Requirement 12.3).  Stored as SQLite integer 0/1.

    Raises:
        sqlite3.IntegrityError: If ``role`` is not ``"user"`` or ``"assistant"``.
    """
    # Generate ISO-8601 UTC timestamp at insertion time so the DB record is
    # self-contained and sortable without relying on the SQLite clock.
    timestamp: str = datetime.now(tz=timezone.utc).isoformat()

    # Convert bool → int for SQLite (which has no native boolean type);
    # preserve None so NULL is stored for user messages.
    escalated_int: Optional[int] = None if escalated is None else int(escalated)

    with sqlite3.connect(db_path) as conn:
        # Insert one row; parametrised to prevent SQL injection.
        conn.execute(
            """
            INSERT INTO messages (session_id, role, content, timestamp, confidence, escalated)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (session_id, role, content, timestamp, confidence, escalated_int),
        )
        conn.commit()


def get_history(
    db_path: str = settings.SQLITE_DB_PATH,
    *,
    session_id: str,
) -> list[dict]:
    """Return all messages for a session in ascending chronological order.

    Args:
        db_path: Path to the SQLite database.  Defaults to
            ``settings.SQLITE_DB_PATH``.
        session_id: Conversation identifier to filter by.

    Returns:
        A list of message dicts (one per row) ordered oldest-first.  Each dict
        has the keys: ``id``, ``session_id``, ``role``, ``content``,
        ``timestamp``, ``confidence``, ``escalated``.  The ``escalated`` field
        is returned as ``bool | None`` (``None`` for user messages).
        Returns an empty list when no messages exist for the given session.
    """
    with sqlite3.connect(db_path) as conn:
        # Use a row factory so each row is a plain dict instead of a tuple.
        conn.row_factory = sqlite3.Row

        # Select all columns ordered by the indexed (session_id, timestamp) pair.
        cursor = conn.execute(
            """
            SELECT id, session_id, role, content, timestamp, confidence, escalated
            FROM   messages
            WHERE  session_id = ?
            ORDER  BY timestamp ASC
            """,
            (session_id,),
        )

        rows = cursor.fetchall()

    # Convert sqlite3.Row objects to plain dicts; coerce escalated back to bool.
    return [_row_to_dict(row) for row in rows]


def get_last_n_turns(
    db_path: str = settings.SQLITE_DB_PATH,
    *,
    session_id: str,
    n: int,
) -> list[dict]:
    """Return the last *n* complete turn pairs for Response Agent context.

    A *turn* is defined as one user message followed by one assistant message.
    This function returns the ``2 * n`` most recent messages (bounded by
    however many exist) in ascending chronological order, which is the format
    expected by the Response Agent's prompt builder (Requirement 7.3).

    Args:
        db_path: Path to the SQLite database.  Defaults to
            ``settings.SQLITE_DB_PATH``.
        session_id: Conversation identifier to filter by.
        n: Maximum number of turn pairs to return.  If fewer than *n* complete
            pairs exist the full available history is returned.

    Returns:
        A list of up to ``2 * n`` message dicts in ascending chronological
        order, using the same dict schema as :func:`get_history`.  Returns an
        empty list when no messages exist for the session.
    """
    # A "turn" is 1 user + 1 assistant message, so we need at most 2*n rows.
    limit: int = 2 * n

    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row

        # First, grab the last `limit` rows in descending order (most-recent
        # first), then wrap in a subquery to flip back to ascending order so
        # the caller sees oldest-first chronological sequence.
        cursor = conn.execute(
            """
            SELECT id, session_id, role, content, timestamp, confidence, escalated
            FROM (
                SELECT id, session_id, role, content, timestamp, confidence, escalated
                FROM   messages
                WHERE  session_id = ?
                ORDER  BY timestamp DESC
                LIMIT  ?
            ) AS recent
            ORDER BY timestamp ASC
            """,
            (session_id, limit),
        )

        rows = cursor.fetchall()

    return [_row_to_dict(row) for row in rows]


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _row_to_dict(row: sqlite3.Row) -> dict:
    """Convert a :class:`sqlite3.Row` to a plain dict with typed ``escalated``.

    The ``escalated`` column is stored as INTEGER (0/1/NULL) in SQLite.  This
    helper converts it back to ``bool | None`` so callers receive Python-native
    types.

    Args:
        row: A row fetched with ``sqlite3.Row`` as the row factory.

    Returns:
        Dict with keys: ``id``, ``session_id``, ``role``, ``content``,
        ``timestamp``, ``confidence``, ``escalated``.
    """
    d = dict(row)

    # Coerce INTEGER → bool, preserving NULL → None.
    raw_escalated = d.get("escalated")
    d["escalated"] = None if raw_escalated is None else bool(raw_escalated)

    return d
