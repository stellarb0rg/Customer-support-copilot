"""
app/dependencies.py — FastAPI dependency injection providers.

Why dependency injection?
-------------------------
FastAPI's ``Depends()`` mechanism lets routes declare their external
dependencies (database path, vector-store path, etc.) as function parameters
rather than importing globals directly.  This decoupling is critical for
testability: tests can override these dependencies via
``app.dependency_overrides`` to redirect I/O to temporary, in-memory, or
fixture-controlled resources — without touching production paths and without
requiring monkeypatching.

Typical production usage (inside a route)::

    from fastapi import Depends
    from app.dependencies import get_db_path, get_chroma_path

    @router.get("/history/{session_id}")
    def get_history(
        session_id: str,
        db_path: str = Depends(get_db_path),
    ):
        return load_history(db_path, session_id=session_id)

Overriding in tests::

    from app.dependencies import get_db_path

    def override_db_path() -> str:
        return str(tmp_path / "test.db")

    app.dependency_overrides[get_db_path] = override_db_path

Requirements: 8.1, 8.2, 12.1, 12.2
"""

from app.config import settings


# ---------------------------------------------------------------------------
# Database dependency
# ---------------------------------------------------------------------------


def get_db_path() -> str:
    """Return the file-system path to the SQLite conversation-history database.

    In production this resolves to ``settings.SQLITE_DB_PATH`` (defaulting to
    ``"./conversations.db"`` unless overridden by the ``SQLITE_DB_PATH``
    environment variable).

    In tests, override this dependency via ``app.dependency_overrides`` to
    point at a temporary file path or ``:memory:``, keeping the production
    database untouched::

        app.dependency_overrides[get_db_path] = lambda: ":memory:"

    Returns:
        str: Absolute or relative path to the SQLite ``.db`` file.
    """
    return settings.SQLITE_DB_PATH


# ---------------------------------------------------------------------------
# Vector-store dependency
# ---------------------------------------------------------------------------


def get_chroma_path() -> str:
    """Return the file-system directory where ChromaDB persists its vector index.

    In production this resolves to ``settings.CHROMA_PERSIST_DIR`` (defaulting
    to ``"./chroma_db"`` unless overridden by the ``CHROMA_PERSIST_DIR``
    environment variable).

    In tests, override this dependency via ``app.dependency_overrides`` to
    point at a temporary directory, ensuring each test run gets an isolated,
    clean vector store::

        app.dependency_overrides[get_chroma_path] = lambda: str(tmp_path / "chroma")

    Returns:
        str: Path to the ChromaDB persistence directory.
    """
    return settings.CHROMA_PERSIST_DIR
