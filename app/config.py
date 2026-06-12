"""
app/config.py — Centralised application settings.

All configuration values are read from environment variables (or a .env file).
Import the ``settings`` singleton anywhere in the application:

    from app.config import settings, FALLBACK_MESSAGE
"""

from pydantic_settings import BaseSettings, SettingsConfigDict


# ---------------------------------------------------------------------------
# Fallback message
# ---------------------------------------------------------------------------

#: Displayed to the customer whenever the pipeline cannot produce a response.
FALLBACK_MESSAGE: str = (
    "I'm sorry, I was unable to process your request at this time. "
    "Please try again or contact support directly."
)


# ---------------------------------------------------------------------------
# Settings model
# ---------------------------------------------------------------------------

class Settings(BaseSettings):
    """
    Application-wide settings loaded from environment variables or a .env file.

    All fields use sensible defaults so the application starts without requiring
    every variable to be set — except ``OPENAI_API_KEY``, which is mandatory.

    Attributes:
        OPENAI_API_KEY (str): Secret key for authenticating against the OpenAI API.
            No default is provided; the application will raise a validation error
            on startup if this variable is absent.
        OPENAI_MODEL (str): The OpenAI model identifier used for chat completions.
            Defaults to ``"gpt-4o-mini"`` — a cost-effective, capable model.
        ESCALATION_THRESHOLD (float): Minimum confidence score (0.0–1.0) below
            which a query is automatically escalated to a human agent.
            Defaults to ``0.5``. Configurable via the ``ESCALATION_THRESHOLD``
            environment variable (Requirement 4.5).
        MIN_SIMILARITY_THRESHOLD (float): Minimum cosine similarity score a
            retrieved chunk must meet to be included in the result set.
            Defaults to ``0.3``.
        CHROMA_PERSIST_DIR (str): File-system path where ChromaDB persists its
            vector index between restarts. Defaults to ``"./chroma_db"``.
        SQLITE_DB_PATH (str): File-system path for the SQLite conversation-history
            database. Defaults to ``"./conversations.db"``.
        APP_VERSION (str): Semantic version string returned by the ``/health``
            endpoint. Defaults to ``"1.0.0"``.
    """

    # ------------------------------------------------------------------
    # Required fields (no default → raises ValidationError if absent)
    # ------------------------------------------------------------------

    #: OpenAI API key — must be set in the environment or .env file.
    OPENAI_API_KEY: str

    # ------------------------------------------------------------------
    # Optional fields (sensible defaults provided)
    # ------------------------------------------------------------------

    #: OpenAI model identifier used for query classification and response generation.
    OPENAI_MODEL: str = "gpt-4o-mini"

    #: Confidence threshold below which the Escalation Agent routes to a human.
    #: Requirement 4.5 mandates this is configurable via the ESCALATION_THRESHOLD env var.
    ESCALATION_THRESHOLD: float = 0.5

    #: Minimum similarity score (cosine) for a chunk to be included in retrieval results.
    MIN_SIMILARITY_THRESHOLD: float = 0.3

    #: Directory where ChromaDB persists its on-disk vector index.
    CHROMA_PERSIST_DIR: str = "./chroma_db"

    #: SQLite database file path for conversation history persistence.
    SQLITE_DB_PATH: str = "./conversations.db"

    #: Application version string surfaced by the /health endpoint.
    APP_VERSION: str = "1.0.0"

    # ------------------------------------------------------------------
    # Pydantic-settings configuration
    # ------------------------------------------------------------------

    model_config = SettingsConfigDict(
        # Read from a .env file in the working directory; silently skip if absent.
        env_file=".env",
        # Ignore any extra environment variables that are not declared above.
        extra="ignore",
    )


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

#: Shared settings instance — import this throughout the application.
settings: Settings = Settings()
