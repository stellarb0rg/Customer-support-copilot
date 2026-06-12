"""
vectorstore/embedder.py — SentenceTransformers embedding wrapper.

Provides a singleton model instance for the ``all-MiniLM-L6-v2`` model and
exposes two public functions for embedding single texts or batches of texts.
All embeddings are 384-dimensional float vectors.

Usage::

    from vectorstore.embedder import embed_text, embed_batch

    vector: list[float] = embed_text("How do I return an item?")
    vectors: list[list[float]] = embed_batch(["query one", "query two"])
"""

from __future__ import annotations

from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

#: The SentenceTransformers model identifier used throughout the application.
#: all-MiniLM-L6-v2 produces 384-dimensional cosine-similarity-optimised vectors.
_MODEL_NAME: str = "all-MiniLM-L6-v2"

#: Expected embedding dimensionality for all-MiniLM-L6-v2.
EMBEDDING_DIM: int = 384


# ---------------------------------------------------------------------------
# Singleton model loader
# ---------------------------------------------------------------------------

class _EmbedderSingleton:
    """
    Lazy singleton that holds the loaded SentenceTransformer model.

    The model is downloaded (on first use) and cached in memory for the
    lifetime of the process.  Subsequent calls to :func:`embed_text` and
    :func:`embed_batch` reuse the same model instance without reloading it.
    """

    _instance: "_EmbedderSingleton | None" = None
    _model: SentenceTransformer | None = None

    def __new__(cls) -> "_EmbedderSingleton":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    @property
    def model(self) -> SentenceTransformer:
        """
        Return the loaded SentenceTransformer model, loading it on first access.

        Raises:
            RuntimeError: If the model cannot be loaded (e.g. missing network
                access on first download or corrupted cache).
        """
        if self._model is None:
            try:
                # Load the model once and cache it on the singleton instance.
                # all-MiniLM-L6-v2 is ~90 MB and is downloaded on first use
                # then served from the local HuggingFace cache on all subsequent runs.
                self._model = SentenceTransformer(_MODEL_NAME)
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to load SentenceTransformer model '{_MODEL_NAME}': {exc}"
                ) from exc
        return self._model


# Module-level singleton instance — constructed once at import time.
_embedder = _EmbedderSingleton()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def embed_text(text: str) -> list[float]:
    """
    Embed a single text string into a 384-dimensional float vector.

    Uses the ``all-MiniLM-L6-v2`` model via the module-level singleton so
    that the model is never reloaded between calls.

    Args:
        text: The input string to embed.  Must be a non-empty string.

    Returns:
        A list of exactly 384 floats representing the semantic embedding of
        ``text`` in cosine-similarity-optimised space.

    Raises:
        ValueError: If ``text`` is not a string.
        RuntimeError: If the model is unavailable or encoding fails.

    Example::

        vector = embed_text("How do I return an item?")
        assert len(vector) == 384
    """
    if not isinstance(text, str):
        raise ValueError(
            f"embed_text expects a str, got {type(text).__name__!r}."
        )

    try:
        # Encode the single string; convert_to_numpy=True returns a numpy array
        # which we then convert to a plain Python list of floats.
        embedding = _embedder.model.encode(text, convert_to_numpy=True)
        return embedding.tolist()
    except Exception as exc:
        raise RuntimeError(
            f"Failed to embed text with model '{_MODEL_NAME}': {exc}"
        ) from exc


def embed_batch(texts: list[str]) -> list[list[float]]:
    """
    Embed a list of text strings into a list of 384-dimensional float vectors.

    Processes all texts in a single forward pass for efficiency.  The returned
    list preserves the input order: ``result[i]`` is the embedding of ``texts[i]``.

    Args:
        texts: A list of strings to embed.  May be empty, in which case an
            empty list is returned immediately without calling the model.

    Returns:
        A list of lists of floats, where each inner list has exactly 384
        elements.  The outer list has the same length as ``texts``.

    Raises:
        ValueError: If ``texts`` is not a list, or if any element is not a str.
        RuntimeError: If the model is unavailable or encoding fails.

    Example::

        vectors = embed_batch(["query one", "query two"])
        assert len(vectors) == 2
        assert all(len(v) == 384 for v in vectors)
    """
    if not isinstance(texts, list):
        raise ValueError(
            f"embed_batch expects a list[str], got {type(texts).__name__!r}."
        )

    # Validate every element up-front so failures are caught before model inference.
    for i, item in enumerate(texts):
        if not isinstance(item, str):
            raise ValueError(
                f"embed_batch: element at index {i} must be str, "
                f"got {type(item).__name__!r}."
            )

    # Short-circuit for empty input — no model call needed.
    if not texts:
        return []

    try:
        # Batch-encode all texts in a single forward pass for efficiency.
        # batch_size defaults to 32 inside SentenceTransformer; convert_to_numpy
        # returns a 2-D numpy array of shape (len(texts), 384).
        embeddings = _embedder.model.encode(texts, convert_to_numpy=True)
        # Convert each row to a plain Python list[float].
        return [row.tolist() for row in embeddings]
    except Exception as exc:
        raise RuntimeError(
            f"Failed to embed batch of {len(texts)} texts with model "
            f"'{_MODEL_NAME}': {exc}"
        ) from exc
