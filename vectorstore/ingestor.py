"""
vectorstore/ingestor.py — Document chunking and ingestion pipeline.

Accepts a filename and raw text, splits the text into overlapping token-based
chunks using tiktoken's ``cl100k_base`` encoding, assigns category-hint metadata
from a filename→category mapping, embeds each chunk using SentenceTransformers,
and persists the chunks to ChromaDB after first removing any pre-existing chunks
for the same filename (deduplication).

Public API::

    from vectorstore.ingestor import ingest_document

    result = ingest_document("refund_policy.txt", raw_text)
    # → {"filename": "refund_policy.txt", "chunk_count": 12}
"""

from __future__ import annotations

import logging
from typing import Any

import tiktoken

from app.config import settings
from vectorstore.embedder import embed_batch
from vectorstore.store import add_chunks, delete_by_filename

# ---------------------------------------------------------------------------
# Module-level logger
# ---------------------------------------------------------------------------

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

#: tiktoken encoding used for token-aware chunking (GPT-4 / GPT-4o tokeniser).
_ENCODING_NAME: str = "cl100k_base"

#: Maximum number of tokens per chunk.
_CHUNK_SIZE: int = 500

#: Number of tokens that overlap between consecutive chunks.
_CHUNK_OVERLAP: int = 50

#: Mapping from well-known document filenames to their canonical category hints.
#: Used to populate the ``category_hint`` metadata field on every chunk so the
#: Retrieval Agent can filter by document type during similarity search.
CATEGORY_HINT_MAP: dict[str, str] = {
    "refund_policy.txt": "Refund_Request",
    "shipping_policy.txt": "Shipping_Question",
    "product_catalog.txt": "Product_Information",
    "account_management_guide.txt": "Account_Issue",
    "technical_troubleshooting_guide.txt": "Technical_Issue",
}

#: Fallback category hint for filenames not found in ``CATEGORY_HINT_MAP``.
_DEFAULT_CATEGORY_HINT: str = "Other"


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _chunk_text(text: str, encoding: tiktoken.Encoding) -> list[str]:
    """
    Split *text* into overlapping token-based chunks.

    Uses a sliding-window approach:

    1. Encode the full text into a token list once.
    2. Advance the window start by ``(_CHUNK_SIZE - _CHUNK_OVERLAP)`` tokens
       on each iteration so consecutive chunks share ``_CHUNK_OVERLAP`` tokens.
    3. Decode each token slice back to a UTF-8 string.

    Args:
        text: The raw document text to split.  May be empty.
        encoding: A ``tiktoken.Encoding`` instance (``cl100k_base``).

    Returns:
        An ordered list of chunk strings.  Returns an empty list when *text*
        has zero tokens after encoding.
    """
    # Encode the entire document into tokens once — avoids repeated encoding
    # overhead on the inner loop.
    tokens: list[int] = encoding.encode(text)

    # No tokens → nothing to chunk.
    if not tokens:
        return []

    chunks: list[str] = []
    start: int = 0

    # Slide the window across the token list.
    while start < len(tokens):
        # Take a slice of up to _CHUNK_SIZE tokens from the current position.
        end: int = start + _CHUNK_SIZE
        chunk_tokens: list[int] = tokens[start:end]

        # Decode the token slice back to a plain string and record it.
        chunk_text: str = encoding.decode(chunk_tokens)
        chunks.append(chunk_text)

        # Advance by (chunk_size - overlap) so the next chunk overlaps this
        # one by _CHUNK_OVERLAP tokens, preserving cross-boundary context.
        step: int = _CHUNK_SIZE - _CHUNK_OVERLAP
        start += step

    return chunks


def _get_category_hint(filename: str) -> str:
    """
    Resolve the category hint for *filename* using the static mapping table.

    Performs an exact match against ``CATEGORY_HINT_MAP`` and falls back to
    ``"Other"`` for any filename not listed in the map.

    Args:
        filename: The base filename (e.g. ``"refund_policy.txt"``).

    Returns:
        A category hint string such as ``"Refund_Request"`` or ``"Other"``.
    """
    # Look up the filename in the mapping; return the default for unknown files.
    return CATEGORY_HINT_MAP.get(filename, _DEFAULT_CATEGORY_HINT)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def ingest_document(
    filename: str,
    text: str,
    chroma_path: str = settings.CHROMA_PERSIST_DIR,
) -> dict[str, Any]:
    """
    Chunk, embed, and store a document in ChromaDB.

    The pipeline follows these steps:

    1. **Deduplicate** — delete all existing chunks for *filename* from the
       collection so re-ingesting the same file does not create duplicates.
    2. **Chunk** — split *text* into overlapping token windows of at most
       ``_CHUNK_SIZE`` (500) tokens with ``_CHUNK_OVERLAP`` (50) token overlap,
       using the ``cl100k_base`` tiktoken encoding.
    3. **Assign metadata** — derive the ``category_hint`` from the filename
       mapping; attach ``source_document``, ``chunk_index``, and ``token_count``.
    4. **Embed** — call :func:`vectorstore.embedder.embed_batch` in a single
       forward pass to produce 384-dimensional vectors for all chunks.
    5. **Store** — call :func:`vectorstore.store.add_chunks` to persist all
       chunk documents, embeddings, and metadata to ChromaDB.

    Args:
        filename: Base filename of the source document, e.g.
            ``"refund_policy.txt"``.  Used as the ``source_document`` metadata
            value and to derive the chunk IDs and category hint.
        text: The full raw text content of the document.  May be empty, in
            which case no chunks are created and the function returns with
            ``chunk_count=0``.
        chroma_path: File-system path for ChromaDB persistence.  Defaults to
            :attr:`app.config.Settings.CHROMA_PERSIST_DIR`.  Pass a temporary
            directory path in tests to avoid polluting the production store.

    Returns:
        A dict with two keys:

        - ``"filename"`` (str): The *filename* argument echoed back.
        - ``"chunk_count"`` (int): The number of chunks inserted (0 for empty
          documents).

    Raises:
        RuntimeError: If embedding or ChromaDB persistence fails.  The caller
            (typically the FastAPI ``/ingest`` route) is responsible for
            translating this into an HTTP 503 response.

    Example::

        result = ingest_document("refund_policy.txt", raw_text)
        # → {"filename": "refund_policy.txt", "chunk_count": 12}
    """
    logger.info("Starting ingestion for filename=%r, text_length=%d", filename, len(text))

    # ------------------------------------------------------------------
    # Step 1: Deduplication — remove any pre-existing chunks for this file.
    # This ensures re-ingesting the same filename always replaces old data
    # rather than accumulating duplicate chunks (Requirement 6.3).
    # ------------------------------------------------------------------
    delete_by_filename(filename, chroma_path=chroma_path)
    logger.debug("Deleted existing chunks for %r before re-ingestion.", filename)

    # ------------------------------------------------------------------
    # Step 2: Initialise the tiktoken encoder and split the document into
    # token-bounded chunks with overlap.
    # ------------------------------------------------------------------
    encoding: tiktoken.Encoding = tiktoken.get_encoding(_ENCODING_NAME)
    chunk_texts: list[str] = _chunk_text(text, encoding)

    # Short-circuit for empty documents — nothing to embed or store.
    if not chunk_texts:
        logger.info("No chunks produced for %r (empty or whitespace-only text).", filename)
        return {"filename": filename, "chunk_count": 0}

    # ------------------------------------------------------------------
    # Step 3: Resolve category_hint from the filename mapping.
    # Documents listed in CATEGORY_HINT_MAP get their designated hint;
    # all other files default to "Other".
    # ------------------------------------------------------------------
    category_hint: str = _get_category_hint(filename)
    logger.debug("Assigned category_hint=%r to filename=%r", category_hint, filename)

    # ------------------------------------------------------------------
    # Step 4: Embed all chunk texts in a single batch for efficiency.
    # embed_batch returns a list[list[float]] of shape (n_chunks, 384).
    # ------------------------------------------------------------------
    embeddings: list[list[float]] = embed_batch(chunk_texts)

    # ------------------------------------------------------------------
    # Step 5: Build the list of chunk dicts and persist to ChromaDB.
    # Each chunk receives:
    #   id              → "{filename}_chunk_{index}"
    #   document        → raw chunk text
    #   embedding       → 384-dim float vector
    #   metadata        → source_document, chunk_index, category_hint, token_count
    # ------------------------------------------------------------------
    chunks: list[dict[str, Any]] = []
    for chunk_index, (chunk_text_content, embedding) in enumerate(
        zip(chunk_texts, embeddings)
    ):
        # Count tokens in this specific chunk for the metadata field.
        token_count: int = len(encoding.encode(chunk_text_content))

        chunks.append(
            {
                # Unique, stable ID combining filename and position.
                "id": f"{filename}_chunk_{chunk_index}",
                # Raw text content stored in the collection for citation retrieval.
                "document": chunk_text_content,
                # 384-dimensional semantic embedding for similarity search.
                "embedding": embedding,
                # Metadata enables filtered retrieval and provenance tracking.
                "metadata": {
                    "source_document": filename,
                    "chunk_index": chunk_index,
                    # Derived from filename; used by Retrieval Agent for category filtering.
                    "category_hint": category_hint,
                    # Informational — records actual tokens in this chunk.
                    "token_count": token_count,
                },
            }
        )

    # Persist all chunks to ChromaDB in one batch call.
    add_chunks(chunks, chroma_path=chroma_path)

    logger.info(
        "Ingestion complete for %r: %d chunk(s) stored (category_hint=%r).",
        filename,
        len(chunks),
        category_hint,
    )

    return {"filename": filename, "chunk_count": len(chunks)}
