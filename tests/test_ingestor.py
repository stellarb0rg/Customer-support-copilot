"""
tests/test_ingestor.py — Unit and property-based tests for vectorstore/ingestor.py

Covers:
- Empty text input → chunk_count=0
- Single-chunk document (text that fits in one 500-token window)
- Multi-chunk document (text exceeding 500 tokens, producing multiple chunks)
- Re-ingesting the same filename replaces all prior chunks (Property 13)
- category_hint metadata for all 5 known filenames and the "Other" fallback
- Return shape: {"filename": str, "chunk_count": int}

Feature: ai-customer-support-copilot, Property 13: Reingest deduplication
"""

from __future__ import annotations

import os
import tempfile

# ---------------------------------------------------------------------------
# Ensure OPENAI_API_KEY is set before app.config is imported so that the
# pydantic Settings singleton does not raise a ValidationError in test mode.
# The ingestor only uses tiktoken, sentence-transformers, and chromadb —
# no actual OpenAI calls are made during these tests.
# ---------------------------------------------------------------------------
os.environ.setdefault("OPENAI_API_KEY", "sk-test-placeholder")

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from vectorstore.ingestor import CATEGORY_HINT_MAP, ingest_document
from vectorstore.store import get_all_ids_by_filename, get_collection

# ---------------------------------------------------------------------------
# Hypothesis profile
# ---------------------------------------------------------------------------

settings.register_profile(
    "ci",
    max_examples=50,
    suppress_health_check=[HealthCheck.too_slow],
    deadline=None,  # ML model inference; disable timing deadline
)
settings.load_profile("ci")


# ---------------------------------------------------------------------------
# Fixture: isolated temporary ChromaDB directory
# ---------------------------------------------------------------------------

@pytest.fixture()
def tmp_chroma(tmp_path: "pathlib.Path") -> str:
    """
    Return a temporary directory path for an ephemeral ChromaDB instance.

    ``tmp_path`` is a pytest built-in fixture that provides a per-test
    temporary directory that is automatically cleaned up after each test.
    """
    return str(tmp_path)


# ---------------------------------------------------------------------------
# Helper: count stored chunks for a filename
# ---------------------------------------------------------------------------

def _count_stored_chunks(filename: str, chroma_path: str) -> int:
    """Return the number of chunks currently stored for *filename*."""
    return len(get_all_ids_by_filename(filename, chroma_path=chroma_path))


def _get_chunk_metadatas(filename: str, chroma_path: str) -> list[dict]:
    """Return the metadata dicts for all stored chunks of *filename*."""
    collection = get_collection(chroma_path)
    results = collection.get(
        where={"source_document": filename},
        include=["metadatas"],
    )
    return results.get("metadatas", [])


# ---------------------------------------------------------------------------
# Unit tests — return shape and basic behaviour
# ---------------------------------------------------------------------------

class TestIngestDocumentReturnShape:
    """Verify the return value shape and types of ingest_document."""

    def test_returns_dict_with_required_keys(self, tmp_chroma: str):
        """ingest_document must return a dict with 'filename' and 'chunk_count'."""
        result = ingest_document("test.txt", "Hello world.", chroma_path=tmp_chroma)
        assert isinstance(result, dict)
        assert "filename" in result
        assert "chunk_count" in result

    def test_filename_echoed_back(self, tmp_chroma: str):
        """The returned 'filename' must equal the input filename."""
        filename = "my_doc.txt"
        result = ingest_document(filename, "Some text.", chroma_path=tmp_chroma)
        assert result["filename"] == filename

    def test_chunk_count_is_int(self, tmp_chroma: str):
        """The returned 'chunk_count' must be an integer."""
        result = ingest_document("doc.txt", "Some text.", chroma_path=tmp_chroma)
        assert isinstance(result["chunk_count"], int)


# ---------------------------------------------------------------------------
# Unit tests — empty text
# ---------------------------------------------------------------------------

class TestEmptyTextIngestion:
    """Empty text should produce zero chunks and still return a valid result."""

    def test_empty_string_returns_chunk_count_zero(self, tmp_chroma: str):
        """ingest_document('', ...) must return chunk_count=0."""
        result = ingest_document("empty.txt", "", chroma_path=tmp_chroma)
        assert result["chunk_count"] == 0

    def test_empty_string_stores_nothing(self, tmp_chroma: str):
        """No chunks should be stored in ChromaDB for an empty document."""
        ingest_document("empty.txt", "", chroma_path=tmp_chroma)
        assert _count_stored_chunks("empty.txt", tmp_chroma) == 0

    def test_whitespace_only_still_returns_valid_result(self, tmp_chroma: str):
        """
        Whitespace-only text is tokenized by cl100k_base (whitespace chars map
        to real tokens), so chunk_count may be >= 0.  The important guarantee
        is that ingest_document does not raise and returns the expected shape.
        """
        result = ingest_document("ws.txt", "   \n\t  ", chroma_path=tmp_chroma)
        assert isinstance(result, dict)
        assert result["filename"] == "ws.txt"
        assert isinstance(result["chunk_count"], int)
        assert result["chunk_count"] >= 0


# ---------------------------------------------------------------------------
# Unit tests — single chunk
# ---------------------------------------------------------------------------

class TestSingleChunkIngestion:
    """A short text that fits in one 500-token window produces exactly 1 chunk."""

    def test_short_text_produces_one_chunk(self, tmp_chroma: str):
        """A brief sentence (well under 500 tokens) → chunk_count=1."""
        text = "Please process my refund as soon as possible."
        result = ingest_document("refund_policy.txt", text, chroma_path=tmp_chroma)
        assert result["chunk_count"] == 1

    def test_single_chunk_stored_in_db(self, tmp_chroma: str):
        """Exactly one chunk should be present in ChromaDB after ingestion."""
        text = "Return window is 30 days from purchase date."
        ingest_document("refund_policy.txt", text, chroma_path=tmp_chroma)
        assert _count_stored_chunks("refund_policy.txt", tmp_chroma) == 1

    def test_single_chunk_id_format(self, tmp_chroma: str):
        """The stored chunk ID must follow the '{filename}_chunk_0' pattern."""
        filename = "refund_policy.txt"
        text = "Refunds are accepted within 30 days."
        ingest_document(filename, text, chroma_path=tmp_chroma)

        collection = get_collection(tmp_chroma)
        results = collection.get(where={"source_document": filename}, include=[])
        ids = results.get("ids", [])

        assert ids == [f"{filename}_chunk_0"]


# ---------------------------------------------------------------------------
# Unit tests — multi-chunk document
# ---------------------------------------------------------------------------

class TestMultiChunkIngestion:
    """A long document should be split into multiple overlapping chunks."""

    def _make_long_text(self, approx_tokens: int = 1200) -> str:
        """
        Build a synthetic text of approximately *approx_tokens* tokens.

        tiktoken's cl100k_base encodes most common English words as single tokens,
        so repeating a ~10-word sentence many times is a reliable way to generate
        a text with a predictable token count.
        """
        sentence = "This is a test sentence with exactly ten words in it. "
        # ~10 tokens per sentence; repeat to exceed the 500-token chunk boundary.
        repeat = approx_tokens // 10 + 1
        return sentence * repeat

    def test_long_text_produces_multiple_chunks(self, tmp_chroma: str):
        """A ~1200-token document should produce more than one chunk."""
        text = self._make_long_text(1200)
        result = ingest_document("shipping_policy.txt", text, chroma_path=tmp_chroma)
        assert result["chunk_count"] > 1

    def test_chunk_count_matches_stored_count(self, tmp_chroma: str):
        """chunk_count in the return value must equal the number of stored IDs."""
        text = self._make_long_text(1200)
        result = ingest_document("shipping_policy.txt", text, chroma_path=tmp_chroma)
        stored = _count_stored_chunks("shipping_policy.txt", tmp_chroma)
        assert result["chunk_count"] == stored

    def test_chunk_ids_are_sequential(self, tmp_chroma: str):
        """Chunk IDs must be sequential: filename_chunk_0, _chunk_1, …"""
        filename = "product_catalog.txt"
        text = self._make_long_text(1200)
        result = ingest_document(filename, text, chroma_path=tmp_chroma)
        n = result["chunk_count"]

        expected_ids = {f"{filename}_chunk_{i}" for i in range(n)}
        stored_ids = set(get_all_ids_by_filename(filename, chroma_path=tmp_chroma))
        assert stored_ids == expected_ids

    def test_chunk_metadata_has_required_keys(self, tmp_chroma: str):
        """Every stored chunk must carry source_document, chunk_index, category_hint, token_count."""
        filename = "product_catalog.txt"
        text = self._make_long_text(600)
        ingest_document(filename, text, chroma_path=tmp_chroma)

        metadatas = _get_chunk_metadatas(filename, tmp_chroma)
        assert len(metadatas) > 0

        for meta in metadatas:
            assert "source_document" in meta, "Missing 'source_document' in metadata"
            assert "chunk_index" in meta, "Missing 'chunk_index' in metadata"
            assert "category_hint" in meta, "Missing 'category_hint' in metadata"
            assert "token_count" in meta, "Missing 'token_count' in metadata"


# ---------------------------------------------------------------------------
# Unit tests — category_hint metadata
# ---------------------------------------------------------------------------

class TestCategoryHintAssignment:
    """category_hint must be derived correctly from the filename mapping."""

    @pytest.mark.parametrize("filename,expected_hint", list(CATEGORY_HINT_MAP.items()))
    def test_known_filename_gets_correct_hint(
        self, filename: str, expected_hint: str, tmp_chroma: str
    ):
        """
        Each of the 5 well-known filenames must receive its designated
        category_hint in every stored chunk's metadata.
        """
        text = f"Sample content for {filename}."
        ingest_document(filename, text, chroma_path=tmp_chroma)

        metadatas = _get_chunk_metadatas(filename, tmp_chroma)
        assert len(metadatas) >= 1, f"Expected at least one chunk for {filename!r}"

        for meta in metadatas:
            assert meta["category_hint"] == expected_hint, (
                f"Expected category_hint={expected_hint!r} for {filename!r}, "
                f"got {meta['category_hint']!r}"
            )

    def test_unknown_filename_gets_other_hint(self, tmp_chroma: str):
        """A filename not in the mapping should receive the 'Other' category hint."""
        filename = "random_document.txt"
        text = "Some content about an unknown topic."
        ingest_document(filename, text, chroma_path=tmp_chroma)

        metadatas = _get_chunk_metadatas(filename, tmp_chroma)
        assert len(metadatas) >= 1

        for meta in metadatas:
            assert meta["category_hint"] == "Other", (
                f"Expected 'Other' for unknown file, got {meta['category_hint']!r}"
            )

    def test_all_five_known_filenames_covered(self):
        """Smoke check: CATEGORY_HINT_MAP must contain exactly the 5 known filenames."""
        expected_filenames = {
            "refund_policy.txt",
            "shipping_policy.txt",
            "product_catalog.txt",
            "account_management_guide.txt",
            "technical_troubleshooting_guide.txt",
        }
        assert set(CATEGORY_HINT_MAP.keys()) == expected_filenames


# ---------------------------------------------------------------------------
# Unit tests — deduplication (re-ingestion replaces old chunks)
# ---------------------------------------------------------------------------

class TestReIngestionDeduplication:
    """
    Re-ingesting the same filename must remove all prior chunks before inserting
    the new ones — no duplicates should accumulate.
    """

    def test_reingest_replaces_chunks(self, tmp_chroma: str):
        """After two ingestions of the same filename, only the second set remains."""
        filename = "refund_policy.txt"
        text_v1 = "Version 1: Refunds processed within 7 days."
        text_v2 = "Version 2: Refunds processed within 14 days."

        result_v1 = ingest_document(filename, text_v1, chroma_path=tmp_chroma)
        result_v2 = ingest_document(filename, text_v2, chroma_path=tmp_chroma)

        # The total stored count must equal v2's chunk_count, not v1+v2.
        stored = _count_stored_chunks(filename, tmp_chroma)
        assert stored == result_v2["chunk_count"], (
            f"Expected {result_v2['chunk_count']} chunks after re-ingest, "
            f"but found {stored} (v1 had {result_v1['chunk_count']} chunks)."
        )

    def test_reingest_content_reflects_new_text(self, tmp_chroma: str):
        """The stored document text after re-ingestion must be from the new content."""
        filename = "shipping_policy.txt"
        unique_marker_v2 = "UNIQUEMARKER_V2_ONLY"

        ingest_document(filename, "Old content about shipping.", chroma_path=tmp_chroma)
        ingest_document(filename, f"New content: {unique_marker_v2}", chroma_path=tmp_chroma)

        # Retrieve stored documents and confirm the v2 marker is present.
        collection = get_collection(tmp_chroma)
        results = collection.get(
            where={"source_document": filename},
            include=["documents"],
        )
        documents: list[str] = results.get("documents", [])

        assert any(unique_marker_v2 in doc for doc in documents), (
            "After re-ingestion, the stored documents should contain new content only."
        )

    def test_multiple_reingests_no_accumulation(self, tmp_chroma: str):
        """Ingesting the same file N times should leave exactly one set of chunks."""
        filename = "account_management_guide.txt"
        text = "Account management guide content here."

        for _ in range(5):
            result = ingest_document(filename, text, chroma_path=tmp_chroma)

        stored = _count_stored_chunks(filename, tmp_chroma)
        assert stored == result["chunk_count"], (
            f"After 5 re-ingests, expected {result['chunk_count']} chunks, got {stored}."
        )


# ---------------------------------------------------------------------------
# Property-based tests — Property 13: Reingest deduplication
# ---------------------------------------------------------------------------

class TestReIngestDeduplicationProperty:
    """
    Property 13: Reingest of same filename produces no duplicate chunks.

    For any document filename that is ingested twice (with potentially different
    content), the Vector Store SHALL contain exactly the chunks from the second
    ingestion for that filename — no chunks from the first ingestion SHALL remain.

    **Validates: Requirements 6.3**
    # Feature: ai-customer-support-copilot, Property 13: Reingest deduplication
    """

    @given(
        text_v1=st.text(min_size=1, max_size=800),
        text_v2=st.text(min_size=1, max_size=800),
    )
    @settings(
        max_examples=50,
        suppress_health_check=[HealthCheck.too_slow],
        deadline=None,
    )
    def test_reingest_chunk_count_matches_second_ingest(
        self,
        text_v1: str,
        text_v2: str,
    ):
        """
        Property 13 — for any two text inputs, after ingesting text_v1 and then
        text_v2 under the same filename, the number of stored chunks SHALL equal
        the chunk_count returned by the second ingestion (not the sum of both).

        **Validates: Requirements 6.3**
        """
        filename = "prop13_test.txt"

        # Use a dedicated temp directory for each hypothesis example so
        # state does not leak between runs.
        with tempfile.TemporaryDirectory() as tmp_dir:
            # First ingestion.
            ingest_document(filename, text_v1, chroma_path=tmp_dir)

            # Second ingestion (may have different content / chunk count).
            result_v2 = ingest_document(filename, text_v2, chroma_path=tmp_dir)

            # The store must contain exactly the second ingestion's chunks.
            stored = _count_stored_chunks(filename, tmp_dir)
            assert stored == result_v2["chunk_count"], (
                f"After re-ingest, stored={stored} but chunk_count={result_v2['chunk_count']}. "
                f"text_v1={text_v1!r:.60}, text_v2={text_v2!r:.60}"
            )
