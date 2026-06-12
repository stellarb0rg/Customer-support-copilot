"""
tests/test_embedder.py — Unit and property-based tests for vectorstore/embedder.py

Covers:
- embed_text: single-string embedding, dimensionality, type, error handling
- embed_batch: batch embedding, dimensionality, empty input, error handling
- Property 14: Embedding dimensionality is exactly 384 for all text inputs

Feature: ai-customer-support-copilot, Property 14: Embedding dimensionality
"""

from __future__ import annotations

import pytest
from hypothesis import given, settings, HealthCheck
from hypothesis import strategies as st

from vectorstore.embedder import (
    EMBEDDING_DIM,
    embed_batch,
    embed_text,
)

# ---------------------------------------------------------------------------
# Hypothesis profile
# ---------------------------------------------------------------------------

settings.register_profile(
    "ci",
    max_examples=100,
    suppress_health_check=[HealthCheck.too_slow],
)
settings.load_profile("ci")


# ---------------------------------------------------------------------------
# Unit tests — embed_text
# ---------------------------------------------------------------------------

class TestEmbedText:
    """Unit tests for the embed_text() function."""

    def test_returns_list(self):
        """embed_text must return a list."""
        result = embed_text("Hello world")
        assert isinstance(result, list)

    def test_dimensionality(self):
        """embed_text must return exactly 384 floats."""
        result = embed_text("Hello world")
        assert len(result) == EMBEDDING_DIM

    def test_all_floats(self):
        """Every element in the returned vector must be a float."""
        result = embed_text("test input")
        assert all(isinstance(v, float) for v in result)

    def test_short_text(self):
        """A very short text (single character) must still produce 384 dims."""
        result = embed_text("a")
        assert len(result) == EMBEDDING_DIM

    def test_long_text(self):
        """A longer paragraph must produce exactly 384 dims."""
        text = "word " * 400  # ~400 tokens
        result = embed_text(text)
        assert len(result) == EMBEDDING_DIM

    def test_different_texts_produce_different_vectors(self):
        """Semantically different texts should yield distinct vectors."""
        v1 = embed_text("How do I return an item?")
        v2 = embed_text("The weather is nice today.")
        assert v1 != v2

    def test_same_text_produces_same_vector(self):
        """The same text must always produce the same vector (deterministic)."""
        text = "consistent embedding check"
        v1 = embed_text(text)
        v2 = embed_text(text)
        assert v1 == v2

    def test_raises_on_non_string(self):
        """embed_text must raise ValueError when given a non-string."""
        with pytest.raises(ValueError, match="embed_text expects a str"):
            embed_text(42)  # type: ignore[arg-type]

    def test_raises_on_none(self):
        """embed_text must raise ValueError when given None."""
        with pytest.raises(ValueError, match="embed_text expects a str"):
            embed_text(None)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Unit tests — embed_batch
# ---------------------------------------------------------------------------

class TestEmbedBatch:
    """Unit tests for the embed_batch() function."""

    def test_empty_list_returns_empty(self):
        """embed_batch([]) must return an empty list without calling the model."""
        result = embed_batch([])
        assert result == []

    def test_single_item_batch(self):
        """A batch of one item should yield a list with one 384-dim vector."""
        result = embed_batch(["single item"])
        assert len(result) == 1
        assert len(result[0]) == EMBEDDING_DIM

    def test_multi_item_batch_length(self):
        """The returned list must have the same length as the input list."""
        texts = ["first", "second", "third"]
        result = embed_batch(texts)
        assert len(result) == len(texts)

    def test_multi_item_batch_dimensionality(self):
        """Every vector in a multi-item batch must be 384-dimensional."""
        texts = ["alpha", "beta", "gamma", "delta"]
        result = embed_batch(texts)
        assert all(len(v) == EMBEDDING_DIM for v in result)

    def test_all_elements_are_float_lists(self):
        """Each inner list must contain only floats."""
        result = embed_batch(["foo", "bar"])
        for vec in result:
            assert all(isinstance(v, float) for v in vec)

    def test_order_preserved(self):
        """
        Batch output order must match input order.

        SentenceTransformers may produce tiny floating-point differences between
        a batch call and individual calls (different numerical paths through the
        model); we verify order by checking cosine similarity rather than exact
        equality.  The vector for texts[0] in the batch must be closer to the
        single embedding of texts[0] than to any other element.
        """
        import math

        def cosine_sim(a: list[float], b: list[float]) -> float:
            dot = sum(x * y for x, y in zip(a, b))
            mag_a = math.sqrt(sum(x * x for x in a))
            mag_b = math.sqrt(sum(x * x for x in b))
            return dot / (mag_a * mag_b) if mag_a and mag_b else 0.0

        texts = ["How do I return an item?", "Tell me about shipping."]
        batch_result = embed_batch(texts)
        single_results = [embed_text(t) for t in texts]

        # Each batch vector should be most similar to its own single-encode result.
        for i, (b_vec, s_vec) in enumerate(zip(batch_result, single_results)):
            sim_self = cosine_sim(b_vec, s_vec)
            for j, other_s_vec in enumerate(single_results):
                if j != i:
                    sim_other = cosine_sim(b_vec, other_s_vec)
                    assert sim_self > sim_other, (
                        f"Batch vector at index {i} is not closest to its own "
                        f"single-encode result (sim_self={sim_self:.4f}, "
                        f"sim_other[{j}]={sim_other:.4f})"
                    )

    def test_raises_on_non_list(self):
        """embed_batch must raise ValueError when given a non-list."""
        with pytest.raises(ValueError, match="embed_batch expects a list"):
            embed_batch("not a list")  # type: ignore[arg-type]

    def test_raises_when_element_is_not_string(self):
        """embed_batch must raise ValueError when any element is not a str."""
        with pytest.raises(ValueError, match="must be str"):
            embed_batch(["valid", 42])  # type: ignore[arg-type]

    def test_raises_on_none_element(self):
        """embed_batch must raise ValueError when an element is None."""
        with pytest.raises(ValueError, match="must be str"):
            embed_batch(["valid", None])  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Property-based tests — Property 14
# ---------------------------------------------------------------------------

class TestEmbeddingDimensionalityProperty:
    """
    Property 14: Embeddings have consistent 384-dimensional output for all text inputs.

    For any text string (whether a document chunk or a query), the Embedder SHALL
    return a vector of exactly 384 float values; the dimensionality SHALL be
    identical for chunk texts and query texts.

    **Validates: Requirements 10.1, 10.4**
    # Feature: ai-customer-support-copilot, Property 14: Embedding dimensionality
    """

    @given(st.text(min_size=1, max_size=2000))
    @settings(
        max_examples=100,
        suppress_health_check=[HealthCheck.too_slow],
        deadline=None,  # ML model inference is slow; disable timing deadline
    )
    def test_embed_text_always_384_dims(self, text: str):
        """
        Property 14 — embed_text: for any non-empty string up to 2000 chars,
        the returned vector has exactly 384 elements, all of which are floats.

        **Validates: Requirements 10.1, 10.4**
        """
        result = embed_text(text)
        assert isinstance(result, list), "embed_text must return a list"
        assert len(result) == EMBEDDING_DIM, (
            f"Expected {EMBEDDING_DIM} dims, got {len(result)} for text={text!r}"
        )
        assert all(isinstance(v, float) for v in result), (
            "All values in the embedding vector must be floats"
        )

    @given(st.lists(st.text(min_size=1, max_size=500), min_size=1, max_size=20))
    @settings(
        max_examples=50,
        suppress_health_check=[HealthCheck.too_slow],
        deadline=None,  # ML model inference is slow; disable timing deadline
    )
    def test_embed_batch_always_384_dims(self, texts: list[str]):
        """
        Property 14 — embed_batch: for any non-empty list of strings (up to 20
        items, each up to 500 chars), every returned vector has exactly 384 elements.

        **Validates: Requirements 10.1, 10.4**
        """
        result = embed_batch(texts)
        assert len(result) == len(texts), (
            "embed_batch must return one vector per input text"
        )
        for i, vec in enumerate(result):
            assert isinstance(vec, list), f"Result[{i}] must be a list"
            assert len(vec) == EMBEDDING_DIM, (
                f"Expected {EMBEDDING_DIM} dims at index {i}, got {len(vec)}"
            )
            assert all(isinstance(v, float) for v in vec), (
                f"All values in result[{i}] must be floats"
            )

    @given(st.text(min_size=1, max_size=2000))
    @settings(
        max_examples=50,
        suppress_health_check=[HealthCheck.too_slow],
        deadline=None,  # ML model inference is slow; disable timing deadline
    )
    def test_single_and_batch_dimensionality_match(self, text: str):
        """
        Property 14 — dimensionality consistency: embed_text and embed_batch
        must return the same dimensionality for the same input.

        **Validates: Requirements 10.1, 10.4**
        """
        single = embed_text(text)
        batch = embed_batch([text])
        assert len(single) == len(batch[0]) == EMBEDDING_DIM
