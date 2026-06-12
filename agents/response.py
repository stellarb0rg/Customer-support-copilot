"""
agents/response.py — Response Generation Agent.

Generates a grounded, cited natural-language response using the retrieved
document chunks and the customer's query. Also incorporates the last 5
conversation turns for multi-turn dialogue context.

Why grounded generation matters (hallucination prevention):
  - LLMs can fabricate plausible-sounding but incorrect information.
  - By including ONLY the retrieved chunks in the prompt and explicitly
    instructing the LLM not to use outside knowledge, we ground every
    factual claim in real company documentation.
  - Every factual sentence must be backed by a citation, creating an
    auditable trail from answer → source document.

Requirements: 3.1–3.5, 7.3, 12.1–12.3
"""

from __future__ import annotations

import asyncio
import json
import logging
from statistics import mean
from typing import Any

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

from app.config import settings, FALLBACK_MESSAGE
from app.database import get_last_n_turns, init_db

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

#: Number of conversation turns to include as context (Requirement 7.3).
_CONTEXT_TURNS: int = 5

#: Timeout for the LLM response generation call.
_TIMEOUT_SECONDS: float = 30.0

# ---------------------------------------------------------------------------
# System prompt template
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """\
You are a helpful customer support assistant for TechMart, an online electronics retailer.

IMPORTANT RULES:
1. Answer ONLY using the information provided in the CONTEXT DOCUMENTS below.
2. Do NOT use any knowledge outside the provided documents.
3. For every factual sentence in your response, you MUST include an inline citation
   in the format: [Source: <document_name>, Chunk: <chunk_index>]
4. If the documents do not contain enough information to answer the question,
   clearly state that you could not find the relevant information.
5. Keep your answer helpful, concise, and professional.

Respond ONLY with a valid JSON object using this exact schema:
{
  "answer": "<your response text with inline citations>",
  "citations": [
    {"source_document": "<filename>", "chunk_index": <int>, "similarity_score": <float>},
    ...
  ]
}

Do not include any text outside the JSON object.
"""


def generate_response(state: dict[str, Any]) -> dict[str, Any]:
    """
    Generate a grounded response with citations from the retrieved chunks.

    Synchronous LangGraph node entry-point. Delegates to the async
    ``_generate_async`` implementation.

    Args:
        state: Current workflow state. Must contain:
            - ``query`` (str): The customer's question.
            - ``retrieved_chunks`` (list[dict]): Chunks from the Retrieval Agent.
            - ``no_results`` (bool): Whether retrieval found anything.
            - ``session_id`` (str): For loading conversation history.

    Returns:
        Partial state update dict with:
            - ``response`` (str): The generated answer text.
            - ``citations`` (list[dict]): Source references used.
            - ``confidence_score`` (float): Mean similarity of cited chunks.
    """
    return asyncio.run(_generate_async(state))


async def _generate_async(state: dict[str, Any]) -> dict[str, Any]:
    """
    Async implementation of response generation.

    Args:
        state: Workflow state dict.

    Returns:
        Partial state update dict.
    """
    query: str = state.get("query", "")
    retrieved_chunks: list[dict] = state.get("retrieved_chunks", [])
    no_results: bool = state.get("no_results", False)
    session_id: str = state.get("session_id", "")

    # ------------------------------------------------------------------
    # Fast path: no relevant chunks found in the knowledge base.
    # Generate a "no information" response without calling the LLM for
    # a full generation pass — avoids hallucination risk (Requirement 3.3).
    # ------------------------------------------------------------------
    if no_results or not retrieved_chunks:
        logger.info("no_results=True — returning empty-context response.")
        return {
            "response": (
                "I'm sorry, I wasn't able to find relevant information in our "
                "knowledge base to answer your question. Please contact our "
                "support team directly for assistance."
            ),
            "citations": [],
            "confidence_score": 0.0,
        }

    # ------------------------------------------------------------------
    # Load conversation history for multi-turn context (Requirement 7.3).
    # We include at most _CONTEXT_TURNS (5) prior turn pairs.
    # ------------------------------------------------------------------
    conversation_context: str = _build_conversation_context(session_id)

    # ------------------------------------------------------------------
    # Build the context string from retrieved chunks.
    # Each chunk is presented with its source metadata so the LLM can
    # generate accurate citations.
    # ------------------------------------------------------------------
    context_str: str = _format_chunks_for_prompt(retrieved_chunks)

    # ------------------------------------------------------------------
    # Construct the full prompt for the LLM.
    # ------------------------------------------------------------------
    user_message: str = _build_user_message(
        query=query,
        context_str=context_str,
        conversation_context=conversation_context,
    )

    # ------------------------------------------------------------------
    # Call the LLM with a 30-second timeout (Requirement 3.5).
    # ------------------------------------------------------------------
    try:
        raw_output = await asyncio.wait_for(
            _call_llm(user_message),
            timeout=_TIMEOUT_SECONDS,
        )
    except asyncio.TimeoutError:
        logger.warning("Response generation timed out after %.1f s.", _TIMEOUT_SECONDS)
        return {
            "response": FALLBACK_MESSAGE,
            "citations": [],
            "confidence_score": 0.0,
        }
    except Exception as exc:
        logger.error("Response generation LLM call failed: %s", exc, exc_info=True)
        return {
            "response": FALLBACK_MESSAGE,
            "citations": [],
            "confidence_score": 0.0,
        }

    # ------------------------------------------------------------------
    # Parse the LLM JSON output and compute confidence score.
    # Confidence = mean similarity of cited chunks (Requirement 3.4).
    # ------------------------------------------------------------------
    answer: str = raw_output.get("answer", FALLBACK_MESSAGE)
    citations: list[dict] = raw_output.get("citations", [])

    # Enrich citations with similarity scores from retrieved_chunks if missing.
    citations = _enrich_citations(citations, retrieved_chunks)

    # Calculate confidence as the mean of cited chunk similarity scores.
    confidence_score: float = _calculate_confidence(citations, retrieved_chunks)

    logger.info(
        "Response generated: %d citation(s), confidence=%.3f",
        len(citations),
        confidence_score,
    )

    return {
        "response": answer,
        "citations": citations,
        "confidence_score": confidence_score,
    }


async def _call_llm(user_message: str) -> dict[str, Any]:
    """
    Call the OpenAI LLM and parse the JSON response.

    Args:
        user_message: The formatted prompt including query and document context.

    Returns:
        Parsed dict with ``answer`` and ``citations`` keys.

    Raises:
        ValueError: If the LLM response is not valid JSON.
        Exception: Re-raises network/API errors.
    """
    llm = ChatOpenAI(
        model=settings.OPENAI_MODEL,
        openai_api_key=settings.OPENAI_API_KEY,
        temperature=0.1,  # Slight temperature for natural language variation.
    )

    messages = [
        SystemMessage(content=_SYSTEM_PROMPT),
        HumanMessage(content=user_message),
    ]

    response = await llm.ainvoke(messages)
    raw_text: str = response.content.strip()

    # Strip markdown code fences if the model wraps its JSON in ```json ... ```.
    if raw_text.startswith("```"):
        raw_text = raw_text.split("```")[1]
        if raw_text.startswith("json"):
            raw_text = raw_text[4:]
        raw_text = raw_text.strip()

    try:
        return json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"LLM returned non-JSON: {raw_text[:300]!r}") from exc


def _build_conversation_context(session_id: str) -> str:
    """
    Load the last _CONTEXT_TURNS conversation turns and format them as a string.

    Args:
        session_id: The current session identifier.

    Returns:
        A formatted string of prior conversation turns, or an empty string if
        no history exists or the session_id is blank.
    """
    if not session_id:
        return ""

    try:
        # init_db is idempotent — safe to call here to ensure the table exists.
        init_db(settings.SQLITE_DB_PATH)
        turns = get_last_n_turns(
            settings.SQLITE_DB_PATH,
            session_id=session_id,
            n=_CONTEXT_TURNS,
        )
    except Exception as exc:
        # History loading failure is non-fatal — the agent can still respond
        # without conversation context.
        logger.warning("Failed to load conversation history: %s", exc)
        return ""

    if not turns:
        return ""

    # Format turns as a simple dialogue transcript for the LLM.
    lines: list[str] = ["PREVIOUS CONVERSATION:"]
    for msg in turns:
        role_label = "Customer" if msg["role"] == "user" else "Assistant"
        lines.append(f"{role_label}: {msg['content']}")
    return "\n".join(lines)


def _format_chunks_for_prompt(chunks: list[dict[str, Any]]) -> str:
    """
    Format retrieved chunks into a numbered list for the LLM prompt.

    Each chunk is presented with its source document name, chunk index, and
    similarity score so the LLM can generate accurate inline citations.

    Args:
        chunks: List of chunk dicts from the Retrieval Agent.

    Returns:
        A formatted string block labelled "CONTEXT DOCUMENTS".
    """
    lines: list[str] = ["CONTEXT DOCUMENTS:"]
    for i, chunk in enumerate(chunks, start=1):
        meta = chunk.get("metadata", {})
        source = meta.get("source_document", "unknown")
        chunk_idx = meta.get("chunk_index", 0)
        score = chunk.get("similarity_score", 0.0)
        text = chunk.get("document", "")
        lines.append(
            f"\n[Document {i}]\n"
            f"Source: {source} | Chunk: {chunk_idx} | Similarity: {score:.3f}\n"
            f"{text}"
        )
    return "\n".join(lines)


def _build_user_message(
    query: str,
    context_str: str,
    conversation_context: str,
) -> str:
    """
    Assemble the full user message sent to the LLM.

    Args:
        query: The customer's current question.
        context_str: Formatted retrieved chunks.
        conversation_context: Formatted prior conversation turns (may be empty).

    Returns:
        The complete user message string.
    """
    parts: list[str] = []

    if conversation_context:
        parts.append(conversation_context)
        parts.append("")  # blank line separator

    parts.append(context_str)
    parts.append("")
    parts.append(f"CUSTOMER QUESTION:\n{query}")

    return "\n".join(parts)


def _enrich_citations(
    citations: list[dict],
    retrieved_chunks: list[dict[str, Any]],
) -> list[dict]:
    """
    Back-fill ``similarity_score`` in citations from the retrieved_chunks list.

    The LLM does not know the similarity scores directly — they come from
    ChromaDB. This function matches citations to their source chunks and
    adds the score if it's missing.

    Args:
        citations: Citation dicts from the LLM output.
        retrieved_chunks: Original chunks with similarity scores.

    Returns:
        Citations with ``similarity_score`` populated where possible.
    """
    # Build a lookup: (source_document, chunk_index) → similarity_score
    score_lookup: dict[tuple[str, int], float] = {}
    for chunk in retrieved_chunks:
        meta = chunk.get("metadata", {})
        key = (meta.get("source_document", ""), meta.get("chunk_index", -1))
        score_lookup[key] = chunk.get("similarity_score", 0.0)

    enriched: list[dict] = []
    for citation in citations:
        source = citation.get("source_document", "")
        chunk_idx = int(citation.get("chunk_index", 0))
        # Use score from lookup if not already present or is 0.
        score = citation.get("similarity_score") or score_lookup.get((source, chunk_idx), 0.0)
        enriched.append(
            {
                "source_document": source,
                "chunk_index": chunk_idx,
                "similarity_score": score,
            }
        )

    return enriched


def _calculate_confidence(
    citations: list[dict],
    retrieved_chunks: list[dict[str, Any]],
) -> float:
    """
    Calculate the confidence score as the mean similarity of cited chunks.

    Per Requirement 3.4: confidence_score = mean(similarity scores of Chunks
    referenced by Citations), expressed as a float in [0.0, 1.0].

    Args:
        citations: Enriched citation dicts with ``similarity_score`` fields.
        retrieved_chunks: Original retrieved chunks (fallback if citations empty).

    Returns:
        Mean similarity score in [0.0, 1.0]. Returns 0.0 when there are no
        cited chunks.
    """
    if not citations:
        return 0.0

    scores: list[float] = [
        float(c.get("similarity_score", 0.0))
        for c in citations
        if c.get("similarity_score") is not None
    ]

    if not scores:
        return 0.0

    # Clamp the mean to [0.0, 1.0] to handle any floating-point edge cases.
    raw_mean = mean(scores)
    return max(0.0, min(1.0, raw_mean))
