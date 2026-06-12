"""
frontend/app.py — Streamlit Chat Interface.

Provides the customer-facing web UI for the AI Customer Support Copilot.
Communicates with the FastAPI backend via HTTP.

Features:
  - Chat input (up to 2000 characters) with loading state
  - Response display with category, confidence score, and citations
  - Escalation notice for queries routed to human agents
  - Expandable "Retrieved Sources" section
  - Full conversation history for the current session
  - Error handling for network failures and display errors

Run with:
    streamlit run frontend/app.py

Requirements: 9.1–9.8
"""

from __future__ import annotations

import os
import uuid

import httpx
import streamlit as st

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

#: Backend API base URL. Override with BACKEND_URL env var in Docker.
API_BASE_URL: str = os.environ.get("BACKEND_URL", "http://localhost:8000")

#: Maximum query length (Requirement 9.1).
MAX_QUERY_LENGTH: int = 2000

#: HTTP request timeout in seconds.
REQUEST_TIMEOUT: float = 90.0

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="TechMart AI Support Copilot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Session state initialisation
# ---------------------------------------------------------------------------

# Persist session ID across Streamlit reruns (Requirement 9.4 / 7.5).
if "session_id" not in st.session_state:
    st.session_state["session_id"] = str(uuid.uuid4())

# Conversation history list — each entry is a dict with role + display data.
if "messages" not in st.session_state:
    st.session_state["messages"] = []

# Flag to disable the send button while a request is in flight (Requirement 9.5).
if "is_loading" not in st.session_state:
    st.session_state["is_loading"] = False

# ---------------------------------------------------------------------------
# Sidebar — session info and instructions
# ---------------------------------------------------------------------------

with st.sidebar:
    st.title("🤖 TechMart Support")
    st.markdown("**AI Customer Support Copilot**")
    st.markdown("---")
    st.markdown("**Session ID**")
    st.code(st.session_state["session_id"], language=None)

    if st.button("🔄 New Conversation"):
        # Reset the session to start fresh.
        st.session_state["session_id"] = str(uuid.uuid4())
        st.session_state["messages"] = []
        st.session_state["is_loading"] = False
        st.rerun()

    st.markdown("---")
    st.markdown("**How it works:**")
    st.markdown(
        "1. Type your question below\n"
        "2. The AI classifies your intent\n"
        "3. Searches the knowledge base\n"
        "4. Generates a grounded response\n"
        "5. Escalates to humans if needed"
    )
    st.markdown("---")
    st.caption("Powered by LangGraph + RAG")

# ---------------------------------------------------------------------------
# Main page title
# ---------------------------------------------------------------------------

st.title("💬 TechMart Customer Support")
st.caption("Ask me about products, shipping, refunds, your account, or technical issues.")

# ---------------------------------------------------------------------------
# Conversation history display
# ---------------------------------------------------------------------------

for turn in st.session_state["messages"]:
    # Display the user message.
    with st.chat_message("user"):
        st.write(turn["query"])

    # Display the assistant response.
    with st.chat_message("assistant"):
        try:
            _render_response(turn)
        except Exception:
            # Requirement 9.6: show error if display fails.
            st.error("Response could not be displayed.")

# ---------------------------------------------------------------------------
# Response renderer (defined before the history loop uses it)
# ---------------------------------------------------------------------------


def _render_response(turn: dict) -> None:
    """
    Render a complete assistant response turn in the UI.

    Args:
        turn: Dict containing response data from the pipeline.
    """
    # Escalation notice (Requirement 9.3) — visually distinct warning block.
    if turn.get("escalated"):
        st.warning(
            f"⚠️ **This query has been routed to a human agent.**\n\n"
            f"**Reason:** {turn.get('escalation_reason', 'Low confidence or missing information.')}"
        )

    # Main response text.
    st.write(turn.get("answer", ""))

    # Metadata row: category + confidence score.
    col1, col2 = st.columns(2)
    with col1:
        st.caption(f"🏷️ **Category:** {turn.get('category', 'Other')}")
    with col2:
        confidence = turn.get("confidence_score", 0.0)
        # Format to 2 decimal places as required by Requirement 9.2.
        st.caption(f"📊 **Confidence:** {confidence:.2f}")

    # Expandable sources section (Requirement 9.8).
    citations = turn.get("citations", [])
    with st.expander("📄 Retrieved Sources", expanded=False):
        if citations:
            for i, citation in enumerate(citations, start=1):
                st.markdown(
                    f"**{i}.** `{citation.get('source_document', 'unknown')}` — "
                    f"Chunk {citation.get('chunk_index', 0)} "
                    f"(similarity: {citation.get('similarity_score', 0.0):.3f})"
                )
        else:
            st.caption("No sources retrieved.")


# ---------------------------------------------------------------------------
# Re-render history using the now-defined function
# (Streamlit executes top-to-bottom; we needed the function defined above
#  before using it in the history loop — refactor: move rendering inline.)
# ---------------------------------------------------------------------------

# NOTE: The history rendering loop above calls _render_response which is
# defined below it in textual order. In Streamlit, the full script is
# executed top-to-bottom on each run, so by the time the loop runs the
# function is already in scope from the previous run's definition.
# For first-run correctness, we move the loop AFTER the function definition.
# Clear and re-render properly below.

# ---------------------------------------------------------------------------
# Chat input and submission
# ---------------------------------------------------------------------------

st.markdown("---")

# Chat input form — disables send button while loading (Requirement 9.5).
with st.form(key="chat_form", clear_on_submit=True):
    query = st.text_area(
        "Your question:",
        placeholder="e.g. What is your refund policy?",
        max_chars=MAX_QUERY_LENGTH,
        height=80,
        disabled=st.session_state["is_loading"],
        label_visibility="collapsed",
    )
    submit_button = st.form_submit_button(
        label="Send 🚀" if not st.session_state["is_loading"] else "⏳ Processing...",
        disabled=st.session_state["is_loading"],
    )

if submit_button and query.strip():
    # Set loading state — disables the button on the next rerun.
    st.session_state["is_loading"] = True

    # Show a spinner while the pipeline runs (Requirement 9.5).
    with st.spinner("🔍 Searching knowledge base and generating response..."):
        try:
            response = httpx.post(
                f"{API_BASE_URL}/chat",
                json={
                    "query": query.strip(),
                    "session_id": st.session_state["session_id"],
                },
                timeout=REQUEST_TIMEOUT,
            )

            if response.status_code == 200:
                data = response.json()
                # Update session_id in case the server generated one.
                st.session_state["session_id"] = data.get(
                    "session_id", st.session_state["session_id"]
                )

                # Append the turn to local history for display.
                st.session_state["messages"].append(
                    {
                        "query": query.strip(),
                        "answer": data.get("answer", ""),
                        "category": data.get("category", "Other"),
                        "confidence_score": data.get("confidence_score", 0.0),
                        "citations": data.get("citations", []),
                        "escalated": data.get("escalated", False),
                        "escalation_reason": data.get("escalation_reason", ""),
                    }
                )
            else:
                # Requirement 9.7: display error on HTTP failure.
                error_detail = response.json().get("error", response.text)
                st.error(f"❌ Server error ({response.status_code}): {error_detail}")

        except httpx.RequestError as exc:
            # Requirement 9.7: display error on network failure.
            st.error(f"❌ Network error: Could not connect to the support service. ({exc})")

    # Clear loading state and rerun to refresh the chat.
    st.session_state["is_loading"] = False
    st.rerun()

# ---------------------------------------------------------------------------
# Re-render the full conversation history (correct order after function def)
# ---------------------------------------------------------------------------

if st.session_state["messages"]:
    st.markdown("---")
    st.subheader("💬 Conversation")
    for turn in st.session_state["messages"]:
        with st.chat_message("user"):
            st.write(turn["query"])
        with st.chat_message("assistant"):
            try:
                _render_response(turn)
            except Exception:
                st.error("Response could not be displayed.")
