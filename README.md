# AI Customer Support Copilot 🤖

A portfolio-grade, end-to-end **Agentic AI** application demonstrating
**Retrieval-Augmented Generation (RAG)** and a **multi-agent architecture**
using LangGraph, LangChain, OpenAI, and ChromaDB.

---

## Problem Statement

Customer support teams face a flood of repetitive queries about refund policies,
shipping timelines, product specs, and account issues. This system uses a
four-agent AI pipeline to answer customer questions automatically — grounded in
real company documentation — while escalating uncertain cases to human agents.

---

## Architecture Diagram

```mermaid
flowchart TD
    User["👤 Customer\n(Browser)"] -->|"types question"| Frontend["Streamlit Frontend\n:8501"]
    Frontend -->|"POST /chat"| API["FastAPI Backend\n:8000"]
    API --> Orchestrator["LangGraph\nWorkflow Orchestrator"]

    subgraph Pipeline ["Multi-Agent Pipeline"]
        Orchestrator --> QC["1. Query Classifier\n(intent detection)"]
        QC --> RA["2. Retrieval Agent\n(semantic search)"]
        RA --> RespA["3. Response Agent\n(grounded generation)"]
        RespA --> EA["4. Escalation Agent\n(confidence check)"]
    end

    EA -->|"escalated=false"| StdOut["✅ Standard Response"]
    EA -->|"escalated=true"| EscOut["⚠️ Human Escalation"]
    StdOut --> API
    EscOut --> API

    RA <--> ChromaDB[("ChromaDB\nVector Store")]
    API <--> SQLite[("SQLite\nConversation History")]

    Admin["🔧 Admin"] -->|"POST /ingest"| API
    API --> Ingestor["Ingestion Pipeline"]
    Ingestor --> Embedder["SentenceTransformers\nall-MiniLM-L6-v2"]
    Embedder --> ChromaDB
```

---

## Agent Responsibilities

| Agent | Role | Technology |
|-------|------|-----------|
| **Query Classifier** | Classifies query into one of 6 categories (Refund, Shipping, Technical, etc.) | OpenAI LLM + JSON output |
| **Retrieval Agent** | Searches ChromaDB for the top-5 relevant document chunks | SentenceTransformers + cosine similarity |
| **Response Agent** | Generates a grounded, cited answer from retrieved chunks | OpenAI LLM with strict grounding prompt |
| **Escalation Agent** | Checks confidence; routes low-confidence queries to human support | Deterministic threshold logic |

---

## RAG Pipeline Explanation

**RAG (Retrieval-Augmented Generation)** combines the power of LLMs with
real-time information retrieval:

1. **Ingestion** — Company documents are split into 500-token chunks and
   embedded into dense vectors using `all-MiniLM-L6-v2`.
2. **Storage** — Embeddings are stored in ChromaDB, a persistent vector database.
3. **Retrieval** — At query time, the customer's question is also embedded
   and the top-5 most similar document chunks are retrieved using cosine similarity.
4. **Generation** — The LLM generates an answer using *only* the retrieved
   chunks, with citations pointing back to the source document.

> **Why RAG?** LLMs hallucinate facts they weren't trained on. RAG grounds
> the model's output in real, verifiable company documentation.

---

## LangGraph Workflow

LangGraph models the pipeline as a **typed state machine**:

```
Customer Query
      ↓
[classify] → sets: category, classification_confidence
      ↓
[retrieve] → sets: retrieved_chunks, no_results
      ↓
[respond]  → sets: response, citations, confidence_score
      ↓
[escalate] → sets: escalated, escalation_reason, suggested_queue
      ↓
   (if escalated=true)  → [escalation_output] → END
   (if escalated=false) → [standard_output]   → END
```

> **Why LangGraph?** Simple function chaining hides control flow. LangGraph
> makes the pipeline *explicit*, *visualisable*, and *fault-tolerant* — each
> node has error handling, and the graph can be exported as a Mermaid diagram.

---

## Key Interview Concepts

| Concept | Explanation in this project |
|---------|----------------------------|
| **What is RAG?** | Retrieval + LLM generation; chunks are retrieved from ChromaDB before answering |
| **Why vector databases?** | Enable semantic (meaning-based) search instead of exact keyword matching |
| **What is semantic search?** | Query and docs are embedded into the same vector space; cosine similarity finds relevant chunks |
| **What is hallucination?** | LLMs generating false facts; prevented here by grounding prompts and citations |
| **Why multiple agents?** | Separation of concerns — each agent is testable, replaceable, and independently tunable |
| **Why human escalation?** | AI confidence is never 100%; low-confidence answers are routed to humans to prevent misinformation |
| **Single vs multi-agent?** | Single agent = one LLM call, monolithic; Multi-agent = specialised pipeline, each step improvable |

---

## Folder Structure

```
customer-support-copilot/
├── app/
│   ├── config.py          # Centralised settings (env vars)
│   ├── database.py        # SQLite conversation history
│   └── dependencies.py    # FastAPI dependency injection
├── agents/
│   ├── classifier.py      # Query Classifier agent
│   ├── retrieval.py       # Retrieval Agent
│   ├── response.py        # Response Agent
│   └── escalation.py      # Escalation Agent
├── workflows/
│   └── orchestrator.py    # LangGraph StateGraph
├── vectorstore/
│   ├── embedder.py        # SentenceTransformers wrapper
│   ├── store.py           # ChromaDB CRUD helpers
│   └── ingestor.py        # Document chunking + ingestion
├── docs/                  # Sample knowledge base documents
│   ├── refund_policy.txt
│   ├── shipping_policy.txt
│   ├── product_catalog.txt
│   ├── account_management_guide.txt
│   └── technical_troubleshooting_guide.txt
├── api/
│   ├── main.py            # FastAPI app factory
│   ├── schemas.py         # Pydantic models
│   └── routes/
│       ├── chat.py        # POST /chat
│       ├── ingest.py      # POST /ingest
│       ├── history.py     # GET /history/{session_id}
│       └── health.py      # GET /health
├── frontend/
│   └── app.py             # Streamlit UI
├── tests/                 # pytest + Hypothesis tests
├── requirements.txt
├── .env.example
├── Dockerfile
├── docker-compose.yml
└── README.md
```

---

## Setup Instructions

### Option A — Docker (Recommended)

```bash
# 1. Clone the repo
git clone <repo-url>
cd customer-support-copilot

# 2. Configure environment
cp .env.example .env
# Edit .env and set your OPENAI_API_KEY

# 3. Start the full stack
docker compose up --build

# API available at:  http://localhost:8000/docs
# UI  available at:  http://localhost:8501
```

### Option B — Local Development

```bash
# 1. Create a virtual environment
python3.11 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment
cp .env.example .env
# Edit .env and set your OPENAI_API_KEY

# 4. Start the API
uvicorn api.main:app --reload --port 8000

# 5. Start the frontend (in a second terminal)
streamlit run frontend/app.py
```

---

## Environment Variable Reference

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `OPENAI_API_KEY` | ✅ Yes | — | Your OpenAI API key |
| `OPENAI_MODEL` | No | `gpt-4o-mini` | OpenAI model identifier |
| `ESCALATION_THRESHOLD` | No | `0.5` | Confidence below which queries escalate |
| `MIN_SIMILARITY_THRESHOLD` | No | `0.3` | Minimum similarity score for retrieval |
| `CHROMA_PERSIST_DIR` | No | `./chroma_db` | ChromaDB persistence directory |
| `SQLITE_DB_PATH` | No | `./conversations.db` | SQLite database path |
| `APP_VERSION` | No | `1.0.0` | Version string returned by /health |

---

## Sample API Requests

### Health Check
```bash
curl http://localhost:8000/health
# {"status": "ok", "version": "1.0.0"}
```

### Ask a Question
```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"query": "What is your refund policy?"}'
```

### Ingest a Custom Document
```bash
curl -X POST http://localhost:8000/ingest \
  -F "file=@./docs/refund_policy.txt"
```

### Get Conversation History
```bash
curl http://localhost:8000/history/<session-id>
```

---

## Running Tests

```bash
# Run all tests (excluding slow property-based tests)
pytest tests/ -v

# Run with property-based tests (slower — uses Hypothesis)
pytest tests/ -v --hypothesis-seed=0
```

---

## Future Improvements

- [ ] Support PDF and DOCX ingestion via `unstructured`
- [ ] Add streaming responses using FastAPI `StreamingResponse`
- [ ] Implement a re-ranking step (cross-encoder) for better retrieval precision
- [ ] Add authentication to the API (JWT / API keys)
- [ ] Deploy to AWS ECS or GCP Cloud Run with Terraform
- [ ] Add a feedback loop — allow users to rate responses to fine-tune thresholds
- [ ] Switch to Gemini API for cost comparison experiments
- [ ] Add observability with LangSmith tracing

---

## Screenshots

> *Add screenshots of the Streamlit UI here after running the project.*

---

## Built With

- [LangGraph](https://langchain-ai.github.io/langgraph/) — Multi-agent orchestration
- [LangChain](https://python.langchain.com/) — LLM abstractions
- [OpenAI](https://platform.openai.com/) — GPT-4o-mini for classification and generation
- [ChromaDB](https://www.trychroma.com/) — Vector store for semantic search
- [SentenceTransformers](https://www.sbert.net/) — all-MiniLM-L6-v2 embeddings
- [FastAPI](https://fastapi.tiangolo.com/) — REST API framework
- [Streamlit](https://streamlit.io/) — Chat frontend
- [SQLite](https://www.sqlite.org/) — Conversation history storage

---

*Built as an undergraduate AI internship portfolio project demonstrating modern Agentic AI patterns.*
