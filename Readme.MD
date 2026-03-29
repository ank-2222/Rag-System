# Insurance RAG System

A Retrieval-Augmented Generation (RAG) chatbot for querying insurance policy documents. Upload a PDF, and the system extracts, chunks, embeds, and indexes the content - then answers natural language questions with source-grounded, streaming responses.

---

## System Design

```
                         +----------------+
                         |  Streamlit UI  |
                         +-------+--------+
                                 | HTTP / SSE
                         +-------v--------+
                         |    FastAPI      |
                         |    Backend      |
                         +---+--------+---+
                             |        |
                    +--------v--+  +--v----------+
                    |  Ingest   |  |  Query       |
                    |  Pipeline |  |  Pipeline    |
                    +----+------+  +--+-----------+
                         |            |
         +---------------v--+   +----v--------------------------+
         | PDF -> Markdown  |   | LangGraph RAG Workflow        |
         | (PyMuPDF4LLM)    |   |                               |
         |                  |   |  Rewrite -> Retrieve ->       |
         | Table Extraction |   |  Grade   -> Generate/         |
         | (Camelot)        |   |             Fallback          |
         |                  |   |                               |
         | Chunk by Headers |   |  Streaming LLM Response       |
         |                  |   |  (Gemini)                     |
         | Keyword/Summary  |   |                               |
         | Extraction       |   |  Session History (Redis)      |
         | (Gemini)         |   |                               |
         +--------+---------+   +--------+----------------------+
                  |                       |
           +------v-----------------------v--------+
           |          ChromaDB (Cloud)              |
           |     Vector Store - Embeddings          |
           |     (Gemini Embedding Model)           |
           +----------------------------------------+
```

### Ingestion Pipeline

1. **PDF Parsing** - Converts PDF to markdown text using PyMuPDF4LLM
2. **Table Extraction** - Extracts structured tables via Camelot (lattice mode) and flattens them to readable text using Gemini
3. **Chunking** - Splits document by uppercase section headers (heuristic-based)
4. **Metadata Enrichment** - Extracts keywords and summaries per chunk using Gemini
5. **Embedding and Storage** - Embeds chunks with gemini-embedding-001 and upserts into ChromaDB

### Query Pipeline (LangGraph)

1. **Query Rewrite** - Rewrites follow-up questions into standalone queries using chat history (Gemini LLM)
2. **Retrieval** - Embeds the query (task type: RETRIEVAL_QUERY) and fetches top-k nearest chunks from ChromaDB
3. **Relevance Grading** - Filters chunks by L2 distance threshold (< 1.5)
4. **Generation** - Streams answer tokens via Gemini with system prompt enforcing context-only answers
5. **Fallback** - Returns a safe "I don't know" response when no relevant context is found

### Session Management

- Chat history stored in **Redis** with configurable TTL (default: 5 min)
- Enables multi-turn conversations with context-aware query rewriting
- Sessions auto-expire; new sessions created transparently on expiry

---

## Tech Stack

| Layer            | Technology                                       |
|------------------|--------------------------------------------------|
| **Backend**      | FastAPI, Uvicorn                                 |
| **Frontend**     | Streamlit                                        |
| **LLM**         | Google Gemini (gemini-2.0-flash)                 |
| **Embeddings**  | Gemini Embedding (gemini-embedding-001)          |
| **Vector DB**   | ChromaDB (Cloud)                                 |
| **Orchestration**| LangGraph (stateful RAG workflow)               |
| **Session Store**| Redis (async, TTL-based chat history)           |
| **PDF Parsing** | PyMuPDF4LLM (text), Camelot (tables)            |
| **Streaming**   | Server-Sent Events (SSE)                         |

---

## Project Structure

```
.
|-- run.py                   # Uvicorn entry point
|-- streamlit_app.py         # Streamlit chat UI
|-- requirements.txt
|-- .gitignore
|
|-- app/
|   |-- main.py              # FastAPI app setup + CORS
|   |-- api/
|   |   |-- routes.py        # /ingest and /query endpoints
|   |-- config/
|   |   |-- config.py        # Environment variable loading
|   |-- db/
|   |   |-- chroma_connection.py  # ChromaDB cloud client singleton
|   |   |-- redis_connection.py   # Redis async client + session ops
|   |-- graph/
|   |   |-- state.py         # RAGState TypedDict
|   |   |-- nodes.py         # Graph nodes: rewrite, retrieve, grade
|   |   |-- rag_graph.py     # LangGraph workflow builder
|   |-- ingestion/
|   |   |-- loader.py        # PageData dataclass
|   |-- llm/
|   |   |-- embeddings.py    # Custom ChromaDB embedding function (Gemini)
|   |   |-- gemini.py        # Gemini text gen, table flattening, keyword extraction
|   |-- retrieval/
|   |   |-- retriever.py     # ChromaDB query with proper query embeddings
|   |-- schemas/
|   |   |-- models.py        # Pydantic request models
|   |-- services/
|   |   |-- ingest_file.py   # PDF -> chunk -> embed -> store pipeline
|   |   |-- query_service.py # RAG query + SSE streaming logic
|   |-- utils/
|       |-- tables.py        # Markdown table extraction from LLM output
```

---

## API Endpoints

### POST /ingest
Upload a PDF file for indexing.

**Request:** multipart/form-data with a file field (PDF only)

**Response:**
```json
{
  "status": "indexed",
  "collection": "policies",
  "file": "policy.pdf",
  "details": {
    "chunks_stored": 12,
    "sections": ["INTRO", "COVERAGE", "EXCLUSIONS"]
  }
}
```

### POST /query
Ask a question over ingested documents. Returns a Server-Sent Events stream.

**Request:**
```json
{
  "question": "What does the policy cover?",
  "session_id": "optional-session-id"
}
```

**SSE Events:**

| Event    | Description                          |
|----------|--------------------------------------|
| session  | Session ID + new session flag        |
| token    | Streamed answer tokens               |
| tables   | Extracted markdown tables (if any)   |
| sources  | Source chunk metadata                |
| done     | End of stream                        |
| error    | Error message (on failure)           |

---

## Setup and Run

### Prerequisites
- Python 3.11+
- Redis server running locally (or remote URL configured)
- ChromaDB Cloud account (API key, tenant, database)
- Google Gemini API key

### 1. Clone and create virtual environment
```bash
git clone <repo-url>
cd insurance-rag
python -m venv venv
```

### 2. Activate virtual environment
```bash
# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure environment variables
Create a .env file in the project root:
```env
GEMINI_API_KEY=your-gemini-api-key
GOOGLE_GEMINI_MODEL=gemini-2.0-flash
GEMINI_EMBEDDING_MODEL=gemini-embedding-001

CHROMA_API_KEY=your-chroma-api-key
CHROMA_TENANT=your-chroma-tenant
CHROMA_DATABASE=insurance

REDIS_URL=redis://localhost:6379/0
SESSION_TTL=300
```

### 5. Start the backend
```bash
python -B run.py
```
The FastAPI server starts at http://127.0.0.1:8000

### 6. Start the Streamlit UI (separate terminal)
```bash
streamlit run streamlit_app.py
```

### 7. Use the app
1. Upload a policy PDF via the UI
2. Wait for ingestion to complete
3. Ask questions about the policy

---

## Environment Variables

| Variable               | Required | Default              | Description                        |
|------------------------|----------|----------------------|------------------------------------|
| GEMINI_API_KEY         | Yes      | -                    | Google Gemini API key              |
| GOOGLE_GEMINI_MODEL    | No       | gemini-2.0-flash     | Gemini model for generation        |
| GEMINI_EMBEDDING_MODEL | No       | gemini-embedding-001 | Gemini model for embeddings        |
| CHROMA_API_KEY         | Yes      | -                    | ChromaDB Cloud API key             |
| CHROMA_TENANT          | Yes      | -                    | ChromaDB Cloud tenant              |
| CHROMA_DATABASE        | No       | insurance            | ChromaDB database name             |
| REDIS_URL              | No       | redis://localhost:6379/0 | Redis connection URL           |
| SESSION_TTL            | No       | 300                  | Session expiry in seconds          |
