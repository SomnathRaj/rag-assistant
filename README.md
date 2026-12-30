# A Personal Knowledge Base AI Assistant

A beginner-friendly Retrieval-Augmented Generation (RAG) web application built with **Flask**, **LangChain**, **ChromaDB**, and **Google Gemini**.

Upload **PDF** or **TXT** documents, index them into a local persistent vector database, and ask natural-language questions answered strictly from the retrieved passages — with source filenames and page numbers shown alongside each answer.

Pipeline: **Document → Text → Chunks → Embeddings → ChromaDB → Retriever → Context + Question → LLM → Answer**

---

## Features

- Upload, validate, and process **PDF** and **TXT** files (with safe UUID storage and path-traversal protection)
- Recursive character chunking with configurable size/overlap and Chroma-safe metadata
- Vector embeddings (`gemini-embedding-001`) and grounded answer generation (`gemini-3.5-flash-lite`) via `langchain-google-genai`
- Local persistent **ChromaDB** vector store (vectors survive app restarts)
- Duplicate detection (filename + SHA-256 hash) and idempotent chunk upserts
- Document management: list, inspect status, retry failed uploads, and delete (removes vectors, stored file, and metadata)
- Prompt-injection-resistant system prompt treating document text as untrusted passive data
- Responsive, XSS-safe web UI (dashboard + chat) with expandable retrieved-chunk debugging
- Automated `pytest` unit and Flask API test suite (45 tests)

---

## Prerequisites

- **Python 3.10 – 3.13** (Python **3.13** recommended).
  > **Note:** Python 3.15 is not currently supported because `chromadb` depends on `onnxruntime`, which does not yet publish Python 3.15 wheels.
- A **Google AI Studio API key** for the Gemini API: <https://aistudio.google.com/>

---

## Quick Start

### 1. Clone / open the project and create a virtual environment

```bash
cd rag-assistant
python3.13 -m venv venv
source venv/bin/activate
```

### 2. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

To run automated tests, also install dev dependencies:

```bash
pip install -r requirements-dev.txt
```

### 3. Get a Gemini API key and configure `.env`

Copy the example environment file:

```bash
cp .env.example .env
```

Open `.env` and set your Google AI Studio key:

```env
GOOGLE_API_KEY=your_api_key_here
```

> **Security:** Never commit `.env` or share your API key. `.gitignore` already excludes `.env`, `venv/`, `uploads/`, and `chroma_db/`.

### 4. Configuration Reference

All settings are loaded from `.env` via `config.py`:

| Variable | Default | Description |
| --- | --- | --- |
| `FLASK_DEBUG` | `false` | Enable Flask debug mode (keep `false` in production) |
| `SECRET_KEY` | *(auto-generated)* | Flask secret key |
| `GOOGLE_API_KEY` | *(required)* | Gemini API key (`GEMINI_API_KEY` is supported as a fallback) |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Gemini chat model for answer generation |
| `GEMINI_EMBEDDING_MODEL` | `gemini-embedding-001` | Gemini embedding model (**changing requires re-indexing**) |
| `CHUNK_SIZE` | `500` | Maximum characters per chunk |
| `CHUNK_OVERLAP` | `50` | Overlapping characters between consecutive chunks |
| `TOP_K` | `4` | Number of most similar chunks retrieved per question |
| `RETRIEVAL_DEBUG` | `false` | When `true`, returns `retrieved_chunks` in `/api/chat/ask` and displays an expandable viewer in the chat UI |
| `MAX_UPLOAD_SIZE_MB` | `10` | Maximum upload file size in MB |
| `ALLOWED_EXTENSIONS` | `pdf,txt` | Comma-separated allowed file extensions |
| `UPLOAD_DIR` | `uploads` | Directory for uploaded files and `_metadata.json` |
| `CHROMA_DB_DIR` | `chroma_db` | Directory for persistent ChromaDB storage |
| `CHROMA_COLLECTION_NAME` | `knowledge_base` | ChromaDB collection name (3–512 characters) |

### 5. Run the application

```bash
venv/bin/python app.py
```

Open your browser to:
- **Documents Dashboard:** <http://127.0.0.1:5000>
- **Chat Interface:** <http://127.0.0.1:5000/chat>
- **Health Check:** <http://127.0.0.1:5000/api/health>

### 6. Run automated tests

```bash
venv/bin/pytest -v
```

*(Tests use temporary directories and mocked embeddings/LLM calls, so they run quickly with zero API quota usage.)*

---

## Architecture & Workflows

```mermaid
flowchart TD
    A[Browser UI] --> B[Flask Application]
    B --> C[Document Service]
    C --> D[LangChain Loaders: PyPDF / TextLoader]
    D --> E[RecursiveCharacterTextSplitter]
    E --> F[Gemini Embeddings]
    F --> G[(ChromaDB)]

    A --> H[User Question]
    H --> B
    B --> I[Question Embedding]
    I --> J[Top-K Cosine Retriever]
    G --> J
    J --> K[Retrieved Context]
    K --> L[Grounded Prompt Template]
    H --> L
    L --> M[Gemini Chat LLM]
    M --> N[Answer + Deduplicated Sources]
    N --> A
```

### Document Ingestion Workflow
1. User uploads a PDF or TXT file via `POST /api/documents/upload`.
2. `document_service.py` validates filename (stripping traversal), extension, non-empty size, `%PDF` header (PDF), and UTF-8 text (TXT).
3. Duplicate check runs (see [Duplicate Policy](#duplicate-policy)).
4. File is saved safely under a generated UUID filename (`{document_id}.{ext}`) and tracked in `uploads/_metadata.json` (`Pending → Processing`).
5. LangChain extracts text (`PyPDFLoader` / `TextLoader`) preserving `source` filename and 1-indexed `page` number.
6. `RecursiveCharacterTextSplitter` splits text into overlapping chunks with deterministic IDs (`{document_id}_{chunk_index}`) and Chroma-safe metadata.
7. `embedding_service.py` generates vectors using the singleton `GoogleGenerativeAIEmbeddings` client.
8. `vector_service.py` upserts chunks into persistent ChromaDB (rolling back partial writes on failure), then status becomes `Completed` (or `Failed` with a safe message).

### Question-Answering Workflow
1. User submits a question via `POST /api/chat/ask`.
2. Blank questions are rejected (`400`). If ChromaDB is empty, a friendly message is returned immediately without calling Gemini.
3. The question is embedded with the **same** embedding model used during ingestion.
4. ChromaDB runs top-K cosine similarity search (with optional `document_ids` filter hook).
5. Retrieved chunks are wrapped inside `<context>...</context>` in a grounded prompt instructing Gemini to treat document text strictly as passive data and answer `"I could not find the answer to that question in the uploaded documents."` when insufficient.
6. Gemini generates an answer; deduplicated `{filename, page}` sources are returned (cleared when the answer indicates not found).
7. When `RETRIEVAL_DEBUG=true`, retrieved chunks and cosine distances are returned with a caveat that distance is not a probability or correctness score.

---

## API Reference

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/api/health` | Service health check (returns `gemini_configured`, never the key) |
| `POST` | `/api/documents/upload` | Upload, validate, chunk, embed, and index a PDF/TXT file (`multipart/form-data`, field `file`) |
| `GET` | `/api/documents` | List uploaded documents with status and timestamps (newest first) |
| `GET` | `/api/documents/<document_id>` | Get single document details (`404` if missing) |
| `DELETE` | `/api/documents/<document_id>` | Remove vectors from ChromaDB, delete stored file, and remove metadata |
| `POST` | `/api/documents/<document_id>/retry` | Retry processing a `Failed` document using its saved file |
| `POST` | `/api/chat/ask` | Submit JSON `{"question": "..."}` (optional `"document_ids": [...]`) |

All errors return a consistent JSON envelope without stack traces, filesystem paths, or secrets:

```json
{
  "success": false,
  "error": {
    "code": 400,
    "message": "Question cannot be blank."
  }
}
```

---

## Project Structure

```text
rag-assistant/
├── app.py                     # Flask app factory, health endpoint, JSON error handlers
├── config.py                  # Env-driven configuration loader & validation
├── pyproject.toml             # pytest configuration
├── requirements.txt           # Production dependencies (pinned)
├── requirements-dev.txt       # Development/test dependencies (pinned)
├── .env.example               # Template of supported environment variables
├── .gitignore
├── routes/
│   ├── document_routes.py     # Upload, list, detail, retry, delete endpoints
│   └── chat_routes.py         # Question-answering endpoint
├── services/
│   ├── document_service.py    # Validation, duplicate policy, loading, chunking, metadata JSON
│   ├── embedding_service.py   # Lazy singleton Gemini embeddings + error classification
│   ├── vector_service.py      # Persistent ChromaDB upsert, rollback, delete, cosine search
│   └── rag_service.py         # Grounded prompt, Gemini LLM singleton, source deduplication
├── templates/
│   ├── base.html              # Layout, nav, inline SVG favicon
│   ├── index.html             # Document upload & management dashboard
│   └── chat.html              # Chat interface
├── static/
│   ├── css/style.css          # Responsive styles (desktop + mobile)
│   └── js/app.js              # XSS-safe DOM rendering (textContent only)
├── tests/                     # pytest unit & API tests
├── uploads/                   # Local uploaded files & _metadata.json (gitignored)
└── chroma_db/                 # Persistent ChromaDB storage (gitignored)
```

---

## Duplicate Policy

An upload is treated as a duplicate when **both** match an existing record with status `Completed`:
1. Sanitized display filename (case-insensitive)
2. SHA-256 hash of the raw file bytes

When matched:
- The file is **not** saved or indexed a second time.
- The API returns `200` with `duplicate: true` and the existing `document_id`.

Uploading updated content under the same filename (different hash) or the same content under a different filename is treated as a new document. If a previous upload with the same filename + hash **failed**, re-uploading is allowed so it can be retried cleanly.

---

## Limitations & Privacy

- **External API data transfer:** Uploaded document text (during embedding) and retrieved excerpts + questions (during generation) are sent to the **Google Gemini API**. Do not upload sensitive or confidential files unless permitted.
- **No OCR:** Scanned or image-only PDFs contain no extractable text and will fail with a clear error message.
- **No authentication / multi-user support:** Designed as a single-user local learning application.
- **No conversation memory:** Each question is answered independently against the indexed documents.
- **Supported formats:** PDF and TXT only (DOCX, Markdown, web pages, audio/video are out of scope for v1).
- **Deprecation warning:** `langchain-community` emits a sunset `DeprecationWarning` on import; it remains functional for `PyPDFLoader` and `TextLoader`.

---

## Troubleshooting

| Issue | Likely Cause | Fix |
| --- | --- | --- |
| `chromadb` fails to install (`no matching distribution for onnxruntime`) | Running Python 3.15 (or unsupported version) | Recreate `venv` with Python 3.10–3.13 (e.g., `brew install python@3.13` then `python3.13 -m venv venv`). |
| `503` — `Gemini API authentication failed` or `GOOGLE_API_KEY is not configured` | Missing or invalid key in `.env` | Check `.env` has a valid `GOOGLE_API_KEY=...` from Google AI Studio, then restart Flask. |
| `503` — `Gemini API rate limit or quota exceeded` | Free-tier RPM/RPD limit hit | Wait briefly and retry, or avoid uploading very large documents in quick succession. |
| `404` / `503` — `The configured Gemini chat model is unavailable` | Deprecated or misspelled model name (e.g. `gemini-2.5-flash` is unavailable to new users) | Set `GEMINI_MODEL=gemini-3.5-flash-lite` (or another active Flash model listed for your API key). |
| `No readable text could be extracted from this document` | Scanned / image-only PDF or empty content | Upload a text-based PDF or convert the file to TXT (OCR is not included in v1). |
| Retrieval quality drops or ChromaDB dimension mismatch error | `GEMINI_EMBEDDING_MODEL` was changed after indexing | Stop Flask, delete `chroma_db/` (and optionally `uploads/_metadata.json`), restart, and re-upload documents. |
| Port `5000` already in use on macOS | AirPlay Receiver uses port 5000 | Disable AirPlay Receiver or run on another port via `flask --app app run --port 5001`. |

---

## Core RAG Concept Notes

### 1. Chunking
LLMs have context limits, and embedding an entire 50-page PDF into one vector blurs unrelated topics together. **Chunking** splits documents into smaller overlapping passages (`CHUNK_SIZE=500`, `CHUNK_OVERLAP=50`):
- Too **small**: sentences lose surrounding context.
- Too **large**: irrelevant text crowds out the key fact and wastes tokens.
- **Overlap** preserves sentences or concepts that cross a chunk boundary.

### 2. Embeddings & Semantic Similarity
An **embedding** turns text into a numerical vector (here, 3072 floats from `gemini-embedding-001`). Passages with similar meaning land close together in vector space even when they use different wording.
- ChromaDB stores vectors with **cosine distance** (lower = closer / more similar).
- **Important caveat:** A similarity/distance score measures vector closeness, **not** probability or factual correctness.

### 3. Top-K Retrieval
When you ask a question, the retriever embeds the question with the **same** model and returns the `TOP_K` (default `4`) closest chunks:
- Too **small** (e.g. `K=1`): may miss a needed passage when an answer spans multiple sections.
- Too **large** (e.g. `K=20`): introduces distracting chunks and increases token usage/latency.

### 4. Why RAG Can Still Be Wrong
RAG reduces hallucination, but does not eliminate errors. Common failure modes include:
- **Poor extraction:** Tables, multi-column layouts, or scanned pages produce broken or missing text.
- **Bad chunk boundaries:** Key context gets separated from the answer across two chunks.
- **Missed retrieval:** The right chunk exists in ChromaDB, but wasn't ranked inside `top-K` (phrasing mismatch).
- **LLM misinterpretation:** Even with the right excerpts, the model may summarize loosely or combine facts incorrectly.
- **Stale or conflicting sources:** Outdated or contradictory uploaded documents will yield outdated or contradictory answers.

Tip: Set `RETRIEVAL_DEBUG=true` in `.env` and expand **"View retrieved chunks"** in the chat UI to inspect exactly what context the LLM saw before answering.
