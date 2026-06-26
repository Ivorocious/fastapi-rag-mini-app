# FastAPI RAG Mini-App

A small, local-first FastAPI backend foundation for a portfolio RAG mini-app. The goal is to show clean Python API structure, document ingestion, embeddings, local vector retrieval, RAG answer generation, testing, and documentation.

This version intentionally does not include PDF parsing, authentication, a frontend, Docker, LangChain, LlamaIndex, or agent frameworks.

## Why This Project Matters

This app demonstrates the backend pattern behind "chat with your documents" products. It shows how to ingest files, turn document chunks into embeddings, retrieve relevant context with a vector database, and generate grounded answers with source citations.

## Current Features

- FastAPI application factory
- Environment-based settings
- `GET /health` endpoint
- `POST /documents/upload` endpoint for `.txt` and `.md` files
- `GET /documents` endpoint for uploaded document metadata
- Local JSON document storage under `data/`
- Simple overlapping text chunking
- Gemini embeddings for document chunks
- Local Chroma vector storage under `data/chroma`
- `POST /search` endpoint for retrieval-only semantic search
- `POST /query` endpoint for RAG answers with source metadata
- Pytest coverage for health, document ingestion, retrieval, and query endpoints

## Architecture Flow

```text
upload -> chunk -> embed -> store in Chroma -> retrieve chunks -> generate answer with sources
```

`POST /search` stops at retrieval and returns matching chunks. `POST /query` uses that same retrieval path, builds a compact context, and asks Gemini to answer only from the retrieved document chunks.

```mermaid
flowchart LR
    A["Upload .txt/.md"] --> B["Extract text"]
    B --> C["Chunk text"]
    C --> D["Gemini embeddings"]
    D --> E["Chroma vector store"]
    E --> F["/search retrieval"]
    E --> G["/query retrieval"]
    G --> H["Gemini answer"]
    H --> I["Answer with sources"]
```

## Setup

From this folder:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Create a local environment file if you want to override defaults:

```powershell
Copy-Item .env.example .env
```

Set your Gemini API key in `.env` before uploading documents. You can create one in Google AI Studio.

```text
GEMINI_API_KEY=your-gemini-key-here
RAG_APP_EMBEDDING_MODEL=gemini-embedding-001
RAG_APP_CHAT_MODEL=gemini-2.5-flash-lite
```

If you previously indexed documents with OpenAI embeddings, start fresh with Gemini embeddings by deleting `data/chroma` or by keeping the default `RAG_APP_CHROMA_COLLECTION=gemini_document_chunks`.

## Gemini Notes

Gemini is used because it has an accessible API setup and is free-tier-friendly for portfolio demos. The default embedding model is `gemini-embedding-001`, which is a text embedding model that supports retrieval task types. Uploaded document chunks use `RETRIEVAL_DOCUMENT`; `/search` queries use `RETRIEVAL_QUERY`; `/query` questions use `QUESTION_ANSWERING`.

The default answer model is `gemini-2.5-flash-lite`, chosen for low-cost, low-latency answer generation. Both model names are configurable with `RAG_APP_EMBEDDING_MODEL` and `RAG_APP_CHAT_MODEL`.

Changing embedding providers, embedding models, or embedding task strategy requires re-indexing documents. Embedding spaces are not compatible across models, so delete `data/chroma` or change `RAG_APP_CHROMA_COLLECTION`, then upload documents again.

## Run Locally

```powershell
.venv\Scripts\python.exe -m uvicorn rag_mini_app.main:app --reload
```

The API will be available at:

- `http://127.0.0.1:8000`
- `http://127.0.0.1:8000/docs`

## Health Check

```powershell
curl http://127.0.0.1:8000/health
```

Example response:

```json
{
  "status": "ok",
  "app_name": "FastAPI RAG Mini-App",
  "environment": "local"
}
```

## Upload a Document

Only `.txt` and `.md` files are supported for now. Uploaded files are decoded as UTF-8 text, split into simple overlapping chunks, stored locally under `data/`, embedded with Gemini, and indexed in local Chroma storage under `data/chroma`.

```powershell
curl.exe -X POST http://127.0.0.1:8000/documents/upload `
  -F "file=@notes.txt;type=text/plain"
```

Example response:

```json
{
  "document_id": "9bfe7d43-6b2c-4c95-9d43-82b682f9b842",
  "filename": "notes.txt",
  "content_type": "text/plain",
  "uploaded_at": "2026-06-26T14:50:00.000000+00:00",
  "chunk_count": 1,
  "chunk_ids": [
    "9bfe7d43-6b2c-4c95-9d43-82b682f9b842-chunk-0000"
  ]
}
```

Unsupported file types return a clear `400` response:

```json
{
  "detail": "Unsupported file type. Upload a .txt or .md file."
}
```

If `GEMINI_API_KEY` is missing, upload returns:

```json
{
  "detail": "GEMINI_API_KEY is not configured."
}
```

## Search Documents

`POST /search` performs retrieval only. It returns matching chunks and metadata, but it does not generate a natural-language answer.

```powershell
curl.exe -X POST http://127.0.0.1:8000/search `
  -H "Content-Type: application/json" `
  -d "{\"query\":\"What does the document say about FastAPI?\",\"top_k\":3}"
```

Example response:

```json
{
  "query": "What does the document say about FastAPI?",
  "top_k": 3,
  "matches": [
    {
      "chunk_id": "9bfe7d43-6b2c-4c95-9d43-82b682f9b842-chunk-0000",
      "text": "FastAPI apps can index document chunks for retrieval.",
      "distance": 0.12,
      "relevance_score": 0.88,
      "metadata": {
        "document_id": "9bfe7d43-6b2c-4c95-9d43-82b682f9b842",
        "filename": "notes.txt",
        "chunk_id": "9bfe7d43-6b2c-4c95-9d43-82b682f9b842-chunk-0000",
        "chunk_index": 0,
        "uploaded_at": "2026-06-26T14:50:00.000000+00:00"
      }
    }
  ]
}
```

Empty queries return a clear `400` response:

```json
{
  "detail": "Query must not be empty."
}
```

If nothing has been indexed yet:

```json
{
  "detail": "No indexed documents found. Upload a document first."
}
```

## Query Documents

`POST /query` retrieves relevant chunks, builds a compact context, and generates an answer with source metadata. The model is instructed to answer only from the retrieved context and cite factual claims using source numbers like `[1]`. The source numbers map to the returned `sources` array. If the context is insufficient, it should say that the provided documents do not contain enough information.

```powershell
curl.exe -X POST http://127.0.0.1:8000/query `
  -H "Content-Type: application/json" `
  -d "{\"question\":\"What does the document say about FastAPI retrieval?\",\"top_k\":3}"
```

Example response:

```json
{
  "question": "What does the document say about FastAPI retrieval?",
  "answer": "The document says FastAPI apps can index document chunks for retrieval [1].",
  "model": "gemini-2.5-flash-lite",
  "sources": [
    {
      "source_number": 1,
      "document_id": "9bfe7d43-6b2c-4c95-9d43-82b682f9b842",
      "filename": "notes.txt",
      "chunk_id": "9bfe7d43-6b2c-4c95-9d43-82b682f9b842-chunk-0000",
      "chunk_index": 0,
      "distance": 0.12,
      "relevance_score": 0.88
    }
  ]
}
```

Empty questions return:

```json
{
  "detail": "Question must not be empty."
}
```

If the vector index exists but no chunks match:

```json
{
  "detail": "No relevant chunks found for the question."
}
```

## List Documents

```powershell
curl.exe http://127.0.0.1:8000/documents
```

Example response:

```json
{
  "documents": [
    {
      "document_id": "9bfe7d43-6b2c-4c95-9d43-82b682f9b842",
      "filename": "notes.txt",
      "content_type": "text/plain",
      "uploaded_at": "2026-06-26T14:50:00.000000+00:00",
      "chunk_count": 1,
      "chunk_ids": [
        "9bfe7d43-6b2c-4c95-9d43-82b682f9b842-chunk-0000"
      ]
    }
  ]
}
```

## Inspect a Document

```powershell
curl.exe http://127.0.0.1:8000/documents/9bfe7d43-6b2c-4c95-9d43-82b682f9b842
```

Example response:

```json
{
  "document_id": "9bfe7d43-6b2c-4c95-9d43-82b682f9b842",
  "filename": "notes.txt",
  "content_type": "text/plain",
  "uploaded_at": "2026-06-26T14:50:00.000000+00:00",
  "chunk_count": 1,
  "chunk_ids": [
    "9bfe7d43-6b2c-4c95-9d43-82b682f9b842-chunk-0000"
  ],
  "chunks": [
    {
      "chunk_id": "9bfe7d43-6b2c-4c95-9d43-82b682f9b842-chunk-0000",
      "index": 0,
      "text": "FastAPI apps can index document chunks for retrieval.",
      "start": 0,
      "end": 55
    }
  ]
}
```

Missing documents return:

```json
{
  "detail": "Document not found."
}
```

## Delete a Document

Deleting a document removes its stored JSON metadata and its matching chunks from Chroma. Chroma deletion is attempted first; if Chroma deletion fails, the local JSON file is kept so the document can be retried instead of silently leaving orphaned vectors.

```powershell
curl.exe -X DELETE http://127.0.0.1:8000/documents/9bfe7d43-6b2c-4c95-9d43-82b682f9b842
```

Example response:

```json
{
  "document_id": "9bfe7d43-6b2c-4c95-9d43-82b682f9b842",
  "deleted": true,
  "deleted_chunk_count": 1
}
```

## Tests

```powershell
.venv\Scripts\python.exe -m pytest
```

## Sample Files

- `sample-documents/rag-mini-app-overview.txt`
- `sample-documents/support-policy.md`
- `sample-requests/search.json`
- `sample-requests/query.json`

Use these for a quick local demo without creating your own documents.

## Manual Smoke Test

See `docs/manual-test.md` for the full live test flow:

```text
start server -> upload sample doc -> list documents -> search -> query -> inspect -> delete
```

## Skills Demonstrated

- FastAPI route design and application factory structure
- Pydantic settings with `.env` configuration
- File upload validation and local JSON persistence
- Text chunking for retrieval
- Gemini embeddings and answer generation through direct HTTP calls
- Chroma vector indexing and retrieval
- Source-grounded RAG responses with numbered citations
- Test isolation with mocked Gemini/vector services
- Clear API documentation and manual verification steps

## Known Limitations

- Only `.txt` and `.md` files are supported.
- There is no frontend, auth, Docker setup, SQL database, or PDF parsing.
- Local JSON files and Chroma are not transactional.
- Gemini may omit or imperfectly format citations despite prompt instructions.
- There is no conversation history or answer-quality evaluation suite yet.
- Changing embedding models or providers requires re-indexing documents.

## Configuration

Settings are loaded from environment variables with the `RAG_APP_` prefix, except `GEMINI_API_KEY`, which is read directly.

| Variable | Default | Purpose |
| --- | --- | --- |
| `RAG_APP_APP_NAME` | `FastAPI RAG Mini-App` | API title and health response name |
| `RAG_APP_ENVIRONMENT` | `local` | Runtime environment label |
| `RAG_APP_DEBUG` | `false` | FastAPI debug mode |
| `RAG_APP_DATA_DIR` | `data` | Local folder for uploaded document JSON files |
| `RAG_APP_CHROMA_DIR` | `data/chroma` | Local Chroma persistence folder |
| `RAG_APP_CHROMA_COLLECTION` | `gemini_document_chunks` | Chroma collection name for chunk embeddings |
| `GEMINI_API_KEY` | none | Gemini API key used for embeddings and answer generation |
| `RAG_APP_EMBEDDING_MODEL` | `gemini-embedding-001` | Gemini embedding model |
| `RAG_APP_CHAT_MODEL` | `gemini-2.5-flash-lite` | Gemini model used for `/query` answer generation |

## Manual Testing Notes

The automated tests mock Gemini embedding and answer-generation calls, so they do not require network access or an API key. Real manual testing of upload, `/search`, and `/query` requires `GEMINI_API_KEY`.
