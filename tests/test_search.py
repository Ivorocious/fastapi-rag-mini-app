from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from rag_mini_app.config import get_settings
from rag_mini_app.dependencies import get_embedding_service, get_vector_store
from rag_mini_app.main import create_app
from rag_mini_app.services.vector_store import SearchResult


class FakeEmbeddingService:
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [[float(index), float(len(text))] for index, text in enumerate(texts)]

    def embed_query(
        self,
        query: str,
        task_type: str = "RETRIEVAL_QUERY",
    ) -> list[float]:
        return [1.0, float(len(query))]


class FakeVectorStore:
    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []

    def add_chunks(
        self,
        chunk_records: list[dict[str, Any]],
        embeddings: list[list[float]],
        metadata: dict[str, str],
    ) -> None:
        for chunk in chunk_records:
            self.records.append(
                {
                    "chunk": chunk,
                    "metadata": {
                        "document_id": metadata["document_id"],
                        "filename": metadata["filename"],
                        "chunk_id": chunk["chunk_id"],
                        "chunk_index": chunk["index"],
                        "uploaded_at": metadata["uploaded_at"],
                    },
                }
            )

    def has_indexed_documents(self) -> bool:
        return bool(self.records)

    def search(self, query_embedding: list[float], top_k: int) -> list[SearchResult]:
        results: list[SearchResult] = []
        for record in self.records[:top_k]:
            chunk = record["chunk"]
            results.append(
                SearchResult(
                    chunk_id=str(chunk["chunk_id"]),
                    text=str(chunk["text"]),
                    metadata=record["metadata"],
                    distance=0.12,
                    relevance_score=0.88,
                )
            )
        return results


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def search_app(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> FastAPI:
    vector_store = FakeVectorStore()
    monkeypatch.setenv("RAG_APP_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("RAG_APP_CHROMA_DIR", str(tmp_path / "chroma"))
    get_settings.cache_clear()
    app = create_app()
    app.dependency_overrides[get_embedding_service] = lambda: FakeEmbeddingService()
    app.dependency_overrides[get_vector_store] = lambda: vector_store
    return app


@pytest.fixture
async def client(search_app: FastAPI) -> AsyncIterator[AsyncClient]:
    transport = ASGITransport(app=search_app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        yield client


@pytest.mark.anyio
async def test_search_returns_retrieved_chunks(client: AsyncClient) -> None:
    await client.post(
        "/documents/upload",
        files={
            "file": (
                "python-notes.txt",
                b"Python FastAPI apps can index document chunks for retrieval.",
                "text/plain",
            )
        },
    )

    response = await client.post("/search", json={"query": "FastAPI retrieval", "top_k": 1})

    assert response.status_code == 200
    body = response.json()
    assert body["query"] == "FastAPI retrieval"
    assert body["top_k"] == 1
    assert len(body["matches"]) == 1
    match = body["matches"][0]
    assert match["text"] == "Python FastAPI apps can index document chunks for retrieval."
    assert match["distance"] == 0.12
    assert match["relevance_score"] == 0.88
    assert match["metadata"]["filename"] == "python-notes.txt"
    assert match["metadata"]["chunk_index"] == 0


@pytest.mark.anyio
async def test_search_rejects_empty_query(client: AsyncClient) -> None:
    response = await client.post("/search", json={"query": "   "})

    assert response.status_code == 400
    assert response.json() == {"detail": "Query must not be empty."}


@pytest.mark.anyio
async def test_search_returns_clear_error_when_no_documents_are_indexed(
    client: AsyncClient,
) -> None:
    response = await client.post("/search", json={"query": "anything"})

    assert response.status_code == 404
    assert response.json() == {
        "detail": "No indexed documents found. Upload a document first."
    }
