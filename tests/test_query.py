from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from rag_mini_app.config import get_settings
from rag_mini_app.dependencies import (
    get_answer_service,
    get_embedding_service,
    get_vector_store,
)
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


class FakeAnswerService:
    model = "fake-chat-model"

    def generate_answer(self, question: str, context: str) -> str:
        assert question == "What does the document say about retrieval?"
        assert "[1] python-notes.txt, chunk 0" in context
        assert "document chunks for retrieval" in context
        return "The document says FastAPI apps can index document chunks for retrieval [1]."


class FakeVectorStore:
    def __init__(self, *, return_matches: bool = True) -> None:
        self.return_matches = return_matches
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
        if not self.return_matches:
            return []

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


def create_query_test_app(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    vector_store: FakeVectorStore,
) -> FastAPI:
    monkeypatch.setenv("RAG_APP_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("RAG_APP_CHROMA_DIR", str(tmp_path / "chroma"))
    get_settings.cache_clear()
    app = create_app()
    app.dependency_overrides[get_embedding_service] = lambda: FakeEmbeddingService()
    app.dependency_overrides[get_vector_store] = lambda: vector_store
    app.dependency_overrides[get_answer_service] = lambda: FakeAnswerService()
    return app


@pytest.fixture
async def client(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> AsyncIterator[AsyncClient]:
    app = create_query_test_app(
        monkeypatch=monkeypatch,
        tmp_path=tmp_path,
        vector_store=FakeVectorStore(),
    )
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        yield client


@pytest.mark.anyio
async def test_query_returns_answer_with_sources(client: AsyncClient) -> None:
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

    response = await client.post(
        "/query",
        json={
            "question": "What does the document say about retrieval?",
            "top_k": 1,
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["question"] == "What does the document say about retrieval?"
    assert (
        body["answer"]
        == "The document says FastAPI apps can index document chunks for retrieval [1]."
    )
    assert body["model"] == "fake-chat-model"
    assert body["sources"] == [
        {
            "source_number": 1,
            "document_id": body["sources"][0]["document_id"],
            "filename": "python-notes.txt",
            "chunk_id": body["sources"][0]["chunk_id"],
            "chunk_index": 0,
            "distance": 0.12,
            "relevance_score": 0.88,
        }
    ]


@pytest.mark.anyio
async def test_query_rejects_empty_question(client: AsyncClient) -> None:
    response = await client.post("/query", json={"question": "   "})

    assert response.status_code == 400
    assert response.json() == {"detail": "Question must not be empty."}


@pytest.mark.anyio
async def test_query_returns_clear_error_when_no_documents_are_indexed(
    client: AsyncClient,
) -> None:
    response = await client.post("/query", json={"question": "What is indexed?"})

    assert response.status_code == 404
    assert response.json() == {
        "detail": "No indexed documents found. Upload a document first."
    }


@pytest.mark.anyio
async def test_query_returns_clear_error_when_no_chunks_match(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    app = create_query_test_app(
        monkeypatch=monkeypatch,
        tmp_path=tmp_path,
        vector_store=FakeVectorStore(return_matches=False),
    )
    transport = ASGITransport(app=app)

    async with AsyncClient(transport=transport, base_url="http://test") as client:
        await client.post(
            "/documents/upload",
            files={"file": ("notes.txt", b"Stored but not matched.", "text/plain")},
        )
        response = await client.post("/query", json={"question": "No match?"})

    assert response.status_code == 404
    assert response.json() == {"detail": "No relevant chunks found for the question."}
