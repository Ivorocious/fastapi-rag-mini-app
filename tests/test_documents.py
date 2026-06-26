from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from rag_mini_app.config import get_settings
from rag_mini_app.dependencies import get_embedding_service, get_vector_store
from rag_mini_app.main import create_app


class FakeEmbeddingService:
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [[float(index), float(len(text))] for index, text in enumerate(texts)]


class FakeVectorStore:
    def __init__(self) -> None:
        self.chunks: list[dict[str, object]] = []
        self.deleted_document_ids: list[str] = []

    def add_chunks(
        self,
        chunk_records: list[dict[str, object]],
        embeddings: list[list[float]],
        metadata: dict[str, str],
    ) -> None:
        self.chunks.extend(chunk_records)

    def delete_document_chunks(self, document_id: str) -> None:
        self.deleted_document_ids.append(document_id)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def documents_app(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> FastAPI:
    monkeypatch.setenv("RAG_APP_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("RAG_APP_CHROMA_DIR", str(tmp_path / "chroma"))
    get_settings.cache_clear()
    app = create_app()
    app.dependency_overrides[get_embedding_service] = lambda: FakeEmbeddingService()
    app.dependency_overrides[get_vector_store] = lambda: FakeVectorStore()
    return app


@pytest.fixture
async def client(documents_app: FastAPI) -> AsyncIterator[AsyncClient]:
    transport = ASGITransport(app=documents_app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        yield client


@pytest.mark.anyio
async def test_upload_txt_document_succeeds(client: AsyncClient) -> None:
    response = await client.post(
        "/documents/upload",
        files={
            "file": (
                "notes.txt",
                b"This is a test document for ingestion.",
                "text/plain",
            )
        },
    )

    assert response.status_code == 201
    body = response.json()
    assert body["document_id"]
    assert body["filename"] == "notes.txt"
    assert body["content_type"] == "text/plain"
    assert body["chunk_count"] == 1
    assert len(body["chunk_ids"]) == 1


@pytest.mark.anyio
async def test_upload_rejects_unsupported_file_type(client: AsyncClient) -> None:
    response = await client.post(
        "/documents/upload",
        files={"file": ("document.pdf", b"%PDF-1.7", "application/pdf")},
    )

    assert response.status_code == 400
    assert response.json() == {
        "detail": "Unsupported file type. Upload a .txt or .md file."
    }


@pytest.mark.anyio
async def test_upload_rejects_empty_file(client: AsyncClient) -> None:
    response = await client.post(
        "/documents/upload",
        files={"file": ("empty.txt", b"", "text/plain")},
    )

    assert response.status_code == 400
    assert response.json() == {"detail": "Uploaded file is empty."}


@pytest.mark.anyio
async def test_upload_returns_clear_error_when_gemini_api_key_is_missing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("RAG_APP_GEMINI_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RAG_APP_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("RAG_APP_CHROMA_DIR", str(tmp_path / "chroma"))
    get_settings.cache_clear()
    app = create_app()
    transport = ASGITransport(app=app)

    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/documents/upload",
            files={"file": ("notes.txt", b"content", "text/plain")},
        )

    assert response.status_code == 503
    assert response.json() == {"detail": "GEMINI_API_KEY is not configured."}


@pytest.mark.anyio
async def test_list_documents_returns_uploaded_metadata(client: AsyncClient) -> None:
    upload_response = await client.post(
        "/documents/upload",
        files={
            "file": (
                "readme.md",
                b"# Demo\n\nThis markdown file should be stored.",
                "text/markdown",
            )
        },
    )

    response = await client.get("/documents")

    assert response.status_code == 200
    documents = response.json()["documents"]
    assert documents == [upload_response.json()]


@pytest.mark.anyio
async def test_get_document_by_id_returns_metadata_and_chunks(
    client: AsyncClient,
) -> None:
    upload_response = await client.post(
        "/documents/upload",
        files={"file": ("notes.txt", b"Stored chunk text.", "text/plain")},
    )
    document_id = upload_response.json()["document_id"]

    response = await client.get(f"/documents/{document_id}")

    assert response.status_code == 200
    body = response.json()
    assert body["document_id"] == document_id
    assert body["filename"] == "notes.txt"
    assert body["chunk_count"] == 1
    assert body["chunk_ids"] == upload_response.json()["chunk_ids"]
    assert body["chunks"] == [
        {
            "chunk_id": f"{document_id}-chunk-0000",
            "index": 0,
            "text": "Stored chunk text.",
            "start": 0,
            "end": 18,
        }
    ]


@pytest.mark.anyio
async def test_get_missing_document_returns_404(client: AsyncClient) -> None:
    response = await client.get("/documents/missing-document")

    assert response.status_code == 404
    assert response.json() == {"detail": "Document not found."}


@pytest.mark.anyio
async def test_delete_document_removes_document_and_chunks(
    client: AsyncClient,
) -> None:
    upload_response = await client.post(
        "/documents/upload",
        files={"file": ("notes.txt", b"Document to delete.", "text/plain")},
    )
    document_id = upload_response.json()["document_id"]

    delete_response = await client.delete(f"/documents/{document_id}")
    list_response = await client.get("/documents")
    get_response = await client.get(f"/documents/{document_id}")

    assert delete_response.status_code == 200
    assert delete_response.json() == {
        "document_id": document_id,
        "deleted": True,
        "deleted_chunk_count": 1,
    }
    assert list_response.json() == {"documents": []}
    assert get_response.status_code == 404


@pytest.mark.anyio
async def test_delete_missing_document_returns_404(client: AsyncClient) -> None:
    response = await client.delete("/documents/missing-document")

    assert response.status_code == 404
    assert response.json() == {"detail": "Document not found."}
