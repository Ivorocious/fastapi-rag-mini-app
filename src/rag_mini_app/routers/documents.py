from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status

from rag_mini_app.config import get_settings
from rag_mini_app.dependencies import get_embedding_service, get_vector_store
from rag_mini_app.services.chunking import chunk_text
from rag_mini_app.services.document_store import DocumentStore
from rag_mini_app.services.embeddings import (
    EmbeddingServiceError,
    GeminiEmbeddingService,
    MissingGeminiAPIKeyError,
)
from rag_mini_app.services.vector_store import ChromaVectorStore, VectorStoreError

router = APIRouter(prefix="/documents", tags=["documents"])

SUPPORTED_EXTENSIONS = {".txt", ".md"}


@router.post("/upload", status_code=status.HTTP_201_CREATED)
async def upload_document(
    file: UploadFile = File(...),
    embedding_service: GeminiEmbeddingService = Depends(get_embedding_service),
    vector_store: ChromaVectorStore = Depends(get_vector_store),
) -> dict[str, object]:
    filename = file.filename or ""
    extension = Path(filename).suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unsupported file type. Upload a .txt or .md file.",
        )

    raw_content = await file.read()
    if not raw_content:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )

    try:
        text = raw_content.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file must be UTF-8 encoded text.",
        ) from exc

    chunks = chunk_text(text)
    if not chunks:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file contains no text.",
        )

    document_id = str(uuid4())
    chunk_records = [
        {
            "chunk_id": f"{document_id}-chunk-{chunk.index:04d}",
            "index": chunk.index,
            "text": chunk.text,
            "start": chunk.start,
            "end": chunk.end,
        }
        for chunk in chunks
    ]
    chunk_ids = [chunk["chunk_id"] for chunk in chunk_records]
    document = {
        "document_id": document_id,
        "filename": filename,
        "content_type": file.content_type or "application/octet-stream",
        "uploaded_at": datetime.now(timezone.utc).isoformat(),
        "chunk_count": len(chunk_records),
        "chunk_ids": chunk_ids,
        "chunks": chunk_records,
    }

    try:
        embeddings = embedding_service.embed_texts(
            [str(chunk["text"]) for chunk in chunk_records]
        )
        vector_store.add_chunks(
            chunk_records=chunk_records,
            embeddings=embeddings,
            metadata={
                "document_id": str(document["document_id"]),
                "filename": str(document["filename"]),
                "uploaded_at": str(document["uploaded_at"]),
            },
        )
    except MissingGeminiAPIKeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except EmbeddingServiceError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc
    except VectorStoreError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from exc

    store = DocumentStore(get_settings().data_dir)
    store.save_document(document)

    return {
        "document_id": document["document_id"],
        "filename": document["filename"],
        "content_type": document["content_type"],
        "uploaded_at": document["uploaded_at"],
        "chunk_count": document["chunk_count"],
        "chunk_ids": document["chunk_ids"],
    }


@router.get("")
async def list_documents() -> dict[str, list[dict[str, object]]]:
    store = DocumentStore(get_settings().data_dir)
    return {"documents": store.list_documents()}


@router.get("/{document_id}")
async def get_document(document_id: str) -> dict[str, object]:
    store = DocumentStore(get_settings().data_dir)
    document = store.get_document(document_id)
    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        )

    return document


@router.delete("/{document_id}")
async def delete_document(
    document_id: str,
    vector_store: ChromaVectorStore = Depends(get_vector_store),
) -> dict[str, object]:
    store = DocumentStore(get_settings().data_dir)
    document = store.get_document(document_id)
    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        )

    try:
        vector_store.delete_document_chunks(document_id)
    except VectorStoreError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from exc

    store.delete_document(document_id)

    return {
        "document_id": document_id,
        "deleted": True,
        "deleted_chunk_count": document["chunk_count"],
    }
