from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field

from rag_mini_app.dependencies import get_embedding_service, get_vector_store
from rag_mini_app.services.embeddings import (
    EmbeddingServiceError,
    GeminiEmbeddingService,
    MissingGeminiAPIKeyError,
)
from rag_mini_app.services.retrieval import NoIndexedDocumentsError, retrieve_chunks
from rag_mini_app.services.vector_store import ChromaVectorStore, VectorStoreError

router = APIRouter(tags=["search"])


class SearchRequest(BaseModel):
    query: str
    top_k: int = Field(default=5, ge=1, le=20)


@router.post("/search")
async def search_documents(
    request: SearchRequest,
    embedding_service: GeminiEmbeddingService = Depends(get_embedding_service),
    vector_store: ChromaVectorStore = Depends(get_vector_store),
) -> dict[str, Any]:
    query = request.query.strip()
    if not query:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Query must not be empty.",
        )

    try:
        results = retrieve_chunks(
            query=query,
            top_k=request.top_k,
            embedding_service=embedding_service,
            vector_store=vector_store,
        )
    except HTTPException:
        raise
    except NoIndexedDocumentsError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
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

    return {
        "query": query,
        "top_k": request.top_k,
        "matches": [
            {
                "chunk_id": result.chunk_id,
                "text": result.text,
                "distance": result.distance,
                "relevance_score": result.relevance_score,
                "metadata": result.metadata,
            }
            for result in results
        ],
    }
