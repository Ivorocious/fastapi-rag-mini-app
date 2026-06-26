from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field

from rag_mini_app.dependencies import (
    get_answer_service,
    get_embedding_service,
    get_vector_store,
)
from rag_mini_app.services.answer_generation import (
    AnswerGenerationError,
    GeminiAnswerService,
)
from rag_mini_app.services.embeddings import (
    EmbeddingServiceError,
    GeminiEmbeddingService,
    MissingGeminiAPIKeyError,
)
from rag_mini_app.services.retrieval import NoIndexedDocumentsError, retrieve_chunks
from rag_mini_app.services.vector_store import ChromaVectorStore, SearchResult, VectorStoreError

router = APIRouter(tags=["query"])


class QueryRequest(BaseModel):
    question: str
    top_k: int = Field(default=3, ge=1, le=10)


@router.post("/query")
async def query_documents(
    request: QueryRequest,
    embedding_service: GeminiEmbeddingService = Depends(get_embedding_service),
    vector_store: ChromaVectorStore = Depends(get_vector_store),
    answer_service: GeminiAnswerService = Depends(get_answer_service),
) -> dict[str, Any]:
    question = request.question.strip()
    if not question:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Question must not be empty.",
        )

    try:
        results = retrieve_chunks(
            query=question,
            top_k=request.top_k,
            embedding_service=embedding_service,
            vector_store=vector_store,
            query_task_type="QUESTION_ANSWERING",
        )
        if not results:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="No relevant chunks found for the question.",
            )

        context = _build_context(results)
        answer = answer_service.generate_answer(question=question, context=context)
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
    except AnswerGenerationError as exc:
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
        "question": question,
        "answer": answer,
        "model": answer_service.model,
        "sources": [
            _source_from_result(source_number=source_number, result=result)
            for source_number, result in enumerate(results, start=1)
        ],
    }


def _build_context(results: list[SearchResult]) -> str:
    context_parts: list[str] = []
    for index, result in enumerate(results, start=1):
        filename = result.metadata.get("filename", "unknown")
        chunk_index = result.metadata.get("chunk_index", "unknown")
        context_parts.append(
            f"[{index}] {filename}, chunk {chunk_index}\n{result.text}"
        )

    return "\n\n".join(context_parts)


def _source_from_result(source_number: int, result: SearchResult) -> dict[str, Any]:
    return {
        "source_number": source_number,
        "document_id": result.metadata.get("document_id"),
        "filename": result.metadata.get("filename"),
        "chunk_id": result.metadata.get("chunk_id", result.chunk_id),
        "chunk_index": result.metadata.get("chunk_index"),
        "distance": result.distance,
        "relevance_score": result.relevance_score,
    }
